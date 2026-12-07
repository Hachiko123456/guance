// Command guance-capture is a headless, single-binary WebSocket passive capture
// helper for Guance built on github.com/lqqyt2423/go-mitmproxy.
//
// It implements the exact CLI and stdout line protocol expected by Guance's
// SubprocessCaptureSupervisor:
//   - Only WebSocket payloads for allowlisted hosts are emitted on stdout as
//     "GUANCE_FRAME <json>\n" (and oversized frames as "GUANCE_DIAG <json>\n").
//   - HTTP headers, cookies, query strings, proxy credentials, and CA private
//     keys are never emitted or logged.
//   - Non-allowlisted HTTPS hosts bypass TLS interception completely via pure
//     TCP pass-through.
package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"encoding/pem"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/lqqyt2423/go-mitmproxy/cert"
	"github.com/lqqyt2423/go-mitmproxy/proxy"
	log "github.com/sirupsen/logrus"
)

const (
	appVersion           = "0.1.0"
	framePrefix          = "GUANCE_FRAME "
	diagPrefix           = "GUANCE_DIAG "
	defaultMaxFrameBytes = 1_048_576
	minMaxFrameBytes     = 256
)

type stringSliceFlag []string

func (s *stringSliceFlag) String() string {
	return strings.Join(*s, ",")
}

func (s *stringSliceFlag) Set(value string) error {
	*s = append(*s, value)
	return nil
}

type cliConfig struct {
	mode          string
	upstreamURL   *url.URL
	listenHost    string
	listenPort    int
	confdir       string
	quiet         bool
	allowHostsRaw string
	allowRegex    *regexp.Regexp
	sslInsecure   bool
	showVersion   bool
}

func parseArgs(args []string) (cliConfig, error) {
	var cfg cliConfig
	var setArgs stringSliceFlag
	var ignoredScript string

	fs := flag.NewFlagSet("guance-capture", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.StringVar(&cfg.mode, "mode", "regular", "proxy mode: regular or upstream:<url>")
	fs.StringVar(&cfg.listenHost, "listen-host", "127.0.0.1", "bind host")
	fs.IntVar(&cfg.listenPort, "listen-port", 8080, "bind port")
	fs.Var(&setArgs, "set", "key=value option (supports confdir=... and block_global=...)")
	fs.BoolVar(&cfg.quiet, "quiet", false, "suppress stderr log output")
	fs.StringVar(&cfg.allowHostsRaw, "allow-hosts", "", "RE2 regex of hosts allowed for TLS interception")
	fs.StringVar(&ignoredScript, "s", "", "ignored compatibility flag for mitmdump CLI parity")
	fs.BoolVar(&cfg.sslInsecure, "ssl-insecure", false, "skip upstream TLS verification (testing only)")
	fs.BoolVar(&cfg.showVersion, "version", false, "print version and exit")

	if err := fs.Parse(args); err != nil {
		return cfg, err
	}
	if cfg.showVersion {
		return cfg, nil
	}

	if cfg.listenHost == "" {
		return cfg, errors.New("listen-host must not be empty")
	}
	if cfg.listenPort < 0 || cfg.listenPort > 65535 {
		return cfg, fmt.Errorf("listen-port out of range: %d", cfg.listenPort)
	}

	mode := strings.TrimSpace(cfg.mode)
	switch {
	case mode == "" || mode == "regular":
		cfg.mode = "regular"
	case strings.HasPrefix(mode, "upstream:"):
		rawUpstream := strings.TrimSpace(strings.TrimPrefix(mode, "upstream:"))
		if rawUpstream == "" {
			return cfg, errors.New("upstream mode requires a non-empty URL")
		}
		parsed, err := url.Parse(rawUpstream)
		if err != nil || parsed.Scheme == "" || parsed.Host == "" {
			return cfg, fmt.Errorf("invalid upstream proxy URL")
		}
		switch strings.ToLower(parsed.Scheme) {
		case "http", "https", "socks5", "socks5h":
		default:
			return cfg, fmt.Errorf("unsupported upstream proxy scheme: %s", parsed.Scheme)
		}
		cfg.mode = mode
		cfg.upstreamURL = parsed
	default:
		return cfg, fmt.Errorf("unsupported mode: %s", mode)
	}

	for _, entry := range setArgs {
		key, val, ok := strings.Cut(entry, "=")
		if !ok {
			continue
		}
		switch strings.TrimSpace(key) {
		case "confdir":
			cfg.confdir = strings.TrimSpace(val)
		case "block_global":
			// Accepted for CLI compatibility; listen-host already bounds bind address.
		}
	}

	if strings.TrimSpace(cfg.allowHostsRaw) != "" {
		compiled, err := regexp.Compile(cfg.allowHostsRaw)
		if err != nil {
			return cfg, fmt.Errorf("invalid --allow-hosts regex: %w", err)
		}
		cfg.allowRegex = compiled
	}

	return cfg, nil
}

func envAllowedHosts(raw string) map[string]struct{} {
	allowed := make(map[string]struct{})
	for _, part := range strings.Split(raw, ",") {
		host := normalizeHost(part)
		if host != "" {
			allowed[host] = struct{}{}
		}
	}
	return allowed
}

func envMaxFrameBytes(raw string) int {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return defaultMaxFrameBytes
	}
	value, err := strconv.Atoi(trimmed)
	if err != nil {
		return defaultMaxFrameBytes
	}
	if value < minMaxFrameBytes {
		return minMaxFrameBytes
	}
	return value
}

func normalizeHost(raw string) string {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return ""
	}
	if host, _, err := net.SplitHostPort(trimmed); err == nil {
		trimmed = host
	} else {
		// Handle IPv6 brackets without port or plain host without port.
		trimmed = strings.TrimPrefix(trimmed, "[")
		trimmed = strings.TrimSuffix(trimmed, "]")
	}
	return strings.TrimSuffix(strings.ToLower(strings.TrimSpace(trimmed)), ".")
}

type hostMatcher struct {
	allowRegex *regexp.Regexp
	envHosts   map[string]struct{}
}

func newHostMatcher(allowRegex *regexp.Regexp, envHosts map[string]struct{}) *hostMatcher {
	return &hostMatcher{
		allowRegex: allowRegex,
		envHosts:   envHosts,
	}
}

func (m *hostMatcher) shouldIntercept(req *http.Request) bool {
	if req == nil {
		return false
	}
	rawHost := strings.TrimSpace(req.Host)
	if rawHost == "" && req.URL != nil {
		rawHost = strings.TrimSpace(req.URL.Host)
	}
	normalized := normalizeHost(rawHost)
	if m.allowRegex != nil {
		if m.allowRegex.MatchString(rawHost) || (normalized != "" && m.allowRegex.MatchString(normalized)) {
			return true
		}
		return false
	}
	if len(m.envHosts) > 0 {
		_, ok := m.envHosts[normalized]
		return ok
	}
	return true
}

func (m *hostMatcher) isFrameHostAllowed(host string) bool {
	normalized := normalizeHost(host)
	if normalized == "" {
		return false
	}
	if len(m.envHosts) > 0 {
		if _, ok := m.envHosts[normalized]; !ok {
			return false
		}
	}
	if m.allowRegex != nil {
		if !m.allowRegex.MatchString(normalized) {
			return false
		}
	}
	return true
}

// ensureSelfSignCA loads or generates mitmproxy-compatible CA files in confdir
// and guarantees both mitmproxy-ca-cert.pem and mitmproxy-ca-cert.cer exist even
// when an existing mitmproxy-ca.pem was loaded without its public cert sidecars.
func ensureSelfSignCA(confdir string) (cert.CA, error) {
	ca, err := cert.NewSelfSignCA(confdir)
	if err != nil {
		return nil, err
	}
	rootCert := ca.GetRootCA()
	if rootCert == nil || len(rootCert.Raw) == 0 {
		return ca, nil
	}
	storeDir := confdir
	if selfCA, ok := ca.(*cert.SelfSignCA); ok && selfCA.StorePath != "" {
		storeDir = selfCA.StorePath
	}
	if storeDir == "" {
		return ca, nil
	}
	pemBytes := pem.EncodeToMemory(&pem.Block{
		Type:  "CERTIFICATE",
		Bytes: rootCert.Raw,
	})
	for _, name := range []string{"mitmproxy-ca-cert.pem", "mitmproxy-ca-cert.cer"} {
		target := filepath.Join(storeDir, name)
		if info, statErr := os.Stat(target); statErr == nil && info.Mode().IsRegular() && info.Size() > 0 {
			continue
		}
		if writeErr := os.WriteFile(target, pemBytes, 0o644); writeErr != nil {
			return nil, fmt.Errorf("write %s: %w", name, writeErr)
		}
	}
	return ca, nil
}

type flowState struct {
	emitted  int
	sequence int
}

type frameRecord struct {
	Host         string  `json:"host"`
	PayloadB64   string  `json:"payload_b64"`
	ReceivedAt   float64 `json:"received_at"`
	ConnectionID string  `json:"connection_id"`
	Sequence     int     `json:"sequence"`
	Direction    string  `json:"direction"`
}

type diagRecord struct {
	Level string `json:"level"`
	Code  string `json:"code"`
	Bytes int    `json:"bytes"`
}

type guanceWSAddon struct {
	proxy.BaseAddon

	mu            sync.Mutex
	out           io.Writer
	matcher       *hostMatcher
	maxFrameBytes int
	flows         map[string]*flowState
}

func newGuanceWSAddon(out io.Writer, matcher *hostMatcher, maxFrameBytes int) *guanceWSAddon {
	if maxFrameBytes < minMaxFrameBytes {
		maxFrameBytes = minMaxFrameBytes
	}
	return &guanceWSAddon{
		out:           out,
		matcher:       matcher,
		maxFrameBytes: maxFrameBytes,
		flows:         make(map[string]*flowState),
	}
}

func flowHost(f *proxy.Flow) string {
	if f == nil {
		return ""
	}
	if f.Request != nil {
		if f.Request.URL != nil && f.Request.URL.Host != "" {
			if host := normalizeHost(f.Request.URL.Host); host != "" {
				return host
			}
		}
		if rawReq := f.Request.Raw(); rawReq != nil && rawReq.Host != "" {
			if host := normalizeHost(rawReq.Host); host != "" {
				return host
			}
		}
	}
	if f.ConnContext != nil && f.ConnContext.ServerConn != nil && f.ConnContext.ServerConn.Address != "" {
		return normalizeHost(f.ConnContext.ServerConn.Address)
	}
	return ""
}

func flowConnectionID(f *proxy.Flow) string {
	if f == nil {
		return ""
	}
	id := f.Id.String()
	if len(id) > 96 {
		return id[:96]
	}
	return id
}

func (a *guanceWSAddon) writeLineLocked(prefix string, record any) {
	encoded, err := json.Marshal(record)
	if err != nil {
		return
	}
	var buf bytes.Buffer
	buf.Grow(len(prefix) + len(encoded) + 1)
	buf.WriteString(prefix)
	buf.Write(encoded)
	buf.WriteByte('\n')
	_, _ = a.out.Write(buf.Bytes())
}

func (a *guanceWSAddon) drainFlowLocked(f *proxy.Flow) {
	if f == nil || f.WebSocket == nil {
		return
	}
	connID := flowConnectionID(f)
	state := a.flows[connID]
	if state == nil {
		state = &flowState{}
		a.flows[connID] = state
	}
	msgs := f.WebSocket.Messages
	if state.emitted >= len(msgs) {
		return
	}
	host := flowHost(f)
	hostAllowed := a.matcher.isFrameHostAllowed(host)

	for i := state.emitted; i < len(msgs); i++ {
		msg := msgs[i]
		state.emitted = i + 1
		if msg == nil || !hostAllowed {
			continue
		}
		content := msg.Content
		if len(content) > a.maxFrameBytes {
			a.writeLineLocked(diagPrefix, diagRecord{
				Level: "warning",
				Code:  "frame_too_large",
				Bytes: len(content),
			})
			continue
		}
		ts := msg.Timestamp
		if ts.IsZero() {
			ts = time.Now()
		}
		direction := "server"
		if msg.FromClient {
			direction = "client"
		}
		seq := state.sequence
		state.sequence++
		a.writeLineLocked(framePrefix, frameRecord{
			Host:         host,
			PayloadB64:   base64.StdEncoding.EncodeToString(content),
			ReceivedAt:   float64(ts.UnixNano()) / 1e9,
			ConnectionID: connID,
			Sequence:     seq,
			Direction:    direction,
		})
	}
}

func (a *guanceWSAddon) WebSocketMessage(f *proxy.Flow) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.drainFlowLocked(f)
}

func (a *guanceWSAddon) WebSocketEnd(f *proxy.Flow) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.drainFlowLocked(f)
	delete(a.flows, flowConnectionID(f))
}

func buildProxy(cfg cliConfig, out io.Writer, allowedEnv string, maxBytesEnv string) (*proxy.Proxy, error) {
	addr := net.JoinHostPort(cfg.listenHost, strconv.Itoa(cfg.listenPort))
	opts := &proxy.Options{
		Addr:              addr,
		StreamLargeBodies: 1024 * 1024 * 5,
		SslInsecure:       cfg.sslInsecure,
		CaRootPath:        cfg.confdir,
		NewCaFunc: func() (cert.CA, error) {
			return ensureSelfSignCA(cfg.confdir)
		},
	}

	p, err := proxy.NewProxy(opts)
	if err != nil {
		return nil, err
	}

	// Explicitly control upstream routing so regular mode never inherits
	// HTTP_PROXY/HTTPS_PROXY from the environment and never loops onto itself.
	if cfg.upstreamURL != nil {
		upstream := cfg.upstreamURL
		p.SetUpstreamProxy(func(*http.Request) (*url.URL, error) {
			return upstream, nil
		})
	} else {
		p.SetUpstreamProxy(func(*http.Request) (*url.URL, error) {
			return nil, nil
		})
	}

	matcher := newHostMatcher(cfg.allowRegex, envAllowedHosts(allowedEnv))
	p.SetShouldInterceptRule(matcher.shouldIntercept)
	p.AddAddon(newGuanceWSAddon(out, matcher, envMaxFrameBytes(maxBytesEnv)))
	return p, nil
}

func configureLogging(quiet bool) {
	if quiet {
		log.SetOutput(io.Discard)
		log.SetLevel(log.PanicLevel)
		return
	}
	log.SetOutput(os.Stderr)
	log.SetLevel(log.ErrorLevel)
}

func main() {
	cfg, err := parseArgs(os.Args[1:])
	if err != nil {
		fmt.Fprintf(os.Stderr, "guance-capture: %v\n", err)
		os.Exit(2)
	}
	if cfg.showVersion {
		fmt.Printf("guance-capture %s (go-mitmproxy v%s)\n", appVersion, proxy.Version)
		return
	}

	configureLogging(cfg.quiet)

	p, err := buildProxy(
		cfg,
		os.Stdout,
		os.Getenv("GUANCE_ALLOWED_HOSTS"),
		os.Getenv("GUANCE_MAX_FRAME_BYTES"),
	)
	if err != nil {
		fmt.Fprintf(os.Stderr, "guance-capture: init failed: %v\n", err)
		os.Exit(1)
	}

	sigCtx, stopSignals := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stopSignals()

	errCh := make(chan error, 1)
	go func() {
		errCh <- p.Start()
	}()

	select {
	case <-sigCtx.Done():
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = p.Shutdown(shutdownCtx)
	case runErr := <-errCh:
		if runErr != nil && !errors.Is(runErr, http.ErrServerClosed) {
			fmt.Fprintf(os.Stderr, "guance-capture: %v\n", runErr)
			os.Exit(1)
		}
	}
}
