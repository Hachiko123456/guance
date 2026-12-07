package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"crypto/rsa"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/base64"
	"encoding/json"
	"encoding/pem"
	"io"
	"math/big"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/lqqyt2423/go-mitmproxy/proxy"
)

type lockedBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *lockedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

func freePort(t *testing.T) int {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("allocate port: %v", err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	_ = ln.Close()
	return port
}

func startTestProxy(
	t *testing.T,
	args []string,
	allowedEnv string,
	maxBytesEnv string,
) (string, *lockedBuffer, string, func()) {
	t.Helper()
	configureLogging(true)

	confdir := t.TempDir()
	port := freePort(t)
	fullArgs := append([]string{
		"--listen-host", "127.0.0.1",
		"--listen-port", itoa(port),
		"--set", "confdir=" + confdir,
		"--set", "block_global=false",
		"--quiet",
	}, args...)

	cfg, err := parseArgs(fullArgs)
	if err != nil {
		t.Fatalf("parseArgs: %v", err)
	}
	out := &lockedBuffer{}
	p, err := buildProxy(cfg, out, allowedEnv, maxBytesEnv)
	if err != nil {
		t.Fatalf("buildProxy: %v", err)
	}

	go func() {
		_ = p.Start()
	}()

	addr := net.JoinHostPort("127.0.0.1", itoa(port))
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		conn, dialErr := net.DialTimeout("tcp", addr, 100*time.Millisecond)
		if dialErr == nil {
			_ = conn.Close()
			break
		}
		time.Sleep(20 * time.Millisecond)
	}

	cleanup := func() {
		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		_ = p.Shutdown(ctx)
	}
	return "http://" + addr, out, confdir, cleanup
}

func itoa(v int) string {
	return (&big.Int{}).SetInt64(int64(v)).String()
}

func startWSEchoServer(t *testing.T) *httptest.Server {
	t.Helper()
	upgrader := websocket.Upgrader{
		CheckOrigin: func(r *http.Request) bool { return true },
	}
	return httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if websocket.IsWebSocketUpgrade(r) {
			conn, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer conn.Close()
			for {
				mt, data, err := conn.ReadMessage()
				if err != nil {
					return
				}
				if err := conn.WriteMessage(mt, data); err != nil {
					return
				}
			}
		}
		_, _ = io.WriteString(w, "ok-https")
	}))
}

func loadCertPool(t *testing.T, certPath string) *x509.CertPool {
	t.Helper()
	pemBytes, err := os.ReadFile(certPath)
	if err != nil {
		t.Fatalf("read cert %s: %v", certPath, err)
	}
	pool := x509.NewCertPool()
	if !pool.AppendCertsFromPEM(pemBytes) {
		t.Fatalf("append cert %s failed", certPath)
	}
	return pool
}

func parseFrameLines(t *testing.T, raw string) ([]frameRecord, []diagRecord) {
	t.Helper()
	var frames []frameRecord
	var diags []diagRecord
	scanner := bufio.NewScanner(strings.NewReader(raw))
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		switch {
		case strings.HasPrefix(line, framePrefix):
			var rec frameRecord
			if err := json.Unmarshal([]byte(strings.TrimPrefix(line, framePrefix)), &rec); err != nil {
				t.Fatalf("invalid frame json %q: %v", line, err)
			}
			frames = append(frames, rec)
		case strings.HasPrefix(line, diagPrefix):
			var rec diagRecord
			if err := json.Unmarshal([]byte(strings.TrimPrefix(line, diagPrefix)), &rec); err != nil {
				t.Fatalf("invalid diag json %q: %v", line, err)
			}
			diags = append(diags, rec)
		default:
			t.Fatalf("unexpected stdout line: %q", line)
		}
	}
	return frames, diags
}

func waitForCondition(t *testing.T, timeout time.Duration, check func() bool, desc string) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if check() {
			return
		}
		time.Sleep(25 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", desc)
}

func TestParseArgsAndModes(t *testing.T) {
	cfg, err := parseArgs([]string{
		"--mode", "upstream:http://127.0.0.1:7890",
		"--listen-host", "127.0.0.1",
		"--listen-port", "8080",
		"--set", "confdir=C:\\tmp\\ca",
		"--set", "block_global=false",
		"--quiet",
		"--allow-hosts", `(?i)^(?:hlxyxws\.huanle\.qq\.com)\.?(:[0-9]+)?$`,
		"-s", "ignored-addon.py",
	})
	if err != nil {
		t.Fatalf("parseArgs unexpected error: %v", err)
	}
	if cfg.upstreamURL == nil || cfg.upstreamURL.String() != "http://127.0.0.1:7890" {
		t.Fatalf("unexpected upstreamURL: %v", cfg.upstreamURL)
	}
	if cfg.confdir != `C:\tmp\ca` {
		t.Fatalf("unexpected confdir: %q", cfg.confdir)
	}
	if cfg.allowRegex == nil || !cfg.allowRegex.MatchString("hlxyxws.huanle.qq.com:443") {
		t.Fatalf("allowRegex did not match expected host")
	}
	if cfg.allowRegex.MatchString("other.example.com:443") {
		t.Fatalf("allowRegex unexpectedly matched non-allowlisted host")
	}

	if _, err := parseArgs([]string{"--mode", "invalid"}); err == nil {
		t.Fatalf("expected error for invalid mode")
	}
	if _, err := parseArgs([]string{"--listen-port", "70000"}); err == nil {
		t.Fatalf("expected error for out-of-range port")
	}
}

func TestEnsureSelfSignCALoadsLegacyPKCS1AndCreatesCer(t *testing.T) {
	dir := t.TempDir()
	key, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		t.Fatalf("rsa.GenerateKey: %v", err)
	}
	tmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(12345),
		Subject:               pkix.Name{CommonName: "mitmproxy"},
		NotBefore:             time.Now().Add(-time.Hour),
		NotAfter:              time.Now().Add(24 * time.Hour),
		BasicConstraintsValid: true,
		IsCA:                  true,
		KeyUsage:              x509.KeyUsageCertSign | x509.KeyUsageCRLSign,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		t.Fatalf("CreateCertificate: %v", err)
	}
	var combined bytes.Buffer
	_ = pem.Encode(&combined, &pem.Block{Type: "RSA PRIVATE KEY", Bytes: x509.MarshalPKCS1PrivateKey(key)})
	_ = pem.Encode(&combined, &pem.Block{Type: "CERTIFICATE", Bytes: der})
	if err := os.WriteFile(filepath.Join(dir, "mitmproxy-ca.pem"), combined.Bytes(), 0o600); err != nil {
		t.Fatalf("write legacy mitmproxy-ca.pem: %v", err)
	}

	ca, err := ensureSelfSignCA(dir)
	if err != nil {
		t.Fatalf("ensureSelfSignCA: %v", err)
	}
	if !bytes.Equal(ca.GetRootCA().Raw, der) {
		t.Fatalf("loaded CA certificate did not match legacy mitmproxy-ca.pem")
	}
	for _, name := range []string{"mitmproxy-ca-cert.cer", "mitmproxy-ca-cert.pem"} {
		data, readErr := os.ReadFile(filepath.Join(dir, name))
		if readErr != nil {
			t.Fatalf("expected sidecar %s to exist: %v", name, readErr)
		}
		block, _ := pem.Decode(data)
		if block == nil || block.Type != "CERTIFICATE" || !bytes.Equal(block.Bytes, der) {
			t.Fatalf("sidecar %s did not contain matching CERTIFICATE PEM", name)
		}
	}
}

func TestWSSCaptureAndPrivacyBoundaries(t *testing.T) {
	wsServer := startWSEchoServer(t)
	defer wsServer.Close()

	proxyAddr, out, confdir, cleanup := startTestProxy(
		t,
		[]string{
			"--mode", "regular",
			"--allow-hosts", `(?i)^(?:localhost)\.?(:[0-9]+)?$`,
			"--ssl-insecure",
		},
		"localhost",
		"1048576",
	)
	defer cleanup()

	proxyURL, _ := url.Parse(proxyAddr)
	caPool := loadCertPool(t, filepath.Join(confdir, "mitmproxy-ca-cert.cer"))

	dialer := websocket.Dialer{
		Proxy: http.ProxyURL(proxyURL),
		TLSClientConfig: &tls.Config{
			RootCAs: caPool,
		},
	}
	wsURL := strings.Replace(wsServer.URL, "https://127.0.0.1", "wss://localhost", 1) + "/room?token=SECRET_QUERY_TOKEN"
	headers := http.Header{
		"Cookie":        []string{"session=SECRET_COOKIE_VALUE"},
		"Authorization": []string{"Bearer SECRET_BEARER_TOKEN"},
	}
	conn, _, err := dialer.Dial(wsURL, headers)
	if err != nil {
		t.Fatalf("websocket dial through guance-capture failed: %v", err)
	}

	payload := []byte{0x01, 0x02, 0xde, 0xad, 0xbe, 0xef}
	if err := conn.WriteMessage(websocket.BinaryMessage, payload); err != nil {
		t.Fatalf("write ws message: %v", err)
	}
	mt, echoed, err := conn.ReadMessage()
	if err != nil {
		t.Fatalf("read echoed ws message: %v", err)
	}
	if mt != websocket.BinaryMessage || !bytes.Equal(echoed, payload) {
		t.Fatalf("unexpected echoed message: type=%d data=%x", mt, echoed)
	}
	_ = conn.WriteMessage(websocket.CloseMessage, websocket.FormatCloseMessage(websocket.CloseNormalClosure, ""))
	_ = conn.Close()

	waitForCondition(t, 2*time.Second, func() bool {
		frames, _ := parseFrameLines(t, out.String())
		return len(frames) >= 2
	}, "2 captured websocket frames")

	rawOut := out.String()
	for _, secret := range []string{"SECRET_QUERY_TOKEN", "SECRET_COOKIE_VALUE", "SECRET_BEARER_TOKEN"} {
		if strings.Contains(rawOut, secret) {
			t.Fatalf("privacy violation: stdout leaked %s", secret)
		}
	}

	frames, diags := parseFrameLines(t, rawOut)
	if len(diags) != 0 {
		t.Fatalf("unexpected diags: %+v", diags)
	}
	if len(frames) != 2 {
		t.Fatalf("expected 2 frames, got %d", len(frames))
	}
	expectedB64 := base64.StdEncoding.EncodeToString(payload)
	if frames[0].Direction != "client" || frames[1].Direction != "server" {
		t.Fatalf("unexpected directions: %+v", frames)
	}
	for i, f := range frames {
		if f.Host != "localhost" {
			t.Fatalf("frame %d host=%q", i, f.Host)
		}
		if f.PayloadB64 != expectedB64 {
			t.Fatalf("frame %d payload_b64=%q want %q", i, f.PayloadB64, expectedB64)
		}
		if f.Sequence != i {
			t.Fatalf("frame %d sequence=%d", i, f.Sequence)
		}
		if f.ConnectionID == "" || f.ConnectionID != frames[0].ConnectionID {
			t.Fatalf("frame %d inconsistent connection_id=%q", i, f.ConnectionID)
		}
	}
}

func TestNonAllowlistedHostPurePassThrough(t *testing.T) {
	upstreamServer := startWSEchoServer(t)
	defer upstreamServer.Close()

	proxyAddr, out, _, cleanup := startTestProxy(
		t,
		[]string{
			"--mode", "regular",
			"--allow-hosts", `(?i)^(?:hlxyxws\.huanle\.qq\.com)\.?(:[0-9]+)?$`,
		},
		"hlxyxws.huanle.qq.com",
		"1048576",
	)
	defer cleanup()

	proxyURL, _ := url.Parse(proxyAddr)
	// Trust ONLY the upstream server certificate (NOT mitmproxy CA).
	// If guance-capture attempted MITM interception, the TLS handshake would fail!
	upstreamPool := x509.NewCertPool()
	upstreamPool.AddCert(upstreamServer.Certificate())
	client := &http.Client{
		Transport: &http.Transport{
			Proxy: http.ProxyURL(proxyURL),
			TLSClientConfig: &tls.Config{
				RootCAs: upstreamPool,
			},
		},
		Timeout: 3 * time.Second,
	}

	resp, err := client.Get(upstreamServer.URL)
	if err != nil {
		t.Fatalf("pass-through HTTPS request failed: %v", err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if string(body) != "ok-https" {
		t.Fatalf("unexpected pass-through body: %q", string(body))
	}
	if out.String() != "" {
		t.Fatalf("expected zero stdout lines for pass-through host, got: %q", out.String())
	}
}

func TestUpstreamProxyChaining(t *testing.T) {
	wsServer := startWSEchoServer(t)
	defer wsServer.Close()

	var connectCount atomic.Int32
	upstreamProxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodConnect {
			http.Error(w, "connect only", http.StatusMethodNotAllowed)
			return
		}
		connectCount.Add(1)
		targetConn, err := net.DialTimeout("tcp", r.Host, 2*time.Second)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
			return
		}
		hijacker, ok := w.(http.Hijacker)
		if !ok {
			_ = targetConn.Close()
			http.Error(w, "hijack unsupported", http.StatusInternalServerError)
			return
		}
		clientConn, _, err := hijacker.Hijack()
		if err != nil {
			_ = targetConn.Close()
			return
		}
		_, _ = io.WriteString(clientConn, "HTTP/1.1 200 Connection Established\r\n\r\n")
		go func() {
			defer targetConn.Close()
			defer clientConn.Close()
			_, _ = io.Copy(targetConn, clientConn)
		}()
		go func() {
			defer targetConn.Close()
			defer clientConn.Close()
			_, _ = io.Copy(clientConn, targetConn)
		}()
	}))
	defer upstreamProxy.Close()

	proxyAddr, out, confdir, cleanup := startTestProxy(
		t,
		[]string{
			"--mode", "upstream:" + upstreamProxy.URL,
			"--allow-hosts", `(?i)^(?:localhost)\.?(:[0-9]+)?$`,
			"--ssl-insecure",
		},
		"localhost",
		"1048576",
	)
	defer cleanup()

	proxyURL, _ := url.Parse(proxyAddr)
	caPool := loadCertPool(t, filepath.Join(confdir, "mitmproxy-ca-cert.cer"))
	dialer := websocket.Dialer{
		Proxy:           http.ProxyURL(proxyURL),
		TLSClientConfig: &tls.Config{RootCAs: caPool},
	}
	wsURL := strings.Replace(wsServer.URL, "https://127.0.0.1", "wss://localhost", 1) + "/upstream-test"
	conn, _, err := dialer.Dial(wsURL, nil)
	if err != nil {
		t.Fatalf("chained websocket dial failed: %v", err)
	}
	payload := []byte("upstream-chain-ok")
	if err := conn.WriteMessage(websocket.BinaryMessage, payload); err != nil {
		t.Fatalf("write ws message: %v", err)
	}
	_, echoed, err := conn.ReadMessage()
	if err != nil {
		t.Fatalf("read echoed message: %v", err)
	}
	if !bytes.Equal(echoed, payload) {
		t.Fatalf("unexpected echoed payload: %q", string(echoed))
	}
	_ = conn.Close()

	waitForCondition(t, 2*time.Second, func() bool {
		frames, _ := parseFrameLines(t, out.String())
		return len(frames) >= 2
	}, "2 frames via upstream proxy chain")

	if connectCount.Load() == 0 {
		t.Fatalf("expected upstream proxy to receive CONNECT request")
	}
}

func TestOversizedFrameEmitsDiagWithoutPayload(t *testing.T) {
	wsServer := startWSEchoServer(t)
	defer wsServer.Close()

	proxyAddr, out, confdir, cleanup := startTestProxy(
		t,
		[]string{
			"--mode", "regular",
			"--allow-hosts", `(?i)^(?:localhost)\.?(:[0-9]+)?$`,
			"--ssl-insecure",
		},
		"localhost",
		"256",
	)
	defer cleanup()

	proxyURL, _ := url.Parse(proxyAddr)
	caPool := loadCertPool(t, filepath.Join(confdir, "mitmproxy-ca-cert.cer"))
	dialer := websocket.Dialer{
		Proxy:           http.ProxyURL(proxyURL),
		TLSClientConfig: &tls.Config{RootCAs: caPool},
	}
	wsURL := strings.Replace(wsServer.URL, "https://127.0.0.1", "wss://localhost", 1) + "/oversize"
	conn, _, err := dialer.Dial(wsURL, nil)
	if err != nil {
		t.Fatalf("dial failed: %v", err)
	}
	oversized := bytes.Repeat([]byte("A"), 400)
	if err := conn.WriteMessage(websocket.BinaryMessage, oversized); err != nil {
		t.Fatalf("write failed: %v", err)
	}
	_, _, _ = conn.ReadMessage()
	_ = conn.Close()

	waitForCondition(t, 2*time.Second, func() bool {
		_, diags := parseFrameLines(t, out.String())
		return len(diags) >= 1
	}, "oversized frame diag")

	frames, diags := parseFrameLines(t, out.String())
	if len(frames) != 0 {
		t.Fatalf("expected 0 GUANCE_FRAME records for oversized payload, got %d", len(frames))
	}
	if diags[0].Level != "warning" || diags[0].Code != "frame_too_large" || diags[0].Bytes != 400 {
		t.Fatalf("unexpected diag record: %+v", diags[0])
	}
	if strings.Contains(out.String(), "AAAA") {
		t.Fatalf("oversized payload leaked into stdout")
	}

	// Ensure unused proxy.Version reference stays linked cleanly.
	if proxy.Version == "" {
		t.Fatalf("empty proxy.Version")
	}
}
