"""Latest-only model transport with bounded codec and full request identity guards."""
from __future__ import annotations

import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import uuid
from typing import Any

from guance.contracts import (CanonicalAdviceResult, CanonicalPublicGameView, GameObservation, ModelContractError,
                               ConfirmedDecisionRecommendationRequest, ModelRecommendationRequest,
                               ModelStatusSnapshot, PublicRecommendationRequest, RequestIdentity,
                               recommendation_request_kind, validate_advice_for_view)
from guance.infrastructure.windows.worker_job import create_worker_job
from guance.ports.model import (
    DANKS_PROVIDERS, DANKS_REQUEST_FAILURES, MODEL_MESSAGES, ModelBackendError, ModelSource, ResultCallback,
    StatusCallback, public_error,
)
from .codec import IDENTITY_FIELDS, dumps, envelope, read_message, safe_metadata
from .manifest import MAX_MANIFEST_BYTES, sha256_file, strict_json
from .marvel_v2.decision_request import parse_confirmed_decision

_WORKER_BOOTSTRAP = (
    "import runpy,sys;"
    "sys.dont_write_bytecode=True;"
    "trusted_root=sys.argv.pop(1);"
    "sys.path.insert(0,trusted_root);"
    "runpy.run_module('guance',run_name='__main__')"
)

# Bounded cold-load handshake. Measured on this host: GPU worker cold load is
# ~23 s (Python + Torch + verified source + checkpoint + model construction),
# well above the historical fixed 12 s that produced a spurious MODEL_NOT_READY.
# 180 s leaves margin for a cold disk/antivirus while remaining bounded; it is
# not an unbounded retry and still fails closed with MODEL_TIMEOUT.
LOAD_TIMEOUT_SECONDS = 180.0
MAX_LOAD_TIMEOUT_SECONDS = 600.0


def _selected_source_fingerprint(source: Path) -> str:
    """Bounded identity for selected/loading/loaded consistency; never scans directories."""
    try:
        if source.suffix.lower() == ".npz":
            return sha256_file(source)
        manifest = source / "manifest.json" if source.is_dir() else source
        if manifest.suffix.lower() != ".json" or not manifest.is_file():
            return ""
        raw = manifest.read_bytes()
        if len(raw) > MAX_MANIFEST_BYTES:
            return ""
        data = strict_json(raw.decode("utf-8"))
        value = data.get("artifact_sha256") if isinstance(data, dict) else None
        return value if isinstance(value, str) and len(value) == 64 else ""
    except Exception:
        return ""


def _selected_source_provider(source: Path) -> str:
    if source.suffix.lower() == ".npz":
        return "fabledan"
    try:
        manifest = source / "manifest.json" if source.is_dir() else source
        if manifest.suffix.lower() != ".json" or not manifest.is_file():
            return ""
        raw = manifest.read_bytes()
        if len(raw) > MAX_MANIFEST_BYTES:
            return ""
        data = strict_json(raw.decode("utf-8"))
        value = data.get("provider") if isinstance(data, dict) else None
        return value if isinstance(value, str) and len(value) <= 128 else ""
    except Exception:
        return ""


class InferenceClient:
    def __init__(self, weights_path: ModelSource | None = None, *, source: ModelSource | None = None,
                 on_result: ResultCallback, on_status: StatusCallback,
                 timeout_seconds: float = 2.0, threads: int = 2,
                 requested_device: str = "auto",
                 load_timeout_seconds: float = LOAD_TIMEOUT_SECONDS) -> None:
        from .device_policy import normalize_requested_device
        if source is not None and weights_path is not None:
            raise ValueError("Specify one model source")
        selected = source if source is not None else weights_path
        if not isinstance(selected, (Path, str)) or not str(selected).strip():
            raise ModelBackendError("MODEL_SOURCE_INVALID")
        if (type(load_timeout_seconds) not in (int, float)
                or not 0.05 <= float(load_timeout_seconds) <= MAX_LOAD_TIMEOUT_SECONDS):
            raise ModelBackendError("MODEL_INPUT_INVALID")
        self.requested_device = normalize_requested_device(requested_device)
        self.load_timeout = float(load_timeout_seconds)
        self.source = Path(selected).resolve()
        self.weights_path = self.source  # Explicit legacy constructor compatibility.
        self.source_fingerprint = _selected_source_fingerprint(self.source)
        self.selected_provider = _selected_source_provider(self.source)
        self.on_result, self.on_status = on_result, on_status
        self.timeout = max(0.2, timeout_seconds)
        self.threads = max(1, min(threads, 4))
        self._requests: queue.Queue[tuple[Any, ...] | None] = queue.Queue(maxsize=1)
        self._responses: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._process: subprocess.Popen[str] | None = None
        self._worker_job = None
        self._thread: threading.Thread | None = None
        self._latest_key: tuple[str, str, int] | None = None
        self._latest_identity: dict[str, Any] | None = None
        self._epoch = 0
        self._generation = 0
        # Compatibility for injected transport tests whose _launch override models
        # an already-loaded provider. The concrete _launch always resets this false
        # until worker metadata proves availability.
        self._model_available = True
        self._loaded_metadata: dict[str, Any] = {}
        self._graceful_shutdown = False
        self._closed = False
        self._lock = threading.RLock()
        self._process_lock = threading.RLock()

    def _notify_status(self, payload: dict[str, Any]) -> None:
        self.on_status(ModelStatusSnapshot.from_wire(payload))

    @property
    def worker_pid(self) -> int | None:
        """Return active worker child PID when running, else None."""
        with self._process_lock:
            proc = self._process
            return int(proc.pid) if (proc is not None and proc.poll() is None) else None

    def start(self) -> None:
        with self._lock:
            if self._closed:
                raise ModelBackendError("MODEL_CLOSED")
            if self._thread and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._run, name="guance-model", daemon=True)
            self._thread.start()

    def submit(self, request: ModelRecommendationRequest, *,
               timeout_seconds: float | None = None) -> str | None:
        kind = recommendation_request_kind(request)
        if kind == "public":
            try:
                view = request.view
                if not isinstance(view, CanonicalPublicGameView):
                    raise ModelContractError("MODEL_INPUT_INVALID")
                view_dict = view.to_dict()
            except Exception as exc:
                self.invalidate()
                self._notify_status({"model_status": "error", **public_error(exc, "MODEL_INPUT_INVALID")})
                return None
            if (
                type(view.hand) is not tuple
                or type(view.remaining) is not tuple
                or type(view.public_history) is not tuple
                or type(view.ambiguities) is not tuple
            ):
                view = CanonicalPublicGameView(
                    session_id=view.session_id,
                    game_id=view.game_id,
                    state_version=view.state_version,
                    my_seat=view.my_seat,
                    current_seat=view.current_seat,
                    first_seat=view.first_seat,
                    partner_seat=view.partner_seat,
                    level=view.level,
                    trick=view.trick,
                    hand=tuple(view.hand),
                    remaining=tuple(view.remaining),
                    public_history=tuple(view.public_history),
                    lead_action=view.lead_action,
                    free_lead=view.free_lead,
                    schema_version=view.schema_version,
                    ruleset_id=view.ruleset_id,
                    phase=view.phase,
                    visibility=view.visibility,
                    completeness=view.completeness,
                    ambiguities=tuple(view.ambiguities),
                )
            prepared_body: dict[str, Any] = {"request_kind": kind, "observation": view_dict}
            declared_facts = getattr(request, "declared_facts", None)
            if declared_facts is not None:
                from guance.contracts import (
                    DeclaredFacts,
                    PartnerEvalObservationWire,
                    PublicRecommendationRequestV2,
                    TableMultObservationWire,
                )
                raw_partner = getattr(request, "partner_eval_obs", None)
                raw_table_mult = getattr(request, "table_mult_obs", None)
                try:
                    if not isinstance(declared_facts, DeclaredFacts):
                        raise ModelContractError("MODEL_INPUT_INVALID")
                    facts_dict = declared_facts.to_dict()
                    partner_dict: dict[str, Any] | None = None
                    if raw_partner is not None:
                        if not isinstance(raw_partner, PartnerEvalObservationWire):
                            raise ModelContractError("MODEL_INPUT_INVALID")
                        partner_dict = raw_partner.to_dict()
                    table_mult_dict: dict[str, Any] | None = None
                    if raw_table_mult is not None:
                        if not isinstance(raw_table_mult, TableMultObservationWire):
                            raise ModelContractError("MODEL_INPUT_INVALID")
                        table_mult_dict = raw_table_mult.to_dict()
                except Exception as exc:
                    self.invalidate()
                    self._notify_status({"model_status": "error", **public_error(exc, "MODEL_INPUT_INVALID")})
                    return None
                prepared_body["declared_facts"] = facts_dict
                if partner_dict is not None:
                    prepared_body["partner_eval_obs"] = partner_dict
                if table_mult_dict is not None:
                    prepared_body["table_mult_obs"] = table_mult_dict
                if type(request) is not PublicRecommendationRequestV2 or request.view is not view:
                    request = PublicRecommendationRequestV2(
                        request.identity,
                        view,
                        declared_facts,
                        partner_eval_obs=raw_partner,
                        table_mult_obs=raw_table_mult,
                    )
            else:
                if type(request) is not PublicRecommendationRequest or request.view is not view:
                    request = PublicRecommendationRequest(request.identity, view)
        else:
            # Strict client-side DTO rejection before the payload can reach the wire.
            parse_confirmed_decision(request.decision)
            prepared_body = {"request_kind": kind, "decision": dict(request.decision)}
        identity = request.identity
        request_id = uuid.uuid4().hex
        with self._lock:
            if self._closed:
                raise ModelBackendError("MODEL_CLOSED")
            self._generation += 1
            request_identity = {
                "request_id": request_id, "session_id": identity.session_id,
                "game_id": identity.game_id, "state_version": identity.state_version,
                "epoch": self._epoch, "generation": self._generation,
            }
            self._latest_identity = dict(request_identity)
            self._latest_key = identity.key
            self._drain_requests()
            self._requests.put_nowait((
                request,
                request_identity,
                request_id,
                self.timeout if timeout_seconds is None else max(0.2, float(timeout_seconds)),
                prepared_body,
            ))
        self.start()
        return request_id

    def _drain_requests(self) -> None:
        try:
            self._requests.get_nowait()
        except queue.Empty:
            pass

    def invalidate(self) -> None:
        with self._lock:
            self._epoch += 1
            self._generation += 1
            self._latest_key = None
            self._latest_identity = None
            self._drain_requests()

    def _send(self, item: dict[str, Any]) -> None:
        with self._process_lock:
            process = self._process
            if self._stop.is_set() or process is None or process.stdin is None or process.poll() is not None:
                raise ModelBackendError("MODEL_UNAVAILABLE")
            process.stdin.write(dumps(item))
            process.stdin.flush()

    def _worker_process_spec(self) -> tuple[list[str], dict[str, str], int]:
        """Build a worker launch spec without trusting selected-provider paths.

        Source mode uses Python isolated mode.  The only pre-start import path is
        Guance's own source root; optional provider source is verified and loaded
        later inside the worker.  Frozen mode likewise drops path-injection env.
        """
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
                   PYTHONNOUSERSITE="1", PYTHONSAFEPATH="1",
                   PYTHONDONTWRITEBYTECODE="1")
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[key] = str(self.threads)
        if getattr(sys, "frozen", False):
            command = [sys.executable]
        else:
            trusted_root = str(Path(__file__).resolve().parents[3])
            command = [sys.executable, "-I", "-X", "utf8", "-c", _WORKER_BOOTSTRAP, trusted_root]
        command += ["--model-worker", "--threads", str(self.threads),
                    "--device", self.requested_device]
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        return command, env, flags

    def _launch(self) -> bool:
        if self._stop.is_set():
            return False
        # Retire the previous worker's process tree before starting a new one.
        self._terminate()
        loading_metadata = ({"bundle_fingerprint": self.source_fingerprint}
                            if self.source_fingerprint else {})
        self._notify_status({"model_status": "loading", "message": "正在加载本地模型",
                             "metadata": loading_metadata})
        self._model_available = False
        self._loaded_metadata = {}
        command, env, flags = self._worker_process_spec()
        responses: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=16)
        self._responses = responses
        first: dict[str, Any] | None = None
        try:
            with self._process_lock:
                if self._stop.is_set():
                    return False
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="strict",
                    bufsize=1, env=env, creationflags=flags)
                self._process = process
                if os.name == "nt" and self.selected_provider in DANKS_PROVIDERS:
                    # The worker waits for the load request before starting its pool.
                    self._worker_job = create_worker_job(process.pid)

            def read() -> None:
                try:
                    assert process.stdout is not None
                    while True:
                        message = read_message(process.stdout)
                        if message is None:
                            break
                        responses.put(message, timeout=1)
                except Exception:
                    try:
                        responses.put_nowait({"type": "reader_error"})
                    except queue.Full:
                        pass
                finally:
                    try:
                        responses.put_nowait({"type": "exited"})
                    except queue.Full:
                        pass

            threading.Thread(target=read, name="guance-model-reader", daemon=True).start()
            with self._lock:
                load_epoch, load_generation = self._epoch, self._generation
            load_ids = {"request_id": uuid.uuid4().hex, "session_id": "", "game_id": "",
                        "state_version": 0, "epoch": load_epoch, "generation": load_generation}
            self._send(envelope("load", load_ids, source=str(self.source)))
            deadline = time.monotonic() + self.load_timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ModelBackendError("MODEL_TIMEOUT")
                try:
                    first = responses.get(timeout=max(0.001, remaining))
                except queue.Empty:
                    raise ModelBackendError("MODEL_TIMEOUT") from None
                if first.get("type") in {"reader_error", "exited"}:
                    raise ModelBackendError("MODEL_UNAVAILABLE")
                if any(first.get(name) != load_ids[name] for name in IDENTITY_FIELDS):
                    raise ModelBackendError("RESPONSE_MISMATCH")
                if first.get("type") == "status" and first.get("model_status") == "loading":
                    if time.monotonic() >= deadline:
                        raise ModelBackendError("MODEL_TIMEOUT")
                    continue
                if first.get("type") == "error":
                    raise ModelBackendError(first.get("error_code", "MODEL_LOAD_FAILED"))
                if first.get("type") != "loaded" or not isinstance(first.get("metadata"), dict):
                    raise ModelBackendError("PROTOCOL_INVALID")
                if self._stop.is_set():
                    self._terminate()
                    return False
                metadata = safe_metadata(first["metadata"])
                if (self.source_fingerprint
                        and metadata.get("bundle_fingerprint") != self.source_fingerprint):
                    raise ModelBackendError("RESPONSE_MISMATCH")
                if (self.selected_provider in DANKS_PROVIDERS
                        and metadata.get("provider") != self.selected_provider):
                    raise ModelBackendError("RESPONSE_MISMATCH")
                self._loaded_metadata = metadata
                loaded_status = str(metadata.get("status", "loaded"))
                self._model_available = loaded_status in {"loaded", "ready"}
                if self._model_available:
                    self._notify_status({"model_status": "ready", "message": "本地模型已就绪",
                                         "metadata": metadata})
                else:
                    self._notify_status({"model_status": "unavailable",
                                         "error_code": "GUANDAN_STATE_UNAVAILABLE",
                                         "message": "当前公开局面尚不满足该实验模型的输入条件。",
                                         "metadata": metadata})
                return True
        except Exception as exc:
            if not self._stop.is_set():
                error = public_error(exc, "MODEL_LOAD_FAILED")
                status = "unavailable" if error["error_code"] == "MODEL_UNAVAILABLE" else "error"
                payload = {"model_status": status, **error}
                if isinstance(first, dict) and isinstance(first.get("device"), dict):
                    device = safe_metadata(first["device"])
                    if device:
                        payload["metadata"] = device
                self._notify_status(payload)
            self._terminate()
            return False

    def _deliver_danks_failure(self, ids: dict[str, Any], code: str) -> bool:
        metadata = self._loaded_metadata
        provider = metadata.get("provider")
        if provider not in DANKS_PROVIDERS or code not in DANKS_REQUEST_FAILURES:
            return False
        with self._lock:
            current = ids == self._latest_identity and not self._closed
        if current:
            self.on_result(CanonicalAdviceResult(
                ids["session_id"], ids["game_id"], ids["state_version"], ids["request_id"],
                status="unavailable", error_code=code, error_message=MODEL_MESSAGES[code],
                provider=provider, model_version=metadata["model_version"],
                score_kind=metadata["score_kind"],
                model_fingerprint=metadata.get("model_sha256", ""),
            ))
        return True

    def _run(self) -> None:
        try:
            with self._lock:
                startup_generation = self._generation
            if not self._launch():
                with self._lock:
                    if self._generation == startup_generation:
                        self._drain_requests()
            while not self._stop.is_set():
                try:
                    pending = self._requests.get(timeout=0.2)
                except queue.Empty:
                    process = self._process
                    if process is not None and process.poll() is not None:
                        self._terminate()
                    continue
                if pending is None:
                    break
                if len(pending) == 5:
                    request, request_identity, request_id, request_timeout, prepared_body = pending
                else:
                    request, request_identity, request_id, request_timeout = pending
                    prepared_body = None
                with self._lock:
                    current = (request_identity == self._latest_identity
                               and request.identity.key == self._latest_key
                               and not self._closed)
                if not current:
                    continue
                ids = dict(request_identity)
                try:
                    if self._process is None or self._process.poll() is not None:
                        if not self._launch():
                            continue
                        with self._lock:
                            if ids != self._latest_identity or self._closed:
                                continue
                    if not self._model_available:
                        self._notify_status({"model_status": "unavailable",
                            "error_code": "GUANDAN_STATE_UNAVAILABLE",
                            "message": "当前公开局面尚不满足该实验模型的输入条件。",
                            "metadata": self._loaded_metadata})
                        continue
                    kind = recommendation_request_kind(request)
                    if prepared_body is not None:
                        body = prepared_body
                    elif kind == "public":
                        body = {"request_kind": kind, "observation": request.view.to_dict()}
                        declared_facts = getattr(request, "declared_facts", None)
                        if declared_facts is not None:
                            body["declared_facts"] = declared_facts.to_dict()
                        partner_eval_obs = getattr(request, "partner_eval_obs", None)
                        if partner_eval_obs is not None:
                            body["partner_eval_obs"] = partner_eval_obs.to_dict()
                        table_mult_obs = getattr(request, "table_mult_obs", None)
                        if table_mult_obs is not None:
                            body["table_mult_obs"] = table_mult_obs.to_dict()
                    else:
                        body = {"request_kind": kind, "decision": dict(request.decision)}
                    self._send(envelope("recommend", ids, **body))
                    started = time.monotonic()
                    reply = self._responses.get(timeout=request_timeout)
                    if reply.get("type") == "exited":
                        raise ModelBackendError("MODEL_WORKER_EXITED")
                    if reply.get("type") == "reader_error":
                        raise ModelBackendError("PROTOCOL_INVALID")
                    if any(reply.get(name) != ids[name] for name in IDENTITY_FIELDS):
                        raise ModelBackendError("RESPONSE_MISMATCH")
                    if reply.get("type") == "error":
                        code = str(reply.get("error_code", "MODEL_INFERENCE_FAILED"))
                        if reply.get("fatal") is False and self._deliver_danks_failure(ids, code):
                            continue
                        raise ModelBackendError(code)
                    if reply.get("type") != "result":
                        raise ModelBackendError("PROTOCOL_INVALID")
                    from guance.contracts import decode_canonical_advice
                    result = decode_canonical_advice(reply.get("result"))
                    if result.key != request.identity.key or result.request_id != ids["request_id"]:
                        raise ModelBackendError("RESPONSE_MISMATCH")
                    metadata = self._loaded_metadata
                    loaded_provider = metadata.get("provider")
                    if loaded_provider in DANKS_PROVIDERS and (
                        result.provider != loaded_provider
                        or result.model_version != metadata.get("model_version")
                        or result.score_kind != metadata.get("score_kind")
                        or result.model_fingerprint != metadata.get("model_sha256", "")
                    ):
                        raise ModelBackendError("RESPONSE_MISMATCH")
                    if (result.status != "ready" or result.error_code or result.error_message):
                        raise ModelBackendError("MODEL_OUTPUT_INVALID")
                    if kind == "public":
                        try:
                            validate_advice_for_view(
                                request.view, result,
                                declared_facts=getattr(request, "declared_facts", None))
                        except ModelContractError as exc:
                            if self._deliver_danks_failure(ids, exc.code):
                                continue
                            raise
                    else:
                        result.to_dict()
                    with self._lock:
                        current = (request_identity == self._latest_identity
                                   and request.identity.key == self._latest_key and not self._closed)
                        closed = self._closed
                    if current and time.monotonic() - started <= request_timeout:
                        self.on_result(result)
                    elif current and self._deliver_danks_failure(ids, "MODEL_TIMEOUT"):
                        self._terminate()
                    elif not closed:
                        self._notify_status({"event": "stale_advice_dropped", "message": "已丢弃过期推荐"})
                except queue.Empty:
                    if not self._stop.is_set() and not self._deliver_danks_failure(ids, "MODEL_TIMEOUT"):
                        self._notify_status({"model_status": "timeout", "error_code": "MODEL_TIMEOUT",
                                        "message": "Model inference timed out."})
                    self._terminate()
                except Exception as exc:
                    if not self._stop.is_set():
                        error = public_error(exc)
                        exited = (error["error_code"] == "MODEL_WORKER_EXITED"
                                  or isinstance(exc, BrokenPipeError)
                                  or (error["error_code"] == "MODEL_UNAVAILABLE"
                                      and self._process is not None
                                      and self._process.poll() is not None))
                        if not exited or not self._deliver_danks_failure(ids, "MODEL_WORKER_EXITED"):
                            self._notify_status({"model_status": "error", **error})
                    self._terminate()
        finally:
            self._terminate()
            with self._lock:
                self._thread = None

    def _terminate(self) -> None:
        self._model_available = False
        self._loaded_metadata = {}
        with self._process_lock:
            process, self._process = self._process, None
            job, self._worker_job = self._worker_job, None
        if process is None:
            return
        try:
            if process.poll() is None and self._graceful_shutdown and process.stdin is not None:
                try:
                    close_ids = {
                        "request_id": uuid.uuid4().hex, "session_id": "", "game_id": "",
                        "state_version": 0, "epoch": self._epoch, "generation": self._generation,
                    }
                    process.stdin.write(dumps(envelope("close", close_ids)))
                    process.stdin.flush()
                    process.stdin.close()
                    process.wait(timeout=0.8)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    pass
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=0.8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=0.8)
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            if job is not None:
                # Release descendants before closing pipes they may still hold.
                job.Close()
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._graceful_shutdown = True
            self._stop.set()
            self.invalidate()
            try:
                self._requests.put_nowait(None)
            except queue.Full:
                pass
            thread = self._thread
        self._terminate()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2)


def default_client_factory(source: ModelSource, *, on_result: ResultCallback,
                           on_status: StatusCallback, timeout_seconds: float,
                           threads: int, requested_device: str = "auto") -> InferenceClient:
    """Composition-root factory for the concrete JSONL client."""
    return InferenceClient(source, on_result=on_result, on_status=on_status,
                           timeout_seconds=timeout_seconds, threads=threads,
                           requested_device=requested_device)


ModelWorkerClient = InferenceClient
