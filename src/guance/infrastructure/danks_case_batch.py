"""One private, CPU-only production model transport for an offline case batch."""
from __future__ import annotations

from concurrent.futures import CancelledError
from pathlib import Path
from queue import Empty, Queue
from threading import Event
from time import monotonic

from guance.contracts import CanonicalAdviceResult, ModelStatusSnapshot, PublicRecommendationRequestV2
from guance.infrastructure.model.client import InferenceClient
from guance.infrastructure.model.danks_v3.provider import (
    DANKS_V3_MODEL_ID, DANKS_V3_PROVIDER, DANKS_V3_SCORE_KIND, FEATURE_VERSION, DanksV3Provider,
)
from guance.infrastructure.model.danks_v3.source_identity import CHECKPOINT_BYTES, CHECKPOINT_SHA256
from guance.infrastructure.model.manifest import (
    MAX_MANIFEST_BYTES, ModelBundle, ModelManifest, strict_json,
)
from guance.ports.model import ModelBackendError

_LOAD_SECONDS = 60.0
_REQUEST_SECONDS = 20.0
_POLL_SECONDS = 0.05


def _verified_bundle(source: Path | str | ModelBundle) -> Path:
    # Read the on-disk descriptor the worker will actually receive. Bound all
    # sizes before hashing so even a misconfigured catalog cannot scan a large
    # unrelated artifact. The worker independently verifies the loaded bytes.
    if isinstance(source, ModelBundle):
        source = source.root
    if not isinstance(source, (Path, str)) or not str(source).strip():
        raise ModelBackendError("MODEL_SOURCE_INVALID")
    path = Path(source)
    manifest_path = path if path.suffix.lower() == ".json" and not path.is_dir() else path / "manifest.json"
    if not manifest_path.is_file():
        raise ModelBackendError("MANIFEST_MISSING")
    try:
        with manifest_path.open("rb") as stream:
            raw = stream.read(MAX_MANIFEST_BYTES + 1)
        if len(raw) > MAX_MANIFEST_BYTES:
            raise ValueError
        manifest = ModelManifest.from_dict(strict_json(raw.decode("utf-8")))
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        if isinstance(exc, ModelBackendError):
            raise
        raise ModelBackendError("MANIFEST_INVALID") from None
    if (manifest.provider != DANKS_V3_PROVIDER or manifest.model_id != DANKS_V3_MODEL_ID
            or manifest.model_version != FEATURE_VERSION or manifest.schema_version != 2):
        raise ModelBackendError("MODEL_VERSION_UNSUPPORTED")
    if manifest.artifact_sha256 != CHECKPOINT_SHA256:
        raise ModelBackendError("ARTIFACT_HASH_MISMATCH")
    DanksV3Provider().validate(manifest)
    descriptor = ModelBundle(manifest, manifest_path.parent)
    artifact = descriptor.artifact_path
    if not artifact.is_file():
        raise ModelBackendError("ARTIFACT_MISSING")
    if manifest.artifact_bytes != CHECKPOINT_BYTES or artifact.stat().st_size != CHECKPOINT_BYTES:
        raise ModelBackendError("ARTIFACT_SIZE_MISMATCH")
    checksums = descriptor.root / "SHA256SUMS"
    if checksums.exists() and (not checksums.is_file() or checksums.stat().st_size > MAX_MANIFEST_BYTES):
        raise ModelBackendError("SHA256SUMS_INVALID")
    descriptor.verify()
    return manifest_path


class _BatchClient(InferenceClient):
    """The live client can restart on the next turn. A batch owns one worker."""

    _launched = False

    def _launch(self) -> bool:
        if self._launched:
            self._notify_status({"model_status": "error", "error_code": "MODEL_WORKER_EXITED"})
            return False
        self._launched = True
        return super()._launch()


class DanksCaseBatch:
    fingerprint = CHECKPOINT_SHA256
    model_version = FEATURE_VERSION

    def __init__(self, bundle: Path | str | ModelBundle, cancel: Event):
        self.source = bundle
        self.cancel = cancel
        self.client: _BatchClient | None = None
        self.error_code = ""
        self._replies: Queue[ModelStatusSnapshot | CanonicalAdviceResult] = Queue(maxsize=8)

    @staticmethod
    def read_archive(path: Path):
        from guance.infrastructure.case_archive import read_case_archive

        return read_case_archive(path)

    def _on_status(self, status: ModelStatusSnapshot) -> None:
        if status.get("model_status") in {"ready", "timeout", "unavailable", "error"}:
            self._replies.put_nowait(status)

    def _wait(self, seconds: float) -> ModelStatusSnapshot | CanonicalAdviceResult:
        deadline = monotonic() + seconds
        while not self.cancel.is_set():
            remaining = deadline - monotonic()
            if remaining <= 0:
                self.error_code = "MODEL_TIMEOUT"
                raise ModelBackendError(self.error_code)
            try:
                reply = self._replies.get(timeout=min(_POLL_SECONDS, remaining))
            except Empty:
                continue
            if self.cancel.is_set():
                break
            if isinstance(reply, ModelStatusSnapshot) and reply.get("model_status") != "ready":
                self.error_code = reply.error_code or "MODEL_UNAVAILABLE"
                raise ModelBackendError(self.error_code)
            return reply
        raise CancelledError

    def _start(self) -> None:
        try:
            path = _verified_bundle(self.source)
            if self.cancel.is_set():
                raise CancelledError
            self.client = _BatchClient(path, on_result=self._replies.put_nowait, on_status=self._on_status,
                                       threads=1, requested_device="cpu", timeout_seconds=_REQUEST_SECONDS,
                                       load_timeout_seconds=_LOAD_SECONDS)
            self.client.start()
            ready = self._wait(_LOAD_SECONDS + 1)
            if not isinstance(ready, ModelStatusSnapshot):
                raise ModelBackendError("RESPONSE_MISMATCH")
            metadata = ready.metadata
            if (metadata.provider != DANKS_V3_PROVIDER or metadata.actual_device != "cpu"
                    or metadata.model_version != FEATURE_VERSION or metadata.test_only
                    or metadata.bundle_fingerprint != CHECKPOINT_SHA256
                    or metadata.model_sha256 != CHECKPOINT_SHA256 or metadata.score_kind != DANKS_V3_SCORE_KIND):
                raise ModelBackendError("RESPONSE_MISMATCH")
        except ModelBackendError as exc:
            self.error_code = exc.code
            raise
        except OSError:
            self.error_code = "MODEL_LOAD_FAILED"
            raise ModelBackendError(self.error_code) from None

    def recommend(self, request: PublicRecommendationRequestV2) -> CanonicalAdviceResult:
        if self.cancel.is_set():
            raise CancelledError
        if self.error_code:
            raise ModelBackendError(self.error_code)
        if self.client is None:
            self._start()
        if self.cancel.is_set():
            raise CancelledError
        assert self.client is not None
        issued = self.client.submit(request)
        if not issued:
            raise ModelBackendError("MODEL_NOT_LOADED")
        result = self._wait(_REQUEST_SECONDS + 1)
        if (not isinstance(result, CanonicalAdviceResult) or result.request_id != issued
                or result.key != request.view.key or result.provider != DANKS_V3_PROVIDER
                or result.model_version != FEATURE_VERSION or result.score_kind != DANKS_V3_SCORE_KIND
                or result.model_fingerprint != CHECKPOINT_SHA256):
            self.error_code = "RESPONSE_MISMATCH"
            raise ModelBackendError(self.error_code)
        if result.status != "ready" or result.error_code or result.error_message:
            raise ModelBackendError(result.error_code or "MODEL_OUTPUT_INVALID")
        return result

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
