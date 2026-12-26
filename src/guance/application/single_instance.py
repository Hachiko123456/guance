"""Single-instance coordination for the Guance desktop application.

The composition root owns the lifecycle of this object.  The module deliberately
has no dependency on the controller, runtime, proxy, or GUI layers (and zero
dependency on ``PySide6.QtNetwork``) so that a second process can be rejected
before any helper or network side effect starts.

Protocol contract
-----------------
``enter(message)`` starts a per-user local IPC endpoint and returns an
:class:`EnterResult`.  The first process receives ``acquired=True``.  A second
process sends its JSON message to the first process and receives
``acquired=False, forwarded=True``; the caller must exit without starting the
runtime or changing the proxy.  ``leave()`` releases the endpoint.  Messages are
JSON objects and are delivered on the owning Qt thread to the callback supplied
to the constructor.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import time
from typing import Any, Callable, Mapping

from PySide6.QtCore import QCoreApplication, QObject, Qt, Signal, Slot


_DEFAULT_SERVER_NAME = "Guance.SingleInstance.v1"
_MAX_MESSAGE_BYTES = 64 * 1024

_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
_PIPE_ACCESS_INBOUND = 0x00000001
_PIPE_UNLIMITED_INSTANCES = 255
_GENERIC_WRITE = 0x40000000
_OPEN_EXISTING = 3
_ERROR_PIPE_CONNECTED = 535
_ERROR_PIPE_BUSY = 231
_ERROR_BROKEN_PIPE = 109


def _win32_kernel():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.ReleaseMutex.argtypes = [ctypes.c_void_p]
    kernel32.ReleaseMutex.restype = ctypes.c_bool
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_bool
    kernel32.CreateNamedPipeW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    kernel32.CreateNamedPipeW.restype = ctypes.c_void_p
    kernel32.ConnectNamedPipe.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel32.ConnectNamedPipe.restype = ctypes.c_int
    kernel32.DisconnectNamedPipe.argtypes = [ctypes.c_void_p]
    kernel32.DisconnectNamedPipe.restype = ctypes.c_int
    kernel32.ReadFile.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_void_p,
    ]
    kernel32.ReadFile.restype = ctypes.c_int
    kernel32.WriteFile.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_void_p,
    ]
    kernel32.WriteFile.restype = ctypes.c_int
    kernel32.CreateFileW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    kernel32.CreateFileW.restype = ctypes.c_void_p
    kernel32.WaitNamedPipeW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32]
    kernel32.WaitNamedPipeW.restype = ctypes.c_int
    return kernel32


class SingleInstanceError(RuntimeError):
    """Raised when the single-instance endpoint cannot be acquired."""


@dataclass(frozen=True, slots=True)
class EnterResult:
    """Result of trying to acquire the application instance."""

    acquired: bool
    forwarded: bool = False
    recovered_stale_endpoint: bool = False


MessageHandler = Callable[[dict[str, Any]], None]


class SingleInstance(QObject):
    """Own or forward a named local application instance without PySide6.QtNetwork.

    Backed directly by a Win32 kernel mutex + Named Pipe on Windows (so an
    abnormal process exit releases both endpoints immediately without leaving a
    lock file), and by a Unix domain socket on POSIX test/dev hosts.
    """

    _forwarded = Signal(object)

    def __init__(
        self,
        name: str = _DEFAULT_SERVER_NAME,
        *,
        on_forward: MessageHandler | None = None,
        connect_timeout_ms: int = 500,
        write_timeout_ms: int = 500,
    ) -> None:
        super().__init__()
        if not name or "\x00" in name:
            raise ValueError("single-instance name must be a non-empty string")
        if connect_timeout_ms <= 0 or write_timeout_ms <= 0:
            raise ValueError("socket timeouts must be positive")
        self.name = name
        self._on_forward = on_forward
        self._connect_timeout_ms = int(connect_timeout_ms)
        self._write_timeout_ms = int(write_timeout_ms)
        self._owned = False
        self._entering = False
        self._mutex_handle: int | None = None
        self._stop_event = threading.Event()
        self._accept_thread: threading.Thread | None = None
        self._unix_server: socket.socket | None = None
        self._unix_path: Path | None = None
        self._forwarded.connect(self._deliver_forwarded, Qt.ConnectionType.QueuedConnection)

    @property
    def owns_instance(self) -> bool:
        """Whether this object currently owns the named instance."""
        return self._owned

    @Slot(object)
    def _deliver_forwarded(self, message: object) -> None:
        if isinstance(message, dict) and self._on_forward is not None:
            self._on_forward(message)

    def _pipe_path(self) -> str:
        return rf"\\.\pipe\{self.name}"

    def _unix_socket_path(self) -> Path:
        digest = hashlib.sha256(self.name.encode("utf-8")).hexdigest()[:24]
        return Path(tempfile.gettempdir()) / f"guance-si-{os.getuid() if hasattr(os, 'getuid') else 0}-{digest}.sock"

    def _create_win32_pipe(self, kernel32) -> int:
        handle = kernel32.CreateNamedPipeW(
            self._pipe_path(),
            _PIPE_ACCESS_INBOUND,
            0,  # PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT
            _PIPE_UNLIMITED_INSTANCES,
            4096,
            _MAX_MESSAGE_BYTES,
            self._connect_timeout_ms,
            None,
        )
        if not handle or handle == _INVALID_HANDLE_VALUE:
            return 0
        return int(handle)

    def enter(self, message: Mapping[str, Any] | None = None) -> EnterResult:
        """Acquire the instance or forward ``message`` to its owner."""
        if self._owned:
            return EnterResult(acquired=True)
        if self._entering:
            raise SingleInstanceError("single-instance entry is already in progress")

        self._entering = True
        try:
            if os.name == "nt":
                mutex_acquired = self._acquire_mutex()
                if not mutex_acquired:
                    return EnterResult(acquired=False, forwarded=self.forward(message))
                kernel32 = _win32_kernel()
                first_pipe = self._create_win32_pipe(kernel32)
                if not first_pipe:
                    err = ctypes.get_last_error()
                    self._release_mutex()
                    raise SingleInstanceError(
                        f"unable to acquire single-instance endpoint '{self.name}': winerr={err}"
                    )
                self._stop_event = threading.Event()
                self._owned = True
                self._accept_thread = threading.Thread(
                    target=self._serve_win32_pipe,
                    args=(first_pipe,),
                    name="guance-single-instance",
                    daemon=True,
                )
                self._accept_thread.start()
                return EnterResult(acquired=True)

            # POSIX fallback using AF_UNIX domain socket.
            sock_path = self._unix_socket_path()
            recovered = False
            for attempt in range(2):
                srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    srv.bind(str(sock_path))
                    srv.listen(8)
                except OSError as exc:
                    srv.close()
                    if attempt == 0:
                        if self.forward(message):
                            return EnterResult(acquired=False, forwarded=True)
                        try:
                            sock_path.unlink(missing_ok=True)
                            recovered = True
                            continue
                        except OSError:
                            pass
                    raise SingleInstanceError(
                        f"unable to acquire single-instance endpoint '{self.name}': {exc}"
                    ) from exc
                self._unix_server = srv
                self._unix_path = sock_path
                self._stop_event = threading.Event()
                self._owned = True
                self._accept_thread = threading.Thread(
                    target=self._serve_unix_socket,
                    args=(srv,),
                    name="guance-single-instance",
                    daemon=True,
                )
                self._accept_thread.start()
                return EnterResult(acquired=True, recovered_stale_endpoint=recovered)
            raise SingleInstanceError(f"unable to acquire single-instance endpoint '{self.name}'")
        finally:
            self._entering = False

    def _dispatch_raw_bytes(self, raw: bytes) -> None:
        if len(raw) > _MAX_MESSAGE_BYTES:
            return
        for line in raw.splitlines():
            if not line:
                continue
            try:
                parsed = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(parsed, dict):
                self._forwarded.emit(parsed)

    def _serve_win32_pipe(self, initial_pipe: int) -> None:
        kernel32 = _win32_kernel()
        current_pipe = initial_pipe
        chunk = ctypes.create_string_buffer(4096)
        n_read = ctypes.c_uint32(0)
        while current_pipe and not self._stop_event.is_set():
            ok = kernel32.ConnectNamedPipe(ctypes.c_void_p(current_pipe), None)
            err = ctypes.get_last_error()
            if self._stop_event.is_set():
                kernel32.CloseHandle(ctypes.c_void_p(current_pipe))
                current_pipe = 0
                break
            connected = bool(ok) or err == _ERROR_PIPE_CONNECTED
            next_pipe = self._create_win32_pipe(kernel32) if not self._stop_event.is_set() else 0
            if connected:
                buf = bytearray()
                oversize = False
                while True:
                    n_read.value = 0
                    read_ok = kernel32.ReadFile(
                        ctypes.c_void_p(current_pipe),
                        chunk,
                        4096,
                        ctypes.byref(n_read),
                        None,
                    )
                    if n_read.value > 0:
                        buf.extend(chunk.raw[: n_read.value])
                        if len(buf) > _MAX_MESSAGE_BYTES:
                            oversize = True
                            break
                    if not read_ok or n_read.value == 0:
                        break
                kernel32.DisconnectNamedPipe(ctypes.c_void_p(current_pipe))
                kernel32.CloseHandle(ctypes.c_void_p(current_pipe))
                if not oversize and buf and not self._stop_event.is_set():
                    self._dispatch_raw_bytes(bytes(buf))
            else:
                kernel32.CloseHandle(ctypes.c_void_p(current_pipe))
            current_pipe = next_pipe
        if current_pipe:
            kernel32.CloseHandle(ctypes.c_void_p(current_pipe))

    def _serve_unix_socket(self, srv: socket.socket) -> None:
        srv.settimeout(0.2)
        while not self._stop_event.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(max(0.05, self._write_timeout_ms / 1000.0))
                buf = bytearray()
                oversize = False
                while True:
                    try:
                        data = conn.recv(4096)
                    except OSError:
                        break
                    if not data:
                        break
                    buf.extend(data)
                    if len(buf) > _MAX_MESSAGE_BYTES:
                        oversize = True
                        break
                if not oversize and buf and not self._stop_event.is_set():
                    self._dispatch_raw_bytes(bytes(buf))

    def _mutex_name(self) -> str:
        return f"Local\\{self.name}"

    def _acquire_mutex(self) -> bool:
        if os.name != "nt":
            return True
        kernel32 = _win32_kernel()
        handle = kernel32.CreateMutexW(None, True, self._mutex_name())
        if not handle:
            raise SingleInstanceError("unable to create single-instance mutex")
        if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
            kernel32.CloseHandle(ctypes.c_void_p(handle))
            return False
        self._mutex_handle = int(handle)
        return True

    def _release_mutex(self) -> None:
        handle = self._mutex_handle
        self._mutex_handle = None
        if handle is None or os.name != "nt":
            return
        kernel32 = _win32_kernel()
        kernel32.ReleaseMutex(ctypes.c_void_p(handle))
        kernel32.CloseHandle(ctypes.c_void_p(handle))

    def forward(self, message: Mapping[str, Any] | None = None) -> bool:
        """Synchronously forward a JSON object to the owning instance."""
        payload = dict(message or {})
        try:
            encoded = (
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError("single-instance message must be JSON serializable") from exc
        if len(encoded) > _MAX_MESSAGE_BYTES:
            raise ValueError("single-instance message is too large")

        if os.name == "nt":
            kernel32 = _win32_kernel()
            pipe_path = self._pipe_path()
            deadline = time.monotonic() + self._connect_timeout_ms / 1000.0
            client_handle = 0
            while True:
                raw_handle = kernel32.CreateFileW(
                    pipe_path, _GENERIC_WRITE, 0, None, _OPEN_EXISTING, 0, None
                )
                if raw_handle and raw_handle != _INVALID_HANDLE_VALUE:
                    client_handle = int(raw_handle)
                    break
                err = ctypes.get_last_error()
                remaining_ms = int((deadline - time.monotonic()) * 1000.0)
                if err == _ERROR_PIPE_BUSY and remaining_ms > 0:
                    kernel32.WaitNamedPipeW(pipe_path, min(50, max(1, remaining_ms)))
                    continue
                return False
            try:
                written = ctypes.c_uint32(0)
                ok = kernel32.WriteFile(
                    ctypes.c_void_p(client_handle),
                    encoded,
                    len(encoded),
                    ctypes.byref(written),
                    None,
                )
                sent = bool(ok and written.value == len(encoded))
            finally:
                kernel32.CloseHandle(ctypes.c_void_p(client_handle))
            if sent and QCoreApplication.instance() is not None:
                QCoreApplication.processEvents()
            return sent

        sock_path = self._unix_socket_path()
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
                cli.settimeout(max(0.05, self._connect_timeout_ms / 1000.0))
                cli.connect(str(sock_path))
                cli.settimeout(max(0.05, self._write_timeout_ms / 1000.0))
                cli.sendall(encoded)
        except OSError:
            return False
        if QCoreApplication.instance() is not None:
            QCoreApplication.processEvents()
        return True

    def leave(self) -> None:
        """Release the owned endpoint; safe to call repeatedly."""
        if not self._owned:
            return
        self._stop_event.set()
        thread = self._accept_thread
        self._accept_thread = None
        if os.name == "nt":
            # Wake any blocking ConnectNamedPipe call cleanly.
            kernel32 = _win32_kernel()
            wake = kernel32.CreateFileW(
                self._pipe_path(), _GENERIC_WRITE, 0, None, _OPEN_EXISTING, 0, None
            )
            if wake and wake != _INVALID_HANDLE_VALUE:
                kernel32.CloseHandle(ctypes.c_void_p(wake))
        else:
            if self._unix_server is not None:
                try:
                    self._unix_server.close()
                except OSError:
                    pass
                self._unix_server = None
            if self._unix_path is not None:
                try:
                    self._unix_path.unlink(missing_ok=True)
                except OSError:
                    pass
                self._unix_path = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=0.5)
        self._owned = False
        self._release_mutex()

    def __enter__(self) -> "SingleInstance":
        result = self.enter()
        if not result.acquired:
            raise SingleInstanceError("another Guance instance is already running")
        return self

    def __exit__(self, *_: object) -> None:
        self.leave()

    def __del__(self) -> None:
        # Avoid calling Qt methods during interpreter teardown; leave() is the explicit API.
        self._stop_event.set()
        self._owned = False
