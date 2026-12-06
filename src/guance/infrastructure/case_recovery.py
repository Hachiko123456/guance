"""One bounded, local write-ahead file for the current hand-case writer.

Each committed frame describes the state after an entire validated writer
batch. Its ZIP may refer to unchanged members of the *exact* signed base case.
The header binds that base and case ID. Length and payload are chained to the
previous HMAC. A reader stops at the first incomplete or unauthenticated byte.
"""
from __future__ import annotations

import hmac
import os
import stat
import struct
from dataclasses import dataclass
from pathlib import Path


_MAGIC = b"GUANCE-HCJ\x01"
_HEADER = struct.Struct(f">{len(_MAGIC)}s16s32s")
_LENGTH = struct.Struct(">I")
_TAG = 32
_LIMIT = 4 * 1024 * 1024
_MAX_FRAMES = 32
EMPTY_BASE = bytes(_TAG)


@dataclass(frozen=True)
class JournalPrefix:
    case_id: str
    base_tag: bytes
    payload: bytes | None
    damaged_tail: bool


class CaseJournal:
    def __init__(self, directory: Path, key: bytes):
        self.path = directory / ".hand-case-active"
        self._key = key
        self._tag = b""
        self._size = self._frames = 0

    @property
    def disk_bytes(self):
        try:
            return self.path.lstat().st_size
        except FileNotFoundError:
            return 0

    def clear(self):
        self.path.unlink(missing_ok=True)
        self._size = self._frames = 0
        self._tag = b""

    def _header(self, case_id, base_tag):
        header = _HEADER.pack(_MAGIC, bytes.fromhex(case_id[3:]), base_tag)
        tag = hmac.digest(self._key, header, "sha256")
        return header + tag, tag

    def checkpoint(self, case_id, base_tag, reserve, write):
        # Even when no observation follows this checkpoint, a forced exit
        # leaves authenticated evidence that its writer did not close normally.
        header, tag = self._header(case_id, base_tag)
        reserve(len(header))
        write(self.path, header)
        self._size, self._tag, self._frames = len(header), tag, 0

    def append(self, case_id, base_tag, payload, reserve) -> bool:
        """Return False if a full case checkpoint is needed to compact the log."""
        if not self._tag:
            prefix, previous = self._header(case_id, base_tag)
        else:
            previous, prefix = self._tag, b""
        length = _LENGTH.pack(len(payload))
        added = len(prefix) + len(length) + len(payload) + _TAG
        if self._size + added > _LIMIT or self._frames >= _MAX_FRAMES:
            return False
        reserve(added)
        mac = hmac.new(self._key, previous + length, "sha256")
        mac.update(payload)
        tag = mac.digest()
        # Exclusive creation prevents clobbering an unconsumed journal. Flush
        # precedes updating the in-memory cursor, including on short writes.
        with self.path.open("r+b" if self._tag else "xb") as stream:
            if stream.seek(0, os.SEEK_END) != self._size:
                raise OSError("hand case journal changed")
            stream.write(prefix)
            stream.write(length)
            stream.write(payload)
            stream.write(tag)
            stream.flush()
            os.fsync(stream.fileno())
        self._size += added
        self._frames += 1
        self._tag = tag
        return True

    def read(self) -> JournalPrefix | None:
        try:
            mode = self.path.lstat().st_mode
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(mode) or self.path.is_symlink():
            raise ValueError("invalid hand case journal")
        with self.path.open("rb") as stream:
            header = stream.read(_HEADER.size)
            previous = stream.read(_TAG)
            if (len(header) != _HEADER.size or
                    not hmac.compare_digest(previous, hmac.digest(self._key, header, "sha256"))):
                raise ValueError("invalid hand case journal")
            magic, ident, base = _HEADER.unpack(header)
            if magic != _MAGIC:
                raise ValueError("invalid hand case journal")
            last = None
            for _ in range(_MAX_FRAMES):
                length = stream.read(_LENGTH.size)
                if not length:
                    return JournalPrefix("hc-" + ident.hex(), base, last, False)
                if len(length) != _LENGTH.size:
                    break
                (size,) = _LENGTH.unpack(length)
                if not 0 < size <= _LIMIT - stream.tell() - _TAG:
                    break
                data, tag = stream.read(size), stream.read(_TAG)
                mac = hmac.new(self._key, previous + length, "sha256")
                mac.update(data)
                if len(data) != size or not hmac.compare_digest(tag, mac.digest()):
                    break
                last, previous = data, tag
            else:
                return JournalPrefix("hc-" + ident.hex(), base, last, bool(stream.read(1)))
            return JournalPrefix("hc-" + ident.hex(), base, last, True)
