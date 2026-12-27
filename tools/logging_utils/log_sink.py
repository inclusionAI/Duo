#!/usr/bin/env python3
"""Bounded local rotating log sink for piped stdout/stderr.

Guarantees:
1. Bounded disk usage: rotates active file at --max-bytes keeping at most --backups files.
2. Never stalls or SIGPIPEs upstream: on ENOSPC, low free disk, or any OSError,
   drops writes into silent backoff while continuously draining stdin until EOF.
3. Ignores SIGINT/SIGTERM so upstream shutdown logs finish flushing before exit.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path

DEFAULT_MAX_BYTES = 50 * 1024 * 1024  # 50 MiB
DEFAULT_BACKUPS = 2
DEFAULT_MIN_FREE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
DEFAULT_ERROR_BACKOFF_S = 30.0
DEFAULT_READ_SIZE = 65536
DISK_CHECK_INTERVAL_S = 5.0


class RotatingLogSink:
    """Append-only binary sink with strict size cap and ENOSPC degradation."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        max_bytes: int = DEFAULT_MAX_BYTES,
        backups: int = DEFAULT_BACKUPS,
        min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
        error_backoff_s: float = DEFAULT_ERROR_BACKOFF_S,
        disk_usage_fn: Callable[[str], shutil._ntuple_diskusage] = shutil.disk_usage,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.path = Path(path)
        self.max_bytes = max(0, int(max_bytes))
        self.backups = max(0, int(backups))
        self.min_free_bytes = max(0, int(min_free_bytes))
        self.error_backoff_s = max(0.0, float(error_backoff_s))
        self._disk_usage = disk_usage_fn
        self._clock = clock_fn

        self._fd: int | None = None
        self._size: int = 0
        self._backoff_until: float = 0.0
        self._last_disk_check: float = -DISK_CHECK_INTERVAL_S

        self.bytes_written: int = 0
        self.bytes_dropped: int = 0
        self.rotations: int = 0
        self.io_errors: int = 0

    def close(self) -> None:
        fd = self._fd
        self._fd = None
        self._size = 0
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def _backup_path(self, idx: int) -> Path:
        return Path(f"{self.path}.{idx}")

    def _remove_backups(self) -> None:
        for idx in range(1, max(self.backups, 1) + 1):
            bp = self._backup_path(idx)
            try:
                if bp.exists():
                    bp.unlink()
            except OSError:
                pass

    def _has_enough_space(self, *, force: bool = False) -> bool:
        if self.min_free_bytes <= 0:
            return True
        now = self._clock()
        if not force and (now - self._last_disk_check) < DISK_CHECK_INTERVAL_S:
            return True
        self._last_disk_check = now
        parent = str(self.path.parent or Path("."))
        try:
            free = self._disk_usage(parent).free
        except OSError:
            return True
        if free >= self.min_free_bytes:
            return True
        self._remove_backups()
        try:
            free = self._disk_usage(parent).free
        except OSError:
            return False
        return free >= self.min_free_bytes

    def _rotate(self) -> None:
        self.close()
        if self.backups <= 0:
            try:
                if self.path.exists():
                    self.path.unlink()
            except OSError:
                pass
            self.rotations += 1
            return
        oldest = self._backup_path(self.backups)
        try:
            if oldest.exists():
                oldest.unlink()
        except OSError:
            pass
        for idx in range(self.backups - 1, 0, -1):
            src = self._backup_path(idx)
            dst = self._backup_path(idx + 1)
            if src.exists():
                os.replace(src, dst)
        if self.path.exists():
            os.replace(self.path, self._backup_path(1))
        self.rotations += 1

    def _ensure_open(self) -> bool:
        if self._fd is not None:
            return True
        if not self._has_enough_space(force=True):
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        fd = os.open(str(self.path), flags, 0o644)
        try:
            self._size = os.fstat(fd).st_size
        except OSError:
            self._size = 0
        self._fd = fd
        return True

    def _enter_backoff(self) -> None:
        self.close()
        self._remove_backups()
        self._backoff_until = self._clock() + self.error_backoff_s

    def _write_all(self, data: bytes) -> None:
        assert self._fd is not None
        view = memoryview(data)
        total = len(data)
        written = 0
        while written < total:
            n = os.write(self._fd, view[written:])
            if n <= 0:
                raise OSError("short write to log sink")
            written += n

    def write(self, data: bytes) -> bool:
        if not data:
            return True
        if self._clock() < self._backoff_until:
            self.bytes_dropped += len(data)
            return False
        if not self._has_enough_space():
            self._enter_backoff()
            self.bytes_dropped += len(data)
            return False

        try:
            if not self._ensure_open():
                self._enter_backoff()
                self.bytes_dropped += len(data)
                return False
            if (
                self.max_bytes > 0
                and self._size > 0
                and (self._size + len(data)) > self.max_bytes
            ):
                self._rotate()
                if not self._ensure_open():
                    self._enter_backoff()
                    self.bytes_dropped += len(data)
                    return False
            self._write_all(data)
            self._size += len(data)
            self.bytes_written += len(data)
            return True
        except OSError:
            self.io_errors += 1
            self._enter_backoff()
            self.bytes_dropped += len(data)
            return False

    def drain_fd(self, fd: int, read_size: int = DEFAULT_READ_SIZE) -> None:
        try:
            while True:
                try:
                    chunk = os.read(fd, read_size)
                except InterruptedError:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                self.write(chunk)
        finally:
            self.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bounded local rotating log sink.")
    p.add_argument("--path", required=True, help="Local log file path")
    p.add_argument(
        "--max-bytes",
        type=int,
        default=DEFAULT_MAX_BYTES,
        help="Max bytes per file before rotation",
    )
    p.add_argument(
        "--backups",
        type=int,
        default=DEFAULT_BACKUPS,
        help="Number of rotated backups to keep",
    )
    p.add_argument(
        "--min-free-bytes",
        type=int,
        default=DEFAULT_MIN_FREE_BYTES,
        help="Min free bytes on target FS",
    )
    p.add_argument(
        "--error-backoff-s",
        type=float,
        default=DEFAULT_ERROR_BACKOFF_S,
        help="Backoff after IO error",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # Wait for EOF on stdin rather than dying early and triggering SIGPIPE upstream.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    sink = RotatingLogSink(
        args.path,
        max_bytes=args.max_bytes,
        backups=args.backups,
        min_free_bytes=args.min_free_bytes,
        error_backoff_s=args.error_backoff_s,
    )
    sink.drain_fd(sys.stdin.fileno())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
