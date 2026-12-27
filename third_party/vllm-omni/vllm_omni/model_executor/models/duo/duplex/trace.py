# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Non-blocking, bounded local trace writer for Duo duplex phases."""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import queue
import shutil
import threading
import time
from typing import Any

_DEFAULT_QUEUE_SIZE = 4096
_DEFAULT_MAX_BYTES = 50 * 1024 * 1024  # 50 MiB per active file
_DEFAULT_BACKUPS = 1  # active + 1 backup => <= 100 MiB total
_DEFAULT_MIN_FREE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB free-space floor
_DEFAULT_FLUSH_INTERVAL_S = 0.2
_DEFAULT_ERROR_BACKOFF_S = 30.0
_DISK_CHECK_INTERVAL_S = 5.0
_MAX_BATCH_ITEMS = 256

_FLUSH_SENTINEL = object()


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw.strip()))
    except ValueError:
        return default


class _AsyncTraceWriter:
    """Single background thread writing JSONL events without blocking callers."""

    def __init__(
        self,
        *,
        queue_size: int | None = None,
        max_bytes: int | None = None,
        backups: int | None = None,
        min_free_bytes: int | None = None,
        flush_interval_s: float | None = None,
        error_backoff_s: float | None = None,
    ) -> None:
        self.queue_size = (
            _env_int("DUO_TRACE_QUEUE_SIZE", _DEFAULT_QUEUE_SIZE, minimum=1)
            if queue_size is None
            else max(1, int(queue_size))
        )
        self.max_bytes = (
            _env_int("DUO_TRACE_MAX_BYTES", _DEFAULT_MAX_BYTES, minimum=0)
            if max_bytes is None
            else max(0, int(max_bytes))
        )
        self.backups = (
            _env_int("DUO_TRACE_BACKUPS", _DEFAULT_BACKUPS, minimum=0) if backups is None else max(0, int(backups))
        )
        self.min_free_bytes = (
            _env_int("DUO_TRACE_MIN_FREE_BYTES", _DEFAULT_MIN_FREE_BYTES, minimum=0)
            if min_free_bytes is None
            else max(0, int(min_free_bytes))
        )
        self.flush_interval_s = (
            _env_float("DUO_TRACE_FLUSH_INTERVAL_S", _DEFAULT_FLUSH_INTERVAL_S, minimum=0.01)
            if flush_interval_s is None
            else max(0.01, float(flush_interval_s))
        )
        self.error_backoff_s = (
            _env_float("DUO_TRACE_ERROR_BACKOFF_S", _DEFAULT_ERROR_BACKOFF_S, minimum=0.0)
            if error_backoff_s is None
            else max(0.0, float(error_backoff_s))
        )

        self._queue: queue.Queue[Any] = queue.Queue(maxsize=self.queue_size)
        self._stats_lock = threading.Lock()
        self._stats: dict[str, int] = {
            "written": 0,
            "dropped_queue_full": 0,
            "dropped_io_error": 0,
            "dropped_low_disk": 0,
            "rotations": 0,
        }

        self._open_path: str | None = None
        self._stream: Any = None
        self._current_size: int = 0
        self._backoff_until: float = 0.0
        self._last_disk_check: float = 0.0

        self._thread = threading.Thread(target=self._run, name="duo-trace-writer", daemon=True)
        self._thread.start()

    def _inc_stat(self, key: str, delta: int = 1) -> None:
        with self._stats_lock:
            self._stats[key] = self._stats.get(key, 0) + delta

    def stats(self) -> dict[str, int]:
        with self._stats_lock:
            return dict(self._stats)

    def enqueue(self, path: str, event: dict[str, Any]) -> bool:
        try:
            self._queue.put_nowait((path, event))
            return True
        except queue.Full:
            self._inc_stat("dropped_queue_full")
            return False

    def flush(self, timeout_s: float = 2.0) -> bool:
        if not self._thread.is_alive():
            return False
        done = threading.Event()
        try:
            self._queue.put((_FLUSH_SENTINEL, done), timeout=max(0.05, timeout_s))
        except queue.Full:
            return False
        return done.wait(timeout=max(0.05, timeout_s))

    def _close_stream(self) -> None:
        stream = self._stream
        self._stream = None
        self._open_path = None
        self._current_size = 0
        if stream is not None:
            try:
                stream.flush()
            except OSError:
                pass
            try:
                stream.close()
            except OSError:
                pass

    def _remove_backups(self, path: str) -> None:
        for idx in range(1, max(self.backups, 1) + 1):
            backup = f"{path}.{idx}"
            try:
                if os.path.exists(backup):
                    os.remove(backup)
            except OSError:
                pass

    def _has_enough_space(self, path: str, *, force: bool = False) -> bool:
        if self.min_free_bytes <= 0:
            return True
        now = time.monotonic()
        if not force and (now - self._last_disk_check) < _DISK_CHECK_INTERVAL_S:
            return True
        self._last_disk_check = now
        parent = os.path.dirname(path) or "."
        try:
            free = shutil.disk_usage(parent).free
        except OSError:
            return True
        if free >= self.min_free_bytes:
            return True
        self._remove_backups(path)
        try:
            free = shutil.disk_usage(parent).free
        except OSError:
            return False
        return free >= self.min_free_bytes

    def _rotate(self, path: str) -> None:
        self._close_stream()
        if self.backups <= 0:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            self._inc_stat("rotations")
            return
        oldest = f"{path}.{self.backups}"
        try:
            if os.path.exists(oldest):
                os.remove(oldest)
        except OSError:
            pass
        for idx in range(self.backups - 1, 0, -1):
            src = f"{path}.{idx}"
            dst = f"{path}.{idx + 1}"
            if os.path.exists(src):
                os.replace(src, dst)
        if os.path.exists(path):
            os.replace(path, f"{path}.1")
        self._inc_stat("rotations")

    def _ensure_open(self, path: str) -> bool:
        if self._stream is not None and self._open_path == path:
            return True
        self._close_stream()
        if not self._has_enough_space(path, force=True):
            return False
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        stream = open(path, "ab")
        try:
            size = os.fstat(stream.fileno()).st_size
        except OSError:
            size = 0
        self._stream = stream
        self._open_path = path
        self._current_size = size
        return True

    def _enter_backoff(self, path: str) -> None:
        self._close_stream()
        self._remove_backups(path)
        self._backoff_until = time.monotonic() + self.error_backoff_s

    def _write_batch(self, items: list[tuple[str, dict[str, Any]]]) -> None:
        if not items:
            return
        now = time.monotonic()
        if now < self._backoff_until:
            self._inc_stat("dropped_io_error", len(items))
            return

        # Group contiguous items targeting the same path.
        idx = 0
        total = len(items)
        while idx < total:
            path = items[idx][0]
            end = idx + 1
            while end < total and items[end][0] == path:
                end += 1
            group = items[idx:end]
            idx = end

            if time.monotonic() < self._backoff_until:
                self._inc_stat("dropped_io_error", len(group))
                continue

            if not self._has_enough_space(path):
                self._close_stream()
                self._backoff_until = time.monotonic() + self.error_backoff_s
                self._inc_stat("dropped_low_disk", len(group))
                continue

            lines: list[bytes] = []
            for _, ev in group:
                try:
                    lines.append((json.dumps(ev) + "\n").encode("utf-8"))
                except (TypeError, ValueError):
                    continue
            if not lines:
                continue
            written_lines = 0
            try:
                if not self._ensure_open(path):
                    self._backoff_until = time.monotonic() + self.error_backoff_s
                    self._inc_stat("dropped_low_disk", len(lines))
                    continue

                buf = bytearray()
                buf_lines = 0

                def _flush_buf() -> None:
                    nonlocal buf, buf_lines, written_lines
                    if not buf:
                        return
                    self._stream.write(buf)
                    self._stream.flush()
                    self._current_size += len(buf)
                    written_lines += buf_lines
                    self._inc_stat("written", buf_lines)
                    buf = bytearray()
                    buf_lines = 0

                aborted_low_disk = False
                for line in lines:
                    if (
                        self.max_bytes > 0
                        and (self._current_size + len(buf)) > 0
                        and (self._current_size + len(buf) + len(line)) > self.max_bytes
                    ):
                        _flush_buf()
                        self._rotate(path)
                        if not self._ensure_open(path):
                            self._backoff_until = time.monotonic() + self.error_backoff_s
                            self._inc_stat("dropped_low_disk", len(lines) - written_lines)
                            aborted_low_disk = True
                            break
                    buf.extend(line)
                    buf_lines += 1

                if not aborted_low_disk:
                    _flush_buf()
            except OSError:
                self._enter_backoff(path)
                self._inc_stat("dropped_io_error", len(lines) - written_lines)

    def _run(self) -> None:
        while True:
            try:
                first = self._queue.get(timeout=self.flush_interval_s)
            except queue.Empty:
                if self._stream is not None:
                    try:
                        self._stream.flush()
                    except OSError:
                        if self._open_path:
                            self._enter_backoff(self._open_path)
                continue

            batch: list[tuple[str, dict[str, Any]]] = []
            flush_events: list[threading.Event] = []

            def _collect(item: Any) -> None:
                if isinstance(item, tuple) and len(item) == 2 and item[0] is _FLUSH_SENTINEL:
                    flush_events.append(item[1])
                else:
                    batch.append(item)

            _collect(first)
            while len(batch) < _MAX_BATCH_ITEMS:
                try:
                    _collect(self._queue.get_nowait())
                except queue.Empty:
                    break

            if batch:
                self._write_batch(batch)
            if flush_events:
                if self._stream is not None:
                    try:
                        self._stream.flush()
                    except OSError:
                        if self._open_path:
                            self._enter_backoff(self._open_path)
                for ev in flush_events:
                    ev.set()


_writer_lock = threading.Lock()
_writer: _AsyncTraceWriter | None = None


def _get_writer() -> _AsyncTraceWriter:
    global _writer
    w = _writer
    if w is not None:
        return w
    with _writer_lock:
        if _writer is None:
            _writer = _AsyncTraceWriter()
        return _writer


def _reset_writer_after_fork() -> None:
    global _writer
    _writer = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_writer_after_fork)


def _atexit_flush() -> None:
    w = _writer
    if w is not None:
        w.flush(timeout_s=1.0)


atexit.register(_atexit_flush)


def emit_trace_event(event: dict[str, Any], path: str | os.PathLike[str] | None = None) -> bool:
    """Enqueue a single trace event without blocking the caller."""
    target = os.fspath(path) if path is not None else os.environ.get("DUO_TRACE_PATH")
    if not target:
        return False
    return _get_writer().enqueue(target, event)


def flush_trace(timeout_s: float = 2.0) -> bool:
    """Wait until all previously enqueued trace events have been flushed."""
    w = _writer
    if w is None:
        return True
    return w.flush(timeout_s=timeout_s)


def get_trace_stats() -> dict[str, int]:
    """Return trace writer counters (written / dropped / rotations)."""
    w = _writer
    if w is None:
        return {
            "written": 0,
            "dropped_queue_full": 0,
            "dropped_io_error": 0,
            "dropped_low_disk": 0,
            "rotations": 0,
        }
    return w.stats()


def trace(phase, state, **values):
    path = os.environ.get("DUO_TRACE_PATH")
    if path:
        event = dict(
            phase=phase,
            monotonic_ns=time.perf_counter_ns(),
            session_id=state.session_id,
            fence=state.fence,
            block=values.pop("block", state.next_block),
            **values,
        )
        emit_trace_event(event, path=path)


async def trace_loop_delays(path: str) -> None:
    """Record host-loop stalls only when the operator enabled Realization tracing."""
    period_ns = 5_000_000
    while True:
        target = time.perf_counter_ns() + period_ns
        await asyncio.sleep(period_ns / 1e9)
        now = time.perf_counter_ns()
        if now - target > 10_000_000:
            event = dict(
                phase="event_loop_delay",
                monotonic_ns=now,
                target_ns=target,
                delay_ms=(now - target) / 1e6,
                pid=os.getpid(),
                tid=threading.get_native_id(),
            )
            emit_trace_event(event, path=path)
