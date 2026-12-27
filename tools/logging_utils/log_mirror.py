#!/usr/bin/env python3
"""Best-effort low-frequency incremental log mirror from local disk to shared storage.

Runs completely outside the inference/gateway critical path:
- Tracks (inode, offset) per source file so local rotations copy the tail of .1 first.
- Caps destination file size on shared storage via single .prev rollover.
- Swallows all destination OSErrors and retries on the next interval.
- Performs one bounded final pass on SIGTERM/SIGINT before exiting cleanly.
"""

from __future__ import annotations

import argparse
import os
import signal
import time
from dataclasses import dataclass
from pathlib import Path

DEFAULT_INTERVAL_S = 10.0
DEFAULT_MAX_DST_BYTES = 500 * 1024 * 1024  # 500 MiB per mirrored file
DEFAULT_CHUNK_BYTES = 1024 * 1024  # 1 MiB
FINAL_SYNC_BUDGET_S = 2.5


@dataclass
class _FileCursor:
    inode: int
    offset: int


class IncrementalLogMirror:
    """Incrementally mirrors local rotating log files to a destination directory."""

    def __init__(
        self,
        src_dir: str | os.PathLike[str],
        dst_dir: str | os.PathLike[str],
        files: list[str],
        *,
        max_dst_bytes: int = DEFAULT_MAX_DST_BYTES,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    ) -> None:
        self.src_dir = Path(src_dir)
        self.dst_dir = Path(dst_dir)
        self.files = list(files)
        self.max_dst_bytes = max(0, int(max_dst_bytes))
        self.chunk_bytes = max(4096, int(chunk_bytes))
        self._cursors: dict[str, _FileCursor] = {}

    def _append_range(
        self,
        src_path: Path,
        dst_path: Path,
        start: int,
        end: int,
        *,
        deadline: float | None = None,
    ) -> int:
        """Copy bytes [start, end) from src_path to dst_path. Returns new offset."""
        if end <= start:
            return start
        self.dst_dir.mkdir(parents=True, exist_ok=True)
        if self.max_dst_bytes > 0:
            try:
                dst_size = dst_path.stat().st_size
            except FileNotFoundError:
                dst_size = 0
            if dst_size > 0 and (dst_size + (end - start)) > self.max_dst_bytes:
                prev = Path(f"{dst_path}.prev")
                try:
                    os.replace(dst_path, prev)
                except OSError:
                    pass

        copied = start
        with open(src_path, "rb") as rf, open(dst_path, "ab") as wf:
            rf.seek(start)
            remaining = end - start
            while remaining > 0:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                buf = rf.read(min(self.chunk_bytes, remaining))
                if not buf:
                    break
                wf.write(buf)
                copied += len(buf)
                remaining -= len(buf)
            wf.flush()
        return copied

    def sync_file(self, name: str, *, deadline: float | None = None) -> int:
        src_path = self.src_dir / name
        dst_path = self.dst_dir / name
        try:
            st = src_path.stat()
        except OSError:
            return 0

        cur = self._cursors.get(name)
        total_copied = 0

        if cur is not None and cur.inode != st.st_ino:
            # Local rotation occurred: walk existing backups oldest-to-newest to catch up
            # from the old inode plus any intermediate rotated segments before active file.
            backups: list[tuple[int, Path, os.stat_result]] = []
            for idx in range(1, 10):
                bp = self.src_dir / f"{name}.{idx}"
                try:
                    backups.append((idx, bp, bp.stat()))
                except OSError:
                    break
            matched_pos: int | None = None
            for pos, (_, _, bst) in enumerate(backups):
                if bst.st_ino == cur.inode:
                    matched_pos = pos
                    break
            if matched_pos is not None:
                # Copy remaining tail of matched inode, then any newer backups (smaller idx).
                _, bp, bst = backups[matched_pos]
                if bst.st_size > cur.offset:
                    try:
                        new_off = self._append_range(
                            bp, dst_path, cur.offset, bst.st_size, deadline=deadline
                        )
                        total_copied += max(0, new_off - cur.offset)
                    except OSError:
                        pass
                for pos in range(matched_pos - 1, -1, -1):
                    _, nbp, nbst = backups[pos]
                    if nbst.st_size > 0:
                        try:
                            new_off = self._append_range(
                                nbp, dst_path, 0, nbst.st_size, deadline=deadline
                            )
                            total_copied += max(0, new_off)
                        except OSError:
                            pass
            cur = _FileCursor(inode=st.st_ino, offset=0)
            self._cursors[name] = cur
        elif cur is None:
            cur = _FileCursor(inode=st.st_ino, offset=0)
            self._cursors[name] = cur
        elif st.st_size < cur.offset:
            # File truncated in place.
            cur.offset = 0

        if st.st_size > cur.offset:
            try:
                new_off = self._append_range(
                    src_path, dst_path, cur.offset, st.st_size, deadline=deadline
                )
                total_copied += max(0, new_off - cur.offset)
                cur.offset = new_off
            except OSError:
                # Leave cursor unchanged so the next cycle retries cleanly.
                pass

        return total_copied

    def sync_once(self, *, budget_s: float | None = None) -> int:
        deadline = (time.monotonic() + budget_s) if budget_s is not None else None
        total = 0
        for name in self.files:
            if deadline is not None and time.monotonic() >= deadline:
                break
            total += self.sync_file(name, deadline=deadline)
        return total


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Best-effort incremental log mirror to shared storage."
    )
    p.add_argument("--src", required=True, help="Local source log directory")
    p.add_argument("--dst", required=True, help="Destination shared log directory")
    p.add_argument("--files", nargs="+", required=True, help="Filenames to mirror")
    p.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_INTERVAL_S,
        help="Poll interval seconds",
    )
    p.add_argument(
        "--max-dst-bytes",
        type=int,
        default=DEFAULT_MAX_DST_BYTES,
        help="Max destination bytes before .prev rotation",
    )
    p.add_argument(
        "--once", action="store_true", help="Run a single sync pass and exit"
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mirror = IncrementalLogMirror(
        args.src,
        args.dst,
        args.files,
        max_dst_bytes=args.max_dst_bytes,
    )
    if args.once:
        mirror.sync_once()
        return 0

    stop = False

    def _handle_stop(_signum: int, _frame: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    interval = max(0.5, float(args.interval))
    while not stop:
        mirror.sync_once()
        slept = 0.0
        while not stop and slept < interval:
            step = min(0.5, interval - slept)
            time.sleep(step)
            slept += step

    # Bounded final flush before exit.
    mirror.sync_once(budget_s=FINAL_SYNC_BUDGET_S)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
