#!/usr/bin/env python3
"""Mirror the current JSONL gallery, including replacements and removals."""

from __future__ import annotations

import argparse
import datetime
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import time
import unicodedata
import uuid
from contextlib import redirect_stdout
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(f"[{now_iso()}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize_dir_name(raw: str, fallback: str) -> str:
    text = unicodedata.normalize("NFC", (raw or "").strip())
    text = re.sub(r"[\x00-\x1f\x7f/\\]+", "_", text)
    text = text.lstrip(".").strip()
    if not text or text in (".", ".."):
        text = fallback
    return text[:120]


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def index_entries(data: bytes, source: Path):
    by_id = {}
    for number, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        key = str(record.get("id") or "").strip()
        raw = str(record.get("image_path") or "").strip()
        if not key or not raw:
            raise ValueError(f"Missing id or image_path on line {number}")
        by_id[key] = record

    used = set()
    for key, record in by_id.items():
        path = Path(record["image_path"].strip())
        if not path.is_absolute():
            path = source.parent / path
        if path.suffix.lower() not in IMAGE_EXTS or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing, empty or unsupported image for {key}: {path}")
        safe_id = sanitize_dir_name(key, "item")
        base = sanitize_dir_name(str(record.get("name") or key), safe_id)
        name = base
        if name in used:
            name = f"{base}_{safe_id}"
            i = 1
            while name in used:
                i += 1
                name = f"{base}_{safe_id}_{i}"
        if len(os.fsencode(name)) > 255:
            name = base[:64] + "_" + hashlib.sha256(key.encode()).hexdigest()[:16]
        if name in used:
            raise ValueError(f"Conflicting name: {name}")
        used.add(name)
        yield key, name, path, record


def matches(folder: Path, image: str, digest: str, prompt: bytes) -> bool:
    if folder.is_symlink() or not folder.is_dir():
        return False
    expected = {image, "prompt.txt"} if prompt else {image}
    if {child.name for child in folder.iterdir()} - {"thumbnail.webp"} != expected:
        return False
    for name in expected:
        child = folder / name
        if child.is_symlink() or not child.is_file():
            return False
    return sha256_file(folder / image) == digest and (not prompt or (folder / "prompt.txt").read_bytes() == prompt)


def thumbnail(image: Path, dest: Path):
    from PIL import Image, ImageOps

    with Image.open(image) as source:
        source.draft("RGB", (192, 192))
        small = ImageOps.fit(
            ImageOps.exif_transpose(source).convert("RGB"),
            (96, 96),
            method=Image.Resampling.LANCZOS,
        )
    with tempfile.NamedTemporaryFile(dir=dest.parent.parent, delete=False) as temp:
        small.save(temp, format="WEBP", quality=80)
    Path(temp.name).chmod(0o644)
    Path(temp.name).replace(dest)


def _mirror(source_index: Path, target_dir: Path, state_path: Path):
    source_index = source_index.resolve(strict=True)
    if target_dir.is_symlink() or source_index.is_relative_to(target_dir.resolve()):
        raise ValueError("Source and destination must be separate")
    data = source_index.read_bytes()
    entries = list(index_entries(data, source_index))
    target_dir.mkdir(parents=True, exist_ok=True)
    prior = json.loads(state_path.read_text()).get("synced_ids", {}) if state_path.exists() else {}
    current = {p.name for p in target_dir.iterdir()}
    desired = {name for _, name, _, _ in entries}
    removed = sorted(current - desired)
    changed, synced = [], {}
    stamp = now_iso()
    with tempfile.TemporaryDirectory(prefix=".duo-sync-", dir=target_dir.parent, ignore_cleanup_errors=True) as work:
        new, old = Path(work) / "new", Path(work) / "old"
        new.mkdir()
        old.mkdir()
        for key, name, src, rec in entries:
            if src.resolve().is_relative_to(target_dir.resolve()):
                raise ValueError(f"Source image inside mirror: {src}")
            ext = src.suffix.lower()
            image = f"portrait{ext}"
            digest = sha256_file(src)
            prompt = rec.get("prompt") or ""
            content = prompt.encode() if prompt.strip() else b""
            if not matches(target_dir / name, image, digest, content):
                staged = new / name
                staged.mkdir()
                shutil.copyfile(src, staged / image)
                if sha256_file(staged / image) != digest:
                    raise ValueError(f"Source image changed during sync: {src}")
                if content:
                    (staged / "prompt.txt").write_bytes(content)
                changed.append(name)
            dest = (new / name if (new / name).is_dir() else target_dir / name) / "thumbnail.webp"
            old_thumb = target_dir / name / "thumbnail.webp"
            previous = prior.get(key, {})
            if (
                previous.get("image_sha256") == digest
                and old_thumb.is_file()
                and not old_thumb.is_symlink()
                and old_thumb.stat().st_size
            ):
                if old_thumb != dest:
                    os.link(old_thumb, dest)
            else:
                thumbnail(dest.parent / image, dest)
            synced[key] = dict(
                dir_name=name,
                source_name=rec.get("name"),
                source_type=rec.get("source"),
                source_image_path=str(src),
                image_sha256=digest,
                source_created_at=rec.get("created_at"),
                synced_at=stamp,
            )
        if source_index.read_bytes() != data:
            raise ValueError("Index changed during sync, will retry")
        for name in changed:
            dest = target_dir / name
            if name in current:
                dest.rename(old / name)
            try:
                (new / name).rename(dest)
            except OSError:
                if name in current:
                    (old / name).rename(dest)
                raise
            log(f"{'UPDATED' if name in current else 'ADDED'} {name}")
        for name in removed:
            (target_dir / name).rename(old / name)
            log(f"REMOVED {name}")

    summary = dict(
        added=len(desired - current),
        updated=len(current.intersection(changed)),
        removed=len(removed),
        skipped=len(entries) - len(changed),
        errors=0,
        total_tracked=len(entries),
    )
    save_state(
        state_path,
        dict(
            version=2,
            source=str(source_index),
            synced_ids=synced,
            last_sync_at=stamp,
            last_summary=summary,
        ),
    )
    log("SYNC DONE " + " ".join(f"{key}={value}" for key, value in summary.items()))

    return summary


def sync_once(
    source_index: Path,
    target_dir: Path,
    state_path: Path,
    *,
    lock_path=None,
    wait=False,
):
    """Hold the gallery lock for just this pass. Return None on contention unless waiting."""
    if lock_path is None:
        lock_path = target_dir.parent / ".sync.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock_fd:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if not wait:
                return None
            log(f"Waiting for gallery sync lock {lock_path}")
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
        try:
            lock_fd.truncate(0)
            lock_fd.write(f"{os.getpid()}\n")
            lock_fd.flush()
            return _mirror(source_index, target_dir, state_path)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument(
        "--interval",
        type=int,
        default=1200,
        help="Seconds between syncs in daemon mode (default: 1200 = 20 min)",
    )
    p.add_argument(
        "--daemon",
        action="store_true",
        help="Run continuously every --interval seconds",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print one-shot summary as JSON, logs to stderr",
    )
    args = p.parse_args()

    if args.target.is_symlink() or any(
        x.resolve().is_relative_to(args.target.resolve()) for x in (args.state, args.lock, args.source)
    ):
        p.error("Keep source, state and lock outside the mirror")
    stop = False

    def handle_sig(signum, _frame):
        nonlocal stop
        log(f"Received signal {signum}, stopping cleanly...")
        stop = True

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)

    if not args.daemon:
        with redirect_stdout(sys.stderr if args.json else sys.stdout):
            summary = sync_once(
                args.source,
                args.target,
                args.state,
                lock_path=args.lock,
                wait=args.daemon,
            )
        if summary is None:
            log(f"Another sync instance holds {args.lock}; exiting.")
            sys.exit(os.EX_TEMPFAIL)
        if args.json:
            print(json.dumps(summary))
        return

    log(f"Daemon started pid={os.getpid()} interval={args.interval}s source={args.source} target={args.target}")
    while not stop:
        try:
            sync_once(
                args.source,
                args.target,
                args.state,
                lock_path=args.lock,
                wait=args.daemon,
            )
        except Exception as exc:
            log(f"ERROR unexpected sync failure: {exc!r}")
        for _ in range(args.interval):
            if stop:
                break
            time.sleep(1)
    log("Daemon exited.")


if __name__ == "__main__":
    main()
