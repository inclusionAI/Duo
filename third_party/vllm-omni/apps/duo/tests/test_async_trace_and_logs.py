"""Unit tests for non-blocking trace writer, bounded log_sink, and incremental log_mirror."""

from __future__ import annotations

import errno
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[5]
TRACE_MOD_PATH = REPO / "third_party/vllm-omni/vllm_omni/model_executor/models/duo/duplex/trace.py"
LOG_SINK_PATH = REPO / "tools/logging_utils/log_sink.py"
LOG_MIRROR_PATH = REPO / "tools/logging_utils/log_mirror.py"
SERVE_PATH = REPO / "third_party/vllm-omni/apps/duo/serve.sh"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


trace_mod = _load_module("duo_test_trace_mod", TRACE_MOD_PATH)
log_sink_mod = _load_module("duo_test_log_sink_mod", LOG_SINK_PATH)
log_mirror_mod = _load_module("duo_test_log_mirror_mod", LOG_MIRROR_PATH)


class TestAsyncTraceWriter(unittest.TestCase):
    def test_non_blocking_write_and_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trace_file = Path(td) / "trace.jsonl"
            writer = trace_mod._AsyncTraceWriter(
                queue_size=128,
                max_bytes=500,
                backups=1,
                min_free_bytes=0,
                flush_interval_s=0.05,
                error_backoff_s=0.1,
            )
            for i in range(40):
                ok = writer.enqueue(str(trace_file), {"phase": "test", "idx": i, "pad": "x" * 30})
                self.assertTrue(ok)
            self.assertTrue(writer.flush(timeout_s=2.0))
            st = writer.stats()
            self.assertEqual(st["written"], 40)
            self.assertEqual(st["dropped_queue_full"], 0)
            self.assertGreaterEqual(st["rotations"], 1)
            self.assertTrue(trace_file.is_file())
            self.assertTrue(Path(f"{trace_file}.1").is_file())
            self.assertFalse(Path(f"{trace_file}.2").exists())
            # Bounded size: active + .1 should stay small.
            total_sz = trace_file.stat().st_size + Path(f"{trace_file}.1").stat().st_size
            self.assertLessEqual(total_sz, 2000)
            # Every line in active file is valid JSON.
            for line in trace_file.read_text(encoding="utf-8").splitlines():
                json.loads(line)

    def test_enospc_degrades_without_raising(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trace_file = Path(td) / "trace.jsonl"
            writer = trace_mod._AsyncTraceWriter(
                queue_size=64,
                max_bytes=1024 * 1024,
                backups=1,
                min_free_bytes=0,
                flush_interval_s=0.02,
                error_backoff_s=5.0,
            )
            # Inject ENOSPC on open.
            with mock.patch("builtins.open", side_effect=OSError(errno.ENOSPC, "No space left")):
                for i in range(5):
                    self.assertTrue(writer.enqueue(str(trace_file), {"phase": "fail", "i": i}))
                self.assertTrue(writer.flush(timeout_s=2.0))
            st = writer.stats()
            self.assertEqual(st["written"], 0)
            self.assertEqual(st["dropped_io_error"], 5)
            # Writer thread stays alive.
            self.assertTrue(writer._thread.is_alive())

    def test_low_disk_drops_and_cleans_backup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trace_file = Path(td) / "trace.jsonl"
            backup = Path(f"{trace_file}.1")
            backup.write_text("old-backup\n", encoding="utf-8")
            fake_usage = shutil._ntuple_diskusage(total=1000, used=999, free=1)
            writer = trace_mod._AsyncTraceWriter(
                queue_size=64,
                max_bytes=1024,
                backups=1,
                min_free_bytes=1024 * 1024,
                flush_interval_s=0.02,
                error_backoff_s=0.1,
            )
            with mock.patch.object(trace_mod.shutil, "disk_usage", return_value=fake_usage):
                writer.enqueue(str(trace_file), {"phase": "low_disk"})
                self.assertTrue(writer.flush(timeout_s=2.0))
            self.assertFalse(backup.exists())
            self.assertEqual(writer.stats()["dropped_low_disk"], 1)

    def test_public_trace_and_emit_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trace_file = Path(td) / "public.jsonl"
            old_env = os.environ.get("DUO_TRACE_PATH")
            os.environ["DUO_TRACE_PATH"] = str(trace_file)
            try:
                state = SimpleNamespace(session_id="s1", fence=0, next_block=7)
                trace_mod.trace("schedule_admitted", state, stage="intent")
                trace_mod.emit_trace_event({"phase": "asr_complete", "block": 7})
                self.assertTrue(trace_mod.flush_trace(timeout_s=2.0))
            finally:
                if old_env is None:
                    os.environ.pop("DUO_TRACE_PATH", None)
                else:
                    os.environ["DUO_TRACE_PATH"] = old_env
            lines = [json.loads(x) for x in trace_file.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([x["phase"] for x in lines], ["schedule_admitted", "asr_complete"])
            self.assertEqual(lines[0]["block"], 7)


class TestRotatingLogSink(unittest.TestCase):
    def test_rotation_caps_file_count(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "backend.log"
            sink = log_sink_mod.RotatingLogSink(p, max_bytes=100, backups=2, min_free_bytes=0)
            for i in range(12):
                self.assertTrue(sink.write(f"line-{i:02d}-{'a' * 30}\n".encode()))
            sink.close()
            self.assertTrue(p.is_file())
            self.assertTrue(Path(f"{p}.1").is_file())
            self.assertTrue(Path(f"{p}.2").is_file())
            self.assertFalse(Path(f"{p}.3").exists())
            self.assertGreaterEqual(sink.rotations, 3)

    def test_enospc_drains_stdin_without_sigpipe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "backend.log"
            fake_clock = [0.0]
            sink = log_sink_mod.RotatingLogSink(
                p,
                max_bytes=1024,
                backups=1,
                min_free_bytes=0,
                error_backoff_s=10.0,
                clock_fn=lambda: fake_clock[0],
            )
            r_fd, w_fd = os.pipe()
            payload = b"x" * 4096
            with mock.patch.object(sink, "_write_all", side_effect=OSError(errno.ENOSPC, "No space left")):
                os.write(w_fd, payload)
                os.close(w_fd)
                sink.drain_fd(r_fd)
            os.close(r_fd)
            self.assertEqual(sink.bytes_dropped, len(payload))
            self.assertEqual(sink.io_errors, 1)

    def test_subprocess_setsid_process_substitution_lifecycle(self) -> None:
        """Verify start-service.sh pattern: setsid ... > >(log_sink.py) preserves real PID and flushes cleanly."""
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "backend.log"
            script = f"""
set -euo pipefail
setsid bash -c 'echo "hello-from-child-$$"; sleep 30' \
  > >("{sys.executable}" "{LOG_SINK_PATH}" --path "{log_path}" \
      --max-bytes 1048576 --backups 1 --min-free-bytes 0) 2>&1 &
backend=$!
sleep 0.3
kill -0 "$backend"
kill -TERM -- "-$backend" 2>/dev/null || kill -TERM "$backend"
wait "$backend" 2>/dev/null || true
sleep 0.3
"""
            res = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=10)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue(log_path.is_file())
            self.assertIn("hello-from-child-", log_path.read_text(encoding="utf-8"))


class TestIncrementalLogMirror(unittest.TestCase):
    def test_incremental_append_and_rotation_handoff(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "local"
            dst = Path(td) / "cpfs"
            src.mkdir()
            sink = log_sink_mod.RotatingLogSink(src / "trace.jsonl", max_bytes=80, backups=2, min_free_bytes=0)
            mirror = log_mirror_mod.IncrementalLogMirror(src, dst, ["trace.jsonl"], max_dst_bytes=1024 * 1024)

            expected = bytearray()
            for i in range(10):
                chunk = f"rec-{i:02d}-{'z' * 20}\n".encode()
                expected.extend(chunk)
                sink.write(chunk)
                if i in (1, 4, 7, 9):
                    mirror.sync_once()
            sink.close()
            mirror.sync_once()

            mirrored = (dst / "trace.jsonl").read_bytes()
            self.assertEqual(mirrored, bytes(expected))

    def test_cpfs_error_does_not_crash_and_recovers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "local"
            dst = Path(td) / "cpfs"
            src.mkdir()
            (src / "web.log").write_bytes(b"line1\n")
            mirror = log_mirror_mod.IncrementalLogMirror(src, dst, ["web.log"])

            with mock.patch.object(mirror, "_append_range", side_effect=OSError(errno.EIO, "CPFS timeout")):
                copied = mirror.sync_once()
            self.assertEqual(copied, 0)
            # Cursor was not advanced on failure, so next healthy cycle copies line1 cleanly.
            copied2 = mirror.sync_once()
            self.assertEqual(copied2, 6)
            self.assertEqual((dst / "web.log").read_bytes(), b"line1\n")

    def test_serve_shell_syntax(self) -> None:
        res = subprocess.run(["bash", "-n", str(SERVE_PATH)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main()
