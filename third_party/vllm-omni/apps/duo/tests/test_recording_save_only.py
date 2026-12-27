# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Verify that Duo call recordings are archived ONLY when decision == 'save'."""

import base64
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

WEB_DIR = Path(__file__).resolve().parents[1] / "web"
if str(WEB_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_DIR))

from recording import FRAMES, Recordings  # noqa: E402


def _make_jpeg_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "blue").save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _feed_one_block(job) -> None:
    jpg = _make_jpeg_b64()
    pcm = base64.b64encode(np.zeros(11333, dtype="<f4").tobytes()).decode("ascii")
    job.put(
        "input",
        {"type": "input_audio_buffer.append", "video_frames": [jpg] * FRAMES, "audio": pcm},
        1024,
    )
    job.put("input", {"type": "input_audio_buffer.commit"}, 0)


class RecordingSaveOnlyTest(unittest.TestCase):
    def test_undecided_call_is_dropped_and_hidden(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = Recordings(root / "runtime", root / "archive")
            job = mgr.create()
            _feed_one_block(job)
            # In-progress undecided call must not appear in replay list or status endpoint.
            self.assertEqual(mgr.list(), [])
            with self.assertRaises(KeyError):
                mgr.status(job.id)

            # End call without sending any decision (e.g., tab close / network drop / classic page).
            job.finish()
            job.thread.join(timeout=10)
            self.assertFalse(job.thread.is_alive())
            self.assertFalse((mgr.spool / job.id).exists())
            self.assertFalse((mgr.archive / job.id).exists())
            self.assertEqual(mgr.list(), [])

    def test_discard_call_is_dropped(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = Recordings(root / "runtime", root / "archive")
            job = mgr.create()
            _feed_one_block(job)
            self.assertTrue(job.decide("discard"))
            job.finish()
            job.thread.join(timeout=10)
            self.assertFalse((mgr.spool / job.id).exists())
            self.assertFalse((mgr.archive / job.id).exists())
            self.assertEqual(mgr.list(), [])

    def test_explicit_save_archives_and_lists(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = Recordings(root / "runtime", root / "archive")
            job = mgr.create()
            _feed_one_block(job)
            self.assertTrue(job.decide("save"))
            self.assertEqual(mgr.status(job.id)["decision"], "save")
            job.finish()
            job.thread.join(timeout=15)
            self.assertTrue((mgr.archive / job.id / "input.mp4").is_file())
            self.assertTrue((mgr.archive / job.id / "recording.json").is_file())
            listed = mgr.list()
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["id"], job.id)
            self.assertEqual(listed[0]["status"], "done")

    def test_crash_recovery_only_keeps_explicit_save(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spool = root / "runtime" / "recording-spool"
            spool.mkdir(parents=True)
            # 1) Undecided crashed spool -> must be deleted on startup.
            undecided_id = "11111111111111111111111111111111"
            u_dir = spool / undecided_id
            (u_dir / "input").mkdir(parents=True)
            (u_dir / "recording.json").write_text(json.dumps({"id": undecided_id, "status": "recording"}))

            # 2) Discarded crashed spool -> must be deleted on startup.
            discard_id = "22222222222222222222222222222222"
            d_dir = spool / discard_id
            (d_dir / "input").mkdir(parents=True)
            (d_dir / "decision").write_text("discard")
            (d_dir / "recording.json").write_text(json.dumps({"id": discard_id, "status": "recording"}))

            # 3) Explicitly saved crashed spool -> kept and recovered.
            saved_id = "33333333333333333333333333333333"
            s_dir = spool / saved_id
            (s_dir / "input" / "0").mkdir(parents=True)
            (s_dir / "output").mkdir(parents=True)
            Image.new("RGB", (32, 32), "green").save(s_dir / "input" / "0" / "0000.jpg")
            (s_dir / "input" / "0.done").touch()
            (s_dir / "decision").write_text("save")
            (s_dir / "recording.json").write_text(
                json.dumps({"id": saved_id, "status": "recording", "decision": "save", "created_at": 1.0})
            )

            mgr = Recordings(root / "runtime", root / "archive")
            self.assertFalse(u_dir.exists())
            self.assertFalse(d_dir.exists())
            self.assertIn(saved_id, mgr.jobs)
            mgr.jobs[saved_id].thread.join(timeout=15)
            self.assertTrue((mgr.archive / saved_id / "input.mp4").is_file())
            self.assertEqual([item["id"] for item in mgr.list()], [saved_id])


if __name__ == "__main__":
    unittest.main()
