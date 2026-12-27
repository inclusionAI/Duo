# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Verify backend pip.mp4 compositing, archival, path resolution, and route exposure."""

import base64
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
from PIL import Image

WEB_DIR = Path(__file__).resolve().parents[1] / "web"
if str(WEB_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_DIR))

from recording import FRAMES, Movie, Recordings, _detect_content_box, package  # noqa: E402


def _jpeg_b64(size, color) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _pillarboxed_jpeg_b64(size, bar_width, color) -> str:
    width, height = size
    img = Image.new("RGB", (width, height), (0, 0, 0))
    inner = Image.new("RGB", (width - bar_width * 2, height), color)
    img.paste(inner, (bar_width, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _feed_call_chunk(job, chunk_index, user_jpg, role_jpg, in_pcm, out_pcm):
    job.put(
        "input",
        {"type": "input_audio_buffer.append", "video_frames": [user_jpg] * FRAMES, "audio": in_pcm},
        1024,
    )
    job.put("input", {"type": "input_audio_buffer.commit"}, 0)
    output_event = {
        "type": "response.output_audio.delta",
        "delta": out_pcm,
        "video": {
            "chunk_index": chunk_index,
            "action": "speak",
            "frame_start": chunk_index * FRAMES,
            "frame_stop": (chunk_index + 1) * FRAMES,
            "audio_start_sample": chunk_index * 22667,
            "audio_stop_sample": (chunk_index + 1) * 22667,
            "frames": [{"data": role_jpg} for _ in range(FRAMES)],
            "timings": {},
        },
    }
    job.put("output", json.dumps(output_event), 4096)


class RecordingPipTest(unittest.TestCase):
    def test_saved_call_archives_pip_mp4_with_proportional_overlay_and_stereo_audio(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = Recordings(root / "runtime", root / "archive")
            job = mgr.create()

            # User input: 4:3 red camera; assistant output: 3:4 blue portrait.
            user_jpg = _jpeg_b64((320, 240), (220, 30, 30))
            role_jpg = _jpeg_b64((576, 768), (20, 60, 210))
            in_pcm = base64.b64encode(np.full(11333, 0.2, dtype="<f4").tobytes()).decode("ascii")
            out_pcm = base64.b64encode(np.full((22667, 2), 4000, dtype="<i2").tobytes()).decode("ascii")

            job.put(
                "input",
                {"type": "input_audio_buffer.append", "video_frames": [user_jpg] * FRAMES, "audio": in_pcm},
                1024,
            )
            job.put("input", {"type": "input_audio_buffer.commit"}, 0)
            output_event = {
                "type": "response.output_audio.delta",
                "delta": out_pcm,
                "video": {
                    "chunk_index": 0,
                    "action": "speak",
                    "frame_start": 0,
                    "frame_stop": FRAMES,
                    "audio_start_sample": 0,
                    "audio_stop_sample": 22667,
                    "frames": [{"data": role_jpg} for _ in range(FRAMES)],
                    "timings": {},
                },
            }
            job.put("output", json.dumps(output_event), 4096)

            self.assertTrue(job.decide("save"))
            job.finish()
            job.thread.join(timeout=20)
            self.assertFalse(job.thread.is_alive())

            pip_path = mgr.path(job.id, "pip")
            comp_path = mgr.path(job.id, "comparison")
            self.assertTrue(pip_path.is_file())
            # Spool copy cleaned up after archiving.
            self.assertFalse((mgr.spool / job.id / "pip.mp4").exists())

            with av.open(str(pip_path)) as pip_ctr:
                pip_frames = [f.to_image() for f in pip_ctr.decode(video=0)]
                self.assertEqual(len(pip_frames), 2 * FRAMES)
                self.assertEqual(pip_frames[0].size, (576, 768))

                # The two sources occupy adjacent blocks.
                tl = pip_frames[-1].getpixel((40, 40))
                br = pip_frames[0].getpixel((576 - 80, 768 - 60))
                self.assertGreater(tl[2], tl[0] + 100, f"expected blue assistant bg, got {tl}")
                self.assertGreater(br[0], br[2] + 100, f"expected red user PiP overlay, got {br}")

            with av.open(str(pip_path)) as pip_audio_ctr, av.open(str(comp_path)) as comp_ctr:
                pip_audio = np.concatenate([f.to_ndarray() for f in pip_audio_ctr.decode(audio=0)], axis=1)
                comp_audio = np.concatenate([f.to_ndarray() for f in comp_ctr.decode(audio=0)], axis=1)
                self.assertEqual(pip_audio.shape, comp_audio.shape)
                self.assertEqual(pip_audio.shape[0], 2)

    def test_pip_respects_pillarboxed_content_box_and_keeps_black_bars_clean(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = Recordings(root / "runtime", root / "archive")
            job = mgr.create()

            # Simulate Case 037 (2:3 character in 576x768 frame with 32px black bars: x=[32..544]).
            user_jpg = _jpeg_b64((320, 240), (220, 30, 30))
            role_jpg = _pillarboxed_jpeg_b64((576, 768), 32, (20, 60, 210))
            in_pcm = base64.b64encode(np.full(11333, 0.15, dtype="<f4").tobytes()).decode("ascii")
            out_pcm = base64.b64encode(np.full((22667, 2), 3000, dtype="<i2").tobytes()).decode("ascii")

            for chunk_idx in range(2):
                _feed_call_chunk(job, chunk_idx, user_jpg, role_jpg, in_pcm, out_pcm)

            self.assertTrue(job.decide("save"))
            job.finish()
            job.thread.join(timeout=20)
            self.assertFalse(job.thread.is_alive())

            rec = json.loads((mgr.archive / job.id / "recording.json").read_text())
            self.assertEqual(rec["status"], "done")
            self.assertEqual(rec["encoding_done_blocks"], 2)
            self.assertEqual(rec["encoding_total_blocks"], 2)

            pip_path = mgr.path(job.id, "pip")
            with av.open(str(pip_path)) as pip_ctr:
                pip_frames = [f.to_image() for f in pip_ctr.decode(video=0)]
                self.assertEqual(len(pip_frames), 3 * FRAMES)
                self.assertEqual(pip_frames[0].size, (576, 768))

                for i, frame in enumerate(pip_frames[::FRAMES]):
                    # Right & left 32px black bars must stay black (PiP must not bleed into black bars).
                    right_bar = frame.getpixel((555, 700))
                    left_bar = frame.getpixel((16, 700))
                    self.assertLess(max(right_bar), 16, f"expected pure black right bar, got {right_bar}")
                    self.assertLess(max(left_bar), 16, f"expected pure black left bar, got {left_bar}")

                    # The same content box applies before and after the first real role frame.
                    pip_inner = frame.getpixel((480, 700))
                    content_tl = frame.getpixel((64, 40))
                    if i == 2:
                        self.assertLess(max(pip_inner), 16)
                    else:
                        self.assertGreater(pip_inner[0], pip_inner[2] + 100)
                    if i == 0:
                        self.assertLess(max(content_tl), 16)
                    else:
                        self.assertGreater(content_tl[2], content_tl[0] + 100)

    def test_pip_all_black_assistant_frames_falls_back_to_full_frame(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = Recordings(root / "runtime", root / "archive")
            job = mgr.create()

            user_jpg = _jpeg_b64((320, 240), (220, 30, 30))
            black_role_jpg = _jpeg_b64((576, 768), (0, 0, 0))
            in_pcm = base64.b64encode(np.full(11333, 0.1, dtype="<f4").tobytes()).decode("ascii")
            out_pcm = base64.b64encode(np.full((22667, 2), 2000, dtype="<i2").tobytes()).decode("ascii")

            _feed_call_chunk(job, 0, user_jpg, black_role_jpg, in_pcm, out_pcm)
            self.assertTrue(job.decide("save"))
            job.finish()
            job.thread.join(timeout=20)
            self.assertFalse(job.thread.is_alive())

            pip_path = mgr.path(job.id, "pip")
            with av.open(str(pip_path)) as pip_ctr:
                pip_frames = [f.to_image() for f in pip_ctr.decode(video=0)]
                self.assertEqual(len(pip_frames), 2 * FRAMES)
                self.assertEqual(pip_frames[0].size, (576, 768))

                tl = pip_frames[-1].getpixel((40, 40))
                br = pip_frames[0].getpixel((576 - 80, 768 - 60))
                self.assertLess(max(tl), 16, f"expected black assistant bg, got {tl}")
                self.assertGreater(br[0], br[2] + 100, f"expected red PiP in full-frame fallback, got {br}")

    def test_detect_content_box_variants(self):
        # 1) Pillarboxed 32px black bars
        pillar = Image.new("RGB", (576, 768), (0, 0, 0))
        pillar.paste(Image.new("RGB", (512, 768), (40, 80, 120)), (32, 0))
        self.assertEqual(_detect_content_box([pillar] * FRAMES), (32, 0, 544, 768))

        # 2) Letterboxed 64px top/bottom bars
        letter = Image.new("RGB", (576, 768), (0, 0, 0))
        letter.paste(Image.new("RGB", (576, 640), (40, 80, 120)), (0, 64))
        self.assertEqual(_detect_content_box([letter] * FRAMES), (0, 64, 576, 704))

        # 3) Tiny bright speck (< 40% width/height) falls back to full frame
        speck = Image.new("RGB", (576, 768), (0, 0, 0))
        speck.paste(Image.new("RGB", (50, 50), (200, 200, 200)), (200, 200))
        self.assertEqual(_detect_content_box([speck] * FRAMES), (0, 0, 576, 768))

        # 4) Dark first frame + bright middle frame still detects full content box via representative max
        dark = Image.new("RGB", (576, 768), (0, 0, 0))
        frames = [dark] * FRAMES
        frames[FRAMES // 2] = pillar
        self.assertEqual(_detect_content_box(frames), (32, 0, 544, 768))

    def test_package_progress_and_worker_error_propagates_without_deadlock(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            (folder / "input").mkdir()
            (folder / "output").mkdir()
            user_bytes = base64.b64decode(_jpeg_b64((64, 64), (200, 20, 20)))
            role_jpg = _jpeg_b64((64, 64), (20, 80, 200))
            in_pcm = np.zeros(11333, dtype="<f4").tobytes()
            out_pcm = base64.b64encode(np.zeros((22667, 2), dtype="<i2").tobytes()).decode("ascii")

            num_chunks = 8
            for n in range(num_chunks):
                block = folder / "input" / str(n)
                block.mkdir()
                for f in range(FRAMES):
                    (block / f"{f:04d}.jpg").write_bytes(user_bytes)
                (block / "audio.f32").write_bytes(in_pcm)
                (folder / "input" / f"{n}.done").touch()
                ev = {
                    "type": "response.output_audio.delta",
                    "delta": out_pcm,
                    "video": {
                        "chunk_index": n,
                        "action": "speak",
                        "frame_start": n * FRAMES,
                        "frame_stop": (n + 1) * FRAMES,
                        "audio_start_sample": n * 22667,
                        "audio_stop_sample": (n + 1) * 22667,
                        "frames": [{"data": role_jpg} for _ in range(FRAMES)],
                        "timings": {},
                    },
                }
                (folder / "output" / f"{n}.json").write_text(json.dumps(ev))

            # 1) Normal run invokes on_progress monotonically from 0 to num_chunks.
            progress_events = []
            counts = package(folder, on_progress=lambda done, total: progress_events.append((done, total)))
            self.assertEqual(counts, (num_chunks, num_chunks))
            self.assertEqual(progress_events[0], (0, num_chunks))
            self.assertEqual(progress_events[-1], (num_chunks, num_chunks))
            self.assertEqual([done for done, _ in progress_events], list(range(num_chunks + 1)))

            # 2) Worker error during multi-chunk encoding cleanly aborts without deadlock or partial promotion.
            for name in ("input.mp4", "output.mp4", "comparison.mp4", "pip.mp4", "chunks.jsonl"):
                (folder / name).unlink(missing_ok=True)
            orig_append = Movie.append
            pip_calls = 0

            def failing_append(self_movie, images, samples):
                nonlocal pip_calls
                if str(self_movie.out.name).endswith("pip.partial.mp4"):
                    pip_calls += 1
                    if pip_calls == 2:
                        raise RuntimeError("injected pip encode failure")
                return orig_append(self_movie, images, samples)

            with patch.object(Movie, "append", failing_append):
                with self.assertRaisesRegex(RuntimeError, "injected pip encode failure"):
                    package(folder)

            self.assertFalse((folder / "pip.mp4").exists())
            self.assertFalse((folder / "output.mp4").exists())
            live_encoders = [t for t in threading.enumerate() if t.name.startswith("duo-encode-") and t.is_alive()]
            self.assertEqual(live_encoders, [])


if __name__ == "__main__":
    unittest.main()
