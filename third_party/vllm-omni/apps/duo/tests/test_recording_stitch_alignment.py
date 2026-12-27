# SPDX-License-Identifier: Apache-2.0
"""Check both the exact encoder clock and the decoded media for each block."""

import base64
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
from PIL import Image

WEB = Path(__file__).resolve().parents[1] / "web"
if str(WEB) not in sys.path:
    sys.path.insert(0, str(WEB))

from recording import FPS, FRAMES, RATE, Movie, package  # noqa: E402

USERS = [(220, 35, 35), (45, 190, 40), (220, 170, 20)]
ROLES = [(25, 50, 200), (170, 30, 180), (30, 210, 200)]
BLACK = (0, 0, 0)


def jpeg(size, color):
    data = io.BytesIO()
    Image.new("RGB", size, color).save(data, format="JPEG", quality=95)
    return data.getvalue()


def boundary(t, rate=RATE):
    return (t * FRAMES * rate + FPS - 1) // FPS


def tone(t, rate, amplitude):
    samples = np.arange(boundary(t, rate), boundary(t + 1, rate))
    return amplitude * np.sin(2 * np.pi * 400 * samples / rate)


def make_blocks(root, n, m):
    (root / "output").mkdir()
    for t in range(n):
        block = root / "input" / str(t)
        block.mkdir(parents=True)
        photo = jpeg((160, 120), USERS[t])
        for f in range(FRAMES):
            (block / f"{f:04d}.jpg").write_bytes(photo)
        tone(t, 16000, 0.1 * (t + 1)).astype("<f4").tofile(block / "audio.f32")
        (block / "meta.json").write_text(json.dumps({"chunk_index": t}))
        block.with_suffix(".done").touch()
    for t in range(m):
        photo = base64.b64encode(jpeg((192, 256), ROLES[t])).decode()
        pcm = (tone(t, RATE, 0.15 * (t + 1)) * 32768).astype("<i2")
        event = {
            "video": {"chunk_index": t, "frames": [{"data": photo}] * FRAMES},
            "delta": base64.b64encode(np.repeat(pcm, 2).tobytes()).decode(),
        }
        (root / "output" / f"{t}.json").write_text(json.dumps(event))


class StitchAlignmentTest(unittest.TestCase):
    def test_stitch_alignment(self):
        for n, m in [(3, 3), (3, 1), (1, 3), (0, 1), (1, 0)]:
            with self.subTest(n=n, m=m), tempfile.TemporaryDirectory() as td:
                self.check_tracks(Path(td), n, m)

    def check_tracks(self, root, n, m):
        make_blocks(root, n, m)
        sizes = {}
        append = Movie.append

        def capture(movie, images, samples):
            name = Path(movie.out.name).name.split(".")[0]
            sizes.setdefault(name, []).append(len(samples))
            return append(movie, images, samples)

        with patch.object(Movie, "append", capture):
            self.assertEqual(package(root), (n, m))
        chunks = [json.loads(line) for line in (root / "chunks.jsonl").read_text().splitlines()]
        self.assertEqual([c["chunk_index"] for c in chunks], list(range(max(n, m))))
        for t, chunk in enumerate(chunks):
            self.assertEqual(chunk["input"]["meta"], {"chunk_index": t} if t < n else None)
            if t < m:
                self.assertEqual(chunk["output"]["video"]["chunk_index"], t)
                self.assertEqual(chunk["output"]["pcm_samples_per_ch"], boundary(t + 1) - boundary(t))
            else:
                self.assertIsNone(chunk["output"])

        stitched = max(n, m + 1) if m else 0
        for name, blocks in [("input", n), ("output", m), ("comparison", stitched), ("pip", stitched)]:
            path = root / f"{name}.mp4"
            if not blocks:
                self.assertFalse(path.exists())
                continue
            self.assertEqual(sizes[name], [boundary(t + 1) - boundary(t) for t in range(blocks)])
            with av.open(str(path)) as movie:
                frames = [frame.to_image() for frame in movie.decode(video=0)]
            self.assertEqual(len(frames), blocks * FRAMES)
            with av.open(str(path)) as movie:
                audio = np.concatenate([frame.to_ndarray() for frame in movie.decode(audio=0)], axis=1)
            self.assertEqual(audio.shape[0], 2)
            self.assertGreaterEqual(audio.shape[1], boundary(blocks))
            self.assertLess(audio.shape[1] - boundary(blocks), 1024)
            for t in range(blocks):
                if name == "input":
                    pixels = {(80, 60): USERS[t]}
                    amps = [0.1 * (t + 1)] * 2
                elif name == "output":
                    pixels = {(96, 128): ROLES[t]}
                    amps = [0.15 * (t + 1)] * 2
                else:
                    user = USERS[t] if t < n else BLACK
                    role = ROLES[t - 1] if 1 <= t <= m else BLACK
                    if name == "comparison":
                        pixels = {(96, 128): user, (288, 128): role}
                    else:
                        pixels = {(154, 223): user, (96, 128): role}
                    amps = [0.1 * (t + 1) if t < n else 0, 0.15 * t if t <= m else 0]
                for image in frames[t * FRAMES : (t + 1) * FRAMES]:
                    for pos, color in pixels.items():
                        np.testing.assert_allclose(image.getpixel(pos), color, atol=10)
                # Leave one AAC frame at each transition for codec overlap.
                segment = audio[:, boundary(t) + 1024 : boundary(t + 1) - 1024]
                amplitude = np.sqrt(2 * np.mean(segment**2, axis=1))
                np.testing.assert_allclose(amplitude, amps, atol=0.012, err_msg=f"{name} block {t}")
