# SPDX-License-Identifier: Apache-2.0
"""Tests for 576x768 / 768x576 portrait passthrough, nearest-bucket scaling, and preset orientation."""

from __future__ import annotations

import asyncio
import base64
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

WEB_DIR = Path(__file__).resolve().parents[1] / "web"
DUO_MODELS_DIR = Path(__file__).resolve().parents[3] / "vllm_omni/model_executor/models/duo"
for _p in (WEB_DIR, DUO_MODELS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import persona  # noqa: E402
from display_geometry import OUTPUT_SIZES, nearest_orientation, normalize_portrait_image  # noqa: E402


def _make_colored_image(size: tuple[int, int], color: tuple[int, int, int] = (80, 140, 200)) -> Image.Image:
    return Image.new("RGB", size, color)


def _make_checker_image(size: tuple[int, int]) -> Image.Image:
    w, h = size
    xs = np.arange(w)[None, :]
    ys = np.arange(h)[:, None]
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[..., 0] = (xs * 3 + ys) % 251 + 4
    arr[..., 1] = (xs + ys * 5) % 251 + 4
    arr[..., 2] = (xs * 7 + ys * 3) % 251 + 4
    return Image.fromarray(arr, mode="RGB")


class TestPortraitGeometry(unittest.TestCase):
    def test_exact_portrait_and_landscape_passthrough_without_resampling(self):
        for expected_orient, size in OUTPUT_SIZES.items():
            src = _make_checker_image(size)
            out, orient = normalize_portrait_image(src)
            self.assertEqual(orient, expected_orient)
            self.assertEqual(out.size, size)
            np.testing.assert_array_equal(np.asarray(out), np.asarray(src))

    def test_nearest_bucket_scaling_without_black_bars(self):
        cases = [
            ((1364, 1023), "landscape", (768, 576)),
            ((1920, 1080), "landscape", (768, 576)),
            ((1104, 1472), "portrait", (576, 768)),
            ((1024, 1536), "portrait", (576, 768)),
            ((800, 800), "portrait", (576, 768)),
        ]
        for size, exp_orient, exp_size in cases:
            with self.subTest(size=size):
                src = _make_colored_image(size, (120, 160, 200))
                out, orient = normalize_portrait_image(src)
                self.assertEqual(orient, exp_orient)
                self.assertEqual(out.size, exp_size)
                arr = np.asarray(out)
                # Ensure no black letterbox/pillarbox borders were introduced.
                self.assertGreater(int(arr[0, :, :].mean()), 100)
                self.assertGreater(int(arr[-1, :, :].mean()), 100)
                self.assertGreater(int(arr[:, 0, :].mean()), 100)
                self.assertGreater(int(arr[:, -1, :].mean()), 100)

    def test_exif_rotated_image_picks_visual_orientation(self):
        # Raw stored 768x576 with EXIF orientation 6 (90 deg CW) is visually 576x768 portrait.
        src = _make_colored_image((768, 576), (90, 150, 210))
        exif = Image.Exif()
        exif[274] = 6
        buf = io.BytesIO()
        src.save(buf, format="JPEG", exif=exif.tobytes())
        buf.seek(0)
        with Image.open(buf) as loaded:
            out, orient = normalize_portrait_image(loaded)
        self.assertEqual(orient, "portrait")
        self.assertEqual(out.size, (576, 768))

    def test_nearest_orientation_validation(self):
        self.assertEqual(nearest_orientation(768, 576), "landscape")
        self.assertEqual(nearest_orientation(576, 768), "portrait")
        self.assertEqual(nearest_orientation(576, 576), "portrait")
        with self.assertRaises(ValueError):
            nearest_orientation(0, 576)

    def test_scan_presets_exposes_orientation_and_prepare_respects_it(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hot = root / "hot"
            sessions = root / "sessions"
            cache = root / "cache"
            model_root = root / "model"
            (model_root / "FL2VA/video_vae/source").mkdir(parents=True)
            (model_root / "FL2VA/video_vae/source/model.safetensors").write_bytes(b"weights")
            (model_root / "FL2VA/video_vae/config.json").write_text("{}")
            sessions.mkdir()
            cache.mkdir()

            land_dir = hot / "Character 104"
            land_dir.mkdir(parents=True)
            _make_colored_image((768, 576), (110, 150, 190)).save(land_dir / "portrait.png")
            (land_dir / "prompt.txt").write_text("测试横屏角色", encoding="utf-8")

            port_dir = hot / "Character 001"
            port_dir.mkdir(parents=True)
            _make_colored_image((576, 768), (110, 150, 190)).save(port_dir / "portrait.png")
            (port_dir / "prompt.txt").write_text("测试竖屏角色", encoding="utf-8")

            async def fake_encode(folder: Path):
                (folder / "reference.pt").write_bytes(b"latent")

            env = {
                "DUO_HOT_PERSONAS_DIR": str(hot),
                "DUO_PORTRAIT_CACHE_DIR": str(cache),
                "DUO_MODEL_ROOT": str(model_root),
            }
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(persona, "SESSIONS", sessions),
                mock.patch.object(persona, "encode_portrait", side_effect=fake_encode),
            ):
                presets = persona.load_presets()
                self.assertEqual(presets["Character 104"]["orientation"], "landscape")
                self.assertEqual(presets["Character 001"]["orientation"], "portrait")

                # Omitting orientation auto-selects landscape for Character 104 (768x576, no black bars).
                folder_land = asyncio.run(
                    persona.prepare(
                        {
                            "preset": "Character 104",
                            "prompt_mode": "system",
                            "system_prompt": presets["Character 104"]["prompt_input"],
                        }
                    )
                )
                with Image.open(folder_land / "portrait.jpg") as saved:
                    self.assertEqual(saved.size, (768, 576))

                # Custom landscape upload with orientation="auto" auto-scales 1364x1023 -> 768x576.
                up_buf = io.BytesIO()
                _make_colored_image((1364, 1023), (130, 170, 210)).save(up_buf, format="PNG")
                folder_up = asyncio.run(
                    persona.prepare(
                        {
                            "preset": "Character 001",
                            "orientation": "auto",
                            "image": base64.b64encode(up_buf.getvalue()).decode("ascii"),
                            "prompt_mode": "system",
                            "system_prompt": presets["Character 001"]["prompt_input"],
                        }
                    )
                )
                with Image.open(folder_up / "portrait.jpg") as saved:
                    self.assertEqual(saved.size, (768, 576))


if __name__ == "__main__":
    unittest.main()
