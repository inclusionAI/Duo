# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Verify camera/file input frames preserve natural aspect ratio without forced 320x384 stretch."""

import base64
import io
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

APP_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = APP_DIR.parents[1]
WEB_DIR = APP_DIR / "web"
DUO_MODEL_DIR = REPO_DIR / "vllm_omni" / "model_executor" / "models" / "duo"
for path in (str(WEB_DIR), str(DUO_MODEL_DIR), str(REPO_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

with mock.patch.dict(sys.modules, {"persona": types.ModuleType("persona")}):
    from file_inference import _fit_model_frame  # noqa: E402


def _load_prepare_camera_frames():
    from vllm_omni.model_executor.models.duo.duplex.plugin import DuoDuplexPlugin

    return DuoDuplexPlugin


def _jpeg_b64(width: int, height: int, color=(20, 140, 220)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class CameraFrameResizeTest(unittest.TestCase):
    def test_plugin_preserves_natural_aspect_ratio_by_default(self):
        plugin_cls = _load_prepare_camera_frames()
        frames_4_3 = [_jpeg_b64(320, 240)] * 17
        rgb = plugin_cls._prepare_camera_frames(frames_4_3, 17, None)
        self.assertEqual(rgb.shape, (17, 240, 320, 3))
        self.assertEqual(rgb.dtype, np.uint8)

        frames_16_9 = [_jpeg_b64(320, 180)] * 17
        rgb_wide = plugin_cls._prepare_camera_frames(frames_16_9, 17, None)
        self.assertEqual(rgb_wide.shape, (17, 180, 320, 3))

    def test_plugin_mixed_sizes_in_same_chunk_do_not_crash(self):
        plugin_cls = _load_prepare_camera_frames()
        mixed = [_jpeg_b64(320, 240)] * 5 + [_jpeg_b64(240, 320)] * 12
        rgb = plugin_cls._prepare_camera_frames(mixed, 17, None)
        # Aligns to the chunk's first frame natural size (320x240) instead of failing np.stack.
        self.assertEqual(rgb.shape, (17, 240, 320, 3))

    def test_plugin_explicit_target_size_still_supported(self):
        plugin_cls = _load_prepare_camera_frames()
        frames = [_jpeg_b64(320, 240)] * 17
        rgb = plugin_cls._prepare_camera_frames(frames, 17, None, target_size=(320, 384))
        self.assertEqual(rgb.shape, (17, 384, 320, 3))

    def test_file_inference_fit_model_frame_keeps_aspect_without_black_bars(self):
        # 4:3 frame already inside 320x384 -> exact untouched size, no black bars.
        src_4_3 = Image.new("RGB", (320, 240), (200, 100, 50))
        fitted = _fit_model_frame(src_4_3)
        self.assertEqual(fitted.size, (320, 240))
        self.assertEqual(fitted.getpixel((0, 0)), (200, 100, 50))

        # 16:9 720p -> downscaled proportionally to 320x180, no padding bars.
        src_hd = Image.new("RGB", (1280, 720), (10, 220, 30))
        fitted_hd = _fit_model_frame(src_hd)
        self.assertEqual(fitted_hd.size, (320, 180))
        self.assertEqual(fitted_hd.getpixel((0, 0)), (10, 220, 30))
        self.assertEqual(fitted_hd.getpixel((319, 179)), (10, 220, 30))

        # 3:4 portrait 900x1200 -> downscaled proportionally to 288x384.
        src_portrait = Image.new("RGB", (900, 1200), (120, 80, 240))
        fitted_portrait = _fit_model_frame(src_portrait)
        self.assertEqual(fitted_portrait.size, (288, 384))


if __name__ == "__main__":
    unittest.main()
