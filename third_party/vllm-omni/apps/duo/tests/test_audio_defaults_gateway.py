# SPDX-License-Identifier: Apache-2.0
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer

WEB = Path(__file__).resolve().parents[1] / "web"
DEFAULTS = {
    "volume": 1,
    "mirror": True,
    "noiseSuppression": True,
    "echoCancellation": True,
    "autoGainControl": False,
    "speakerMode": "raw",
    "asrPreset": "rb1_w10_tail64",
    "seed": 42,
    "gateEnabled": True,
    "gateDb": -40,
}


class AudioDefaultsTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = root / "settings/audio-defaults.json"
        self.enterContext(
            patch.dict(
                os.environ,
                DUO_RECORDINGS_DIR=str(root / "rec/recordings"),
                DUO_AUDIO_DEFAULTS_PATH=str(self.path),
                DUO_HOT_PERSONAS_DIR=str(root / "hot/roles"),
                DUO_CAM_MODEL="",
                DUO_SAMPLE_DIR="",
                DUO_STUDIO_DIR="",
            )
        )
        with (
            patch.object(sys, "path", [str(WEB), *sys.path]),
            patch("recording.Recordings"),
            patch.dict(sys.modules, persona=ModuleType("persona")),
        ):
            import gateway

            self.gateway = gateway
        gateway.app.cleanup_ctx.clear()  # No model warmup for these HTTP tests.
        self.client = TestClient(TestServer(gateway.app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def test_path_precedence(self):
        path = self.gateway.audio_defaults_path
        self.assertEqual(path(), self.path)
        del os.environ["DUO_AUDIO_DEFAULTS_PATH"]
        self.assertEqual(path(), self.path.parents[1] / "hot/audio-defaults.json")
        del os.environ["DUO_HOT_PERSONAS_DIR"]
        self.assertEqual(path(), self.path.parents[1] / "rec/audio-defaults.json")
        del os.environ["DUO_RECORDINGS_DIR"]
        self.assertEqual(path(), WEB.parent / "audio-defaults.json")

    async def test_round_trip(self):
        response = await self.client.get("/audio-defaults")
        self.assertEqual(await response.json(), DEFAULTS)
        self.assertFalse(self.path.exists())
        for mode, preset, volume, db, seed in (
            ("auto", "rb1_w10", 0, -80, 0),
            ("enroll", "rb2_w20", 1, 0, 42),
            ("raw", "default", 0.45, -35.5, 4294967295),
            ("raw", "w10_rb0", 0.5, -40, 7),
            ("auto", "rb1_w10_tail160", 0.8, -35, 11),
            ("auto", "rb1_w10_tail96", 0.8, -35, 12),
            ("auto", "rb1_w10_tail64", 0.8, -35, 16),
            ("auto", "rb1_w10_tail32", 0.8, -35, 17),
            ("auto", "rb1_w10_tail160_fastopen", 0.8, -35, 13),
            ("auto", "rb1_w10_tail_conf", 0.8, -35, 14),
            ("enroll", "rb2_w10_tail160", 0.8, -35, 15),
        ):
            data = dict(
                DEFAULTS,
                speakerMode=mode,
                asrPreset=preset,
                volume=volume,
                gateDb=db,
                gateEnabled=True,
                mirror=False,
                seed=seed,
            )
            response = await self.client.post("/audio-defaults", json=data)
            for result in (response, await self.client.get("/audio-defaults")):
                self.assertEqual(result.status, 200)
                self.assertEqual(result.headers["Cache-Control"], "no-store")
                self.assertEqual(await result.json(), data)
            self.assertEqual(json.loads(self.path.read_text()), data)

    async def test_legacy_defaults_only_on_disk(self):
        self.path.parent.mkdir()
        for omitted in (("seed",), ("asrPreset",), ("seed", "asrPreset")):
            legacy = dict(DEFAULTS, volume=0.25)
            for key in omitted:
                del legacy[key]
            self.path.write_text(json.dumps(legacy))
            expected = dict(legacy)
            for key in omitted:
                expected[key] = DEFAULTS[key]
            self.assertEqual(await (await self.client.get("/audio-defaults")).json(), expected)
            self.assertEqual((await self.client.post("/audio-defaults", json=legacy)).status, 400)
            self.assertEqual(json.loads(self.path.read_text()), legacy)
        for bad in (dict(DEFAULTS, unknown=True), dict(DEFAULTS, volume=False), {}):
            self.path.write_text(json.dumps(bad))
            self.assertEqual((await self.client.get("/audio-defaults")).status, 500)

    async def test_invalid_does_not_replace_file(self):
        self.path.parent.mkdir()
        self.path.write_text(json.dumps(DEFAULTS))
        invalid = [
            [],
            None,
            {},
            dict(DEFAULTS, deviceId="cam"),
            dict(DEFAULTS, speakerMode="off"),
            dict(DEFAULTS, asrPreset="rb3_w4"),
        ]
        invalid.extend(dict(DEFAULTS, seed=value) for value in [-1, 4294967296, 1.5, 42.0, True, None, "42"])
        invalid.extend(dict(DEFAULTS, **{key: 1}) for key, value in DEFAULTS.items() if isinstance(value, bool))
        for key, values in (("volume", [-0.01, 1.1]), ("gateDb", [-81, 0.01])):
            invalid.extend(dict(DEFAULTS, **{key: value}) for value in [*values, True, None, "0", float("nan")])
        for body in ["{", *map(json.dumps, invalid)]:
            with self.subTest(body=body):
                result = await self.client.post(
                    "/audio-defaults", data=body, headers={"Content-Type": "application/json"}
                )
                self.assertEqual(result.status, 400)
                self.assertEqual(result.headers["Cache-Control"], "no-store")
        self.assertEqual(json.loads(self.path.read_text()), DEFAULTS)

    async def test_failed_replace_preserves_previous_file(self):
        self.path.parent.mkdir()
        self.path.write_text(json.dumps(DEFAULTS))
        with patch("os.replace", side_effect=OSError) as replace:
            response = await self.client.post("/audio-defaults", json=dict(DEFAULTS, mirror=False))
        self.assertEqual(response.status, 500)
        self.assertEqual(Path(replace.call_args.args[0]).parent, self.path.parent)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertEqual(json.loads(self.path.read_text()), DEFAULTS)
