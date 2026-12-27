# SPDX-License-Identifier: Apache-2.0
import asyncio
import fcntl
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

WEB = Path(__file__).resolve().parents[1] / "web"


class PersonaSyncTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.index = root / "index.jsonl"
        self.index.write_text(json.dumps({"id": "test", "image_path": "photo.jpg"}))
        Image.new("RGB", (24, 24), "red").save(root / "photo.jpg")
        self.lock = root / ".sync.lock"
        self.gallery = root / "roles"
        self.state = root / ".sync_state.json"
        self.enterContext(
            patch.dict(
                os.environ,
                DUO_RECORDINGS_DIR=str(root / "recordings"),
                DUO_HOT_PERSONAS_DIR=str(self.gallery),
                DUO_PERSONA_SYNC_SCRIPT="",
                DUO_PERSONA_SYNC_SOURCE=str(self.index),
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
            import sync_personas

            self.assertNotIn("torch", sys.modules)
            self.gateway = gateway
            self.sync = sync_personas
        gateway.app.cleanup_ctx.clear()
        self.client = TestClient(TestServer(gateway.app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def post(self, status):
        response = await asyncio.wait_for(self.client.post("/sync-personas"), 5)
        self.assertEqual(response.status, status)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        return await response.json()

    async def test_daemon_sleep_releases_lock(self):
        args = [
            "sync",
            "--daemon",
            "--source",
            str(self.index),
            "--target",
            str(self.gallery),
            "--lock",
            str(self.lock),
            "--state",
            str(self.state),
        ]

        def sleep(_):
            with self.lock.open("a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            raise StopIteration

        with (
            patch.object(sys, "argv", args),
            patch.object(self.sync.signal, "signal"),
            patch.object(self.sync.time, "sleep", sleep),
            self.assertRaises(StopIteration),
        ):
            self.sync.main()
        self.assertTrue(self.state.is_file())

    async def test_sync_summary(self):
        summary = dict(added=1, updated=0, removed=0, skipped=0, errors=0, total_tracked=1)
        self.assertEqual(await self.post(200), {"status": "ok", "summary": summary})
        self.assertEqual(json.loads(self.state.read_text())["last_summary"], summary)
        self.assertTrue((self.gallery / "test/thumbnail.webp").is_file())
        os.environ["DUO_PERSONA_SYNC_SCRIPT"] = str(WEB / "sync_personas.py")
        self.assertEqual((await self.post(200))["summary"], dict(summary, added=0, skipped=1))

    async def test_file_and_process_contention(self):
        busy = {"status": "busy", "message": "正在同步中"}
        with self.lock.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertEqual(await self.post(409), busy)
        async with self.gateway.persona_sync_lock:
            self.assertEqual(await self.post(409), busy)
        self.assertFalse(self.state.exists())

    async def test_errors(self):
        self.index.write_text("invalid")
        with self.assertLogs(level="ERROR"):
            self.assertEqual((await self.post(500))["status"], "error")
        os.environ["DUO_PERSONA_SYNC_SCRIPT"] = str(self.gallery / "missing.py")
        self.assertIn("脚本", (await self.post(503))["message"])
        del os.environ["DUO_HOT_PERSONAS_DIR"]
        self.assertIn("目录", (await self.post(503))["message"])
