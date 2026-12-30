# SPDX-License-Identifier: Apache-2.0
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import yaml
from aiohttp.test_utils import TestClient, TestServer

APP = Path(__file__).resolve().parents[1]


class RuntimeInfoTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "DUO_RELEASE_DIR": str(self.root),
                    "DUO_RECORDINGS_DIR": str(self.root / "recordings"),
                    "DUO_ENGINE_URL": "http://127.0.0.1:1",
                    "DUO_WEB_PORT": "18081",
                    "POD_IP": "10.2.3.4",
                    "SECRET_KEY": "never-share-secret",
                    "API_TOKEN": "never-share-token",
                    "OSS_ACCESS_KEY": "never-share-access",
                },
                clear=True,
            )
        )
        with (
            patch.object(sys, "path", [str(APP / "web"), *sys.path]),
            patch("recording.Recordings"),
            patch.dict(sys.modules, persona=ModuleType("persona")),
        ):
            import gateway

            self.gateway = gateway
        gateway.ROOT = self.root / "web"
        gateway.app.cleanup_ctx.clear()
        self.client = TestClient(TestServer(gateway.app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def info(self):
        response = await self.client.get("/runtime-info")
        self.assertEqual(response.status, 200)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        body = await response.text()
        for forbidden in (
            "adapter_modules",
            "adapter_module_count",
            "never-share",
            "SECRET_KEY",
            "API_TOKEN",
            "OSS_ACCESS_KEY",
            "gpu_memory_utilization",
            "kv_capacity",
            "intent_protocol_manifest",
            "cudagraph_capture_sizes",
            "text_graph_buckets",
            '"raw":',
            '"deploy":',
        ):
            self.assertNotIn(forbidden, body)
        data = await response.json()
        self.assertEqual(set(data), {"service", "intent", "realization", "codec", "asr"})
        return data

    async def test_c2_and_protocol_pixel_budget(self):
        protocol = self.root / "serving.protocol.json"
        protocol.write_text(json.dumps({"training_options": {"video_cache_contract": {"max_pixels": [262144]}}}))
        (self.root / "session.json").write_text(json.dumps({"intent_protocol_manifest": str(protocol)}))
        overrides = {
            "intent_adapter_path": "/step_000016",
            "intent_c2_clock_off": "/c2/adapters-384.pt",
            "duo_tight_prefix_window": False,
        }
        deploy = {"stages": [{"stage_id": 1, "hf_overrides": overrides}]}
        (self.root / "deploy.yaml").write_text(yaml.safe_dump(deploy))
        intent = (await self.info())["intent"]
        self.assertEqual(intent["adapter_path"], "/step_000016")
        self.assertEqual(intent["c2_adapter_path"], "/c2/adapters-384.pt")
        self.assertTrue(intent["c2_clock_off"])
        self.assertFalse(intent["tight_prefix_window"])
        self.assertFalse(intent["extra"]["intent_tight_prefix"])
        self.assertEqual(intent["max_pixels"], 262144)

    async def test_prepared_runtime(self):
        # Populate the same nested layout used by a prepared release.
        session = json.loads((APP / "session.template.json").read_text())
        session.update(
            intent_system_prompt_version="legacy",
            intent_min_speak_tokens=3,
            asr_language_bias=[0.6, 0.35, 0.45],
            latent_stream=True,
            intent_api_token="never-share",
            intent_gpu_memory_utilization=0.3,
            intent_blank_wait_threshold=0,
        )
        (self.root / "session.json").write_text(json.dumps(session))
        deploy = yaml.safe_load((APP / "deploy.template.yaml").read_text())
        a, i, r, c = deploy["stages"]
        a["default_sampling_params"].update(
            frequency_penalty=0,
            repetition_detection={
                "n": 2,
                "secret": "never-share",
                "adapter_modules": ["never-share"],
                "kv_capacity": 0,
            },
        )
        i["default_sampling_params"].update(blind=False)
        i["hf_overrides"]["intent_adapter_path"] = "/path/step_000800"
        r["model_config"]["duo"].update(kv_reset_chunks=5, future_internal="never-share")
        deploy["stages"].reverse()
        (self.root / "deploy.yaml").write_text(yaml.safe_dump(deploy))
        release = dict(
            commit="1234abcd",
            branch="inference/vllm-omni-duo",
            dirty_tracked=[],
            record_id="123456789",
            realization_backbone={"checkpoint_id": "id:step-005000"},
            config="never-share",
        )
        (self.root / "release.json").write_text(json.dumps(release))
        os.environ.update(DUO_RELEASE_NAME="test", DUO_VLLM_VERSION="0.15", DUO_BACKEND_PORT="9091")
        data = await self.info()
        service = data["service"]
        self.assertEqual(service["record_id"], "123456789")
        self.assertEqual(service["commit"], "1234abcd")
        self.assertFalse(service["dirty_tracked"])
        self.assertEqual((service["web_port"], service["backend_port"]), (18081, 9091))
        self.assertEqual((service["release_name"], service["vllm_version"]), ("test", "0.15"))
        self.assertEqual(service["pod_ip"], "10.2.3.4")
        status = await (await self.client.get("/status")).json()
        for key in ("ready", "busy", "speaker_gate", "input_asr", "file_asr"):
            self.assertEqual(status[key], service[key])
        self.assertEqual(data["intent"]["adapter_path"], "/path/step_000800")
        self.assertTrue(data["intent"]["tight_prefix_window"])
        self.assertEqual(
            data["intent"]["extra"],
            {"intent_tight_prefix": True, "intent_min_speak_tokens": 3, "blind": False},
        )
        self.assertEqual(data["intent"]["intent_blank_wait_threshold"], 0)
        self.assertEqual(data["asr"]["extra"], {"frequency_penalty": 0, "repetition_detection": {"n": 2}})
        self.assertEqual(data["asr"]["repetition_penalty"], 1.05)
        self.assertEqual(data["codec"]["width"], 576)
        self.assertEqual(data["codec"]["tensor_parallel_size"], 4)
        self.assertEqual(data["realization"]["checkpoint_id"], "id:step-005000")
        self.assertTrue(data["realization"]["latent_stream"])
        self.assertTrue(data["realization"]["realization_early_codec_dispatch"])
        self.assertEqual(data["realization"]["kv_reset_chunks"], 5)
        os.environ.update(DUO_COMMIT="changed", EXECUTIONRECORD_ID="new")
        session["intent_min_speak_tokens"] = 4
        (self.root / "session.json").write_text(json.dumps(session))
        updated = await self.info()
        self.assertEqual(updated["service"]["commit"], "changed")
        self.assertEqual(updated["service"]["record_id"], "new")
        self.assertEqual(updated["intent"]["extra"]["intent_min_speak_tokens"], 4)

    async def test_missing_and_invalid_files(self):
        del os.environ["POD_IP"]
        with (
            patch.object(self.gateway, "gethostname", return_value="worker.example"),
            patch("socket.gethostbyname", return_value="10.0.3.4") as resolve,
        ):
            data = await self.info()
        resolve.assert_called_once_with("worker.example")
        self.assertEqual(data["service"]["pod_ip"], "10.0.3.4")
        self.assertIsNone(data["intent"]["model"])
        self.assertIsNone(data["service"]["commit"])
        (self.root / "session.json").write_text("{")
        (self.root / "deploy.yaml").write_text("stages: [null, {stage_id: 2, model_config: []}]")
        with (
            patch.object(self.gateway, "gethostname", return_value="local"),
            patch("socket.gethostbyname", side_effect=OSError),
        ):
            data = await self.info()
        self.assertIsNone(data["service"]["pod_ip"])
        self.assertEqual(data["intent"]["extra"], {})
        self.assertIsNone(data["realization"]["rank"])
