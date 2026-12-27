# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Verify lightweight recording diagnostics (chunks.jsonl, events.jsonl, recording.json)."""

import ast
import asyncio
import base64
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

WEB_DIR = Path(__file__).resolve().parents[1] / "web"
DUO_PROMPT_DIR = Path(__file__).resolve().parents[3] / "vllm_omni/model_executor/models/duo"
for _p in (WEB_DIR, DUO_PROMPT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from recording import FRAMES, Recordings, _sanitize_event_value, store_output  # noqa: E402


def _make_jpeg_b64(color="blue") -> str:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_pcm_f32_b64(samples=11333) -> str:
    return base64.b64encode(np.zeros(samples, dtype="<f4").tobytes()).decode("ascii")


def _make_pcm_i16_stereo_b64(samples_per_ch=4533) -> str:
    return base64.b64encode(np.zeros((samples_per_ch, 2), dtype="<i2").tobytes()).decode("ascii")


def _make_output_slices(chunk_index=0, action="speak"):
    """Build 5 contiguous latent slices for one 17-frame output chunk."""
    jpg = _make_jpeg_b64("red")
    slice_frames = [1, 4, 4, 4, 4]
    slice_audio = [1333, 5333, 5333, 5334, 5334]
    packets = []
    frame_cursor = chunk_index * FRAMES
    audio_cursor = chunk_index * sum(slice_audio)
    for latent_index, (n_frames, n_audio) in enumerate(zip(slice_frames, slice_audio)):
        frames = [
            {
                "frame_index": frame_cursor + i,
                "pts_ms": round((frame_cursor + i) * 1000 / 24, 2),
                "data": jpg,
            }
            for i in range(n_frames)
        ]
        pkt = {
            "type": "response.output_audio.delta",
            "response_id": f"resp_{chunk_index}",
            "item_id": f"item_{chunk_index}",
            "audio_duration_ms": 708,
            "audio_duration_is_cumulative": False,
            "delta": _make_pcm_i16_stereo_b64(n_audio),
            "video": {
                "action": action,
                "codec": "jpeg",
                "chunk_index": chunk_index,
                "latent_index": latent_index,
                "latent_count": 5,
                "chunk_complete": latent_index == 4,
                "frame_start": frame_cursor,
                "frame_stop": frame_cursor + n_frames,
                "audio_start_sample": audio_cursor,
                "audio_stop_sample": audio_cursor + n_audio,
                "timings": {
                    "codec": {"slice": latent_index, "ms": 10 + latent_index},
                    "realization_latent": {"slice": latent_index, "ms": 20 + latent_index},
                },
                "frames": frames,
            },
        }
        packets.append(json.dumps(pkt))
        frame_cursor += n_frames
        audio_cursor += n_audio
    return packets


def _feed_input_block(job, speech=True):
    jpg = _make_jpeg_b64("green")
    for i in range(0, FRAMES, 2):
        job.put(
            "input",
            {
                "type": "input_audio_buffer.append",
                "audio": "",
                "is_speech": False,
                "video_frames": [jpg] * min(2, FRAMES - i),
            },
            512,
        )
    if speech:
        job.put(
            "input",
            {
                "type": "input_audio_buffer.append",
                "audio": _make_pcm_f32_b64(11333),
                "is_speech": True,
                "video_frames": [],
            },
            1024,
        )
    else:
        job.put(
            "input",
            {"type": "demo.record_audio", "audio": _make_pcm_f32_b64(11334)},
            1024,
        )
    job.put("input", {"type": "input_audio_buffer.commit", "final": True}, 0)


class RecordingDiagnosticsTest(unittest.TestCase):
    def test_sanitize_event_value_strips_large_fields_preserves_short_text(self):
        payload = {
            "type": "response.output_audio_transcript.delta",
            "delta": "你好，世界",
            "audio": "A" * 5000,
            "nested": {
                "data": "B" * 4097,
                "image": "C" * 8000,
                "keep": "short",
                "video_frames": ["D" * 1000] * 5,
            },
            "raw_bytes": b"12345",
        }
        cleaned = _sanitize_event_value(payload)
        self.assertEqual(cleaned["delta"], "你好，世界")
        self.assertEqual(cleaned["audio"], {"_omitted_len": 5000})
        self.assertEqual(cleaned["nested"]["data"], {"_omitted_len": 4097})
        self.assertEqual(cleaned["nested"]["image"], {"_omitted_len": 8000})
        self.assertEqual(cleaned["nested"]["keep"], "short")
        self.assertEqual(cleaned["nested"]["video_frames"], {"_omitted_len": 5000, "_omitted_count": 5})
        self.assertEqual(cleaned["raw_bytes"], {"_omitted_len": 5})

    def test_store_output_collects_all_slice_timings(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            slices = _make_output_slices(chunk_index=0, action="speak")
            for idx, pkt in enumerate(slices):
                store_output(out_dir, pkt, received_ts=1000.0 + idx)
            merged = json.loads((out_dir / "0.json").read_text())
            video = merged["video"]
            self.assertEqual(len(video["frames"]), FRAMES)
            self.assertIn("slice_timings", video)
            self.assertEqual(len(video["slice_timings"]), 5)
            for idx, entry in enumerate(video["slice_timings"]):
                self.assertEqual(entry["latent_index"], idx)
                self.assertEqual(entry["timings"]["codec"]["slice"], idx)
                self.assertEqual(entry["received_ts"], 1000.0 + idx)
            self.assertEqual(video["slice_timings"][0]["frame_start"], 0)
            self.assertEqual(video["slice_timings"][0]["frame_stop"], 1)
            self.assertEqual(video["slice_timings"][4]["frame_start"], 13)
            self.assertEqual(video["slice_timings"][4]["frame_stop"], 17)

    def test_save_archives_chunks_events_and_enriched_recording_json(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = Recordings(root / "runtime", root / "archive")
            job = mgr.create()
            self.assertEqual(job.queue.maxsize, 512)
            job.set_connection(
                {"speaker": "auto", "latent": "1", "video": "h264", "binary": "1", "credits": "1", "setup": "1"}
            )
            job.describe({"preset": "demo_role", "recording_name": "测试角色"})

            # Session meta + engine events + CAM decisions + client events + large-field event
            job.put(
                "event",
                (
                    "gateway",
                    10.0,
                    100,
                    {
                        "type": "session.meta",
                        "query": {"speaker": "auto", "latent": "1"},
                        "setup": {"preset": "demo_role", "has_custom_image": True, "seed": 42},
                    },
                ),
                128,
            )
            job.put(
                "event",
                ("engine", 10.1, 101, json.dumps({"type": "session.created", "session": {"id": "sess_abc123"}})),
                128,
            )
            job.put(
                "event",
                (
                    "gateway",
                    10.2,
                    102,
                    {"type": "cam.decision", "chunk_index": 0, "allowed": True, "locked": False, "expired": False},
                ),
                64,
            )
            job.put(
                "event",
                (
                    "gateway",
                    10.3,
                    103,
                    {"type": "cam.decision", "chunk_index": 1, "allowed": False, "locked": True, "expired": False},
                ),
                64,
            )
            job.put(
                "event",
                (
                    "engine",
                    10.4,
                    104,
                    json.dumps(
                        {
                            "type": "conversation.item.input_audio_transcription.completed",
                            "transcript": "你好呀",
                            "audio": "X" * 6000,
                        }
                    ),
                ),
                128,
            )
            job.put(
                "event",
                (
                    "engine",
                    10.5,
                    105,
                    json.dumps({"type": "response.output_audio_transcript.delta", "delta": "很高兴见到你"}),
                ),
                128,
            )
            job.put(
                "event",
                ("client", 10.6, 106, {"type": "demo.client_stats", "block": 0, "display_latency_ms": 320}),
                64,
            )
            job.put(
                "event",
                ("client", 10.7, 107, {"type": "demo.reset_media", "reset_generation": 1}),
                64,
            )

            # Chunk 0: speech input + 5-slice output
            _feed_input_block(job, speech=True)
            for pkt in _make_output_slices(chunk_index=0, action="speak"):
                job.put("output", pkt, len(pkt))
            # Chunk 1: record-only input, no output
            _feed_input_block(job, speech=False)

            self.assertTrue(job.decide("save"))
            job.finish()
            job.thread.join(timeout=20)
            self.assertFalse(job.thread.is_alive())

            arch = mgr.archive / job.id
            self.assertTrue((arch / "input.mp4").is_file())
            self.assertTrue((arch / "output.mp4").is_file())
            self.assertTrue((arch / "comparison.mp4").is_file())
            self.assertTrue((arch / "chunks.jsonl").is_file())
            self.assertTrue((arch / "events.jsonl").is_file())

            # Spool copies cleaned after archival
            spool = mgr.spool / job.id
            self.assertFalse((spool / "input").exists())
            self.assertFalse((spool / "output").exists())
            self.assertFalse((spool / "chunks.jsonl").exists())
            self.assertFalse((spool / "events.jsonl").exists())

            # Verify recording.json
            rec = json.loads((arch / "recording.json").read_text())
            self.assertEqual(rec["status"], "done")
            self.assertEqual(rec["backend_session_id"], "sess_abc123")
            self.assertEqual(rec["connection"]["speaker"], "auto")
            self.assertEqual(rec["connection"]["latent"], "1")
            self.assertIsInstance(rec["finished_at"], float)
            self.assertGreaterEqual(rec["finished_at"], rec["created_at"])

            # Verify chunks.jsonl
            chunks = [json.loads(line) for line in (arch / "chunks.jsonl").read_text().splitlines()]
            self.assertEqual(len(chunks), 2)

            c0 = chunks[0]
            self.assertEqual(c0["chunk_index"], 0)
            self.assertTrue(c0["input"]["committed"])
            self.assertEqual(c0["input"]["frame_count"], FRAMES)
            self.assertEqual(c0["input"]["audio_samples_16k"], 11333)
            self.assertTrue(c0["input"]["has_audio_file"])
            self.assertEqual(c0["input"]["meta"]["chunk_index"], 0)
            self.assertEqual(c0["input"]["meta"]["frame_count"], FRAMES)
            self.assertEqual(c0["input"]["meta"]["append_audio_samples_16k"], 11333)
            self.assertEqual(c0["input"]["meta"]["append_audio_bytes"], 11333 * 4)
            self.assertEqual(c0["input"]["meta"]["record_only_audio_bytes"], 0)
            self.assertEqual(c0["input"]["meta"]["is_speech_packets"], 1)
            self.assertEqual(c0["input"]["meta"]["non_speech_packets"], 9)
            self.assertIsInstance(c0["input"]["meta"]["commit_ts"], float)
            self.assertIsInstance(c0["input"]["meta"]["commit_mono_ns"], int)

            out0 = c0["output"]
            self.assertNotIn("delta", out0)
            self.assertEqual(out0["response_id"], "resp_0")
            self.assertEqual(out0["item_id"], "item_0")
            self.assertEqual(out0["audio_duration_ms"], 708)
            self.assertFalse(out0["audio_duration_is_cumulative"])
            self.assertEqual(out0["pcm_samples_per_ch"], 22667)
            self.assertEqual(out0["pcm_bytes"], 22667 * 4)
            self.assertEqual(out0["frame_count"], FRAMES)
            self.assertEqual(out0["video"]["action"], "speak")
            self.assertEqual(out0["video"]["chunk_index"], 0)
            self.assertEqual(out0["video"]["frame_start"], 0)
            self.assertEqual(out0["video"]["frame_stop"], 17)
            self.assertEqual(out0["video"]["codec"], "jpeg")
            self.assertEqual(len(out0["video"]["slice_timings"]), 5)
            self.assertEqual(len(out0["video"]["frames"]), FRAMES)
            for frame_meta in out0["video"]["frames"]:
                self.assertNotIn("data", frame_meta)
                self.assertIn("frame_index", frame_meta)
                self.assertIn("pts_ms", frame_meta)

            c1 = chunks[1]
            self.assertEqual(c1["chunk_index"], 1)
            self.assertTrue(c1["input"]["committed"])
            self.assertEqual(c1["input"]["meta"]["record_only_audio_samples_16k"], 11334)
            self.assertEqual(c1["input"]["meta"]["record_only_audio_bytes"], 11334 * 4)
            self.assertEqual(c1["input"]["meta"]["append_audio_bytes"], 0)
            self.assertIsNone(c1["output"])

            # Verify events.jsonl
            events = [json.loads(line) for line in (arch / "events.jsonl").read_text().splitlines()]
            by_type = {}
            for ev in events:
                by_type.setdefault(ev["type"], []).append(ev)
            self.assertIn("session.meta", by_type)
            self.assertIn("session.created", by_type)
            self.assertEqual(len(by_type["cam.decision"]), 2)
            self.assertEqual([e["event"]["allowed"] for e in by_type["cam.decision"]], [True, False])
            asr = by_type["conversation.item.input_audio_transcription.completed"][0]["event"]
            self.assertEqual(asr["transcript"], "你好呀")
            self.assertEqual(asr["audio"], {"_omitted_len": 6000})
            intent = by_type["response.output_audio_transcript.delta"][0]["event"]
            self.assertEqual(intent["delta"], "很高兴见到你")
            self.assertEqual(by_type["demo.client_stats"][0]["event"]["display_latency_ms"], 320)
            self.assertEqual(by_type["demo.reset_media"][0]["event"]["reset_generation"], 1)

    def test_opt_in_undecided_and_discard_clean_events_and_chunks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = Recordings(root / "runtime", root / "archive")
            for decision in (None, "discard"):
                job = mgr.create()
                job.put("event", ("gateway", 1.0, 10, {"type": "session.meta", "query": {"speaker": "raw"}}), 64)
                _feed_input_block(job, speech=True)
                if decision is not None:
                    self.assertTrue(job.decide(decision))
                job.finish()
                job.thread.join(timeout=10)
                self.assertFalse((mgr.spool / job.id).exists())
                self.assertFalse((mgr.archive / job.id).exists())
            self.assertEqual(mgr.list(), [])

    def test_crash_recovery_with_and_without_meta_and_events(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spool = root / "runtime" / "recording-spool"
            spool.mkdir(parents=True)

            # 1) New-format crashed spool with events.jsonl and input/0/meta.json
            new_id = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            n_dir = spool / new_id
            (n_dir / "input" / "0").mkdir(parents=True)
            (n_dir / "output").mkdir(parents=True)
            Image.new("RGB", (32, 32), "yellow").save(n_dir / "input" / "0" / "0000.jpg")
            (n_dir / "input" / "0" / "meta.json").write_text(
                json.dumps({"chunk_index": 0, "frame_count": 1, "is_speech_packets": 1})
            )
            (n_dir / "input" / "0.done").touch()
            (n_dir / "events.jsonl").write_text(
                json.dumps({"ts": 1.0, "mono_ns": 10, "source": "engine", "type": "session.created", "event": {}})
                + "\n"
            )
            (n_dir / "decision").write_text("save")
            (n_dir / "recording.json").write_text(
                json.dumps({"id": new_id, "status": "recording", "decision": "save", "created_at": 2.0})
            )

            # 2) Legacy crashed spool without meta.json or events.jsonl
            old_id = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
            o_dir = spool / old_id
            (o_dir / "input" / "0").mkdir(parents=True)
            (o_dir / "output").mkdir(parents=True)
            Image.new("RGB", (32, 32), "cyan").save(o_dir / "input" / "0" / "0000.jpg")
            (o_dir / "input" / "0.done").touch()
            (o_dir / "decision").write_text("save")
            (o_dir / "recording.json").write_text(
                json.dumps({"id": old_id, "status": "recording", "decision": "save", "created_at": 1.0})
            )

            mgr = Recordings(root / "runtime", root / "archive")
            for rec_id in (new_id, old_id):
                mgr.jobs[rec_id].thread.join(timeout=15)

            # Verify new-format recovery
            new_arch = mgr.archive / new_id
            self.assertTrue((new_arch / "events.jsonl").is_file())
            self.assertTrue((new_arch / "chunks.jsonl").is_file())
            new_chunks = [json.loads(line) for line in (new_arch / "chunks.jsonl").read_text().splitlines()]
            self.assertEqual(new_chunks[0]["input"]["meta"]["is_speech_packets"], 1)

            # Verify legacy recovery succeeds without meta.json or events.jsonl
            old_arch = mgr.archive / old_id
            self.assertTrue((old_arch / "input.mp4").is_file())
            self.assertTrue((old_arch / "chunks.jsonl").is_file())
            self.assertFalse((old_arch / "events.jsonl").exists())
            old_chunks = [json.loads(line) for line in (old_arch / "chunks.jsonl").read_text().splitlines()]
            self.assertIsNone(old_chunks[0]["input"]["meta"])

    def test_gateway_and_recording_are_torch_free(self):
        forbidden = {"torch", "vllm_omni"}
        for filename in ("recording.py", "gateway.py"):
            tree = ast.parse((WEB_DIR / filename).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden, f"{filename} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, forbidden, f"{filename} imports from {node.module}")
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                f"import sys; sys.path.insert(0, {str(WEB_DIR)!r}); import recording; "
                "assert 'torch' not in sys.modules and 'vllm_omni' not in sys.modules",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


class GatewayEndToEndDiagnosticsTest(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _load_gateway(mod_name, runtime_dir, recordings_dir, engine_port, prepare_fn=None):
        fake_persona = types.ModuleType("persona")

        async def _default_prepare(setup):
            p = runtime_dir / "persona_tmp"
            p.mkdir(exist_ok=True)
            return p

        fake_persona.prepare = prepare_fn or _default_prepare
        fake_persona.load_presets = lambda: {}
        fake_persona.portrait_path = lambda key: None
        env_patch = {
            "DUO_RECORDINGS_DIR": str(recordings_dir),
            "DUO_ENGINE_URL": f"http://127.0.0.1:{engine_port}",
            "DUO_SAMPLE_DIR": "",
            "DUO_CAM_MODEL": "",
            "DUO_STUDIO_DIR": "",
        }
        with patch.dict(os.environ, env_patch, clear=False), patch.dict(sys.modules, {"persona": fake_persona}):
            spec = importlib.util.spec_from_file_location(mod_name, WEB_DIR / "gateway.py")
            gw = importlib.util.module_from_spec(spec)
            with patch("recording.Recordings") as dummy_rec:
                dummy_rec.return_value = Recordings(runtime_dir, recordings_dir)
                spec.loader.exec_module(gw)
        gw.ROOT = runtime_dir / "web"
        gw.ENGINE = f"http://127.0.0.1:{engine_port}"
        gw.warmed_pid = "99999"
        gw.active = False
        gw.recordings = Recordings(runtime_dir, recordings_dir)
        return gw

    async def test_gateway_socket_captures_full_telemetry_on_save(self):
        with tempfile.TemporaryDirectory() as td:
            runtime_dir = Path(td) / "runtime"
            web_dir = runtime_dir / "web"
            web_dir.mkdir(parents=True)
            (web_dir / "preset.json").write_text((WEB_DIR / "preset.json").read_text())
            (runtime_dir / "serve.pid").write_text("99999\n")
            (runtime_dir / "warmup.pid").write_text("99999\n")
            (runtime_dir / "session.json").write_text(json.dumps({"realization_joint_execution": True}))

            # Mock backend duplex engine WS server
            async def mock_engine_ws(request):
                ws = web.WebSocketResponse(max_msg_size=64 << 20)
                await ws.prepare(request)
                await ws.send_json({"type": "session.created", "session": {"id": "eng_session_777"}})
                chunk_idx = 0
                async for msg in ws:
                    data = json.loads(msg.data)
                    typ = data.get("type")
                    if typ == "session.update":
                        await ws.send_json({"type": "session.updated", "session": data.get("session", {})})
                    elif typ == "input_audio_buffer.commit":
                        await ws.send_json(
                            {
                                "type": "conversation.item.input_audio_transcription.completed",
                                "transcript": f"用户说了第{chunk_idx}句",
                            }
                        )
                        await ws.send_json(
                            {"type": "response.output_audio_transcript.delta", "delta": f"回复{chunk_idx}"}
                        )
                        for slice_pkt in _make_output_slices(chunk_index=chunk_idx, action="speak"):
                            await ws.send_str(slice_pkt)
                        await ws.send_json({"type": "response.done", "response": {"id": f"resp_{chunk_idx}"}})
                        chunk_idx += 1
                    elif typ == "session.close":
                        await ws.send_json({"type": "session.closed"})
                        break
                await ws.close()
                return ws

            engine_app = web.Application()
            engine_app.router.add_get("/v1/duplex", mock_engine_ws)
            engine_server = TestServer(engine_app)
            await engine_server.start_server()
            try:
                gw = self._load_gateway(
                    "duo_gateway_under_test", runtime_dir, Path(td) / "recordings", engine_server.port
                )

                # Mock speaker gate: first audio packet allowed=True, second allowed=False
                decisions = iter(
                    [
                        {"allowed": True, "locked": False, "expired": False},
                        {"allowed": False, "locked": True, "expired": False},
                    ]
                )

                class FakeGate:
                    def request(self, cmd, data=None):
                        if cmd == "accept":
                            return next(decisions)
                        return {}

                gw.speaker_models = FakeGate()

                gw_app = web.Application()
                gw_app.router.add_get("/ws", gw.socket)
                gw_app.router.add_put("/recordings/{identity}/decision", gw.recording_decision)

                async with TestClient(TestServer(gw_app)) as client:
                    async with client.ws_connect(
                        "/ws?speaker=auto&latent=1&video=jpeg&binary=0&credits=1&setup=1"
                    ) as ws:
                        notice = await ws.receive_json()
                        self.assertEqual(notice["type"], "demo.recording")
                        rec_id = notice["id"]
                        control = notice["control"]

                        # Send setup with custom image base64
                        await ws.send_json(
                            {
                                "preset": "test_preset",
                                "orientation": "portrait",
                                "prompt_mode": "system",
                                "system_prompt": "你是测试助手",
                                "seed": 123,
                                "recording_name": "端到端测试",
                                "image": "I" * 6000,
                            }
                        )
                        # Receive demo.preparing + session.created + session.updated
                        received_types = []
                        while "session.updated" not in received_types:
                            msg = await ws.receive_json()
                            received_types.append(msg["type"])

                        # Chunk 0: allowed by CAM++
                        jpg = _make_jpeg_b64("green")
                        for i in range(0, FRAMES, 2):
                            await ws.send_json(
                                {
                                    "type": "input_audio_buffer.append",
                                    "audio": "",
                                    "is_speech": False,
                                    "video_frames": [jpg] * min(2, FRAMES - i),
                                }
                            )
                        await ws.send_json(
                            {
                                "type": "input_audio_buffer.append",
                                "audio": _make_pcm_f32_b64(11333),
                                "format": "pcm_f32le",
                                "sample_rate_hz": 16000,
                                "is_speech": True,
                                "video_frames": [],
                            }
                        )
                        await ws.send_json({"type": "input_audio_buffer.commit", "final": True})

                        # Wait for response.done for chunk 0
                        while True:
                            msg = await ws.receive_json()
                            if msg.get("type") == "response.done":
                                break

                        # Client stats + reset_media
                        await ws.send_json({"type": "demo.client_stats", "block": 0, "display_latency_ms": 250})
                        await ws.send_json({"type": "demo.reset_media"})
                        while True:
                            msg = await ws.receive_json()
                            if msg.get("type") == "session.updated":
                                break

                        # Chunk 1: audio rejected by CAM++ (still recorded as cam.decision allowed=False)
                        await ws.send_json(
                            {
                                "type": "input_audio_buffer.append",
                                "audio": _make_pcm_f32_b64(11333),
                                "format": "pcm_f32le",
                                "sample_rate_hz": 16000,
                                "is_speech": True,
                                "video_frames": [],
                            }
                        )
                        while True:
                            cam_msg = await ws.receive_json()
                            if cam_msg.get("type") == "cam.decision":
                                break
                        self.assertFalse(cam_msg["allowed"])

                        # Opt-in save before closing
                        resp = await client.put(
                            f"/recordings/{rec_id}/decision",
                            json={"decision": "save"},
                            headers={"X-Recording-Control": control},
                        )
                        self.assertEqual(resp.status, 200)
                        await ws.send_json({"type": "session.close"})
                        while True:
                            msg = await ws.receive_json()
                            if msg.get("type") == "session.closed":
                                break

                job = gw.recordings.jobs[rec_id]
                await asyncio.to_thread(job.thread.join, 20)
                self.assertFalse(job.thread.is_alive())

                arch = gw.recordings.archive / rec_id
                rec = json.loads((arch / "recording.json").read_text())
                self.assertEqual(rec["status"], "done")
                self.assertEqual(rec["backend_session_id"], "eng_session_777")
                self.assertEqual(rec["connection"]["speaker"], "auto")
                self.assertEqual(rec["connection"]["setup"], "1")
                self.assertIsInstance(rec["finished_at"], float)

                events = [json.loads(line) for line in (arch / "events.jsonl").read_text().splitlines()]
                by_type = {}
                for ev in events:
                    by_type.setdefault(ev["type"], []).append(ev)

                # session.meta has query, stripped setup (no image, has_custom_image=True), preset, session_config
                smeta = by_type["session.meta"][0]["event"]
                self.assertEqual(smeta["query"]["speaker"], "auto")
                self.assertNotIn("image", smeta["setup"])
                self.assertTrue(smeta["setup"]["has_custom_image"])
                self.assertEqual(smeta["setup"]["seed"], 123)
                self.assertEqual(smeta["setup"]["system_prompt"], "你是测试助手")
                self.assertTrue(smeta["preset"]["extra_body"]["duo_latent_stream"])
                self.assertEqual(smeta["session_config"], {"realization_joint_execution": True})

                # CAM decisions: both allowed=True (chunk 0) and allowed=False (chunk 1)
                cams = [e["event"] for e in by_type["cam.decision"]]
                self.assertEqual([(c["chunk_index"], c["allowed"]) for c in cams], [(0, True), (1, False)])

                # ASR, Intent transcript, client_stats, reset_media, session.closed all captured
                self.assertEqual(
                    by_type["conversation.item.input_audio_transcription.completed"][0]["event"]["transcript"],
                    "用户说了第0句",
                )
                self.assertEqual(by_type["response.output_audio_transcript.delta"][0]["event"]["delta"], "回复0")
                self.assertEqual(by_type["demo.client_stats"][0]["event"]["display_latency_ms"], 250)
                self.assertEqual(by_type["demo.reset_media"][0]["event"]["reset_generation"], 1)
                self.assertIn("session.closed", by_type)

                # chunks.jsonl has chunk 0 with 5 slice_timings and no base64 payloads
                chunks = [json.loads(line) for line in (arch / "chunks.jsonl").read_text().splitlines()]
                self.assertEqual(len(chunks), 1)
                self.assertEqual(len(chunks[0]["output"]["video"]["slice_timings"]), 5)
                self.assertNotIn("delta", chunks[0]["output"])
                for frame_meta in chunks[0]["output"]["video"]["frames"]:
                    self.assertNotIn("data", frame_meta)
            finally:
                await engine_server.close()

    async def test_gateway_missing_session_json_and_error_event(self):
        with tempfile.TemporaryDirectory() as td:
            runtime_dir = Path(td) / "runtime"
            web_dir = runtime_dir / "web"
            web_dir.mkdir(parents=True)
            (web_dir / "preset.json").write_text((WEB_DIR / "preset.json").read_text())
            (runtime_dir / "serve.pid").write_text("99999\n")
            (runtime_dir / "warmup.pid").write_text("99999\n")
            # Intentionally no session.json in runtime_dir

            async def mock_engine_ws(request):
                ws = web.WebSocketResponse(max_msg_size=64 << 20)
                await ws.prepare(request)
                await ws.send_json({"type": "session.created", "session_id": "eng_fallback_sid"})
                async for msg in ws:
                    data = json.loads(msg.data)
                    if data.get("type") == "input_audio_buffer.commit":
                        await ws.send_json({"type": "error", "error": {"message": "engine test error"}})
                    elif data.get("type") == "session.close":
                        await ws.send_json({"type": "session.closed"})
                        break
                await ws.close()
                return ws

            engine_app = web.Application()
            engine_app.router.add_get("/v1/duplex", mock_engine_ws)
            engine_server = TestServer(engine_app)
            await engine_server.start_server()
            try:
                gw = self._load_gateway(
                    "duo_gateway_under_test_2", runtime_dir, Path(td) / "recordings", engine_server.port
                )
                gw.speaker_models = None

                gw_app = web.Application()
                gw_app.router.add_get("/ws", gw.socket)
                gw_app.router.add_put("/recordings/{identity}/decision", gw.recording_decision)

                async with TestClient(TestServer(gw_app)) as client:
                    async with client.ws_connect("/ws?speaker=raw") as ws:
                        notice = await ws.receive_json()
                        rec_id, control = notice["id"], notice["control"]
                        while True:
                            msg = await ws.receive_json()
                            if msg.get("type") == "session.created":
                                break
                        await ws.send_json({"type": "input_audio_buffer.commit", "final": True})
                        while True:
                            err_msg = await ws.receive_json()
                            if err_msg.get("type") == "error":
                                break
                        resp = await client.put(
                            f"/recordings/{rec_id}/decision",
                            json={"decision": "save"},
                            headers={"X-Recording-Control": control},
                        )
                        self.assertEqual(resp.status, 200)
                        # Trigger a gateway ValueError via malformed JSON from client
                        await ws.send_str("{bad json")
                        while True:
                            gw_err = await ws.receive_json()
                            if gw_err.get("type") == "error":
                                break

                job = gw.recordings.jobs[rec_id]
                await asyncio.to_thread(job.thread.join, 20)
                arch = gw.recordings.archive / rec_id
                rec = json.loads((arch / "recording.json").read_text())
                self.assertEqual(rec["backend_session_id"], "eng_fallback_sid")

                events = [json.loads(line) for line in (arch / "events.jsonl").read_text().splitlines()]
                smeta = next(ev["event"] for ev in events if ev["type"] == "session.meta")
                self.assertIsNone(smeta["setup"])
                self.assertIsNone(smeta["session_config"])
                errors = [ev for ev in events if ev["type"] == "error"]
                self.assertEqual(len(errors), 2)
                self.assertEqual({e["source"] for e in errors}, {"engine", "gateway"})
            finally:
                await engine_server.close()


if __name__ == "__main__":
    unittest.main()
