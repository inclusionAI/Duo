# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import asyncio
import base64
import copy
import json
import logging
import os
import shutil
import struct
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from socket import gethostname
from uuid import uuid4

import numpy as np
import persona
from aiohttp import ClientError, ClientSession, ClientTimeout, WSMsgType, web
from engine_events import receive_and_ack
from recording import Recordings
from runtime_info import pick, pod_ip, runtime_config
from session_setup import prepare_persona
from speaker_gate import SpeakerWorker

STARTED_AT = datetime.now(timezone.utc).isoformat()
ROOT = Path(__file__).resolve().parent
SAMPLE = Path(os.environ["DUO_SAMPLE_DIR"]) if os.environ.get("DUO_SAMPLE_DIR") else None
ENGINE = os.environ.get("DUO_ENGINE_URL", "http://127.0.0.1:8091")
speaker_models = None
if os.environ.get("DUO_CAM_MODEL"):
    speaker_models = SpeakerWorker()
manifest, frames, pcm = None, [], None
if SAMPLE is not None:
    manifest = json.loads((SAMPLE / "input_manifest.json").read_text())
    frames = sorted((SAMPLE / "camera_controlled").glob("*.jpg"))
    pcm = np.load(SAMPLE / "input_mono16k.npy", mmap_mode="r")
    if (
        not frames
        or manifest["blocks"] < 1
        or len(manifest["speech_blocks"]) < manifest["blocks"]
        or not (SAMPLE / "input_conversation.mp4").is_file()
    ):
        raise ValueError("Invalid sample directory")
active = False
warm_receipt = ROOT.parent / "warmup.pid"
warmed_pid = warm_receipt.read_text().strip() if warm_receipt.exists() else None
file_owner = None
input_credit_sessions = {}
recordings = Recordings(ROOT.parent, os.environ.get("DUO_RECORDINGS_DIR", str(ROOT.parent / "recordings")))


class InputCredits:
    def __init__(self):
        self.through = 0
        self.reset = 0
        self.changed = asyncio.Event()
        self.closed = False
        self.attached = False

    async def send_updates(self, ws):
        try:
            while not self.closed:
                await self.changed.wait()
                if self.closed:
                    break
                self.changed.clear()
                await ws.send_json(dict(through=self.through, reset=self.reset))
        finally:
            await ws.close()


def check_socket_origin(request):
    if request.headers.get("Origin") not in {None, "http://" + request.host, "https://" + request.host}:
        raise web.HTTPForbidden()


async def input_credits_socket(request):
    check_socket_origin(request)
    credits = input_credit_sessions.get(request.match_info["key"])
    if credits is None:
        raise web.HTTPNotFound()
    if credits.attached:
        raise web.HTTPConflict()
    ws = web.WebSocketResponse(heartbeat=5)
    credits.attached = True
    try:
        await ws.prepare(request)
        credits.changed.set()
        sender = asyncio.create_task(credits.send_updates(ws))
        try:
            async for _ in ws:
                pass
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
    finally:
        credits.attached = False
    return ws


async def page(request):
    name = request.match_info.get("name", "index.html")
    return web.FileResponse(ROOT / name)


async def service_status():
    ready = False
    try:
        async with ClientSession(timeout=ClientTimeout(total=2)) as client:
            async with client.get(ENGINE + "/health") as response:
                ready = response.status == 200 and warmed_pid == (ROOT.parent / "serve.pid").read_text().strip()
    except (ClientError, OSError, asyncio.TimeoutError):
        pass
    return dict(
        ready=ready,
        speaker_gate=speaker_models is not None,
        asr_presets=list(ASR_PRESETS),
        busy=active and ready,
        blocks=manifest["blocks"] if manifest else 0,
        sample_available=manifest is not None,
        media_reset_supported=True,
        input_asr="streaming_chunks",
        file_asr="offline_aligned" if os.environ.get("DUO_ALIGNMENT_PYTHON") else "streaming_chunks",
    )


async def status(request):
    return web.json_response(await service_status())


async def runtime_info(request):
    host = gethostname()
    data, state, ip = await asyncio.gather(
        asyncio.to_thread(runtime_config, ROOT.parent, ENGINE), service_status(), pod_ip(host)
    )
    data["service"].update(
        pick(state, "ready busy speaker_gate input_asr file_asr"), host=host, pod_ip=ip, started_at=STARTED_AT
    )
    return web.json_response(data, headers=NO_STORE)


def sample_block(n):
    if manifest is None or not 0 <= n < manifest["blocks"]:
        raise web.HTTPNotFound()
    start, stop = (n * 17 * 16000 + 23) // 24, ((n + 1) * 17 * 16000 + 23) // 24
    return dict(
        frames=[
            base64.b64encode(frames[min(i, len(frames) - 1)].read_bytes()).decode() for i in range(n * 17, (n + 1) * 17)
        ],
        audio=base64.b64encode(pcm[start:stop].astype("<f4").tobytes()).decode(),
        speech=bool(manifest["speech_blocks"][n]),
    )


def binary_av(packet, encoder=None, commit_received_ns=None):
    started = time.perf_counter_ns()
    audio = base64.b64decode(packet.pop("delta"))
    frames = packet["video"]["frames"]
    if encoder is None:
        images = [base64.b64decode(frame.pop("data")) for frame in frames]
    else:
        images = encoder.encode(frames)
        packet["video"].update(codec="h264", avc_codec=encoder.avc_codec)
    for frame, raw in zip(frames, images):
        frame["byte_length"] = len(raw)
    packet["audio_byte_length"] = len(audio)
    timings = packet["video"]["timings"]
    payload = b"".join([audio, *images])
    prepared_ns = time.perf_counter_ns()
    timings["gateway_encode_ms"] = (prepared_ns - started) / 1e6
    if commit_received_ns is not None:
        # Stamp after payload preparation, just before serializing the outgoing header.
        timings["gateway_commit_received_ns"] = commit_received_ns
        timings["gateway_send_ready_ns"] = prepared_ns
    header = json.dumps(packet, separators=(",", ":")).encode()
    return struct.pack("<I", len(header)) + header + payload


def _read_session_config():
    path = ROOT.parent / "session.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _connection_meta(request):
    return {
        "speaker": request.query.get("speaker", "raw"),
        "asr_preset": request.query.get("asr_preset", "default"),
        "latent": request.query.get("latent"),
        "video": request.query.get("video"),
        "binary": request.query.get("binary"),
        "credits": request.query.get("credits"),
        "setup": request.query.get("setup"),
    }


def _strip_setup_meta(setup):
    meta = {k: v for k, v in setup.items() if k != "image"}
    meta["has_custom_image"] = bool(setup.get("image"))
    return meta


async def socket(request):
    global active
    check_socket_origin(request)
    if active:
        raise web.HTTPConflict(text="已有体验会话")
    if warmed_pid != (ROOT.parent / "serve.pid").read_text().strip():
        raise web.HTTPServiceUnavailable(text="模型正在预热")
    active = True
    ws = web.WebSocketResponse(max_msg_size=12 << 20, compress=False, heartbeat=5)
    folder = None
    recording = None
    gate = None
    credit_key = None
    credits = None
    try:
        await ws.prepare(request)
        mode = request.query.get("speaker", "raw")
        if mode != "raw":
            if speaker_models is None or mode not in ("enroll", "auto"):
                raise ValueError("当前服务不支持所选主讲模式")
            profile = None
            if mode == "enroll":
                msg = await ws.receive(timeout=12)
                if msg.type != WSMsgType.BINARY:
                    raise ValueError("请先录制主讲人的声音")
                profile = base64.b64encode(msg.data).decode()
                del msg
            gate = speaker_models
            await asyncio.to_thread(gate.request, "start", profile)
        recording = recordings.create()
        connection = _connection_meta(request)
        recording.set_connection(connection)
        notice = dict(type="demo.recording", id=recording.id, control=recording.control)
        if request.query.get("credits") == "1":
            credit_key = uuid4().hex
            credits = input_credit_sessions[credit_key] = InputCredits()
            notice["input_credit_key"] = credit_key
        await ws.send_json(notice)
        preset = json.loads((ROOT / "preset.json").read_text())
        video_encoder = None
        if request.query.get("video") == "h264":
            from video_encoding import LiveH264Encoder

            video_encoder = LiveH264Encoder()
        if request.query.get("latent") == "1":
            preset["extra_body"]["duo_latent_stream"] = True
        asr_preset = request.query.get("asr_preset", "default")
        if asr_preset not in ASR_PRESETS:
            raise ValueError("当前服务不支持所选 ASR 配置")
        preset["extra_body"]["realization_asr_preset"] = asr_preset
        setup_meta = None
        if request.query.get("setup") == "1":
            setup = await ws.receive_json(timeout=30)
            if "seed" in setup:
                validate_seed(setup["seed"])
                preset["extra_body"]["realization_seed"] = setup["seed"]
            recording.describe(setup)
            setup_meta = _strip_setup_meta(setup)
            folder = await prepare_persona(ws, setup, persona.prepare)
            preset["extra_body"]["realization_persona_id"] = folder.name
        recording.put(
            "event",
            (
                "gateway",
                time.time(),
                time.monotonic_ns(),
                {
                    "type": "session.meta",
                    "query": dict(connection),
                    "setup": setup_meta,
                    "preset": copy.deepcopy(preset),
                    "session_config": _read_session_config(),
                },
            ),
            512,
        )
        async with ClientSession() as client:
            async with client.ws_connect(
                ENGINE.replace("http:", "ws:") + "/v1/duplex", max_msg_size=64 << 20, compress=0
            ) as engine:
                await engine.send_json(dict(type="session.update", session=preset))
                close_sent = False
                reset_generation = 0
                binary = request.query.get("binary") == "1"
                commit_times = {}

                async def upload():
                    nonlocal close_sent, reset_generation
                    next_chunk = 0
                    async for msg in ws:
                        if msg.type == WSMsgType.TEXT:
                            received_ns = time.perf_counter_ns()
                            packet = json.loads(msg.data)
                            typ = packet.get("type")
                            if typ in ("input_audio_buffer.commit", "demo.sample_block"):
                                if binary:
                                    # Match Studio's zero-based commit index, not frame uploads or
                                    # credits. Bound pending entries even if output stops arriving.
                                    commit_times[next_chunk] = received_ns
                                    commit_times.pop(next_chunk - 16, None)
                                next_chunk += 1
                            if gate and typ == "input_audio_buffer.append" and packet.get("audio"):
                                result = await asyncio.to_thread(gate.request, "accept", packet)
                                recording.put(
                                    "event",
                                    (
                                        "gateway",
                                        time.time(),
                                        time.monotonic_ns(),
                                        dict(type="cam.decision", chunk_index=next_chunk, **result),
                                    ),
                                    128,
                                )
                                await ws.send_json(dict(type="cam.decision", **result))
                                if not result["allowed"]:
                                    continue
                            if typ in ("input_audio_buffer.append", "input_audio_buffer.commit", "demo.record_audio"):
                                recording.put("input", packet, len(msg.data))
                            if typ == "demo.record_audio":
                                continue
                            if packet.get("type") == "demo.client_stats":
                                recording.put(
                                    "event", ("client", time.time(), time.monotonic_ns(), packet), len(msg.data)
                                )
                                with (ROOT.parent / "client-playback.jsonl").open("a") as log:
                                    log.write(json.dumps(packet) + "\n")
                            elif packet.get("type") == "demo.reset_media":
                                reset_generation += 1
                                recording.put(
                                    "event",
                                    (
                                        "client",
                                        time.time(),
                                        time.monotonic_ns(),
                                        {**packet, "reset_generation": reset_generation},
                                    ),
                                    len(msg.data),
                                )
                                preset["extra_body"]["realization_media_reset_generation"] = reset_generation
                                metadata = {
                                    **preset.get("metadata", {}),
                                    "media_reset_generation": str(reset_generation),
                                }
                                session = {**preset, "metadata": metadata}
                                await engine.send_json(dict(type="session.update", session=session))
                            elif packet.get("type") == "demo.sample_block":
                                block = sample_block(int(packet["index"]))
                                append = dict(
                                    type="input_audio_buffer.append", format="pcm_f32le", sample_rate_hz=16000
                                )
                                for i in range(0, 17, 2):
                                    sample_packet = dict(
                                        **append, audio="", is_speech=False, video_frames=block["frames"][i : i + 2]
                                    )
                                    recording.put("input", sample_packet, sum(map(len, sample_packet["video_frames"])))
                                    await engine.send_json(sample_packet)
                                if block["speech"]:
                                    sample_packet = dict(
                                        **append, audio=block["audio"], is_speech=True, video_frames=[]
                                    )
                                    recording.put("input", sample_packet, len(block["audio"]))
                                    await engine.send_json(sample_packet)
                                else:
                                    recording.put(
                                        "input",
                                        dict(type="demo.record_audio", audio=block["audio"]),
                                        len(block["audio"]),
                                    )
                                recording.put("input", dict(type="input_audio_buffer.commit"), 0)
                                await engine.send_json(dict(type="input_audio_buffer.commit", final=True))
                            else:
                                close_sent |= packet.get("type") == "session.close"
                                await engine.send_str(msg.data)

                async def progress():
                    warned = False
                    while not ws.closed:
                        error = recording.status().get("error")
                        if error and not warned:
                            await ws.send_json(dict(type="demo.recording_warning", message=error))
                            warned = True
                        await ws.send_json(dict(type="demo.progress"))
                        await asyncio.sleep(2)

                progress_task = asyncio.create_task(progress())

                async def download():
                    async for msg in engine:
                        if msg.type == WSMsgType.TEXT:
                            header = msg.data[:256]
                            av_output = '"response.output_audio.delta"' in header
                            if av_output:
                                packet = json.loads(msg.data)
                                if credits is not None and packet["video"].get("chunk_complete", True):
                                    credits.through += 1
                                    credits.changed.set()
                                recording.put("output", msg.data, len(msg.data))
                            else:
                                recording.put(
                                    "event", ("engine", time.time(), time.monotonic_ns(), msg.data), len(msg.data)
                                )
                                if credits is not None and '"session.updated"' in header:
                                    session = json.loads(msg.data).get("session", {})
                                    generation = (session.get("metadata") or {}).get("media_reset_generation")
                                    if reset_generation > credits.reset and generation == str(reset_generation):
                                        credits.reset = reset_generation
                                        credits.changed.set()
                            if not ws.closed:
                                if binary and av_output:
                                    video = packet["video"]
                                    index = video["chunk_index"]
                                    # Every slice shares the same input commit. A legacy packet
                                    # or the last slice consumes it, just like input credit.
                                    received_ns = commit_times.get(index)
                                    if video.get("chunk_complete", True):
                                        commit_times.pop(index, None)
                                    await ws.send_bytes(
                                        await asyncio.to_thread(binary_av, packet, video_encoder, received_ns)
                                    )
                                else:
                                    await ws.send_str(msg.data)
                            if '"session.closed"' in header and json.loads(msg.data).get("type") == "session.closed":
                                return

                tasks = [asyncio.create_task(upload()), asyncio.create_task(download())]
                try:
                    done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        task.result()
                    if tasks[0] in done and not tasks[1].done():
                        if not close_sent:
                            await engine.send_json(dict(type="session.close"))
                        await asyncio.wait_for(tasks[1], 45)
                finally:
                    for task in [*tasks, progress_task]:
                        task.cancel()
                    await asyncio.gather(*tasks, progress_task, return_exceptions=True)
    except (OSError, asyncio.TimeoutError, KeyError, ValueError) as exc:
        if recording is not None:
            recording.put(
                "event",
                (
                    "gateway",
                    time.time(),
                    time.monotonic_ns(),
                    {"type": "error", "error": {"message": str(exc), "exc_type": type(exc).__name__}},
                ),
                256,
            )
        if not ws.closed:
            await ws.send_json(dict(type="error", error=dict(message=str(exc))))
    finally:
        if credits is not None:
            input_credit_sessions.pop(credit_key)
            credits.closed = True
            credits.changed.set()
        if recording is not None:
            recording.finish()
        if gate is not None:
            try:
                await asyncio.to_thread(gate.request, "end")
            except OSError:
                app.logger.exception("Speaker worker unavailable")
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)
        active = False
        await ws.close()
    return ws


async def presets(request):
    return web.json_response(await asyncio.to_thread(persona.load_presets), headers={"Cache-Control": "no-store"})


persona_sync_lock = asyncio.Lock()


async def sync_personas(request):
    check_socket_origin(request)

    def error(message, status):
        return web.json_response({"status": "error", "message": message}, status=status, headers=NO_STORE)

    def busy():
        return web.json_response({"status": "busy", "message": "正在同步中"}, status=409, headers=NO_STORE)

    if persona_sync_lock.locked():
        return busy()
    async with persona_sync_lock:
        gallery = os.environ.get("DUO_HOT_PERSONAS_DIR", "").strip()
        if not gallery:
            return error("未配置角色库目录", 503)
        script = os.environ.get("DUO_PERSONA_SYNC_SCRIPT")
        if not script:
            if not os.environ.get("DUO_PERSONA_SYNC_SOURCE"):
                return error("未配置角色库同步来源", 503)
            script = ROOT / "sync_personas.py"
        if not Path(script).is_file():
            return error("未找到角色库同步脚本", 503)
        root = Path(gallery).parent
        cmd = [
            sys.executable,
            str(script),
            "--json",
            "--target",
            gallery,
            "--state",
            str(root / ".sync_state.json"),
            "--lock",
            str(root / ".sync.lock"),
        ]
        if source := os.environ.get("DUO_PERSONA_SYNC_SOURCE"):
            cmd.extend(["--source", source])
        try:
            process = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await process.communicate()
            if process.returncode == os.EX_TEMPFAIL:
                return busy()
            if process.returncode:
                raise RuntimeError(stderr.decode(errors="replace")[-2000:])
            summary = json.loads(stdout)
        except Exception:
            logging.exception("Persona sync failed")
            return error("角色库同步失败，请稍后重试", 500)
        return web.json_response({"status": "ok", "summary": summary}, headers=NO_STORE)


async def portrait(request):
    key = request.match_info["key"]
    path = await asyncio.to_thread(persona.portrait_path, key)
    if path is None:
        raise web.HTTPNotFound()
    return web.FileResponse(path, headers={"Cache-Control": "private, no-cache"})


async def warmup_persona(client, key, orientation):
    fields = persona.load_presets()[key]
    setup = dict(preset=key, orientation=orientation, prompt_mode="system", system_prompt=fields["prompt_input"])
    folder = await persona.prepare(setup)
    try:
        preset = json.loads((ROOT / "preset.json").read_text())
        session_config = json.loads((ROOT.parent / "session.json").read_text())
        preset["extra_body"].update(
            realization_persona_id=folder.name,
            realization_prewarm_text_graphs=not session_config.get("realization_joint_execution", False),
        )
        async with client.ws_connect(
            ENGINE.replace("http:", "ws:") + "/v1/duplex", max_msg_size=64 << 20, heartbeat=5
        ) as engine:
            await engine.send_json(dict(type="session.update", session=preset))
            while True:
                event = await receive_and_ack(engine, timeout=120)
                if event["type"] == "error":
                    raise RuntimeError(event["error"])
                if event["type"] == "session.created":
                    break
            # Sample speech exercises ASR. Without it, reference-image frames
            # warm the graph paths but do not establish ASR speech warmup.
            for n in range(3):
                if manifest is not None and n < manifest["blocks"]:
                    block = sample_block(n)
                else:
                    image = base64.b64encode(persona.portrait_jpeg_bytes(key)).decode()
                    block = dict(frames=[image] * 17, audio="", speech=False)
                append = dict(type="input_audio_buffer.append", format="pcm_f32le", sample_rate_hz=16000)
                for i in range(0, 17, 2):
                    await engine.send_json(
                        dict(**append, audio="", is_speech=False, video_frames=block["frames"][i : i + 2])
                    )
                if block["speech"]:
                    await engine.send_json(dict(**append, audio=block["audio"], is_speech=True, video_frames=[]))
                await engine.send_json(dict(type="input_audio_buffer.commit", final=True))
                while True:
                    event = await receive_and_ack(engine, timeout=120)
                    if event["type"] == "error":
                        raise RuntimeError(event["error"])
                    if event["type"] == "response.output_audio.delta" and event.get("video"):
                        timing = event["video"]["timings"]
                        realization = timing.get("realization_latent") or timing["realization_clean"]
                        print(
                            "Graph warmup",
                            key,
                            "Realization captures",
                            realization["serial_graph_captures_total"],
                            "Codec captures",
                            timing["codec"]["video_graph_captures_total"],
                            flush=True,
                        )
                        break
            await engine.send_json(dict(type="session.close"))
            while (await receive_and_ack(engine, timeout=45))["type"] != "session.closed":
                pass
    finally:
        shutil.rmtree(folder, ignore_errors=True)


async def warmup_models(app):
    global active, warmed_pid
    async with ClientSession() as client:
        while True:
            try:
                pid = (ROOT.parent / "serve.pid").read_text().strip()
            except FileNotFoundError:
                await asyncio.sleep(2)
                continue
            if pid != warmed_pid and not active:
                try:
                    async with client.get(ENGINE + "/health", timeout=ClientTimeout(total=2)) as response:
                        ready = response.status == 200
                except (OSError, asyncio.TimeoutError):
                    ready = False
                if ready:
                    active = True
                    try:
                        if manifest is None:
                            print("Warmup uses silent reference frames; ASR speech is not prewarmed", flush=True)
                        warm_keys = list(persona.load_presets().keys())[:1]
                        for orientation in ("portrait", "landscape"):
                            for key in warm_keys:
                                await warmup_persona(client, key, orientation)
                        warmed_pid = pid
                        warm_receipt.write_text(pid)
                        print("Model warmup completed for", pid, flush=True)
                    except Exception as exc:
                        print("Model warmup failed", repr(exc), flush=True)
                        raise
                    finally:
                        active = False
            await asyncio.sleep(2)


async def warmup_context(app):
    await persona.start_encoder()
    task = asyncio.create_task(warmup_models(app))
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await persona.close_encoder()
        if speaker_models:
            await asyncio.to_thread(speaker_models.close)


from file_inference import FileInference  # noqa: E402
from file_routes import install_file_routes  # noqa: E402


def claim_file(identity, request=None):
    global active, file_owner
    if request is not None:
        if request.headers.get("Origin") not in {None, "http://" + request.host, "https://" + request.host}:
            raise web.HTTPForbidden()
        if active:
            raise web.HTTPConflict(text="已有体验会话或视频任务正在运行")
        if warmed_pid != (ROOT.parent / "serve.pid").read_text().strip():
            raise web.HTTPServiceUnavailable(text="模型正在预热")
        active = True
    file_owner = identity


def release_file(identity):
    global active, file_owner
    if file_owner == identity:
        active = False
        file_owner = None


app = web.Application(client_max_size=4 << 20)
file_jobs = FileInference(
    Path(os.environ.get("DUO_RECORDINGS_DIR", str(ROOT.parent / "recordings"))) / "file-jobs",
    ENGINE,
    ROOT / "preset.json",
    legacy_root=ROOT.parent / "file-jobs",
)
install_file_routes(app, file_jobs, claim_file, release_file)
app.cleanup_ctx.append(warmup_context)
app.router.add_get("/presets", presets)
app.router.add_post("/sync-personas", sync_personas)
app.router.add_get("/portraits/{key}.jpg", portrait)


ASR_PRESETS = (
    "default",
    "rb1_w4",
    "rb1_w10",
    "rb1_w15",
    "rb1_w20",
    "rb2_w4",
    "rb2_w10",
    "rb2_w15",
    "rb2_w20",
    "w10_rb0",
    "rb1_w10_tail160",
    "rb1_w10_tail96",
    "rb1_w10_tail64",
    "rb1_w10_tail32",
    "rb1_w10_tail160_fastopen",
    "rb1_w10_tail_conf",
    "rb2_w10_tail160",
)

AUDIO_DEFAULTS = {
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
NO_STORE = {"Cache-Control": "no-store"}


def audio_defaults_path():
    if path := os.environ.get("DUO_AUDIO_DEFAULTS_PATH"):
        return Path(path)
    root = os.environ.get("DUO_HOT_PERSONAS_DIR") or os.environ.get(
        "DUO_RECORDINGS_DIR", str(ROOT.parent / "recordings")
    )
    return Path(root).parent / "audio-defaults.json"


def validate_seed(value):
    if type(value) is not int or not 0 <= value <= 4294967295:
        raise ValueError("Invalid seed")


def validate_audio_defaults(data):
    if not isinstance(data, dict) or data.keys() != AUDIO_DEFAULTS.keys():
        raise ValueError("Expected the complete audio settings object")
    validate_seed(data["seed"])
    for key, default in AUDIO_DEFAULTS.items():
        if isinstance(default, bool) and not isinstance(data[key], bool):
            raise ValueError(f"Invalid {key}")
    if data["speakerMode"] not in ("raw", "auto", "enroll"):
        raise ValueError("Invalid speakerMode")
    if data["asrPreset"] not in ASR_PRESETS:
        raise ValueError("Invalid asrPreset")
    for key, low, high in (("volume", 0, 1), ("gateDb", -80, 0)):
        if type(data[key]) not in (int, float) or not low <= data[key] <= high:
            raise ValueError(f"Invalid {key}")
    return data


def read_audio_defaults(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        # Only persisted settings from before asrPreset/seed were added may omit them.
        if isinstance(data, dict):
            data.setdefault("asrPreset", AUDIO_DEFAULTS["asrPreset"])
            data.setdefault("seed", AUDIO_DEFAULTS["seed"])
        return validate_audio_defaults(data)
    except FileNotFoundError:
        return AUDIO_DEFAULTS


def write_audio_defaults(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    try:
        with tmp:
            json.dump(data, tmp)
        os.replace(tmp.name, path)
    except BaseException:
        Path(tmp.name).unlink(missing_ok=True)
        raise


async def audio_defaults(request):
    path = audio_defaults_path()
    try:
        if request.method == "POST":
            check_socket_origin(request)
            try:
                data = validate_audio_defaults(await request.json())
            except ValueError as exc:
                raise web.HTTPBadRequest(text=str(exc), headers=NO_STORE) from exc
            await asyncio.to_thread(write_audio_defaults, path, data)
        else:
            data = await asyncio.to_thread(read_audio_defaults, path)
    except (OSError, ValueError) as exc:
        raise web.HTTPInternalServerError(text="Cannot access audio defaults", headers=NO_STORE) from exc
    return web.json_response(data, headers=NO_STORE)


app.router.add_get("/audio-defaults", audio_defaults)
app.router.add_post("/audio-defaults", audio_defaults)


async def studio_page(request):
    return web.FileResponse(studio / "index.html", headers={"Cache-Control": "no-cache"})


def thumbnail_index():
    root = os.environ.get("DUO_HOT_PERSONAS_DIR")
    if not root:
        return {}
    state = Path(root).parent / ".sync_state.json"
    if not state.is_file():
        return {}
    rows = json.loads(state.read_text())["synced_ids"]
    return {v["dir_name"]: "v1-" + v["image_sha256"] + ".webp" for v in rows.values()}


async def previews(request):
    index = await asyncio.to_thread(thumbnail_index)
    filename = request.match_info.get("filename")
    if not filename:
        return web.json_response(index, headers={"Cache-Control": "no-store"})
    key = next((k for k, v in index.items() if v == filename), None)
    if not key or Path(key).name != key or key in (".", ".."):
        raise web.HTTPNotFound()
    path = Path(os.environ["DUO_HOT_PERSONAS_DIR"]) / key / "thumbnail.webp"
    if not path.is_file() or path.is_symlink():
        raise web.HTTPNotFound()
    return web.FileResponse(path, headers={"Cache-Control": "private, max-age=31536000, immutable"})


app.router.add_get("/portrait-thumbs/index.json", previews)
app.router.add_get("/portrait-thumbs/{filename}", previews)
if os.environ.get("DUO_STUDIO_DIR"):
    studio = Path(os.environ["DUO_STUDIO_DIR"])
    app.router.add_get("/", studio_page)
    app.router.add_static("/assets/", studio / "assets")
    app.router.add_get("/classic.html", page)
else:
    app.router.add_get("/", page)
app.router.add_get(
    "/{name:app.js|capture.js|catchup.js|input_catchup.js|input_credits.js|video_decoding.js|file_jobs.js|style.css}",
    page,
)
app.router.add_get("/status", status)
app.router.add_get("/runtime-info", runtime_info)
app.router.add_get("/ws", socket)
app.router.add_get("/input-credits/{key}", input_credits_socket)


async def recording_list(request):
    return web.json_response(await asyncio.to_thread(recordings.list), headers={"Cache-Control": "no-store"})


async def recording_decision(request):
    check_socket_origin(request)
    identity = request.match_info["identity"]
    job = recordings.jobs.get(identity)
    if job is None or request.headers.get("X-Recording-Control") != job.control:
        raise web.HTTPForbidden()
    value = (await request.json()).get("decision")
    if value not in ("save", "discard"):
        raise web.HTTPBadRequest()
    if not await asyncio.to_thread(job.decide, value):
        raise web.HTTPConflict()
    return web.json_response({"id": identity, "decision": value})


async def recording_delete(request):
    check_socket_origin(request)
    try:
        await asyncio.to_thread(recordings.delete, request.match_info["identity"])
    except KeyError:
        raise web.HTTPNotFound()
    except RuntimeError:
        raise web.HTTPConflict(text="录像仍在处理")
    return web.Response(status=204)


async def recording_status(request):
    try:
        return web.json_response(await asyncio.to_thread(recordings.status, request.match_info["identity"]))
    except KeyError:
        raise web.HTTPNotFound()


async def recording_video(request):
    try:
        path = await asyncio.to_thread(recordings.path, request.match_info["identity"], request.match_info["kind"])
    except KeyError:
        raise web.HTTPNotFound()
    return web.FileResponse(
        path,
        headers={"Content-Disposition": f'inline; filename="duo-{path.name}"', "Cache-Control": "private, no-store"},
    )


app.router.add_get("/recordings", recording_list)
app.router.add_put("/recordings/{identity}/decision", recording_decision)
app.router.add_delete("/recordings/{identity}", recording_delete)
app.router.add_get("/recordings/{identity}", recording_status)
app.router.add_get("/recordings/{identity}/{kind:input|output|comparison|pip}.mp4", recording_video)


async def preview(request):
    if SAMPLE is None:
        raise web.HTTPNotFound()
    return web.FileResponse(SAMPLE / "input_conversation.mp4")


app.router.add_get("/example.mp4", preview)
if __name__ == "__main__":
    web.run_app(
        app,
        host=os.environ.get("DUO_WEB_HOST", "127.0.0.1"),
        port=int(os.environ.get("DUO_WEB_PORT", "18080")),
        print=None,
    )
