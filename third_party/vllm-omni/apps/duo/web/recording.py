# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded, asynchronous call capture and post-call MP4 archival."""

import base64
import io
import json
import queue
import shutil
import threading
import time
from fractions import Fraction
from pathlib import Path
from uuid import UUID, uuid4

import av
import numpy as np
from PIL import Image, ImageDraw, ImageOps

FRAMES, FPS, RATE = 17, 24, 32000
LARGE_EVENT_KEYS = frozenset({"audio", "delta", "data", "image", "video_frames"})
MAX_LARGE_FIELD_LEN = 4096
MAX_GENERIC_STRING_LEN = 65536


def _new_input_meta(chunk_index):
    return {
        "chunk_index": chunk_index,
        "commit_ts": None,
        "commit_mono_ns": None,
        "frame_count": 0,
        "append_audio_bytes": 0,
        "append_audio_samples_16k": 0,
        "record_only_audio_bytes": 0,
        "record_only_audio_samples_16k": 0,
        "is_speech_packets": 0,
        "non_speech_packets": 0,
    }


def _sanitize_event_value(value, key=None):
    if isinstance(value, dict):
        return {k: _sanitize_event_value(v, k) for k, v in value.items()}
    if isinstance(value, bytes | bytearray):
        return {"_omitted_len": len(value)}
    if isinstance(value, str):
        limit = MAX_LARGE_FIELD_LEN if key in LARGE_EVENT_KEYS else MAX_GENERIC_STRING_LEN
        if len(value) > limit:
            return {"_omitted_len": len(value)}
        return value
    if isinstance(value, list):
        if key == "video_frames":
            total_len = sum(len(item) for item in value if isinstance(item, str | bytes | bytearray))
            if total_len > MAX_LARGE_FIELD_LEN:
                return {"_omitted_len": total_len, "_omitted_count": len(value)}
        return [_sanitize_event_value(item, key) for item in value]
    return value


def _strip_output_event(event, pcm_bytes, pcm_samples_per_ch, frame_count):
    stripped = {k: v for k, v in event.items() if k not in ("delta", "audio")}
    video = event.get("video")
    if isinstance(video, dict):
        clean_video = {k: v for k, v in video.items() if k != "frames"}
        frames = video.get("frames")
        if isinstance(frames, list):
            clean_video["frames"] = [
                {k: v for k, v in item.items() if k != "data"} if isinstance(item, dict) else item for item in frames
            ]
        stripped["video"] = clean_video
    stripped = _sanitize_event_value(stripped)
    stripped["pcm_bytes"] = pcm_bytes
    stripped["pcm_samples_per_ch"] = pcm_samples_per_ch
    stripped["frame_count"] = frame_count
    return stripped


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False))
    tmp.replace(path)


def valid_id(value):
    try:
        return UUID(value).hex == value
    except (ValueError, AttributeError):
        return False


class Movie:
    def __init__(self, path):
        self.out = av.open(str(path), "w", format="mp4", options={"movflags": "+faststart"})
        self.video = self.out.add_stream("libx264", rate=FPS)
        self.video.pix_fmt = "yuv420p"
        self.video.codec_context.thread_count = 8
        self.video.options = {"preset": "ultrafast", "crf": "20", "profile": "baseline"}
        self.audio = self.out.add_stream("aac", rate=RATE)
        self.audio.layout = "stereo"
        self.audio.bit_rate = 128000
        self.frames = self.samples = 0

    def append(self, images, samples):
        for image in images:
            if not self.frames:
                self.video.width, self.video.height = image.size
            frame = av.VideoFrame.from_image(image)
            frame.pts, frame.time_base = self.frames, Fraction(1, FPS)
            for packet in self.video.encode(frame):
                self.out.mux(packet)
            self.frames += 1
        frame = av.AudioFrame.from_ndarray(
            np.ascontiguousarray(samples.T, dtype=np.float32), format="fltp", layout="stereo"
        )
        frame.sample_rate, frame.pts, frame.time_base = RATE, self.samples, Fraction(1, RATE)
        for packet in self.audio.encode(frame):
            self.out.mux(packet)
        self.samples += len(samples)

    def close(self):
        try:
            for stream in (self.video, self.audio):
                for packet in stream.encode(None):
                    self.out.mux(packet)
        finally:
            self.out.close()


def source_audio(path, n, count):
    # Map each input block to the same 17/24-second clock as generated output.
    if not path.is_file():
        return np.zeros(count, dtype=np.float32)
    data = np.fromfile(path, dtype="<f4")
    if not len(data):
        return np.zeros(count, dtype=np.float32)
    expected = ((n + 1) * FRAMES * 16000 + FPS - 1) // FPS - (n * FRAMES * 16000 + FPS - 1) // FPS
    data = np.pad(data[:expected], (0, max(0, expected - len(data))))
    return np.interp(np.arange(count) * 16000 / RATE, np.arange(len(data)), data, right=0).astype(np.float32)


def store_output(folder, packet, received_ts=None):
    """Reassemble in the recorder thread only. A partial tail survives a restart."""
    ts = time.time() if received_ts is None else received_ts
    event = json.loads(packet)
    video = event["video"]
    index = video["chunk_index"]
    if type(index) is not int or index < 0:
        raise ValueError("Invalid recording block")
    path = folder / f"{index}.json"
    part = video.get("latent_index")
    if part is None:
        path.write_text(packet)
        return
    if type(part) is not int or not 0 <= part < 5 or video.get("chunk_complete") != (part == 4):
        raise ValueError("Invalid recording slice")
    tail = path.with_suffix(".partial")
    if len(video["frames"]) != (1 if part == 0 else 4) or path.exists():
        raise ValueError("Invalid or duplicate recording slice")
    slice_info = {
        "latent_index": part,
        "frame_start": video.get("frame_start"),
        "frame_stop": video.get("frame_stop"),
        "audio_start_sample": video.get("audio_start_sample"),
        "audio_stop_sample": video.get("audio_stop_sample"),
        "timings": video.get("timings"),
        "received_ts": ts,
    }
    if part:
        prev = json.loads(tail.read_text())
        before = prev["video"]
        if (
            before["latent_index"] + 1 != part
            or before["frame_stop"] != video["frame_start"]
            or (before["audio_stop_sample"] != video["audio_start_sample"])
        ):
            raise ValueError("Noncontiguous recording slices")
        video["frame_start"] = before["frame_start"]
        video["audio_start_sample"] = before["audio_start_sample"]
        video["frames"] = before["frames"] + video["frames"]
        video["slice_timings"] = [*before.get("slice_timings", []), slice_info]
        pcm = base64.b64decode(prev["delta"]) + base64.b64decode(event["delta"])
        event["delta"] = base64.b64encode(pcm).decode()
    else:
        if tail.exists():
            raise ValueError("Duplicate initial recording slice")
        video["slice_timings"] = [slice_info]
    if part == 4:
        for key in ("latent_index", "latent_count", "chunk_complete"):
            video.pop(key, None)
        atomic_json(path, event)
        tail.unlink()
    else:
        atomic_json(tail, event)


def _detect_content_box(frames):
    """Detect the non-black content bounding box (x0, y0, x1, y1) from representative frames."""
    if not frames:
        return None
    rw, rh = frames[0].size
    indices = sorted({0, len(frames) // 2, len(frames) - 1})
    max_channel = None
    for idx in indices:
        arr = np.asarray(frames[idx], dtype=np.uint8)
        ch_max = arr.max(axis=2) if arr.ndim == 3 else arr
        max_channel = ch_max if max_channel is None else np.maximum(max_channel, ch_max)
    col_mask = max_channel.max(axis=0) > 16
    row_mask = max_channel.max(axis=1) > 16
    if not col_mask.any() or not row_mask.any():
        return (0, 0, rw, rh)
    xs = np.flatnonzero(col_mask)
    ys = np.flatnonzero(row_mask)
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    if (x1 - x0) < rw * 0.4 or (y1 - y0) < rh * 0.4:
        return (0, 0, rw, rh)
    return (x0, y0, x1, y1)


def _compose_pip_frame(left_image, right_image, mask_cache, content_box=None):
    """Composite proportional user PiP into the bottom-right corner of the assistant content box."""
    base = right_image.copy()
    rw, rh = base.size
    x0, y0, x1, y1 = content_box if content_box is not None else (0, 0, rw, rh)
    cw, ch = x1 - x0, y1 - y0
    lw, lh = left_image.size
    scale = min((cw * 0.28) / lw, (ch * 0.28) / lh)
    pw = max(16, int(round(lw * scale)))
    ph = max(16, int(round(lh * scale)))
    inset = left_image.resize((pw, ph), Image.Resampling.BILINEAR)
    radius = max(4, min(12, min(pw, ph) // 10))
    border = 2
    key = (pw, ph, radius, border)
    cached = mask_cache.get(key)
    if cached is None:
        inner_mask = Image.new("L", (pw, ph), 0)
        ImageDraw.Draw(inner_mask).rounded_rectangle((0, 0, pw - 1, ph - 1), radius=radius, fill=255)
        bw, bh = pw + border * 2, ph + border * 2
        border_mask = Image.new("L", (bw, bh), 0)
        ImageDraw.Draw(border_mask).rounded_rectangle((0, 0, bw - 1, bh - 1), radius=radius + border, fill=110)
        border_fill = Image.new("RGB", (bw, bh), (255, 255, 255))
        cached = (inner_mask, border_mask, border_fill)
        mask_cache[key] = cached
    inner_mask, border_mask, border_fill = cached
    margin = max(12, int(round(min(cw, ch) * 0.03)))
    x = max(x0 + border, x1 - pw - margin)
    y = max(y0 + border, y1 - ph - margin)
    base.paste(border_fill, (x - border, y - border), border_mask)
    base.paste(inset, (x, y), inner_mask)
    return base


class _MovieWriter:
    """Bounded background encoder thread for one archival MP4 stream."""

    def __init__(self, kind, path, cancel_event, maxsize=4):
        self.kind = kind
        self._cancel = cancel_event
        self._movie = Movie(path)
        self._queue = queue.Queue(maxsize=maxsize)
        self.error = None
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"duo-encode-{kind}")
        try:
            self._thread.start()
        except BaseException:
            self._movie.close()
            raise

    def submit(self, images, samples):
        while True:
            if self._cancel.is_set():
                return False
            try:
                self._queue.put((images, samples), timeout=0.05)
                return True
            except queue.Full:
                continue

    def close_input(self):
        while True:
            if self._cancel.is_set():
                return
            try:
                self._queue.put(None, timeout=0.05)
                return
            except queue.Full:
                continue

    def join(self):
        self._thread.join()

    def _run(self):
        try:
            while True:
                if self._cancel.is_set():
                    break
                try:
                    item = self._queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is None:
                    break
                images, samples = item
                self._movie.append(images, samples)
        except BaseException as exc:
            self.error = exc
            self._cancel.set()
        finally:
            try:
                self._movie.close()
            except Exception as close_exc:
                if self.error is None:
                    self.error = close_exc
                    self._cancel.set()


def _raise_first_writer_error(writers):
    for writer in writers.values():
        if writer.error is not None:
            raise writer.error


def _block_samples(n):
    return ((n + 1) * FRAMES * RATE + FPS - 1) // FPS - (n * FRAMES * RATE + FPS - 1) // FPS


def _fit_audio(samples, count):
    if len(samples) >= count:
        return samples[:count]
    return np.pad(samples, ((0, count - len(samples)), (0, 0)))


def _read_output(outputs, n):
    event = json.loads((outputs / f"{n}.json").read_text())
    pcm_raw = base64.b64decode(event["delta"])
    right = np.frombuffer(pcm_raw, dtype="<i2").reshape(-1, 2).astype(np.float32) / 32768
    pcm_samples_per_ch = len(right)
    generated_images = []
    for item in event["video"]["frames"][:FRAMES]:
        with Image.open(io.BytesIO(base64.b64decode(item["data"]))) as image:
            generated_images.append(image.convert("RGB"))
    if len(generated_images) != FRAMES:
        raise ValueError(f"输出块 {n} 帧数不完整")
    record = _strip_output_event(event, len(pcm_raw), pcm_samples_per_ch, len(generated_images))
    return generated_images, right, record


def _submit_stitched(writers, images, left, role_images, role_audio, pip_masks, pip_content_box):
    combined = []
    pip_frames = []
    for left_image, right_image in zip(images, role_images):
        pip_frames.append(_compose_pip_frame(left_image, right_image, pip_masks, pip_content_box))
        padded_left = ImageOps.pad(left_image, right_image.size, method=Image.Resampling.BILINEAR, color="black")
        image = Image.new("RGB", (right_image.width * 2, right_image.height))
        image.paste(padded_left, (0, 0))
        image.paste(right_image, (right_image.width, 0))
        combined.append(image)
    stereo_mix = np.stack((left, _fit_audio(role_audio, len(left)).mean(axis=1)), axis=1)
    for kind, frames in (("comparison", combined), ("pip", pip_frames)):
        if not writers[kind].submit(frames, stereo_mix):
            _raise_first_writer_error(writers)


def package(folder, on_progress=None):
    inputs = folder / "input"
    outputs = folder / "output"
    committed = sorted(int(p.stem) for p in inputs.glob("*.done"))
    generated = sorted(int(p.stem) for p in outputs.glob("*.json"))
    if not committed and not generated:
        raise ValueError("没有可保存的完整媒体块")
    if committed != list(range(len(committed))) or generated != list(range(len(generated))):
        raise ValueError("媒体块不连续，原始暂存已保留")
    total_blocks = max(len(committed), len(generated))
    stitched_blocks = max(len(committed), len(generated) + 1) if generated else len(committed)
    cancel_event = threading.Event()
    writers = {}
    chunks_partial = folder / "chunks.partial.jsonl"
    chunks_file = None
    try:
        if committed:
            writers["input"] = _MovieWriter("input", folder / "input.partial.mp4", cancel_event)
        if generated:
            writers["output"] = _MovieWriter("output", folder / "output.partial.mp4", cancel_event)
            writers["comparison"] = _MovieWriter("comparison", folder / "comparison.partial.mp4", cancel_event)
            writers["pip"] = _MovieWriter("pip", folder / "pip.partial.mp4", cancel_event)
        chunks_file = chunks_partial.open("w", encoding="utf-8")
        if on_progress is not None:
            on_progress(0, total_blocks)
        last_left = None
        pip_masks = {}
        previous_role = None
        silence = np.empty((0, 2), dtype=np.float32)
        for n in range(stitched_blocks):
            _raise_first_writer_error(writers)
            block = inputs / str(n)
            is_committed = n < len(committed)
            paths = sorted(block.glob("*.jpg")) if is_committed else []
            audio_path = block / "audio.f32"
            has_audio_file = is_committed and audio_path.is_file()
            audio_samples_16k = audio_path.stat().st_size // 4 if has_audio_file else 0
            input_meta = None
            if is_committed:
                meta_path = block / "meta.json"
                if meta_path.is_file():
                    try:
                        input_meta = json.loads(meta_path.read_text())
                    except (OSError, ValueError):
                        input_meta = None
            input_record = {
                "committed": is_committed,
                "frame_count": len(paths),
                "audio_samples_16k": audio_samples_16k,
                "has_audio_file": has_audio_file,
                "meta": input_meta,
            }
            images = []
            for path in paths[:FRAMES]:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            if images:
                last_left = images[-1]
            fallback = last_left or Image.new("RGB", (320, 384), "black")
            if not is_committed:
                images = [Image.new("RGB", fallback.size)] * FRAMES
            while len(images) < FRAMES:
                images.append(fallback.copy())
            samples_count = _block_samples(n)
            left = (
                source_audio(audio_path, n, samples_count)
                if is_committed
                else np.zeros(samples_count, dtype=np.float32)
            )
            if is_committed and not writers["input"].submit(images, np.stack((left, left), axis=1)):
                _raise_first_writer_error(writers)
            output_record = None
            current_role = None
            if n < len(generated):
                role_images, role_audio, output_record = _read_output(outputs, n)
                if not writers["output"].submit(role_images, _fit_audio(role_audio, samples_count)):
                    _raise_first_writer_error(writers)
                if n == 0:
                    pip_content_box = _detect_content_box(role_images)
                    black_role = [Image.new("RGB", role_images[0].size)] * FRAMES
                current_role = (role_images, role_audio)

            if generated:
                # Keep raw blocks and diagnostics on their own clock. Only the two
                # composites pair input[n] with the previous output, including its PCM.
                role = previous_role or (black_role, silence)
                _submit_stitched(writers, images, left, *role, pip_masks, pip_content_box)
                previous_role = current_role
            if n >= total_blocks:
                break  # The extra composite block has no raw chunk or progress entry.
            chunks_file.write(
                json.dumps({"chunk_index": n, "input": input_record, "output": output_record}, ensure_ascii=False)
                + "\n"
            )
            if on_progress is not None:
                on_progress(n + 1, total_blocks)
        for writer in writers.values():
            writer.close_input()
    except BaseException:
        cancel_event.set()
        raise
    finally:
        if chunks_file is not None:
            chunks_file.close()
        for writer in writers.values():
            writer.join()
    _raise_first_writer_error(writers)
    for kind in writers:
        (folder / f"{kind}.partial.mp4").replace(folder / f"{kind}.mp4")
    chunks_partial.replace(folder / "chunks.jsonl")
    return len(committed), len(generated)


class Recorder:
    def __init__(self, manager, identity, recover=False):
        self.manager, self.id = manager, identity
        self.folder = manager.spool / identity
        self.queue = queue.Queue(maxsize=512)
        self.lock = threading.Lock()
        self.pending_bytes = 0
        self.closed = False
        self.control = uuid4().hex
        self.decision = None
        self.error = None
        self.state = {
            "id": identity,
            "status": "recovering" if recover else "recording",
            "error": "",
            "created_at": time.time(),
        }
        if recover:
            self.state.update(json.loads((self.folder / "recording.json").read_text()))
            self.decision = self.state.get("decision")
        self.thread = threading.Thread(target=self.run, args=(recover,), daemon=True, name="duo-record-" + identity[:8])
        self.thread.start()

    def put(self, kind, packet, size=0):
        ts = time.time()
        mono_ns = time.monotonic_ns()
        with self.lock:
            if self.closed or self.error or self.decision == "discard":
                return False
            if self.pending_bytes + size > 32 * 1024 * 1024:
                self.error = "录像暂存队列已满；已保留此前原始媒体"
                return False
            try:
                self.queue.put_nowait((kind, packet, size, ts, mono_ns))
            except queue.Full:
                self.error = "录像暂存队列已满；已保留此前原始媒体"
                return False
            self.pending_bytes += size
            return True

    def set_connection(self, connection):
        with self.lock:
            self.state["connection"] = dict(connection)

    def describe(self, setup):
        preset = str(setup.get("preset", "")) if not setup.get("image") else ""
        with self.lock:
            self.state.update(
                name=str(setup.get("recording_name") or preset or "自建角色")[:128],
                persona_id="preset:" + preset if preset else str(setup.get("recording_persona", ""))[:128],
                reference=preset,
            )

    def decide(self, decision):
        with self.lock:
            if self.decision:
                return self.decision == decision
            if self.closed:
                return False
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / "decision").write_text(decision)
            self.decision = self.state["decision"] = decision
            return True

    def finish(self):
        with self.lock:
            if not self.closed:
                self.closed = True
                self.state["finished_at"] = time.time()

    def status(self):
        with self.lock:
            return dict(self.state, error=self.error or self.state.get("error", ""))

    def save(self, status, error=""):
        with self.lock:
            self.state.update(status=status, error=error)
            value = dict(self.state)
        atomic_json(self.folder / "recording.json", value)

    def _write_event(self, packet, fallback_ts, fallback_mono_ns):
        if isinstance(packet, tuple) and len(packet) == 4:
            source, ev_ts, ev_mono_ns, raw_or_dict = packet
        else:
            source, ev_ts, ev_mono_ns, raw_or_dict = "unknown", fallback_ts, fallback_mono_ns, packet
        if isinstance(raw_or_dict, str | bytes):
            try:
                payload = json.loads(raw_or_dict)
            except ValueError:
                raw_text = (
                    raw_or_dict.decode("utf-8", errors="replace") if isinstance(raw_or_dict, bytes) else raw_or_dict
                )
                payload = {"type": "raw.unparseable", "raw": raw_text}
        else:
            payload = raw_or_dict
        if isinstance(payload, dict) and payload.get("type") == "session.created":
            session_obj = payload.get("session")
            backend_sid = (session_obj.get("id") if isinstance(session_obj, dict) else None) or payload.get(
                "session_id"
            )
            if backend_sid:
                with self.lock:
                    self.state["backend_session_id"] = backend_sid
                    value = dict(self.state)
                atomic_json(self.folder / "recording.json", value)
        sanitized = _sanitize_event_value(payload)
        event_type = sanitized.get("type") if isinstance(sanitized, dict) else None
        entry = {
            "ts": ev_ts,
            "mono_ns": ev_mono_ns,
            "source": source,
            "type": event_type,
            "event": sanitized,
        }
        with (self.folder / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def run(self, recover):
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / "input").mkdir(exist_ok=True)
            (self.folder / "output").mkdir(exist_ok=True)
            if not recover:
                self.save("recording")
                n = frame_no = 0
                input_meta = _new_input_meta(0)
                while True:
                    try:
                        kind, packet, size, enqueued_ts, enqueued_mono_ns = self.queue.get(timeout=0.2)
                    except queue.Empty:
                        with self.lock:
                            done = self.closed
                        if done:
                            break
                        continue
                    try:
                        if kind == "input":
                            typ = packet.get("type")
                            block = self.folder / "input" / str(n)
                            block.mkdir(exist_ok=True)
                            if typ == "input_audio_buffer.append":
                                for image in packet.get("video_frames", []):
                                    (block / f"{frame_no:04d}.jpg").write_bytes(base64.b64decode(image))
                                    frame_no += 1
                                if packet.get("audio"):
                                    raw = base64.b64decode(packet["audio"])
                                    with (block / "audio.f32").open("ab") as f:
                                        f.write(raw)
                                    input_meta["append_audio_bytes"] += len(raw)
                                    input_meta["append_audio_samples_16k"] += len(raw) // 4
                                if packet.get("is_speech"):
                                    input_meta["is_speech_packets"] += 1
                                else:
                                    input_meta["non_speech_packets"] += 1
                            elif typ == "demo.record_audio":
                                if packet.get("audio"):
                                    raw = base64.b64decode(packet["audio"])
                                    with (block / "audio.f32").open("ab") as f:
                                        f.write(raw)
                                    input_meta["record_only_audio_bytes"] += len(raw)
                                    input_meta["record_only_audio_samples_16k"] += len(raw) // 4
                            elif typ == "input_audio_buffer.commit":
                                input_meta["frame_count"] = frame_no
                                input_meta["commit_ts"] = enqueued_ts
                                input_meta["commit_mono_ns"] = enqueued_mono_ns
                                atomic_json(block / "meta.json", input_meta)
                                (self.folder / "input" / f"{n}.done").touch()
                                n += 1
                                frame_no = 0
                                input_meta = _new_input_meta(n)
                        elif kind == "event":
                            self._write_event(packet, enqueued_ts, enqueued_mono_ns)
                        else:
                            store_output(self.folder / "output", packet, received_ts=enqueued_ts)
                    finally:
                        with self.lock:
                            self.pending_bytes -= size
            if self.decision != "save" or not (
                any((self.folder / "input").glob("*.done")) or any((self.folder / "output").glob("*.json"))
            ):
                self.manager.drop(self)
                return
            self.save("queued")
            with self.manager.packaging_lock:
                destination = self.manager.archive / self.id
                if (destination / "recording.json").is_file():
                    saved = json.loads((destination / "recording.json").read_text())
                    if saved.get("status") == "done":
                        with self.lock:
                            self.state.update(saved)
                        self.save("done")
                        return
                self.save("encoding")

                def _on_progress(done_blocks, total_blocks):
                    with self.lock:
                        self.state["encoding_done_blocks"] = done_blocks
                        self.state["encoding_total_blocks"] = total_blocks

                counts = package(self.folder, on_progress=_on_progress)
                uncommitted = self.folder / "input" / str(counts[0])
                tail = self.folder / "output" / f"{counts[1]}.partial"
                tail_frames = len(json.loads(tail.read_text())["video"]["frames"]) if tail.is_file() else 0
                partial_frames = len(list(uncommitted.glob("*.jpg"))) if uncommitted.is_dir() else 0
                input_frames = sum(len(list((self.folder / "input" / str(n)).glob("*.jpg"))) for n in range(counts[0]))
                self.state.update(
                    input_blocks=counts[0],
                    output_blocks=counts[1],
                    input_frames=input_frames,
                    output_frames=counts[1] * FRAMES,
                    uncommitted_input_frames=partial_frames,
                    uncommitted_output_frames=tail_frames,
                    interrupted=recover,
                    partial=recover
                    or tail_frames > 0
                    or partial_frames > 0
                    or counts[0] != counts[1]
                    or input_frames != counts[0] * FRAMES,
                )
                if self.error:
                    raise RuntimeError(self.error)
                self.save("archiving")
                self.manager.archive.mkdir(parents=True, exist_ok=True)
                destination = self.manager.archive / self.id
                staging = self.manager.archive / (self.id + ".partial")
                if destination.is_dir() and (destination / "recording.json").is_file():
                    saved = json.loads((destination / "recording.json").read_text())
                    if saved.get("status") == "done":
                        with self.lock:
                            self.state.update(saved)
                        self.save("done")
                        return
                staging.mkdir(exist_ok=True)
                for name in ("input.mp4", "output.mp4", "comparison.mp4", "pip.mp4", "chunks.jsonl", "events.jsonl"):
                    source = self.folder / name
                    if source.is_file():
                        shutil.copy2(source, staging / name)
                if tail_frames:
                    shutil.copy2(tail, staging / "uncommitted-output.json")
                if uncommitted.is_dir() and any(uncommitted.iterdir()):
                    shutil.copytree(uncommitted, staging / "uncommitted-input", dirs_exist_ok=True)
                # Raw chunks remain local until the archive is atomically published.
                with self.lock:
                    completed = dict(self.state, status="done")
                atomic_json(staging / "recording.json", completed)
                staging.replace(destination)
                self.save("done")
                shutil.rmtree(self.folder / "input", ignore_errors=True)
                shutil.rmtree(self.folder / "output", ignore_errors=True)
                for name in ("input.mp4", "output.mp4", "comparison.mp4", "pip.mp4", "chunks.jsonl", "events.jsonl"):
                    (self.folder / name).unlink(missing_ok=True)
        except Exception as exc:
            if self.decision != "save":
                self.manager.drop(self)
                return
            self.error = str(exc)
            try:
                self.save("failed", self.error)
            except OSError:
                pass
            # Keep everything already captured even when finalization or the
            # bounded queue fails. A failing archive leaves the local spool intact.
            try:
                self.manager.archive.mkdir(parents=True, exist_ok=True)
                failed = self.manager.archive / (self.id + ".failed-partial")
                shutil.copytree(self.folder, failed, dirs_exist_ok=True)
            except OSError:
                pass


class Recordings:
    def __init__(self, runtime, archive):
        self.spool, self.archive = Path(runtime) / "recording-spool", Path(archive) / "calls"
        self.spool.mkdir(parents=True, exist_ok=True)
        self.jobs = {}
        self.packaging_lock = threading.Lock()
        self.jobs_lock = threading.Lock()
        for folder in self.spool.iterdir():
            if not folder.is_dir() or not valid_id(folder.name):
                continue
            decision = folder / "decision"
            if not (decision.is_file() and decision.read_text() == "save"):
                shutil.rmtree(folder)
                continue
            try:
                state = json.loads((folder / "recording.json").read_text())
            except (OSError, ValueError):
                continue
            if state["status"] not in ("done", "failed"):
                self.jobs[folder.name] = Recorder(self, folder.name, recover=True)

    def drop(self, job):
        shutil.rmtree(job.folder, ignore_errors=True)
        with self.jobs_lock:
            self.jobs.pop(job.id, None)

    def delete(self, identity):
        if not valid_id(identity):
            raise KeyError(identity)
        with self.jobs_lock:
            job = self.jobs.get(identity)
            if job and job.thread.is_alive():
                raise RuntimeError("录像仍在处理")
            folders = [
                self.spool / identity,
                self.archive / (identity + ".partial"),
                self.archive / (identity + ".failed-partial"),
                self.archive / identity,
            ]
            for folder in folders:
                if folder.is_symlink():
                    raise KeyError(identity)
            for folder in folders:
                if folder.is_dir():
                    shutil.rmtree(folder)
            self.jobs.pop(identity, None)

    def create(self):
        identity = uuid4().hex
        job = Recorder(self, identity)
        with self.jobs_lock:
            self.jobs[identity] = job
        return job

    def status(self, identity):
        if not valid_id(identity):
            raise KeyError(identity)
        job = self.jobs.get(identity)
        if job:
            state = job.status()
            if state.get("decision") != "save":
                raise KeyError(identity)
            return state
        for folder in (self.archive / identity, self.spool / identity, self.archive / (identity + ".failed-partial")):
            try:
                state = json.loads((folder / "recording.json").read_text())
            except FileNotFoundError:
                continue
            if folder.parent == self.spool and state.get("decision") != "save":
                continue
            return state
        raise KeyError(identity)

    def list(self):
        with self.jobs_lock:
            identities = set(self.jobs)
        for root in (self.archive, self.spool):
            if root.is_dir():
                for path in root.iterdir():
                    name = path.name.removesuffix(".failed-partial")
                    if path.is_dir() and valid_id(name):
                        identities.add(name)
        items = []
        for identity in identities:
            try:
                item = self.status(identity)
                items.append(item)
            except (KeyError, OSError, ValueError):
                continue
        return sorted(items, key=lambda item: item.get("created_at", 0), reverse=True)

    def path(self, identity, kind):
        if not valid_id(identity) or kind not in ("input", "output", "comparison", "pip"):
            raise KeyError(identity)
        path = self.archive / identity / (kind + ".mp4")
        if not path.is_file():
            raise KeyError(identity)
        return path
