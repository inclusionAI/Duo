# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One bounded JPEG/PCM packet, with a shared integer AV clock."""

import io

import numpy as np
import pybase64
from PIL import Image

from vllm_omni.protocol.duplex.av import AVChunkClock

# Temporal padding makes only the first code of each five-code block a single frame.
LATENT_BOUNDARIES = (0, 1, 5, 9, 13, 17)


def latent_clock(block, index):
    if type(index) is not int or not 0 <= index < 5:
        raise ValueError("Invalid latent index")
    start, stop = (block * 17 + n for n in LATENT_BOUNDARIES[index : index + 2])
    return dict(
        latent_index=index,
        latent_count=5,
        chunk_complete=index == 4,
        frame_start=start,
        frame_stop=stop,
        audio_start_sample=(start * 32000 + 23) // 24,
        audio_stop_sample=(stop * 32000 + 23) // 24,
        fps=24,
        sample_rate=32000,
    )


def encode_av_chunk(payload, metadata, *, max_bytes=32 * 1024 * 1024, jpeg_quality=85):
    rgb = payload["rgb"]
    wave = payload["waveform"]
    rgb = rgb.detach().cpu().numpy() if hasattr(rgb, "detach") else np.asarray(rgb)
    wave = wave.detach().cpu().numpy() if hasattr(wave, "detach") else np.asarray(wave)
    clock = AVChunkClock(
        int(metadata["block"]),
        int(metadata["frame_start"]),
        int(metadata["frame_stop"]),
        int(metadata["audio_start_sample"]),
        int(metadata["audio_stop_sample"]),
        int(metadata["fps"]),
        int(metadata["sample_rate"]),
    )
    part = metadata.get("latent_index")
    if part is not None:
        expected = latent_clock(clock.chunk_index, part)
        if any(metadata.get(k) != v for k, v in expected.items()):
            raise ValueError("Invalid latent AV clock")
    if (
        rgb.dtype != np.uint8
        or rgb.ndim != 4
        or (part is None and rgb.shape[0] not in (4, 17))
        or rgb.shape[-1] != 3
        or clock.frame_stop - clock.frame_start != len(rgb)
        or wave.shape != (2, clock.audio_stop_sample - clock.audio_start_sample)
        or not np.isfinite(wave).all()
        or rgb.nbytes + wave.nbytes > max_bytes
    ):
        raise ValueError("Invalid/oversize synchronized AV chunk")
    frames = []
    for i, frame in enumerate(rgb):
        out = io.BytesIO()
        Image.fromarray(frame).save(out, format="JPEG", quality=jpeg_quality)
        frames.append(dict(pts=clock.frame_start + i, data=pybase64.b64encode(out.getvalue()).decode("ascii")))
    pcm = (np.clip(wave.T, -1, 1) * 32767).round().astype("<i2").tobytes()
    audio = pybase64.b64encode(pcm).decode("ascii")
    video = dict(codec="jpeg", width=int(rgb.shape[2]), height=int(rgb.shape[1]), frames=frames, **clock.to_wire())
    if part is not None:
        video.update(latent_index=part, latent_count=5, chunk_complete=part == 4)
    if len(audio) + sum(len(f["data"]) for f in frames) > max_bytes:
        raise ValueError("Encoded AV chunk exceeds output budget")
    return dict(
        audio_data=audio,
        audio_format="pcm16",
        sample_rate_hz=clock.sample_rate_hz,
        channels=2,
        video=video,
        audio_duration_ms=1000 * (clock.audio_stop_sample - clock.audio_start_sample) / clock.sample_rate_hz,
        audio_text_mark=False,
        text_requires_complete_audio=True,
    )
