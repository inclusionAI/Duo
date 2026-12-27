# SPDX-License-Identifier: Apache-2.0
"""Opt-in parity test against the resident SolarX and audio checkpoints."""

import base64
import os
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_omni.diffusion.models.duo.codec import DuoCodecBlock, DuoCodecPipeline


@pytest.mark.skipif(not os.getenv("DUO_TEST_MODEL_ROOT"), reason="requires local Duo VAE weights and CUDA")
def test_latent_gpu_parity():
    options = dict(codec_mode="duo_5_17", decode_backend="solarx", height=768, width=576, audio_headroom_db=3.0)
    config = SimpleNamespace(
        model=os.environ["DUO_TEST_MODEL_ROOT"],
        model_config={"duo_codec": options},
        parallel_config=SimpleNamespace(tensor_parallel_size=1, sequence_parallel_size=1),
        step_execution=True,
        streaming_output=True,
        enable_cpu_offload=False,
        enable_layerwise_offload=False,
        enable_sleep_mode=False,
        quantization_config=None,
        dtype=torch.float32,
        trust_remote_code=True,
    )
    with torch.device("cuda"):
        codec = DuoCodecPipeline(config)
    rng = torch.Generator().manual_seed(42)
    blocks = [
        DuoCodecBlock(
            "parity",
            1,
            n,
            torch.randn(24, 5, 48, 36, generator=rng),
            torch.randn(2, 32, 29, generator=rng),
            reference=None if n else torch.zeros(24, 1, 48, 36),
            final=n == 2,
            reset_media_cache=n == 2,
            codec_mode="duo_5_17",
        )
        for n in range(3)
    ]
    full = []
    for block in blocks:
        start = time.perf_counter()
        batch = SimpleNamespace(requests=[SimpleNamespace(prepared_layout=block)])
        full.append(codec.forward(batch)[0].output["payload"]["packets"][0]["payload"])
        print("whole block ms", (time.perf_counter() - start) * 1000)
    for block, expected in zip(blocks, full):
        state = SimpleNamespace(prepared_layout=replace(block, fence=2), extra={})
        parts, times = [], []
        start = time.perf_counter()
        for i in range(5):
            state.step_index = i
            parts.append(codec.decode_latent(state)["payload"]["packets"][0]["payload"])
            times.append(round((time.perf_counter() - start) * 1000, 2))
            assert codec._streaming_video.received % 5 == (i + 1) % 5
        print("latent delivery ms", times)
        assert [len(p["video"]["frames"]) for p in parts] == [1, 4, 4, 4, 4]
        assert [f for p in parts for f in p["video"]["frames"]] == expected["video"]["frames"]
        pcm = b"".join(base64.b64decode(p["audio_data"]) for p in parts)
        n = expected["video"]["audio_stop_sample"] - expected["video"]["audio_start_sample"]
        # Compare quantization to the SAME waveform exactly. The checkpoint's
        # CUDA convolutions can vary slightly across independent inferences.
        wave = state.extra["audio"][:, :n].numpy()
        assert pcm == (np.clip(wave.T, -1, 1) * 32767).round().astype("<i2").tobytes()
        old = np.frombuffer(base64.b64decode(expected["audio_data"]), dtype="<i2").astype(int)
        difference = np.abs(np.frombuffer(pcm, dtype="<i2") - old)
        assert difference.max() <= 8 and difference.mean() < 0.05
    assert not codec.sessions
