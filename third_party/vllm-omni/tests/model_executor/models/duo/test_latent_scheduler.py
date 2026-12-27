# SPDX-License-Identifier: Apache-2.0
"""Exercise the same scheduler, preprocessing and runner boundary as the inline Codec stage."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.duo.codec import DuoCodecBlock, get_duo_codec_pre_process_func
from vllm_omni.diffusion.models.duo.model_runner import DuoCodecRunner
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched.step_scheduler import StepScheduler
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.duo.duplex.plugin import DuoDuplexPlugin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def make_request(config, enabled):
    plugin = DuoDuplexPlugin(encode_audio=None)
    plugin.intent_stage_id, plugin.realization_stage_id, plugin.codec_stage_id = -2, -1, 0
    plugin.options = {"latent_stream": True, "realization_defer_clean_until_codec": True}
    extra = dict(auto_response=True, duo_intent_backend="vllm", duo_realization_conditioning="native_ntp")
    if enabled:
        extra["duo_latent_stream"] = True
    session = SimpleNamespace(extra_body=extra, response_format="pcm16", speed=1, initial_user_text="", max_tokens=128)
    runtime = plugin.runtime_config_for_update(session, {})
    assert runtime["latent_stream"] is enabled
    (params,) = plugin.configure_sampling_params(
        runtime_config=runtime, defaults=[OmniDiffusionSamplingParams(num_inference_steps=1)]
    )
    req = OmniDiffusionRequest(request_id="child", prompt={}, sampling_params=params)
    req.prepared_layout = DuoCodecBlock(
        "test",
        1,
        0,
        torch.zeros(24, 5, 2, 2),
        torch.zeros(2, 32, 29),
        reference=torch.zeros(24, 1, 2, 2),
        codec_mode="duo_5_17",
    )
    return get_duo_codec_pre_process_func(config)(req)


def test_latent_scheduler_returns_before_last_code():
    config = SimpleNamespace(step_execution=True, streaming_output=True, cache_backend=None)
    runner = DuoCodecRunner.__new__(DuoCodecRunner)
    runner.od_config = config
    runner.state_cache = {}
    runner.kv_transfer_manager = None
    runner.pipeline = SimpleNamespace(decode_latent=lambda state: {"part": state.step_index})
    scheduler = StepScheduler()
    scheduler.initialize(config)
    assert not make_request(config, False).use_step_execution
    req = make_request(config, True)
    assert req.use_step_execution and req.sampling_params.num_inference_steps == 5
    scheduler.add_request(req)
    for i in range(5):
        batch = scheduler.schedule()
        output = runner.execute_stepwise(batch)
        item = output.get_request_output("child")
        assert item.result.output == {"part": i}
        assert item.finished == item.result.finished == (i == 4)
        assert scheduler.update_from_output(batch, output) == ({"child"} if i == 4 else set())
        assert bool(runner.state_cache) == (i < 4)


def test_interrupted_slice_retires_its_fence_but_not_the_next_session():
    from vllm_omni.diffusion.models.duo.codec import DuoCodecPipeline

    codec = DuoCodecPipeline.__new__(DuoCodecPipeline)
    session = SimpleNamespace(fence=3, next_block=1)
    codec.sessions = {"s": session}
    codec.retired = {}
    state = SimpleNamespace(
        prepared_layout=SimpleNamespace(session_id="s", fence=3, block=1), extra={"session": session}
    )
    codec.release_step_request(state)
    assert not codec.sessions and codec.retired["s"] == 3
    codec.sessions["s"] = SimpleNamespace(fence=4, next_block=0)
    codec.release_step_request(state)
    assert codec.sessions["s"].fence == 4
