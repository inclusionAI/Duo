# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import pytest
import torch

from vllm_omni.model_executor.models.duo.intent import DuoIntentForConditionalGeneration

pytestmark = pytest.mark.core_model


def _model(buffers, active=0):
    model = DuoIntentForConditionalGeneration.__new__(DuoIntentForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.deepstack_num_level = len(buffers)
    model.deepstack_input_embeds = buffers
    model.deepstack_input_embeds_num_tokens = active
    return model


@pytest.mark.cpu
@pytest.mark.parametrize("active", [0, 3])
def test_clear_uses_scheduled_rows_even_when_capture_is_idle(active):
    buffers = [torch.ones(8, 4) for _ in range(3)]
    model = _model(buffers, active)
    model._clear_deepstack_input_embeds(4)
    assert model.deepstack_input_embeds_num_tokens == 0
    for buf in buffers:
        assert not buf[:4].any()
        assert buf[4:].eq(1).all()


@pytest.mark.cpu
@pytest.mark.parametrize("active", [0, 73])
def test_finished_request_clears_abandoned_prefill_in_place(active):
    buffers = [torch.ones(128, 4) for _ in range(3)]
    model = _model(buffers, active)
    pointers = [buf.data_ptr() for buf in buffers]
    model.on_requests_finished({"cancelled"})
    assert model.deepstack_input_embeds_num_tokens == 0
    assert [buf.data_ptr() for buf in model.deepstack_input_embeds] == pointers
    for buf in buffers:
        assert not buf.any()


@pytest.mark.cpu
def test_same_input_after_cancelled_video_prefill():
    model = _model([torch.zeros(128, 4) for _ in range(3)])
    video = torch.arange(3 * 73 * 4).view(3, 73, 4).float()

    def prefill():
        model._set_deepstack_input_embeds(video)
        rows = model._get_deepstack_input_embeds(96)
        result = sum(rows[f"deepstack_input_embeds_{i}"] for i in range(3))
        model._clear_deepstack_input_embeds(96)
        return result

    first = prefill()
    model._set_deepstack_input_embeds(torch.ones(3, 128, 4))
    model.on_requests_finished({"b"})
    assert torch.equal(prefill(), first)
    assert torch.equal(first[:73], video.sum(0))
    assert not first[73:].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")
def test_video_prefill_does_not_leak_into_text_decode():
    with torch.cuda.stream(torch.cuda.Stream()):
        buffers = [torch.zeros(128, 16, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        model = _model(buffers)
        model._realization_scheduled_metadata = {}
        graphs = {}
        for size in (128, 96, 1):
            graph = torch.cuda.CUDAGraph()
            # Capture without video, as during startup.
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                consumed = sum(buf[:size] for buf in buffers)
                model._clear_deepstack_input_embeds(size)
            graphs[size] = graph, consumed

        for size, rows in ((128, 128), (96, 73), (1, 0), (1, 0), (96, 72), (128, 128)):
            graph, consumed = graphs[size]
            if rows:
                model._set_deepstack_input_embeds(buffers[0].new_ones((3, rows, 16)))
            graph.replay()
            model.post_sample_multimodal_outputs(req_ids=["a"], invalid_req_indices=[], multimodal_outputs={})
            assert model.deepstack_input_embeds_num_tokens == 0
            assert consumed[:rows].eq(3).all()
            assert not consumed[rows:].any()
            for buf in buffers:
                assert not buf.any()
