# SPDX-License-Identifier: Apache-2.0
"""Exercise C2 with synthetic weights. No checkpoint or GPU required."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.model_executor.models.duo.intent_c2 import C2Attention, C2Mask, ClockOff, load_clock

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def state():
    gen = torch.Generator().manual_seed(96)
    return {
        f"{i}.{key}": torch.randn(*shape, generator=gen) * 0.1
        for i in range(8)
        for key, shape in (("q.weight", (16, 128)), ("k.weight", (16, 128)), ("gate", (64,)), ("freq", (8,)))
    }


def test_load_clock(tmp_path, state):
    path = tmp_path / "test.pt"
    torch.save({"clock": state, "flat": {}}, path)
    assert torch.equal(load_clock(path)["0.gate"], state["0.gate"])
    for bad in (torch.zeros(64).half(), torch.zeros(16), torch.full((64,), torch.nan)):
        torch.save({"clock": {**state, "0.gate": bad}}, path)
        with pytest.raises(ValueError, match="0.gate"):
            load_clock(path)
    torch.save({"flat": state}, path)
    with pytest.raises(KeyError, match="clock"):
        load_clock(path)


def test_mask_across_chunks_and_mixed_requests():
    mask = C2Mask(10, "cpu")
    addr = mask.enabled.data_ptr()
    a, b = ({"intent_first_user": n} for n in (4, 7))
    mask.prepare([0], [3], [a])
    assert not mask.enabled.any()
    mask.prepare([3, 8, 5], [3, 1, 4], [a, b, b])
    assert mask.enabled.tolist() == [0, 1, 1, 1, 0, 0, 1, 1, 0, 0]
    mask.prepare([4], [1], [a])
    assert mask.enabled.tolist() == [1] + [0] * 9
    assert mask.enabled.data_ptr() == addr
    with pytest.raises(ValueError):
        mask.prepare([0], [1], [{}])
    with pytest.raises(ValueError):
        mask.prepare([0], [11], [a])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_tp_heads_and_pre_rotary_projection(dtype, state):
    enabled = torch.tensor([False, False, True, True, False, True])
    q, k = (torch.randn(len(enabled), h, 128, dtype=dtype) for h in (64, 8))
    for layer in range(56, 64):
        key = f"{layer - 56}."
        dq = F.linear(q, state[key + "q.weight"].to(dtype)).float()
        dq = (dq * state[key + "gate"][None, :, None] * (8**0.5)).to(dtype)
        dk = F.linear(k, state[key + "k.weight"].to(dtype))
        dq[~enabled] = dk[~enabled] = 0
        for tp in (1, 4):
            for rank in range(tp):
                branch = ClockOff(state, layer, tp, rank, "cpu", dtype)
                assert branch.gate.dtype == torch.float32
                a, b = branch(q.chunk(tp, 1)[rank], k.chunk(tp, 1)[rank], enabled)
                torch.testing.assert_close(a, dq.chunk(tp, 1)[rank])
                torch.testing.assert_close(b, dk.chunk(tp, 1)[rank])


def test_attention_combines_scores_before_softmax(state):
    n, h = 5, 16
    mask = C2Mask(n, "cpu")
    mask.prepare([0], [n], [{"intent_first_user": 2}])
    branch = ClockOff(state, 56, 4, 2, "cpu", torch.float32)
    x = torch.randn(n, (h + 4) * 128)
    q, k, v = [t.reshape(n, -1, 128) for t in x.split((h * 128, 256, 256), -1)]
    dq, dk = branch(q, k, mask.enabled)

    def dots(a, b):
        return a.transpose(0, 1) @ b.repeat_interleave(8, 1).permute(1, 2, 0)

    def attend(scores, values):
        scores = scores.masked_fill(torch.ones(n, n, dtype=torch.bool).triu(1), -torch.inf)
        return (scores.softmax(-1) @ values.repeat_interleave(8, 1).transpose(0, 1)).transpose(0, 1)

    def kernel(qr, kr, vr):
        assert qr.shape == (n, h * 144) and kr.shape == vr.shape == (n, 2 * 144)
        assert not vr.view(n, 2, 144)[..., 128:].any()
        return attend(dots(qr.view(n, h, 144), kr.view(n, 2, 144)) * 128**-0.5, vr.view(n, 2, 144)).flatten(1)

    base = SimpleNamespace(
        qkv_proj=lambda x: (x.clone(), None),
        o_proj=lambda x: (x, None),
        q_norm=torch.nn.Identity(),
        k_norm=torch.nn.Identity(),
        rotary_emb=lambda p, q, k: (q.neg_(), k),
        q_size=h * 128,
        kv_size=256,
    )
    result = C2Attention(base, kernel, branch, mask)(None, x)
    expected = attend((dots(-q, k) + dots(dq, dk)) * 128**-0.5, v)
    torch.testing.assert_close(result, expected.flatten(1), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("width", [128, 144])
def test_slide_keeps_the_entire_packed_kv_row(width):
    from vllm_omni.model_executor.models.duo.native_window import move_rows

    table = torch.tensor([2, 0, 3, 1])
    page_size = 16
    cache = torch.arange(4 * 2 * page_size * 2 * width).view(4, 2, page_size, 2 * width)

    def sequence():
        return cache[table].transpose(1, 2).flatten(0, 1)

    before = sequence()
    move_rows(cache, table, prefix=7, count=21, old=61, page_size=page_size)
    assert torch.equal(sequence()[:40], torch.cat((before[:7], before[28:61])))


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("forced", [False, True])
def test_append_carries_first_user_boundary(enabled, forced, monkeypatch):
    from unittest.mock import Mock

    from vllm_omni.model_executor.models.duo.duplex.plugin import DuoDuplexPlugin
    from vllm_omni.model_executor.models.duo.duplex.session import DuoSessionState

    monkeypatch.delenv("DUO_TRACE_PATH", raising=False)
    plugin = DuoDuplexPlugin.__new__(DuoDuplexPlugin)
    plugin.c2_clock_off = enabled
    plugin.max_rows = plugin.intent_position_limit = 1024
    plugin.options = {}
    plugin._repeat_punctuation_ids = set()
    plugin.data_plane = Mock()
    plugin.eos = 3
    plugin.tokenizer = SimpleNamespace(encode=lambda *a, **kw: [42], convert_tokens_to_ids=lambda x: 4)
    fragment = SimpleNamespace(prompt={"prompt_token_ids": [1, 2]}, expected_token_ids=[1, 2])
    state = DuoSessionState(audio_buffer=None, request_id="req", fence=1, native_intent=True, next_block=1)
    state.connector = SimpleNamespace(closed=False)
    state.serializer = SimpleNamespace(prefix=list(range(23)), separator=[1, 2], fragment=lambda *a, **kw: fragment)
    sampling = SimpleNamespace(extra_args={"keep": 1})
    plugin.plan_append(
        request_id="req",
        fence=SimpleNamespace(epoch=1),
        session_config={"realization_session_state": state, "conversation": [{"role": "user", "content": "text"}]},
        runtime_config={"wait_until_block": 2 if forced else 0},
        seq=1,
        turn_seq=1,
        payload={},
        prepared_rgb=object(),
        final=True,
        sampling_params=sampling,
    )
    assert sampling.extra_args.get("intent_first_user") == (23 if enabled else None)
    assert ("realization_action" in sampling.extra_args) == (not forced)
    assert sampling.extra_args["keep"] == 1
