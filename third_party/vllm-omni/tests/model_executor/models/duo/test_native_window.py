# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.duo.native_window import (
    _apply_rope_fp32,
    apply_window,
    intent_position_fits,
    move_rows,
    scheduler_trim,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_absolute_intent_positions_outlive_the_kv_window():
    # A sliding 32K KV cache can hold a turn with absolute positions above 262K.
    assert not intent_position_fits(262_062, 120, 129, 262_144)
    assert intent_position_fits(262_062, 120, 129, 1_048_576)


def test_absolute_intent_position_limit_includes_the_prompt_and_reserved_output():
    limit = 1_048_576
    assert intent_position_fits(-1, 120, 129, limit)
    assert intent_position_fits(limit - 250, 120, 129, limit)
    assert not intent_position_fits(limit - 249, 120, 129, limit)


def test_whole_turn_cut_across_permuted_pages():
    @dataclass
    class Span:
        offset: int
        length: int

    @dataclass
    class Video:
        mm_position: Span

    prefix, count, old, page = 13, 29, 115, 16
    table = torch.tensor([6, 1, 5, 2, 4, 0, 3, 7])
    cache = torch.arange(8 * 2 * page * 8).reshape(8, 2, page, 8)

    def read(n):
        ix = torch.arange(n)
        return cache.transpose(1, 2)[table[ix // page], ix % page]

    before = read(old)
    session = SimpleNamespace(
        prompt_token_ids=list(range(111)),
        _all_token_ids=list(range(old + 1)),
        mm_features=[Video(Span(18, 8)), Video(Span(48, 8))],
        num_prompt_tokens=111,
        num_computed_tokens=old,
        block_hashes=[],
    )
    scheduler_trim(session, prefix, count)
    move_rows(cache, table, prefix, count, old, page)
    torch.testing.assert_close(
        read(session.num_computed_tokens), torch.cat((before[:prefix], before[prefix + count :])), rtol=0, atol=0
    )
    assert session._all_token_ids == list(range(prefix)) + list(range(prefix + count, old + 1))
    assert session.prompt_token_ids == session._all_token_ids[: session.num_prompt_tokens]
    assert session.mm_features == [Video(Span(19, 8))]


@pytest.mark.parametrize("drop", [0, 2])
def test_streaming_append_discards_period_and_old_eos(drop):
    from vllm import SamplingParams
    from vllm.v1.request import Request

    from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
    from vllm_omni.request import OmniStreamingUpdate

    scheduler = OmniARScheduler.__new__(OmniARScheduler)
    scheduler._new_prompt_len_snapshot = {}
    scheduler.chunk_transfer_adapter = None
    scheduler.hash_block_size = 16
    scheduler.log_stats = False
    scheduler._streaming_update_overflows = lambda *_: False
    scheduler.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            stage_id=1, hf_config=SimpleNamespace(architectures=["DuoIntentForConditionalGeneration"])
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
    )
    period, eos = 1773, 151645
    prefix = [10, 11, 12, 13, 14]
    params = SamplingParams(max_tokens=4)
    session = Request("intent", prefix.copy(), params, None, resumable=True)
    session.append_output_token_ids([40, period, eos])
    session.num_computed_tokens = len(prefix) + 2
    update = OmniStreamingUpdate(
        prompt_token_ids=[eos, 21],
        model_intermediate_buffer={
            "meta": {"realization_prefix": 2, "realization_drop": drop, "drop_computed_tail_token_id": period}
        },
        mm_features=[],
        arrival_time=0.0,
        sampling_params=params,
        max_tokens=4,
    )
    scheduler._update_request_as_session(session, update)
    kept = [*prefix[:2], *prefix[2 + drop :], 40]
    assert session.num_computed_tokens == len(kept)
    assert session._all_token_ids == session.prompt_token_ids == [*kept, eos, 21]


def _make_rotary(max_pos=4096, rotary_dim=128, *, is_neox_style=True, dtype=torch.bfloat16):
    inv_freq = 1.0 / (5_000_000.0 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    t = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    cos_sin_cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype)
    return SimpleNamespace(rotary_dim=rotary_dim, is_neox_style=is_neox_style, cos_sin_cache=cos_sin_cache)


def _read_logical_rows(cache, table, count, page_size):
    ix = torch.arange(count)
    return cache.transpose(1, 2)[table[ix // page_size], ix % page_size]


def _write_logical_rows(cache, table, start, rows, page_size):
    ix = torch.arange(start, start + rows.size(0))
    cache.transpose(1, 2)[table[ix // page_size], ix % page_size] = rows


def test_tight_prefix_window_matches_mrope_and_preserves_c2_and_v():
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    from vllm_omni.model_executor.models.duo.intent import DuoIntentForConditionalGeneration

    torch.manual_seed(0)
    prefix, page_size, num_kv_heads, rotary_dim = 19, 16, 2, 128
    max_pos = 2048
    with set_current_vllm_config(VllmConfig()):
        rotary_emb = MRotaryEmbedding(
            head_size=rotary_dim,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_pos,
            base=5_000_000.0,
            is_neox_style=True,
            dtype=torch.bfloat16,
            mrope_section=[24, 20, 20],
            mrope_interleaved=True,
            positions_factor=1,
        )

    table = torch.tensor([5, 1, 7, 2, 6, 0, 4, 3], dtype=torch.long)
    num_blocks = table.numel()
    # Layer 0: standard 128-dim head; Layer 1: 2.1.3 C2 clock_off 144-dim head (128 RoPE + 16 extra).
    caches = [
        torch.zeros((num_blocks, num_kv_heads, page_size, 2 * 128), dtype=torch.bfloat16),
        torch.zeros((num_blocks, num_kv_heads, page_size, 2 * 144), dtype=torch.bfloat16),
    ]
    raw_prefix_k = [torch.randn((prefix, num_kv_heads, rotary_dim), dtype=torch.bfloat16) for _ in range(2)]
    prefix_v = [
        torch.randn((prefix, num_kv_heads, 128), dtype=torch.bfloat16),
        torch.randn((prefix, num_kv_heads, 144), dtype=torch.bfloat16),
    ]
    init_pos_3d = torch.arange(prefix, dtype=torch.long).view(1, -1).expand(3, -1)
    dummy_q = torch.zeros((prefix, num_kv_heads * rotary_dim), dtype=torch.bfloat16)

    for layer_idx, cache in enumerate(caches):
        head_size = cache.size(-1) // 2
        _, k_init_flat = rotary_emb.forward_native(
            init_pos_3d, dummy_q.clone(), raw_prefix_k[layer_idx].flatten(1).clone()
        )
        k_init = k_init_flat.view(prefix, num_kv_heads, rotary_dim)
        if head_size > rotary_dim:
            k_init = torch.cat(
                (k_init, torch.zeros((prefix, num_kv_heads, head_size - rotary_dim), dtype=torch.bfloat16)), dim=-1
            )
        _write_logical_rows(cache, table, 0, torch.cat((k_init, prefix_v[layer_idx]), dim=-1), page_size)
        # Populate history rows [prefix, prefix + 60) with distinct values to verify move_rows.
        hist = torch.randn((60, num_kv_heads, 2 * head_size), dtype=torch.bfloat16)
        _write_logical_rows(cache, table, prefix, hist, page_size)

    hist_before = [_read_logical_rows(c, table, prefix + 60, page_size)[prefix:].clone() for c in caches]

    model = DuoIntentForConditionalGeneration.__new__(DuoIntentForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model._duplex_tight_prefix_window = True
    model._prefix_raw_k_cache = {}
    model.deepstack_input_embeds = ()
    model.language_model = SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(rotary_emb=rotary_emb))])
    )

    # Disabled switch keeps prefix keys untouched.
    caches_off = [c.clone() for c in caches]
    model._duplex_tight_prefix_window = False
    state_off = SimpleNamespace(
        mrope_positions=torch.arange(prefix + 40, dtype=torch.long).view(1, -1).expand(3, -1).clone(),
        mrope_position_delta=0,
    )
    req_off = SimpleNamespace(
        req_id="req-off",
        num_computed_tokens=prefix + 40,
        block_ids=[table.tolist()],
        model_intermediate_buffer={
            "meta": {"realization_prefix": prefix, "realization_drop": 20, "realization_rope_shift": 500}
        },
    )
    apply_window(
        SimpleNamespace(model=model, requests={"req-off": state_off}, kv_caches=caches_off, device=torch.device("cpu")),
        SimpleNamespace(scheduled_new_reqs=[req_off]),
    )
    for c_orig, c_off in zip(caches, caches_off):
        torch.testing.assert_close(
            _read_logical_rows(c_off, table, prefix, page_size),
            _read_logical_rows(c_orig, table, prefix, page_size),
            rtol=0,
            atol=0,
        )
    assert "req-off" not in model._prefix_raw_k_cache

    # Enabled switch: run 50 evictions across shifts up to 1900; verify cached raw_k never drifts.
    model._duplex_tight_prefix_window = True
    runner = SimpleNamespace(model=model, requests={}, kv_caches=caches, device=torch.device("cpu"))
    first_step_err = None
    last_step_err = None
    initial_raw_k = None
    for step in range(1, 51):
        shift = 100 + (step * 1800) // 50
        drop = 20 if step == 1 else 1
        kept_len = prefix + 40
        state = SimpleNamespace(
            mrope_positions=torch.arange(kept_len, dtype=torch.long).view(1, -1).expand(3, -1).clone(),
            mrope_position_delta=0,
        )
        runner.requests["req-1"] = state
        req = SimpleNamespace(
            req_id="req-1",
            num_computed_tokens=kept_len,
            block_ids=[table.tolist()],
            model_intermediate_buffer={
                "meta": {"realization_prefix": prefix, "realization_drop": drop, "realization_rope_shift": shift}
            },
        )
        apply_window(runner, SimpleNamespace(scheduled_new_reqs=[req]))
        if step == 1:
            initial_raw_k = model._prefix_raw_k_cache["req-1"][1].clone()
        if step in (1, 50):
            target_pos_3d = torch.arange(shift, shift + prefix, dtype=torch.long).view(1, -1).expand(3, -1)
            max_err = 0.0
            for layer_idx, cache in enumerate(caches):
                head_size = cache.size(-1) // 2
                _, expected_flat = rotary_emb.forward_native(
                    target_pos_3d, dummy_q.clone(), raw_prefix_k[layer_idx].flatten(1).clone()
                )
                expected_k = expected_flat.view(prefix, num_kv_heads, rotary_dim)
                actual_rows = _read_logical_rows(cache, table, prefix, page_size)
                actual_k = actual_rows[..., :rotary_dim]
                max_err = max(max_err, float((actual_k.float() - expected_k.float()).abs().max().item()))
                # V and C2 extra 16 dims must be bit-for-bit untouched.
                torch.testing.assert_close(actual_rows[..., head_size:], prefix_v[layer_idx], rtol=0, atol=0)
                if head_size > rotary_dim:
                    assert not actual_rows[..., rotary_dim:head_size].any()
            if step == 1:
                first_step_err = max_err
                # Verify first eviction moved history rows accurately.
                for layer_idx, cache in enumerate(caches):
                    moved = _read_logical_rows(cache, table, prefix + 40, page_size)[prefix:]
                    torch.testing.assert_close(moved, hist_before[layer_idx][20:], rtol=0, atol=0)
            else:
                last_step_err = max_err
                # Cached raw_k stays bit-identical across evictions -> zero cumulative drift.
                torch.testing.assert_close(model._prefix_raw_k_cache["req-1"][1], initial_raw_k, rtol=0, atol=0)

    assert first_step_err is not None and last_step_err is not None
    # Single BF16 inverse+forward quantization error stays bounded (no drift across slides).
    assert first_step_err < 0.05
    assert last_step_err < 0.05

    # Lifecycle cleanup frees only finished requests.
    model._prefix_raw_k_cache["req-other"] = (prefix, torch.zeros(1))
    model.on_requests_finished({"req-1"})
    assert "req-1" not in model._prefix_raw_k_cache
    assert "req-other" in model._prefix_raw_k_cache


def test_tight_prefix_window_gptj_and_error_guards():
    rotary = _make_rotary(max_pos=64, rotary_dim=16, is_neox_style=False, dtype=torch.float32)
    raw = torch.randn((2, 8, 2, 16), dtype=torch.float32)
    p0 = torch.arange(8)
    p1 = torch.arange(20, 28)
    rot0 = _apply_rope_fp32(raw, rotary.cos_sin_cache, p0, is_neox_style=False, inverse=False)
    inv0 = _apply_rope_fp32(rot0, rotary.cos_sin_cache, p0, is_neox_style=False, inverse=True)
    torch.testing.assert_close(inv0, raw, rtol=1e-5, atol=1e-5)
    rot1_from_inv = _apply_rope_fp32(inv0, rotary.cos_sin_cache, p1, is_neox_style=False, inverse=False)
    rot1_direct = _apply_rope_fp32(raw, rotary.cos_sin_cache, p1, is_neox_style=False, inverse=False)
    torch.testing.assert_close(rot1_from_inv, rot1_direct, rtol=1e-5, atol=1e-5)

    with pytest.raises(ValueError, match="exceed cos_sin_cache"):
        _apply_rope_fp32(raw, rotary.cos_sin_cache, torch.arange(60, 68), is_neox_style=False, inverse=False)
