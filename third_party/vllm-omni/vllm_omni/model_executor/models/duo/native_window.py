# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Relocate retained rows of an unpadded single-session native FA3 paged cache."""

from dataclasses import replace

import torch


def intent_position_fits(last_position, prompt_rows, reserved_output_rows, position_limit):
    """Upper-bound the next block's absolute positions for unpruned Qwen3-VL."""
    # Each new token advances the maximum MRoPE coordinate by at most one.
    # A video grid can share coordinates, making this bound conservative.
    return last_position + prompt_rows + reserved_output_rows < position_limit


def scheduler_trim(session, prefix, count):
    end = prefix + count
    if not (0 < prefix < end <= session.num_prompt_tokens <= session.num_computed_tokens):
        raise ValueError("Native Realization window cut lies outside the committed prompt")
    retained = []
    for mm in session.mm_features:
        a, b = mm.mm_position.offset, mm.mm_position.offset + mm.mm_position.length
        if b <= prefix:
            retained.append(mm)
        elif a >= end:
            retained.append(replace(mm, mm_position=replace(mm.mm_position, offset=a - count)))
        elif not (prefix <= a and b <= end):
            raise ValueError("Native Realization chunk cut splits an encoded video")
    session.mm_features = retained
    del session.prompt_token_ids[prefix:end]
    del session._all_token_ids[prefix:end]
    session.num_prompt_tokens -= count
    session.num_computed_tokens -= count
    # APC is disabled. Drop stale hashes; upstream regenerates them on append.
    session.block_hashes.clear()


def move_rows(cache, table, prefix, count, old, page_size):
    # vLLM FlashAttention packed cache: [physical page, KV head, row, K|V].
    rows = torch.arange(prefix + count, old, device=table.device)
    dest = rows - count
    view = cache.transpose(1, 2)
    view[table[dest // page_size], dest % page_size] = view[table[rows // page_size], rows % page_size]


def _resolve_rotary_emb(model):
    language_model = getattr(model, "language_model", None)
    decoder = getattr(language_model, "model", None)
    layers = getattr(decoder, "layers", None)
    if not layers:
        raise ValueError("Tight prefix window requires decoder layers with rotary_emb")
    rotary_emb = getattr(getattr(layers[0], "self_attn", None), "rotary_emb", None)
    if rotary_emb is None or not hasattr(rotary_emb, "cos_sin_cache"):
        raise ValueError("Tight prefix window requires MRotaryEmbedding with cos_sin_cache")
    return rotary_emb


def _apply_rope_fp32(
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    is_neox_style: bool,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply forward or exact inverse RoPE in FP32 on [..., prefix, heads, rotary_dim]."""
    if positions.numel() == 0:
        return k.float()
    max_pos = int(positions.max().item())
    if int(positions.min().item()) < 0 or max_pos >= cos_sin_cache.size(0):
        raise ValueError(
            f"Tight prefix RoPE positions [{int(positions.min().item())}, {max_pos}] "
            f"exceed cos_sin_cache size {cos_sin_cache.size(0)}"
        )
    cos_sin = cos_sin_cache.index_select(0, positions.to(cos_sin_cache.device)).to(device=k.device, dtype=torch.float32)
    cos, sin = cos_sin.chunk(2, dim=-1)
    # Broadcast over leading layer dim (if present) and KV head dim.
    shape = [1] * (k.ndim - 3) + [positions.numel(), 1, cos.size(-1)]
    cos = cos.view(*shape)
    sin = sin.view(*shape)
    kf = k.float()
    if is_neox_style:
        half = kf.size(-1) // 2
        x1, x2 = kf[..., :half], kf[..., half:]
    else:
        x1, x2 = kf[..., 0::2], kf[..., 1::2]
    if inverse:
        # Divide by cos^2 + sin^2 to exactly invert a BF16-rounded cos/sin matrix.
        denom = cos * cos + sin * sin
        y1 = (x1 * cos + x2 * sin) / denom
        y2 = (x2 * cos - x1 * sin) / denom
    else:
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin
    if is_neox_style:
        return torch.cat((y1, y2), dim=-1)
    return torch.stack((y1, y2), dim=-1).flatten(-2)


def _prefix_slot_indices(table: torch.Tensor, prefix: int, page_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    p_idx = torch.arange(prefix, device=table.device)
    return table[p_idx // page_size], p_idx % page_size


def _read_prefix_keys(kv_caches, table, prefix: int, rotary_dim: int) -> torch.Tensor:
    slots_by_page: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    layers = []
    for cache in kv_caches:
        page_size = cache.size(2)
        head_size = cache.size(-1) // 2
        if rotary_dim > head_size:
            raise ValueError(f"rotary_dim {rotary_dim} exceeds KV cache head_size {head_size}")
        slots = slots_by_page.get(page_size)
        if slots is None:
            slots = _prefix_slot_indices(table, prefix, page_size)
            slots_by_page[page_size] = slots
        block_idx, offset_idx = slots
        k_view = cache[..., :rotary_dim].transpose(1, 2)
        layers.append(k_view[block_idx, offset_idx])
    return torch.stack(layers, dim=0)


def _write_prefix_keys(kv_caches, table, prefix: int, rotated_keys: torch.Tensor) -> None:
    slots_by_page: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    rotary_dim = rotated_keys.size(-1)
    for layer_idx, cache in enumerate(kv_caches):
        page_size = cache.size(2)
        slots = slots_by_page.get(page_size)
        if slots is None:
            slots = _prefix_slot_indices(table, prefix, page_size)
            slots_by_page[page_size] = slots
        block_idx, offset_idx = slots
        k_view = cache[..., :rotary_dim].transpose(1, 2)
        k_view[block_idx, offset_idx] = rotated_keys[layer_idx].to(cache.dtype)


def rotate_prefix_window(runner, req_id: str, state, table: torch.Tensor, prefix: int, shift: int) -> None:
    """Keep system-prefix K adjacent to the earliest retained turn ([shift, shift + prefix - 1])."""
    if prefix <= 0 or shift <= 0:
        return
    if not runner.kv_caches:
        raise ValueError("Tight prefix window requires allocated KV caches")
    model = runner.model
    rotary_emb = _resolve_rotary_emb(model)
    rotary_dim = int(getattr(rotary_emb, "rotary_dim", 128))
    is_neox_style = bool(getattr(rotary_emb, "is_neox_style", True))
    cos_sin_cache = rotary_emb.cos_sin_cache

    raw_cache = getattr(model, "_prefix_raw_k_cache", None)
    if raw_cache is None:
        raw_cache = {}
        model._prefix_raw_k_cache = raw_cache

    entry = raw_cache.get(req_id)
    if entry is None:
        init_pos = torch.arange(prefix, device=table.device, dtype=torch.long)
        mrope = getattr(state, "mrope_positions", None)
        if mrope is not None:
            prefix_pos = mrope[:, :prefix] if mrope.ndim == 2 else mrope[:prefix]
            expected = init_pos.expand(prefix_pos.size(0), -1) if prefix_pos.ndim == 2 else init_pos
            if not torch.equal(prefix_pos.to(device=table.device, dtype=torch.long), expected):
                raise ValueError("Tight prefix window expects initial prefix positions to be 0..prefix-1")
        initial_k = _read_prefix_keys(runner.kv_caches, table, prefix, rotary_dim)
        raw_k = _apply_rope_fp32(
            initial_k,
            cos_sin_cache,
            init_pos,
            is_neox_style=is_neox_style,
            inverse=True,
        )
        raw_cache[req_id] = (prefix, raw_k)
    else:
        cached_prefix, raw_k = entry
        if cached_prefix != prefix:
            raise ValueError(f"Tight prefix length changed mid-request: {cached_prefix} -> {prefix}")

    target_pos = torch.arange(shift, shift + prefix, device=table.device, dtype=torch.long)
    rotated_k = _apply_rope_fp32(
        raw_k,
        cos_sin_cache,
        target_pos,
        is_neox_style=is_neox_style,
        inverse=False,
    )
    _write_prefix_keys(runner.kv_caches, table, prefix, rotated_k)


def apply_window(runner, scheduler_output):
    tight_prefix = bool(getattr(getattr(runner, "model", None), "_duplex_tight_prefix_window", False))
    for new in scheduler_output.scheduled_new_reqs:
        meta = (getattr(new, "model_intermediate_buffer", None) or {}).get("meta", {})
        shift = meta.get("realization_rope_shift", 0)
        if not shift:
            continue
        prefix = meta["realization_prefix"]
        state = runner.requests[new.req_id]
        state.mrope_positions[:, prefix:] += shift
        state.mrope_position_delta += shift
        if drop := meta.get("realization_drop"):
            old = new.num_computed_tokens + drop
            table = torch.as_tensor(new.block_ids[0], dtype=torch.long, device=runner.device)
            for cache in runner.kv_caches:
                move_rows(cache, table, prefix, drop, old, cache.size(2))
            if tight_prefix:
                rotate_prefix_window(runner, new.req_id, state, table, prefix, shift)
