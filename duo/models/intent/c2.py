"""Duo 1.2 C2 for Qwen3-VL. Only the original 128 channels use RoPE."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ClockOffAttention(nn.Module):
    def __init__(self, attention, state, index):
        super().__init__()
        self.attention = attention
        self.first_user = None
        weight = attention.q_norm.weight
        for name, shape in (("q", (16, 128)), ("k", (16, 128)), ("gate", (64,))):
            key = f"{index}.{name}" + ("" if name == "gate" else ".weight")
            value = state[key]
            if (
                value.shape != shape
                or value.dtype != torch.float32
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"Invalid Intent C2 parameter {key}")
            dtype = torch.float32 if name == "gate" else weight.dtype
            self.register_buffer(
                name, value.to(device=weight.device, dtype=dtype), persistent=False
            )

    def forward(
        self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs
    ):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            ALL_ATTENTION_FUNCTIONS,
            apply_rotary_pos_emb,
            eager_attention_forward,
        )

        attn = self.attention
        # The uncached original-prompt extraction must remain the unadapted base.
        if past_key_values is None:
            return attn(hidden_states, position_embeddings, attention_mask, **kwargs)
        if self.first_user is None:
            raise RuntimeError("Missing first user boundary for Intent C2")
        batch, length = hidden_states.shape[:2]
        shape = (batch, length, -1, 128)
        q = attn.q_norm(attn.q_proj(hidden_states).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(hidden_states).view(shape)).transpose(1, 2)
        v = attn.v_proj(hidden_states).view(shape).transpose(1, 2)
        # Count physical tokens, including video pads. M-RoPE positions do not count them.
        offset = past_key_values.get_seq_length(attn.layer_idx)
        prefix = (torch.arange(length, device=q.device) + offset < self.first_user)[
            None, None, :, None
        ]
        dq = F.linear(q, self.q).float() * self.gate[None, :, None, None] * math.sqrt(8)
        dk = F.linear(k, self.k)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        q = torch.cat((q, dq.masked_fill(prefix, 0).to(q.dtype)), dim=-1)
        k = torch.cat((k, dk.masked_fill(prefix, 0)), dim=-1)
        k, v = past_key_values.update(k, F.pad(v, (0, 16)), attn.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(
            attn.config._attn_implementation, eager_attention_forward
        )
        output, weights = attention(
            attn, q, k, v, attention_mask, dropout=0.0, scaling=attn.scaling, **kwargs
        )
        return attn.o_proj(output[..., :128].reshape(batch, length, -1)), weights


def install_clock(layers, path):
    if len(layers) != 64:
        raise ValueError("Duo 1.2 expects 64 Intent layers")
    state = torch.load(path, map_location="cpu", weights_only=True)["clock"]
    for index, layer in enumerate(layers[56:]):
        layer.self_attn = ClockOffAttention(layer.self_attn, state, index).eval()
