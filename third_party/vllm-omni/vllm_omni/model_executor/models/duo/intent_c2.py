# SPDX-License-Identifier: Apache-2.0
"""C2 Step96 clock_off for the final eight Qwen3-VL Intent layers."""

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

FIRST_LAYER = 56
HEAD_DIM = 128
EXTRA_DIM = 16
CACHE_DIM = HEAD_DIM + EXTRA_DIM
SCALE = HEAD_DIM**-0.5


def load_clock(path: Path) -> dict[str, torch.Tensor]:
    state = torch.load(path, map_location="cpu", weights_only=True)["clock"]
    shapes = {"q.weight": (16, 128), "k.weight": (16, 128), "gate": (64,)}
    expected = {f"{i}.{name}": shape for i in range(8) for name, shape in shapes.items()}
    # The training module also serialized eight rotation frequency buffers.
    # clock_off never consumes them.
    if set(state) - {f"{i}.freq" for i in range(8)} != set(expected):
        raise ValueError("C2 clock requires exactly eight sets of Q/K projections and gates")
    for key, shape in expected.items():
        value = state[key]
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != shape
            or value.dtype != torch.float32
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Invalid C2 clock parameter {key}")
    return state


class C2Mask(nn.Module):
    """One address shared by all layers and all graph sizes on this worker."""

    def __init__(self, capacity, device):
        super().__init__()
        self.register_buffer("enabled", torch.zeros(capacity, device=device, dtype=torch.bool), persistent=False)

    def prepare(self, computed, scheduled, extra_args):
        self.enabled.zero_()
        offset = 0
        for done, size, args in zip(computed, scheduled, extra_args, strict=True):
            start = args.get("intent_first_user")
            if type(start) is not int or start < 0:
                raise ValueError("C2 requires the first user token offset for every request")
            end = offset + int(size)
            if end > self.enabled.numel():
                raise ValueError("C2 schedule exceeds mask capacity")
            first = offset + max(0, start - int(done))
            if first < end:
                self.enabled[first:end].fill_(True)
            offset = end


class ClockOff(nn.Module):
    def __init__(self, state, layer, tp_size, tp_rank, device, dtype):
        super().__init__()
        if not FIRST_LAYER <= layer < 64 or tp_size not in (1, 2, 4, 8) or not 0 <= tp_rank < tp_size:
            raise ValueError("Invalid C2 layer or tensor-parallel partition")
        key = f"{layer - FIRST_LAYER}."
        for name in ("q", "k"):
            weight = state[key + name + ".weight"].to(device=device, dtype=dtype)
            self.register_buffer(name, weight, persistent=False)
        gate = state[key + "gate"].chunk(tp_size)[tp_rank]
        self.register_buffer("gate", gate.to(device=device), persistent=False)

    def forward(self, q, k, enabled):
        disabled = ~enabled[:, None, None]
        dq = F.linear(q, self.q).float()
        dq = dq * self.gate[None, :, None] * math.sqrt(HEAD_DIM / EXTRA_DIM)
        dk = F.linear(k, self.k)
        return dq.masked_fill(disabled, 0).to(q.dtype), dk.masked_fill(disabled, 0)


class C2Attention(nn.Module):
    """Keep base projection names so native weight loading and fixed LoRA still apply."""

    def __init__(self, original, attention, branch, mask):
        super().__init__()
        self.qkv_proj = original.qkv_proj
        self.o_proj = original.o_proj
        self.q_norm = original.q_norm
        self.k_norm = original.k_norm
        self.rotary_emb = original.rotary_emb
        self.q_size = original.q_size
        self.kv_size = original.kv_size
        self.attn = attention
        self.branch = branch
        self.mask = mask

    def forward(self, positions, hidden_states):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        n = q.shape[0]
        q = self.q_norm(q.view(n, -1, HEAD_DIM))
        k = self.k_norm(k.view(n, -1, HEAD_DIM))
        # Native rotary can mutate its inputs. Project before invoking it.
        dq, dk = self.branch(q, k, self.mask.enabled[:n])
        qr, kr = self.rotary_emb(positions, q.flatten(1), k.flatten(1))
        q = torch.cat((qr.view_as(q), dq), dim=-1)
        k = torch.cat((kr.view_as(k), dk), dim=-1)
        v = F.pad(v.view(n, -1, HEAD_DIM), (0, EXTRA_DIM))
        result = self.attn(q.flatten(1), k.flatten(1), v.flatten(1))
        heads = result.view(n, -1, CACHE_DIM)[..., :HEAD_DIM]
        output, _ = self.o_proj(heads.flatten(1))
        return output


def install_c2(decoder, config, path):
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
    from vllm.model_executor.layers.attention import Attention

    tp = get_tensor_model_parallel_world_size()
    rank = get_tensor_model_parallel_rank()
    if len(decoder.layers) != 64 or tp not in (1, 2, 4, 8):
        raise ValueError("C2 requires the full 64-layer decoder with contiguous TP heads")
    state = load_clock(Path(path))
    device = decoder.embed_tokens.weight.device
    mask = C2Mask(config.scheduler_config.max_num_batched_tokens, device)
    registry = config.compilation_config.static_forward_context
    for i in range(FIRST_LAYER, 64):
        layer = decoder.layers[i]
        original = layer.self_attn
        old = original.attn
        if (old.head_size, old.num_heads * tp, old.num_kv_heads * tp) != (128, 64, 8):
            raise ValueError("C2 requires 64 Q and 8 KV heads of width 128")
        branch = ClockOff(state, i, tp, rank, device, config.model_config.dtype)
        # Recreate the native backend before cache planning, under the same
        # layer name. Changing head_size in place would leave stale kernels.
        if registry.get(old.layer_name) is not old:
            raise RuntimeError("Unexpected Intent attention registration")
        del registry[old.layer_name]
        attention = Attention(
            old.num_heads,
            CACHE_DIM,
            SCALE,
            num_kv_heads=old.num_kv_heads,
            cache_config=config.cache_config,
            prefix=old.layer_name,
            attn_type=old.attn_type,
        )
        layer.self_attn = C2Attention(original, attention, branch, mask)
    return mask
