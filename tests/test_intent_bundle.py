import hashlib
import json

import pytest

from duo.config import load_service_config
from duo.models.intent.bundle import read_protocol, video_budget


def test_protocol_selection_and_training_identity(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"weights": {"intent_adapter": str(adapter)}}))
    service = load_service_config(config)
    training = adapter / "protocol_manifest.json"
    original = {"chunk_tokens": {"708": {"text": "<chunk_708>", "id": 151679}}}
    training.write_text(json.dumps(original))
    assert service.intent_protocol_path() == str(training)
    assert read_protocol(adapter, training) == (original, training)
    assert video_budget(original) == 16384

    clock = adapter / "adapters-384.pt"
    clock.write_bytes(b"test")
    serving = adapter / "serving.protocol.json"
    receipt = dict(
        original,
        intent_version="2.1.3",
        intent_c2_clock_off=clock.name,
        intent_c2_sha256=hashlib.sha256(clock.read_bytes()).hexdigest(),
    )
    serving.write_text(json.dumps(receipt))
    assert service.intent_protocol_path() == str(serving)
    for path in (serving, training):
        assert read_protocol(adapter, path) == (receipt, training)
    stale = tmp_path / "stale.json"
    stale.write_text("{}")
    with pytest.raises(ValueError, match="differs"):
        read_protocol(adapter, stale)
    clock.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="C2"):
        read_protocol(adapter, serving)
    clock.unlink()
    with pytest.raises(ValueError, match="C2"):
        read_protocol(adapter, training)


@pytest.mark.parametrize("value", [262144, [262144]])
def test_intent_video_budget(value):
    contract = {"max_pixels": value}
    protocol = {"training_options": {"video_cache_contract": contract}}
    assert video_budget(protocol) == 262144
    contract["max_pixels"] = [16384, 262144]
    with pytest.raises(ValueError, match="budget"):
        video_budget(protocol)


def test_clock_off_cached_decode_matches_full_prefill():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import DynamicCache
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLTextAttention,
        Qwen3VLTextConfig,
    )

    from duo.models.intent.c2 import ClockOffAttention

    config = Qwen3VLTextConfig(
        hidden_size=32,
        head_dim=128,
        num_attention_heads=64,
        num_key_value_heads=8,
        num_hidden_layers=1,
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        base = Qwen3VLTextAttention(config, layer_idx=0).eval()
        state = {
            "0.q.weight": torch.randn(16, 128) * 0.1,
            "0.k.weight": torch.randn(16, 128) * 0.1,
            "0.gate": torch.randn(64),
        }
        layer = ClockOffAttention(base, state, 0).eval()
        layer.first_user = 2
        x = torch.randn(1, 5, 32)
        angle = torch.randn(1, 5, 64).repeat(1, 1, 2)
        mask = torch.full((1, 1, 5, 5), float("-inf")).triu(1)

    def run(cache, start, end):
        phase = angle[:, start:end]
        return layer(
            x[:, start:end], (phase.cos(), phase.sin()), mask[:, :, start:end, :end], cache
        )[0]

    with torch.no_grad():
        full = run(DynamicCache(), 0, 5)
        cache = DynamicCache()
        chunks = [run(cache, a, b) for a, b in [(0, 2), (2, 4), (4, 5)]]
        torch.testing.assert_close(torch.cat(chunks, dim=1), full, atol=1e-5, rtol=1e-5)
        plain = run(None, 0, 5)
        torch.testing.assert_close(plain[:, :2], full[:, :2])
        assert not torch.allclose(plain[:, 2:], full[:, 2:])
        keys = cache.layers[0].keys
        assert keys.shape == (1, 8, 5, 144)
        assert not keys[..., :2, 128:].any()
        expected = base.k_norm(base.k_proj(x).view(1, 5, 8, 128)).transpose(1, 2)
        expected = torch.nn.functional.linear(expected, state["0.k.weight"])
        torch.testing.assert_close(keys[..., 2:, 128:], expected[..., 2:, :])
