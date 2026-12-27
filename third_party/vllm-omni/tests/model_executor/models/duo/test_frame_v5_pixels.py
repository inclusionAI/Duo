# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the Intent receipt, expected video placeholders and vLLM preprocessing size."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

from vllm_omni.model_executor.models.duo.frame_v5 import NativeFrameV5Serializer

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class Tokenizer:
    all_special_ids = []

    def __init__(self, **options):
        self.duplex_protocol_manifest = {"training_options": options}

    def encode(self, text, **kwargs):
        return [1] * text.count("<|video_pad|>")


def serializer(processor, tokenizer, **kwargs):
    return NativeFrameV5Serializer(tokenizer, processor, assistant_description="Speaker", total_frames=34, **kwargs)


@pytest.mark.parametrize("value", [262144, [262144]])
def test_video_budget_follows_receipt_for_grid_and_preprocessing(monkeypatch, value):
    model = SimpleNamespace(Qwen3VLMultiModalProcessor=SimpleNamespace(_expands_only_video_token=lambda p: True))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.qwen3_vl", model)
    processor = SimpleNamespace(video_processor=Qwen3VLVideoProcessor())
    initial = dict(processor.video_processor.size)
    tokenizer = Tokenizer(video_cache_contract={"max_pixels": value})
    fast = serializer(processor, tokenizer, grid_only=True)
    full = serializer(processor, tokenizer)
    control = serializer(processor, tokenizer, max_pixels=16384)
    assert processor.video_processor.size == initial
    frames = np.zeros((17, 384, 320, 3), dtype=np.uint8)
    for start in (0, 17):
        predicted = fast.fragment(frames, frame_start=start)
        actual = full.fragment(frames, frame_start=start)
        assert predicted.expected_token_ids == actual.expected_token_ids == [1] * 108
        for fragment in (predicted, actual):
            assert fragment.prompt["mm_processor_kwargs"]["size"]["longest_edge"] == 262144
    assert len(control.fragment(frames, frame_start=0).expected_token_ids) == 9


@pytest.mark.parametrize(
    "contract",
    [
        None,
        {},
        {"max_pixels": []},
        {"max_pixels": [16384, 262144]},
        {"max_pixels": "262144"},
        {"max_pixels": True},
        {"max_pixels": -1},
    ],
)
def test_invalid_receipt_does_not_fall_back(contract):
    with pytest.raises(ValueError, match="video_cache_contract.max_pixels"):
        serializer(None, Tokenizer(video_cache_contract=contract))


def test_pre_contract_adapters_keep_original_budget():
    processor = SimpleNamespace(video_processor=SimpleNamespace())
    assert serializer(processor, Tokenizer()).size["longest_edge"] == 16384


@pytest.mark.parametrize("version", ["v2", "legacy"])
def test_intent_prefix_shared_rows(version):
    class OffsetTokenizer(Tokenizer):
        duplex_chunk_token = "<chunk_708>"

        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"] + "\n<wait>"

        def __call__(self, text, **kwargs):
            return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}

        def encode(self, text, **kwargs):
            return list(map(ord, text))

    tokenizer = OffsetTokenizer(explicit_speak_token=True)
    obj = serializer(
        SimpleNamespace(video_processor=SimpleNamespace()), tokenizer, duo_legacy=True, prompt_version=version
    )
    shared = "".join(chr(obj.prefix[i]) for i in obj.shared_offsets)
    cue = "In this chunk, the assistant should say:" if version == "legacy" else ""
    facts = "Speaker" if version == "legacy" else "Identity and appearance: Speaker"
    assert shared == facts + cue
    assert obj.shared_lengths == (len(facts), len(cue))
    assert obj.bootstrap_offset is None
