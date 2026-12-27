# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import pytest
import torch

from vllm_omni.model_executor.models.duo.token_mask import normalize_action_logits

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_reference_greedy_action_commits_only_executed_body_rows():
    logits = torch.full((6, 10), -20.0)
    for row, best in enumerate((7, 3, 2, 5, 5, 5)):
        logits[row, best] = 2.0
    # generated rows, body cap, WAIT, SPEAK, EOS
    config = torch.tensor([[n, 4, 2, 3, 1] for n in (0, 0, 0, 1, 4, 2)])
    normalize_action_logits(logits, torch.tensor([0, 0, 0, 2, 9, 9]), config)
    assert logits.argmax(-1).tolist() == [2, 3, 2, 1, 1, 5]


def test_assistant_bigram_penalty_skips_user_tokens_and_wait_boundaries():
    from vllm_omni.model_executor.models.duo.token_mask import (
        apply_assistant_bigram_penalty,
        assistant_bigram_pairs,
    )

    pairs = assistant_bigram_pairs([(0, (2, 3)), (2, (4, 5, 7)), (3, (8, 9))], {9}, {5})
    assert pairs == [(2, 3), (5, 7), (7, 8)]
    logits = torch.zeros(2, 10)
    apply_assistant_bigram_penalty(
        logits, torch.tensor([2, 4]), torch.tensor([(0, *pair) for pair in pairs]), torch.full((len(pairs),), 2.0)
    )
    assert logits[0, 3] == -2
    assert torch.count_nonzero(logits) == 1

def test_assistant_repeat_memory_survives_waits_but_respects_kv_eviction():
    from vllm_omni.model_executor.models.duo.token_mask import assistant_bigram_pairs

    speech = [(637, (3837, 99487, 101045)), (668, (5, 6))]
    assert assistant_bigram_pairs(speech, {3837}, set()) == [(5, 6), (99487, 101045)]
    assert assistant_bigram_pairs(speech, {3837}, {101045}) == [(5, 6)]
    assert assistant_bigram_pairs(speech, {3837}, set(), first_retained_block=638) == [(5, 6)]


@pytest.mark.parametrize(
    "text,expected",
    [("你觉得呢？  ", 0.5), ("Ready?\n", 0.5), ("", 0.0), ("好。", 0.0), ("什么？\n等一下", 0.0)],
)
def test_question_speak_bias_uses_current_chunk_suffix(text, expected):
    from vllm_omni.model_executor.models.duo.token_mask import question_speak_bias

    assert question_speak_bias(text, 0.5) == expected
    assert question_speak_bias(text, 0.0) == 0.0


def test_question_bias_only_affects_initial_action_in_mixed_batch():
    # WAIT=2, SPEAK=3, EOS=1. Include a body token, a forced wait and a partial prefill.
    config = torch.tensor([[n, 4, 2, 3, 1] for n in (0, 0, 0, 1, 0, 0, -1)] + [[-1, 0, 0, 0, 0]])
    logits = torch.zeros(8, 10)
    logits[:, 2] = 2.25
    logits[:, 3] = 2.0
    logits[2, 2] = 3.0  # A strong WAIT still wins.
    logits[4, 7] = 2.375  # Compare the biased score before invalid-action fallback.
    logits[5, 7] = 3.0
    logits[7, 1:] = -float("inf")  # Pre-filled WAIT has no action config.
    original = logits.clone()
    bias = torch.tensor([0.5, 0, 0.5, 0.5, 0.5, 0.5, 0.5, 0])
    normalize_action_logits(logits, torch.tensor([9] * 8), config, speak_bias=bias)
    assert logits.argmax(-1).tolist() == [3, 2, 2, 2, 3, 2, 2, 0]
    torch.testing.assert_close(logits[[1, 3, 6, 7]], original[[1, 3, 6, 7]])
    assert logits[0, 3] == 2.5
