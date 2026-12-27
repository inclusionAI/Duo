# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for native Intent blank turns."""

import pytest

from vllm_omni.model_executor.models.duo.duplex.blank_wait import BlankWaitGuard

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def wait(guard, n):
    for _ in range(n):
        assert not guard.begin_block(has_text=False)
        guard.record(waited=True, text="")


def test_silence_then_slow_first_reply():
    guard = BlankWaitGuard()
    assert guard.begin_block(has_text=False)
    assert not guard.begin_block(has_text=True)
    guard.record(waited=True, text="")
    wait(guard, 30)
    for empty in ("", "，？！", "  ", "🙂"):
        assert not guard.begin_block(has_text=False)
        guard.record(waited=False, text=empty)
        wait(guard, 8)
    assert guard.waits_after_reply is None


def test_hold_next_blank_and_release_on_current_text():
    guard = BlankWaitGuard()
    assert not guard.begin_block(has_text=True)
    guard.record(waited=False, text="好")
    wait(guard, 4)
    for _ in range(30):
        assert guard.begin_block(has_text=False)
    assert guard.waits_after_reply == 4
    assert not guard.begin_block(has_text=True)
    guard.record(waited=True, text="")
    wait(guard, 10)
    assert not guard.begin_block(has_text=False)
    guard.record(waited=False, text="2")
    wait(guard, 4)
    assert guard.begin_block(has_text=False)


def test_broken_streak_and_new_input_before_lock():
    guard = BlankWaitGuard(3)
    assert not guard.begin_block(has_text=True)
    guard.record(waited=False, text="Hi")
    wait(guard, 2)
    assert not guard.begin_block(has_text=False)
    guard.record(waited=False, text="again")
    wait(guard, 2)
    assert not guard.begin_block(has_text=True)
    guard.record(waited=True, text="")
    wait(guard, 5)
    assert guard.waits_after_reply is None


def test_disabled():
    guard = BlankWaitGuard(0)
    assert not guard.begin_block(has_text=False)
    assert not guard.begin_block(has_text=True)
    guard.record(waited=False, text="好")
    wait(guard, 10)


@pytest.mark.parametrize("value", [-1, 2.5, True, "4"])
def test_invalid_threshold(value):
    with pytest.raises(ValueError, match="intent_blank_wait_threshold"):
        BlankWaitGuard(value)
