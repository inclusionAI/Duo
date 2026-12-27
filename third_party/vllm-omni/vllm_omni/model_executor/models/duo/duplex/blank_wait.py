# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-call policy for staying quiet after an answered user turn."""

from dataclasses import dataclass


@dataclass
class BlankWaitGuard:
    threshold: int = 4
    seen_user: bool = False
    # None means the latest user text has not received any spoken content.
    waits_after_reply: int | None = None

    def __post_init__(self):
        if type(self.threshold) is not int or self.threshold < 0:
            raise ValueError("intent_blank_wait_threshold must be a nonnegative integer")

    def begin_block(self, *, has_text: bool) -> bool:
        """Return whether this block must prefill WAIT, before Intent sampling."""
        if has_text:
            self.seen_user = True
            self.waits_after_reply = None
            return False
        if not self.threshold:
            return False
        return not self.seen_user or (self.waits_after_reply is not None and self.waits_after_reply >= self.threshold)

    def record(self, *, waited: bool, text: str):
        """Record a model decision, excluding forced waits and delayed playback."""
        if not self.threshold or not self.seen_user:
            return
        if self.waits_after_reply is not None:
            self.waits_after_reply = self.waits_after_reply + 1 if waited else 0
        elif not waited and any(c.isalnum() for c in text):
            self.waits_after_reply = 0
