# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Language priors for fresh streaming ASR headers."""

import math

from vllm.v1.sample.logits_processor import AdapterLogitsProcessor


class LanguageBias(AdapterLogitsProcessor):
    """Apply a prior only between the generated 'language' and its label."""

    def is_argmax_invariant(self):
        return False

    def new_req_logits_processor(self, params):
        prior = (params.extra_args or {}).get("duo_asr_prior")
        if not prior:
            return None
        marker, biases = prior

        def apply(output_ids, logits):
            if len(output_ids) == 1 and output_ids[0] == marker:
                for token, bias in biases:
                    logits[token].add_(bias)
            return logits

        return apply


class LanguagePrior:
    """Use raw model evidence, never the biased score, for cross-window memory."""

    def __init__(self, tokenizer, chinese, english, previous):
        marker, zh, tag = tokenizer.encode("language Chinese<asr_text>", add_special_tokens=False)
        _, en, _ = tokenizer.encode("language English<asr_text>", add_special_tokens=False)
        self.marker, self.tag = marker, tag
        self.biases = {zh: chinese, en: english}
        self.previous = previous

    def configure(self, params, previous):
        biases = self.biases.copy()
        if previous is not None:
            biases[previous] = biases.get(previous, 0.0) + self.previous
        params.logprobs = 5
        params.extra_args = {**(params.extra_args or {}), "duo_asr_prior": (self.marker, list(biases.items()))}

    def candidate(self, completion):
        ids = completion.token_ids
        # Do not promote a partial multi-token label or a close call.
        if len(ids) < 3 or ids[0] != self.marker or ids[2] != self.tag or not completion.logprobs:
            return None
        chosen = ids[1]
        if completion.logprobs[1][chosen].logprob >= math.log(0.7):
            return chosen
        return None

    def diagnostics(self, completion):
        ids = completion.token_ids
        if len(ids) < 2 or ids[0] != self.marker or not completion.logprobs:
            return {}
        return {
            "language_token_id": ids[1],
            "language_raw_logprobs": {k: v.logprob for k, v in completion.logprobs[1].items()},
        }
