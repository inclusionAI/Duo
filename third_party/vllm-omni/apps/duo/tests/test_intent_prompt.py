# SPDX-License-Identifier: Apache-2.0
"""Exercise the standalone renderer without loading vLLM or GPU dependencies."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "vllm_omni/model_executor/models"))
from duo.frame_v5 import NativeFrameV5Serializer  # noqa: E402
from duo.intent_prompt import V2_PREFIX, V2_SUFFIX, normalize_description, parse_prompt, render_prompt  # noqa: E402


class IntentPromptTest(unittest.TestCase):
    def test_raw_and_edited_prompts(self):
        raw = '  外套印着 "NY"\n\n随后转身。\r\n  '
        for version, body in (("legacy", raw), ("v2", '  外套印着 "NY"  随后转身。   ')):
            with self.subTest(version=version):
                prompt = render_prompt(raw, version)
                start, end = prompt.shared_span
                self.assertEqual(prompt.text[start:end], '"' + body)
                self.assertEqual(prompt.text[end : end + 2], '"\n')
                self.assertNotEqual(prompt.text[end + 2], "\n")
                self.assertNotIn("Additional conversation instructions", prompt.text)
                if version == "v2":
                    self.assertEqual(prompt.text, f'{V2_PREFIX}Identity and appearance: "{body}"{V2_SUFFIX}')
                self.assertEqual(parse_prompt(prompt.text), prompt)
                edited = prompt.text.replace("You are", "You really are") + "\nKeep replies brief."
                parsed = parse_prompt(edited)
                self.assertEqual(parsed.text, edited)
                self.assertEqual(edited[slice(*parsed.shared_span)], '"' + body)

    def test_fields_follow_a_single_order(self):
        fields = dict(initial_pose="坐下。", environment=" ", appearance="女孩。", voice="轻声。")
        for version in ("legacy", "v2"):
            self.assertEqual(render_prompt(fields, version), render_prompt("女孩。\n轻声。\n坐下。", version))
            self.assertEqual(render_prompt({"voice": "轻声。"}, version), render_prompt("轻声。", version))

    def test_legacy_body_can_quote_a_label(self):
        prompt = render_prompt('第一行\nIdentity and appearance: "NY"\n第三行', "legacy")
        self.assertEqual(parse_prompt(prompt.text), prompt)

    def test_import_old_v2_message(self):
        old = V2_PREFIX + "Identity and appearance: 女孩。\nInitial pose: 坐下。" + V2_SUFFIX + "\n简短回复。"
        self.assertEqual(parse_prompt(old).text, render_prompt("女孩。\n坐下。", "v2").text + "\n简短回复。")

    def test_legacy_edited_instructions_and_windows_line_endings(self):
        prompt = render_prompt("你好", "legacy")
        edited = prompt.text.split("\nBegin every")[0] + '\nSay "hello"\nThen listen.'
        for text in (prompt.text.replace("\n", "\r\n"), edited):
            parsed = parse_prompt(f"<|im_start|>system\r\n{text}<|im_end|>")
            self.assertEqual(parsed.text, text)
            self.assertEqual(text[slice(*parsed.shared_span)], '"你好')

    def test_old_v2_quoted_first_field(self):
        old = V2_PREFIX + 'Identity and appearance: "NY"\nInitial pose: 坐下。' + V2_SUFFIX
        self.assertEqual(parse_prompt(old), render_prompt('"NY" 坐下。', "v2"))

    def test_shared_rows_keep_opening_quote_and_exclude_merged_closing_quote(self):
        for version in ("legacy", "v2"):
            prompt = render_prompt("NY.", version)
            text = "<|im_start|>system\n" + prompt.text
            opening = text.index('"')
            # Simulate the tokenizer's leading space + quote and period + quote tokens.
            boundaries = [0, opening - int(version == "v2"), opening + 1, opening + 3, opening + 5, len(text)]
            tokenizer = Mock(duplex_protocol_manifest={"training_options": {"explicit_speak_token": True}})
            tokenizer.apply_chat_template.return_value = text
            tokenizer.return_value = {"input_ids": list(range(5)), "offset_mapping": zip(boundaries, boundaries[1:])}
            frame = NativeFrameV5Serializer(
                tokenizer, Mock(), assistant_description="NY.", total_frames=17, duo_legacy=True, prompt_version=version
            )
            self.assertEqual(frame.shared_offsets, [1, 2])
            self.assertEqual(frame.shared_lengths, (2, 0))

    def test_invalid_inputs(self):
        for value in ("  ", {"voice": "  "}, "正文<wait>"):
            with self.assertRaises(ValueError):
                normalize_description(value)
