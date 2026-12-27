# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Duo system messages shared by the standalone gateway and Intent engine."""

import re
from dataclasses import dataclass

FIELDS = ("appearance", "environment", "voice", "initial_pose")
LEGACY_PREFIX = (
    "<chunk_708> You are the assistant in a real-time full-duplex video call.\n"
    "The assistant's visual appearance and scene are described as follows:\n"
)
LEGACY_SUFFIX = (
    "\nBegin every speaking chunk with <speak>. Output <wait> "
    "if the assistant is waiting or continuing an unfinished utterance.\n"
    "In this chunk, the assistant should say:"
)
V2_PREFIX = (
    "<chunk_708> You are the assistant in a real-time full-duplex video call.\n"
    "The video frames supplied with each chunk come from the USER camera. They show the user and the "
    "user's surroundings, not you. When answering about the user's location, appearance, actions, or "
    "surroundings, rely on those frames.\n"
    "The assistant facts configured by the user before the call are:\n"
)
V2_SUFFIX = (
    "\n"
    "Reply in the language of the user's current question or request unless the user has explicitly "
    "specified a reply language.\n"
    "Begin every speaking chunk with <speak>, including when continuing your own reply. Follow <speak> "
    "with the words to say in that chunk.\n"
    "When silent or listening, output only <wait>. <wait> means you are silent in this chunk.\n"
    "While the user is still speaking, output <wait> in every chunk. If the user only gives a brief "
    "acknowledgment during your ongoing reply, you may continue that reply.\n"
    "If the user explicitly asks you to stop speaking, stop your current reply immediately. Output <wait>"
    " in every chunk until the user finishes asking a new question, including during pauses and while the"
    " new question is still in progress.\n"
    "Respond promptly when the user finishes asking a question. In ordinary conversation, respond "
    "promptly to a completed greeting as well."
)


@dataclass(frozen=True)
class IntentPrompt:
    text: str
    shared_span: tuple[int, int]  # Character offsets [opening quote, closing quote).


def normalize_description(value: str | dict) -> str:
    if isinstance(value, dict):
        value = "\n".join(s for k in FIELDS if isinstance(s := value.get(k), str) and s.strip())
    if not isinstance(value, str) or not value.strip():
        raise ValueError("请至少提供一项人物设定")
    if any(token in value for token in ("<|", "<chunk_", "<wait>", "<speak>", "<blank>")):
        raise ValueError("人物描述不能包含协议控制符")
    return value


def render_prompt(value: str | dict, version: str, *, explicit_speak: bool = True) -> IntentPrompt:
    body = normalize_description(value)
    if version == "legacy":
        prefix, suffix = LEGACY_PREFIX, LEGACY_SUFFIX
        if not explicit_speak:
            suffix = suffix.replace(
                "Begin every speaking chunk with <speak>.", "Predict what the assistant should say in the next chunk."
            )
    elif version == "v2":
        prefix, suffix = V2_PREFIX + "Identity and appearance: ", V2_SUFFIX
        body = re.sub(r"\r\n?|\n", " ", body)
    else:
        raise ValueError(f"Unknown intent_system_prompt_version: {version}")
    return IntentPrompt(f'{prefix}"{body}"{suffix}', (len(prefix), len(prefix) + 1 + len(body)))


def parse_prompt(text: str) -> IntentPrompt:
    """Only for explicitly supplied full system messages. Keep edited instructions intact."""
    text = re.sub(r"^<\|im_start\|>system\r?\n", "", text.strip()).removesuffix("<|im_end|>").rstrip()
    if not text.startswith("<chunk_708>") or "<|" in text:
        raise ValueError("请只提供一条以 <chunk_708> 开头的 system 消息")

    # Match the first description header, never a label quoted inside the body.
    header = re.search(r'described as follows:\s*(?=")|^Identity and appearance: (?=")', text, re.MULTILINE)
    labels = ("Identity and appearance", "Initial scene", "Voice and speaking style", "Initial pose")
    # Old v2 can have a quoted first field followed by other labeled fields.
    second_label = text[len(V2_PREFIX) :].partition("\n")[2].partition(":")[0]
    old_fields = text.startswith(V2_PREFIX) and second_label in labels[1:]
    if header and not old_fields:
        start = header.end()
        if header[0].startswith("Identity"):
            line = text[start:].partition("\n")[0].removesuffix("\r")
            end = start + len(line) - 1
        else:
            # A legacy body may itself contain quoted lines. Prefer the speech instruction boundary.
            body = text[start + 1 :]
            closing = re.search(r'"\r?\n(?:Begin every speaking chunk|Predict what the assistant|In this chunk,)', body)
            closing = closing or re.search(r'"(?:\r?\n|$)', body)
            end = start + 1 + closing.start() if closing else -1
        if end <= start or text[end] != '"':
            raise ValueError("请保留人物描述的前后双引号")
        normalize_description(text[start + 1 : end])
        return IntentPrompt(text, (start, end))

    # Import a previously saved four-field v2 message, preserving its custom instructions.
    if text.startswith(V2_PREFIX):
        facts, marker, tail = text[len(V2_PREFIX) :].partition("\n" + V2_SUFFIX.splitlines()[1])
        names = dict(zip(labels, FIELDS, strict=True))
        if not marker:
            raise ValueError("请保留原 v2 模板的语言指令")
        fields = {}
        for line in facts.splitlines():
            if not line.strip():
                continue
            label, _, value = line.partition(":")
            key = names.get(label.strip())
            if not key or key in fields:
                raise ValueError("请保留 v2 人物字段和语言指令")
            fields[key] = value.removeprefix(" ")
        prompt = render_prompt(fields, "v2")
        return IntentPrompt(prompt.text.removesuffix(V2_SUFFIX) + marker + tail, prompt.shared_span)

    raise ValueError("完整 system 消息需保留人物描述标签和前后双引号")
