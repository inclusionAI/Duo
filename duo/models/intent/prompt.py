"""Duo 1.2 system prefix and optional original-Intent prompt extraction."""

import copy
import time

from ...serving.common import atomic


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


def v2_prefix(stream, description):
    """Match the vLLM-Omni v2 message and shared layer-50 span, including the opening quote."""
    body = " ".join(description.splitlines())
    head = V2_PREFIX + "Identity and appearance: "
    stream.system = f'{head}"{body}"{V2_SUFFIX}'
    messages = [
        {"role": "system", "content": stream.system},
        {"role": "assistant", "content": "<wait>"},
    ]
    rendered = stream.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    encoded = stream.tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    start = rendered.index(stream.system) + len(head)
    stop = start + 1 + len(body)
    keep = [start < end <= stop for _, end in encoded["offset_mapping"]]
    rows = sum(keep)
    if not rows or encoded["input_ids"] != stream.prompt(messages):
        raise ValueError("Invalid Intent v2 prefix or shared description")
    group = {
        "start": 0,
        "end": rows,
        "section": "assistant_description",
        "block": -1,
        "phase": -1,
        "role": "system",
    }
    context = [{"section": group["section"], "rows": rows, "text": body}]
    return {"input_ids": encoded["input_ids"], "keep": keep, "text_groups": [group]}, context


def shared_text(text):
    """Keep the native causal input through the final global-prompt token."""
    spans = [s for s in text["selected_spans"] if s["block"] == -1]
    stop = max(s["end"] for s in spans)
    return dict(
        text,
        input_ids=text["input_ids"][:stop],
        keep=text["keep"][:stop],
        input_spans=[s for s in text["input_spans"] if s["end"] <= stop],
        text_groups=[g for g in text["text_groups"] if g["block"] == -1],
        selected_spans=spans,
        patches=[],
        video_grid_thw=[],
        controls=[],
        intent_state_ends=[],
    )


def describe_groups(text, tokenizer):
    return [
        dict(
            section=g["section"],
            rows=g["end"] - g["start"],
            text=tokenizer.decode(
                text["input_ids"][s["start"] : s["end"]],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            ),
        )
        for g, s in zip(text["text_groups"], text["selected_spans"])
        if g["block"] == -1
    ]


class OriginalPrompt:
    def __init__(self, stream):
        # The historical origin-intent entry and the loaded v2 base resolve to
        # the same checkpoint. Keep one resident base and disable *all* PEFT
        # adapters (including trained token embeddings) only for this forward.
        self.args = copy.copy(stream.args)
        self.args.origin_intent = True
        self.args.intent_adapter = ""
        self.args.intent_protocol_manifest = ""
        self.tokenizer, _ = stream.intent.prepare_tokenizer(self.args)
        config = stream.model.active_peft_config
        if config.bias != "none" or getattr(config, "lora_bias", False):
            raise ValueError("Original P requires a base without trained adapter biases")
        if stream.model.get_model_status().merged_adapters:
            raise ValueError("Original P requires unmerged Intent adapters")
        embedding = stream.model.get_input_embeddings()
        # PEFT's TrainableTokensWrapper exposes the unmodified embedding here,
        # but does not forward num_embeddings while its adapter is enabled.
        embedding = getattr(embedding, "original_module", embedding)
        if max(self.tokenizer.reciprocal_vocab_ids) >= embedding.num_embeddings:
            raise ValueError("Original Intent vocabulary exceeds resident base embeddings")

    def extract(self, stream, folder):
        # P is before every User/video/Assistant chunk. The native origin-mode
        # serializer supplies its own tokenizer, instruction and control filter;
        # causal extraction can stop at the speech cue without any request KV.
        text = stream.qc.serialize(
            stream.record(1),
            self.tokenizer,
            {},
            "planning",
            generation=True,
            context_mode="closed_loop",
        )
        text = shared_text(text)
        model = stream.model
        core = model.get_base_model().model
        rope_deltas = core.rope_deltas
        began = time.time()
        try:
            with model.disable_adapter(), stream.torch.inference_mode():
                result = stream.qc.extract_intent_states(text, model)
        finally:
            core.rope_deltas = rope_deltas
            model.requires_grad_(False)
        hidden = result["intent_states"]
        groups = [dict(g) for g in result["text_groups"]]
        context_groups = describe_groups(text, self.tokenizer)
        atomic(
            folder / "prompt.json",
            dict(
                source="original",
                intent=self.args.intent_identity,
                execution="resident_base_with_all_adapters_disabled",
                use_cache=False,
                intent_state_layer=50,
                before_final_norm=True,
                rows=len(hidden),
                input_ids=text["input_ids"],
                input_keep=text["keep"],
                input_spans=text["input_spans"],
                text_groups=groups,
                selected_spans=text["selected_spans"],
                wait_silence=stream.wait_silence,
                condition_version=stream.condition_version,
                started=began,
                finished=time.time(),
            ),
        )
        (folder / "full_prompt.txt").write_text(
            self.tokenizer.decode(
                text["input_ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
        )
        (folder / "selected_condition.txt").write_text(
            "\n\n".join(g["text"] for g in context_groups)
        )
        return dict(
            intent_states=hidden,
            groups=groups,
            context_groups=context_groups,
            intent=self.args.intent_identity,
        )
