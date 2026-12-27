# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Frame-v5 Realization through official duplex sessions and resident stage engines."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import io
import json
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pybase64
import torch
from PIL import Image
from vllm.sampling_params import RequestOutputKind

from vllm_omni.engine.duplex.config import DuplexCapabilities
from vllm_omni.engine.duplex.contracts import DuplexAppendPlan
from vllm_omni.engine.duplex.plugin import DuplexModelPlugin, DuplexRuntimeConfigError, PartialStageForward
from vllm_omni.model_executor.models.duo.frame_v5 import NativeFrameV5Serializer
from vllm_omni.model_executor.models.duo.h50_connector import H50Connector
from vllm_omni.model_executor.models.duo.token_mask import (
    assistant_bigram_pairs,
    forbidden_token_ids,
    question_speak_bias,
)
from vllm_omni.model_executor.stage_input_processors.duo import multimodal_payload

from ..asr_language import LanguagePrior
from .blank_wait import BlankWaitGuard
from .data_plane import DuoDataPlane
from .scheduling import DuoPhaseSchedule
from .session import DuoChunkState, DuoInputBuffer, DuoSessionState
from .trace import emit_trace_event, trace

_ASR_WIN4_MODE = "win4_auto_r0_nosystem"
_ASR_VALID_MODES = frozenset((_ASR_WIN4_MODE, "overlap", "none"))
_ASR_WIN4_MAX_HISTORY_CHUNKS = 3
_ASR_TEXT_TAG = "<asr_text>"


@dataclass(frozen=True, slots=True)
class _AsrPresetSpec:
    window_chunks: int
    rollback_tokens: int
    tail_silence_ms: int | None = None
    first_utterance_tail_ms: int | None = None
    conf_tail_ms: int | None = None
    conf_margin: float | None = None
    smart_punct_holdback: bool = False


# Per-call selectable ASR presets.
# All other parameters (language_bias, repetition_penalty, max_tokens, recheck,
# length/empty/language guards) remain strictly identical to "default".
# Existing 9 presets leave all optional fields None/False so their behavior is untouched.
_ASR_PRESETS: dict[str, _AsrPresetSpec] = {
    "default": _AsrPresetSpec(4, 0),
    "rb1_w4": _AsrPresetSpec(4, 1),
    "rb1_w10": _AsrPresetSpec(10, 1),
    "rb1_w15": _AsrPresetSpec(15, 1),
    "rb1_w20": _AsrPresetSpec(20, 1),
    "rb2_w4": _AsrPresetSpec(4, 2),
    "rb2_w10": _AsrPresetSpec(10, 2),
    "rb2_w15": _AsrPresetSpec(15, 2),
    "rb2_w20": _AsrPresetSpec(20, 2),
    "w10_rb0": _AsrPresetSpec(10, 0),
    "rb1_w10_tail160": _AsrPresetSpec(10, 1, tail_silence_ms=160, smart_punct_holdback=True),
    "rb1_w10_tail96": _AsrPresetSpec(10, 1, tail_silence_ms=96, smart_punct_holdback=True),
    "rb1_w10_tail64": _AsrPresetSpec(10, 1, tail_silence_ms=64, smart_punct_holdback=True),
    "rb1_w10_tail32": _AsrPresetSpec(10, 1, tail_silence_ms=32, smart_punct_holdback=True),
    "rb1_w10_tail160_fastopen": _AsrPresetSpec(
        10, 1, tail_silence_ms=160, first_utterance_tail_ms=256, smart_punct_holdback=True
    ),
    "rb1_w10_tail_conf": _AsrPresetSpec(
        10, 1, tail_silence_ms=192, conf_tail_ms=96, conf_margin=2.0, smart_punct_holdback=True
    ),
    "rb2_w10_tail160": _AsrPresetSpec(10, 2, tail_silence_ms=160, smart_punct_holdback=True),
}


def _is_droppable_silent_punct(text: str) -> bool:
    """True when text is pure non-question punctuation (keeps trailing ?/？ so question_speak_bias still fires)."""
    stripped = text.strip()
    return bool(stripped) and not any(ch.isalnum() for ch in stripped) and not stripped.endswith(("?", "？"))


def _measure_trailing_silence_ms(
    vad_backend,
    chunk_audio: np.ndarray,
    vad_state,
    *,
    threshold: float = 0.5,
) -> tuple[int, object]:
    """Run Silero VAD frame-by-frame across one 16 kHz chunk and return trailing silence ms."""
    frame_samples = int(getattr(vad_backend, "frame_samples", 512))
    sample_rate_hz = int(getattr(vad_backend, "sample_rate_hz", 16000))
    frame_ms = round(frame_samples * 1000 / sample_rate_hz)
    state = vad_backend.new_state() if vad_state is None else vad_state
    audio = np.asarray(chunk_audio, dtype=np.float32).reshape(-1)
    n_frames = audio.size // frame_samples
    trailing_frames = 0
    for idx in range(n_frames):
        frame = audio[idx * frame_samples : (idx + 1) * frame_samples]
        prob, state = vad_backend.infer(frame, state)
        if float(prob) < threshold:
            trailing_frames += 1
        else:
            trailing_frames = 0
    return trailing_frames * frame_ms, state


def _last_content_token_logprob_margin(completion, tokenizer) -> float | None:
    """Return top1 - top2 logprob margin for the last non-special, non-period content token."""
    token_ids = getattr(completion, "token_ids", None)
    logprobs = getattr(completion, "logprobs", None)
    if not token_ids or not logprobs:
        return None
    special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ()) if tokenizer is not None else set()
    limit = min(len(token_ids), len(logprobs))
    for idx in range(limit - 1, -1, -1):
        tid = token_ids[idx]
        if tid in special_ids:
            continue
        if tokenizer is not None:
            piece = tokenizer.decode([tid])
            if not piece or not piece.strip("。．. \t\r\n"):
                continue
        lp_dict = logprobs[idx]
        if not isinstance(lp_dict, Mapping) or len(lp_dict) < 2:
            return None
        chosen = lp_dict.get(tid)
        if chosen is not None:
            others = [entry.logprob for key, entry in lp_dict.items() if key != tid]
            if not others:
                return None
            return float(chosen.logprob - max(others))
        vals = sorted((entry.logprob for entry in lp_dict.values()), reverse=True)
        return float(vals[0] - vals[1])
    return None


def _norm_asr_text(text: str) -> str:
    return " ".join(text.split())


def _split_asr_tokens(tokenizer, text: str) -> list[str]:
    """Split text into UTF-8-safe Qwen3-ASR BPE token strings (merging split byte tokens)."""
    if not text:
        return []
    ids = tokenizer.encode(text, add_special_tokens=False)
    tokens: list[str] = []
    buf: list[int] = []
    for tid in ids:
        buf.append(tid)
        piece = tokenizer.decode(buf)
        if "\ufffd" not in piece:
            if piece:
                tokens.append(piece)
            buf.clear()
    if buf:
        piece = tokenizer.decode(buf).replace("\ufffd", "")
        if piece:
            tokens.append(piece)
    return tokens


def _split_holdback_tokens(tokenizer, text: str, k: int) -> tuple[str, str]:
    """Hold back the last k UTF-8-safe Qwen BPE tokens from text."""
    if not text or k <= 0:
        return text, ""
    if tokenizer is None:
        raise DuplexRuntimeConfigError("ASR token rollback requires asr_tokenizer to be configured")
    tokens = _split_asr_tokens(tokenizer, text)
    if len(tokens) <= k:
        return "", text
    return "".join(tokens[:-k]), "".join(tokens[-k:])


def _parse_qwen3_asr_header(raw_text: str) -> tuple[str, str]:
    """Return (header_with_tag, language_name) when raw_text carries a usable language header."""
    if _ASR_TEXT_TAG not in raw_text:
        return "", ""
    head = raw_text.split(_ASR_TEXT_TAG, 1)[0]
    parts = head.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "language":
        return "", ""
    lang = parts[1].strip()
    if not lang or lang.lower() == "none":
        return "", ""
    return f"{head}{_ASR_TEXT_TAG}", lang


def _asr_pair_boundary(previous: str, joint: str) -> int:
    """Find the committed prefix in a two-chunk decode, keeping original text offsets."""
    old = [c.casefold() for c in previous if c.isalnum()]
    offsets = [i for i, c in enumerate(joint) if c.isalnum()]
    n = len(old)
    if not n or not offsets:
        return 0
    # Allow one edit per three characters, capped at two. Prefer the original
    # length on ties. Keep the full text on a poor match.
    budget = min(2, n // 3)
    new = [joint[i].casefold() for i in offsets[: n + budget]]
    if new[:n] == old:
        end = n
    elif budget and len(new) >= n - budget:
        row = list(range(len(new) + 1))
        for i, a in enumerate(old, 1):
            prev, row = row, [i]
            for j, b in enumerate(new, 1):
                row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (a != b)))
        end = min(range(n - budget, len(row)), key=lambda j: (row[j], abs(j - n)))
        if row[end] > budget:
            return 0
    else:
        return 0
    return len(joint) if end == len(offsets) else offsets[end - 1] + 1


def _new_asr_text(previous: str, current: str) -> str:
    """Trim the recognized overlap while retaining punctuation inside new text."""
    old = [char.casefold() for char in previous if char.isalnum()]
    offsets = [index for index, char in enumerate(current) if char.isalnum()]
    new = [current[index].casefold() for index in offsets]
    for length in range(min(len(old), len(new)), 0, -1):
        if old[-length:] == new[:length]:
            return current[offsets[length] :] if length < len(offsets) else ""
    return current


class DuoDuplexPlugin(DuplexModelPlugin):
    plugin_id = "duo"
    language_prior: LanguagePrior | None = None
    asr_tokenizer = None
    asr_vad = None
    pipelined_input_limit = 3
    private_runtime_config_keys = frozenset({"reference", "adapter_path", "model", "assistant_description"})

    def __init__(self, encode_audio):
        self.data_plane = DuoDataPlane()
        self.processor = self.tokenizer = self.reference = None
        path = os.environ.get("VLLM_OMNI_DUO_SESSION_CONFIG")
        self.options = json.loads(Path(path).read_text()) if path else {}
        self.data_plane.defer_clean = self.options.get("realization_defer_clean_until_codec", False)
        self.intent_stage_id, self.realization_stage_id, self.codec_stage_id = 0, 1, 2
        self.asr_stage_id = None
        self.duo_legacy = self.options.get("conditioning_profile") == "duo_legacy_training_prefix"
        self._processor_lock = asyncio.Lock()
        self._camera_prepare_slots = asyncio.Semaphore(3)
        self._loop_trace_task = None

    def configure_pipeline(self, pipeline_config):
        stages = {s.model_stage: s.stage_id for s in pipeline_config.stages}
        self.intent_stage_id, self.realization_stage_id, self.codec_stage_id = (
            stages[k] for k in ("intent", "realization", "codec")
        )
        self.asr_stage_id = stages.get("asr")
        self.data_plane.realization_stage_id, self.data_plane.codec_stage_id = (
            self.realization_stage_id,
            self.codec_stage_id,
        )

    def input_stage_id(self, payload):
        if isinstance(payload, Mapping) and payload.get("audio"):
            if self.asr_stage_id is None:
                raise DuplexRuntimeConfigError("Speech input requires the duo_asr profile")
            return self.asr_stage_id
        return self.intent_stage_id

    def stage_is_resumable(self, stage_id, capabilities):
        return stage_id == self.intent_stage_id

    def model_state_session_key(self, session_id, epoch):
        return f"{session_id}/epoch/{epoch}"

    def model_state_stage_ids(self):
        return frozenset((self.realization_stage_id, self.codec_stage_id))

    def split_transcription_input(self, payload):
        if not isinstance(payload, Mapping) or not payload.get("audio"):
            return payload, None
        self.input_stage_id(payload)
        first = {k: v for k, v in payload.items() if k != "video_frames"}
        remaining = {
            k: v
            for k, v in payload.items()
            if k not in ("audio", "format", "sample_rate_hz", "committed_audio_segments")
        }
        return first, remaining

    def start_transcription_preparation(self, payload):
        frames = tuple((payload.get("video_frames") or [])[-self._frames_per_block() :])
        if not frames:
            return None
        block_frames = self._frames_per_block()
        target_size = self.options.get("camera_frame_size")
        target_size = tuple(target_size) if target_size is not None else None

        async def prepare():
            await self._camera_prepare_slots.acquire()
            try:
                worker = asyncio.create_task(
                    asyncio.to_thread(self._prepare_camera_frames, frames, block_frames, None, target_size)
                )
            except BaseException:
                self._camera_prepare_slots.release()
                raise

            def finished(task):
                self._camera_prepare_slots.release()
                if not task.cancelled():
                    task.exception()

            worker.add_done_callback(finished)
            return await asyncio.shield(worker)

        return asyncio.create_task(prepare())

    def create_session_state(self):
        return DuoSessionState(audio_buffer=DuoInputBuffer())

    def capabilities(self, *, max_sessions):
        if self.options.get("realization_scheduling", "free") in ("alternating", "serial") and max_sessions != 1:
            raise DuplexRuntimeConfigError("Phased Realization scheduling requires a single-session replica")
        return DuplexCapabilities(
            supports_input_append=True,
            supports_replace_latest_chunk=False,
            supports_reencode_context=False,
            supports_turn_commit_only=True,
            supports_core_resumable_request=True,
            supports_stage_resumption=True,
            supports_scheduler_native_append=True,
            supports_model_internal_state=True,
            required_input_modalities=frozenset(),
            optional_input_modalities=frozenset({"video", "audio"} if self.asr_stage_id is not None else {"video"}),
            supports_independent_io_streams=True,
            supports_realtime_endpoint=True,
            supports_multi_session=max_sessions > 1,
            supports_multi_session_same_replica=max_sessions > 1,
            supports_session_lease=True,
            supports_session_resume=True,
            session_admission_mode="engine_managed",
            supports_output_video=True,
            supports_text_only_turn=False,
            adapter_patterns=["frame_v5_append"],
            signal_sources=["client_event", "server_policy"],
            stage_handoff_transport="inline_tensor_payload",
            chunk_period_ms=round(self._frames_per_block() * 1000 / 24),
            target_barge_in_latency_ms=None,
        )

    async def prepare_runtime_config(self, config, *, model_config):
        self.validate_client_extra_body(config.extra_body)
        async with self._processor_lock:
            if self.processor is None:
                trace_path = os.environ.get("DUO_TRACE_PATH")
                if trace_path and self._loop_trace_task is None:
                    from .trace import trace_loop_delays

                    self._loop_trace_task = asyncio.create_task(trace_loop_delays(trace_path))
                path = os.environ.get("VLLM_OMNI_DUO_SESSION_CONFIG")
                if not path:
                    raise DuplexRuntimeConfigError("Server must set VLLM_OMNI_DUO_SESSION_CONFIG")
                self.options = json.loads(Path(path).read_text())
                self._realization_inference_steps()
                if not 0 <= self.options.get("intent_question_speak_bias", 0.5) < float("inf"):
                    raise ValueError("intent_question_speak_bias must be finite and nonnegative")
                penalty = self.options.get("intent_output_repeat_penalty", 0.0)
                if not 0 <= penalty <= 10:
                    raise ValueError("intent_output_repeat_penalty must be between 0 and 10")
                spoken_penalty = self.options.get("intent_spoken_repetition_penalty", 1.1)
                if not 1.0 <= spoken_penalty < float("inf"):
                    raise ValueError("intent_spoken_repetition_penalty must be finite and at least 1.0")
                from transformers import AutoProcessor, AutoTokenizer

                asr_tokenizer_path = self.options.get("asr_tokenizer")
                if asr_tokenizer_path:
                    self.asr_tokenizer = await asyncio.to_thread(AutoTokenizer.from_pretrained, asr_tokenizer_path)
                if biases := self.options.get("asr_language_bias"):
                    if self.asr_tokenizer is None:
                        raise DuplexRuntimeConfigError("asr_language_bias requires asr_tokenizer")
                    self.language_prior = LanguagePrior(self.asr_tokenizer, *biases)
                asr_vad_model = self.options.get("asr_vad_model") or os.environ.get("DUO_VAD_MODEL")
                if asr_vad_model:
                    from vllm_omni.engine.duplex.vad import SileroVADBackend

                    self.asr_vad = await asyncio.to_thread(SileroVADBackend, asr_vad_model)
                self.tokenizer = await asyncio.to_thread(AutoTokenizer.from_pretrained, self.options["tokenizer"])
                if self.options.get("intent_protocol_manifest"):
                    from ..frame_v5 import bind_intent_protocol

                    await asyncio.to_thread(
                        bind_intent_protocol,
                        self.tokenizer,
                        self.options["tokenizer"],
                        self.options["intent_protocol_manifest"],
                    )
                self.processor = await asyncio.to_thread(AutoProcessor.from_pretrained, self.options["processor"])
                self.reference = torch.load(self.options["reference_latent"], map_location="cpu", weights_only=True)
                if (
                    not isinstance(self.reference, torch.Tensor)
                    or self.reference.ndim != 4
                    or self.reference.shape[:2] != (24, 1)
                    or not torch.isfinite(self.reference).all()
                ):
                    raise DuplexRuntimeConfigError("Server reference latent has invalid geometry")
                if model_config is None:
                    raise DuplexRuntimeConfigError("Realization requires its Intent model configuration")
                self.max_rows = model_config.max_model_len
                self.c2_clock_off = getattr(model_config.hf_config, "intent_c2_clock_off", None) is not None
                self.intent_position_limit = model_config.hf_config.text_config.max_position_embeddings
                self.eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
                period_ids = self.tokenizer.encode("。", add_special_tokens=False)
                self._trailing_period_id = period_ids[0] if len(period_ids) == 1 else None
                self._repeat_special_ids = set(self.tokenizer.all_special_ids)
                self._repeat_special_ids.update(
                    self.tokenizer.convert_tokens_to_ids(token) for token in ("<wait>", "<speak>", "<|im_end|>")
                )
                self._repeat_punctuation_ids = {
                    tokens[0]
                    for mark in ("。", "，", "？", "！", "、", ".", ",", "?", "!", "\n")
                    if len(tokens := self.tokenizer.encode(mark, add_special_tokens=False)) == 1
                }
                self._period_bad_words = [
                    text
                    for text in self.tokenizer.batch_decode(
                        [[token] for token in range(len(self.tokenizer))], clean_up_tokenization_spaces=False
                    )
                    if "。" in text
                ]
                self.forbidden = forbidden_token_ids(self.tokenizer)
                native_mask = getattr(model_config.hf_config, "duo_forbidden_token_ids", None)
                if native_mask is not None and native_mask != self.forbidden:
                    raise DuplexRuntimeConfigError("Native Intent hard mask differs from the session tokenizer")
                self.native_token_mask = native_mask is not None
        return self.runtime_config_for_update(config, {})

    def runtime_config_for_update(self, config, current):
        self.validate_client_extra_body(config.extra_body)
        if (
            self.options.get("realization_defer_clean_until_codec", False)
            and (config.extra_body or {}).get("auto_response") is not True
        ):
            raise DuplexRuntimeConfigError("Deferred clean requires the continuous auto_response lifecycle")
        from vllm_omni.protocol.realtime.formats import realtime_output_format

        if realtime_output_format(config.response_format) != "pcm16" or config.speed not in (None, 1, 1.0):
            raise DuplexRuntimeConfigError("Realization synchronized AV requires pcm16 at native speed")
        audio = (config.extra_body or {}).get("realtime_audio", {})
        if audio:
            from vllm_omni.protocol.realtime.formats import parse_realtime_audio_format

            output = audio.get("output", {})
            fmt, rate = parse_realtime_audio_format(output.get("format", config.response_format))
            rate = rate or output.get("sample_rate_hz") or output.get("sample_rate")
            if fmt != "pcm16" or rate != 32000:
                raise DuplexRuntimeConfigError("Realization AV requires audio.output.format audio/pcm at rate 32000")
        realization_conditioning = (config.extra_body or {}).get(
            "duo_realization_conditioning", self.options.get("realization_conditioning", "training_prefix")
        )
        intent_backend = (config.extra_body or {}).get("duo_intent_backend", self.options.get("intent_backend", "duo"))
        if realization_conditioning != "native_ntp" or intent_backend != "vllm":
            raise DuplexRuntimeConfigError("Realization requires resident vLLM Intent with native_ntp conditioning")
        generation = (config.extra_body or {}).get(
            "realization_media_reset_generation", current.get("media_reset_generation", 0)
        )
        if type(generation) is not int or generation < 0:
            raise DuplexRuntimeConfigError("Media reset generation must be a nonnegative integer")
        seed = (config.extra_body or {}).get("realization_seed", current.get("generation_seed"))
        if seed is not None and (type(seed) is not int or not 0 <= seed <= 2**32 - 1):
            raise DuplexRuntimeConfigError("Realization seed must be an integer between 0 and 4294967295")
        extra = config.extra_body or {}
        asr_preset = extra.get("realization_asr_preset", current.get("asr_preset", "default"))
        if asr_preset is None:
            asr_preset = "default"
        if not isinstance(asr_preset, str) or asr_preset not in _ASR_PRESETS:
            raise DuplexRuntimeConfigError(f"Unsupported realization_asr_preset: {asr_preset!r}")
        if _ASR_PRESETS[asr_preset].tail_silence_ms is not None and self.asr_vad is None:
            raise DuplexRuntimeConfigError(
                f"ASR preset {asr_preset!r} requires asr_vad_model (Silero VAD) to be configured"
            )
        deferred = self.options.get("realization_defer_clean_until_codec", False) and extra.get(
            "realization_defer_clean_until_codec", True
        )
        return {
            "asr_preset": asr_preset,
            "latent_stream": self.options.get("latent_stream", False)
            and deferred
            and extra.get("duo_latent_stream") is True,
            "generation_seed": seed,
            "media_reset_generation": generation,
            "wait_until_block": (config.extra_body or {}).get(
                "realization_wait_until_block", current.get("wait_until_block", 0)
            ),
            "defer_clean": deferred,
            "native_intent": True,
            "realization_conditioning": realization_conditioning,
            "persona_id": (config.extra_body or {}).get("realization_persona_id"),
            "suppress_period": self.options.get("intent_suppress_period", False)
            or (config.extra_body or {}).get("realization_suppress_period", False),
            "prewarm_text_graphs": (config.extra_body or {}).get("realization_prewarm_text_graphs", False),
            "initial_user_text": config.initial_user_text,
            "temperature": 0.0,
            "max_tokens": min(config.max_tokens or 128, 128),
        }

    def _frames_per_block(self):
        mode = self.options.get("codec_mode", "stream_4frame")
        if mode not in ("stream_4frame", "old", "duo_5_17"):
            raise DuplexRuntimeConfigError("Unknown server Realization codec mode")
        return 17 if mode == "duo_5_17" else 4

    def _realization_inference_steps(self):
        steps = getattr(self, "options", {}).get("realization_num_inference_steps", 4)
        if type(steps) is not int or steps < 1:
            raise DuplexRuntimeConfigError("Server realization_num_inference_steps must be a positive integer")
        return steps

    def configure_sampling_params(self, *, runtime_config, defaults):
        params = []
        for stage_id, value in enumerate(defaults):
            value = value.clone()
            if stage_id == self.intent_stage_id:
                value.temperature = 0.0
                value.max_tokens = runtime_config.get("max_tokens", 128)
                value.detokenize = False
                if runtime_config.get("suppress_period"):
                    from vllm.tokenizers.hf import get_cached_tokenizer

                    value.bad_words = self._period_bad_words
                    value.update_from_tokenizer(get_cached_tokenizer(self.tokenizer))
                if self.tokenizer is not None:
                    value.stop_token_ids = [self.eos]
                    # The fixed model owns the identical -inf mask when declared
                    # in hf_config. Avoid cloning/serializing a 151k-ID allowlist
                    # on every resumable append. Keep fallback deployments exact.
                    value.allowed_token_ids = (
                        None
                        if getattr(self, "native_token_mask", False)
                        else sorted(set(range(len(self.tokenizer))) - set(self.forbidden))
                    )
                value.output_kind = RequestOutputKind.CUMULATIVE
                if self.duo_legacy:
                    value.allowed_token_ids = None
            if stage_id == self.realization_stage_id:
                value.num_inference_steps = self._realization_inference_steps()
                value.extra_args = {
                    **(value.extra_args or {}),
                    "realization_early_codec_dispatch": True,
                    "realization_defer_clean_until_codec": runtime_config.get("defer_clean", False),
                    "realization_prewarm_text_graphs": runtime_config.get("prewarm_text_graphs", False),
                }
            if runtime_config.get("latent_stream") and stage_id == self.codec_stage_id:
                value.num_inference_steps = 5
                value.extra_args = {**(value.extra_args or {}), "duo_latent_stream": True}
            if stage_id == self.asr_stage_id:
                value.detokenize = True
                value.output_kind = RequestOutputKind.FINAL_ONLY
            params.append(value)
        return tuple(params)

    def prepare_prompt_config(self, config, *, state, payload):
        return {**config, "realization_session_state": state}

    def _initialize_epoch(self, state, request_id, fence, runtime_config):
        state.close()
        state.consumed_input_items = set()
        state.fence = fence.epoch
        state.session_id = self.model_state_session_key(fence.session_id, fence.epoch)
        state.request_id = request_id
        state.next_block = state.next_publish = state.sampled_rows = state.history_cursor = 0
        state.asr_next_block = 0
        state.first_utterance_seen = state.first_utterance_complete = False
        state.waiting_for_user = self.options.get("wait_for_user_speech", False)
        state.prefilled_wait = False
        state.blank_wait = BlankWaitGuard(self.options.get("intent_blank_wait_threshold", 4))
        state.media_reset_generation = runtime_config.get("media_reset_generation", 0)
        state.reset_media_cache = False
        state.generation_seed = runtime_config.get("generation_seed")
        state.connector = (
            H50Connector(request_id, fence.epoch, max_rows=self.max_rows) if request_id is not None else None
        )
        state.reference = self.reference
        state.description = self.options["assistant_description"]
        system_message = self.options.get("intent_system_message")
        persona_id = runtime_config.get("persona_id")
        if persona_id is not None:
            from uuid import UUID

            folder = Path(self.options["persona_directory"]) / UUID(persona_id).hex
            state.description = json.loads((folder / "description.json").read_text())
            state.reference = torch.load(folder / "reference.pt", map_location="cpu", weights_only=True)
            message_file = folder / "system_message.txt"
            system_message = message_file.read_bytes().decode() if message_file.is_file() else None
            trace("persona_applied", state, reference_shape=list(state.reference.shape))
        state.native_turns.clear()
        state.recent_assistant_speech.clear()
        state.native_rope_shift = state.native_evicted = 0
        state.intent_last_position = -1
        state.native_intent = runtime_config.get("native_intent", False)
        if state.native_intent and runtime_config.get("realization_conditioning") != "native_ntp":
            raise DuplexRuntimeConfigError("Native Intent requires native_ntp conditioning")
        state.realization_conditioning = runtime_config.get("realization_conditioning", "training_prefix")
        state.serializer = NativeFrameV5Serializer(
            self.tokenizer,
            self.processor,
            assistant_description=state.description,
            system_prompt=self.options.get("system_prompt", ""),
            system_message=system_message,
            prompt_version=self.options.get("intent_system_prompt_version", "v2"),
            total_frames=self.max_rows * self._frames_per_block(),
            duo_legacy=self.duo_legacy,
            grid_only=self.options.get("frame_v5_grid_only", True),
        )
        state.audio_buffer.max_frames = self._frames_per_block()
        state.intent_ready = asyncio.Event()
        state.intent_ready.set()
        # Admit the sole successor on latent-ready for joint clean execution.
        state.realization_credit = asyncio.Semaphore(1)
        state.capacity = asyncio.Semaphore(3)
        state.schedule = DuoPhaseSchedule(
            state,
            self.options.get("realization_scheduling", "free"),
            defer_clean=runtime_config.get("defer_clean", False),
        )

    async def prepare_append_plan(self, **kwargs):
        state = kwargs["session_config"]["realization_session_state"]
        if kwargs["payload"].get("audio"):
            fence = kwargs["fence"]
            if state.fence != fence.epoch:
                # ASR owns a temporary input unit, not Intent's computed-row ledger.
                self._initialize_epoch(state, None, fence, kwargs["runtime_config"])
            block = state.asr_next_block
            state.asr_next_block += 1
            ready_ns = time.perf_counter_ns()
            trace("asr_admission_requested", state, block=block)
            mode = self.options.get("asr_scheduling", "overlap")
            await state.schedule.admit(f"asr_{mode}", block)
            plan = self.plan_append(**kwargs)
            plan.prompt["additional_information"]["realization_asr_timing"].update(
                block=block,
                input_ready_ns=ready_ns,
                admission_wait_ms=(time.perf_counter_ns() - ready_ns) / 1e6,
                scheduling=mode,
            )
            self.data_plane.bind_state(
                kwargs["request_id"],
                DuoChunkState(
                    kwargs["request_id"],
                    state.request_id or kwargs["request_id"],
                    state,
                    state.session_id,
                    state.fence,
                    block,
                    state.tenant,
                    "",
                ),
            )
            return plan
        fence = kwargs["fence"]
        if state.fence != fence.epoch:
            self._initialize_epoch(state, kwargs["request_id"], fence, kwargs["runtime_config"])
        elif state.request_id is None:
            state.request_id = kwargs["request_id"]
            state.connector = H50Connector(state.request_id, fence.epoch, max_rows=self.max_rows)
        trace("intent_admission_requested", state)
        ready, capacity, schedule = state.intent_ready, state.capacity, state.schedule
        await ready.wait()
        await capacity.acquire()
        try:
            if state.fence != fence.epoch or state.connector.closed:
                raise DuplexRuntimeConfigError("Pipeline epoch was cancelled before admission")
            ready.clear()
            await schedule.admit("cpu", state.next_block)
            prepared = time.perf_counter_ns()
            trace("intent_cpu_prepare_started", state)
            preparation = kwargs["session_config"].get("_duplex_input_preparation")
            if preparation is None:
                rgb = await asyncio.to_thread(
                    self._prepare_camera_frames,
                    kwargs["payload"].get("video_frames") or [],
                    self._frames_per_block(),
                    state.last_frames,
                    self.options.get("camera_frame_size"),
                )
            else:
                rgb = await preparation
            if state.fence != fence.epoch or state.connector.closed:
                raise DuplexRuntimeConfigError("Pipeline epoch was cancelled during CPU preparation")
            plan = self.plan_append(**kwargs, prepared_rgb=rgb)
            trace("intent_cpu_prepare_complete", state, prepare_ms=(time.perf_counter_ns() - prepared) / 1e6)
            await schedule.admit("intent", state.next_block)
            trace("intent_submitted", state)
            return plan
        except BaseException:
            capacity.release()
            ready.set()
            raise

    @staticmethod
    def _prepare_camera_frames(frames, block_frames, last_frames, target_size=None):
        """Decode owned camera observations without mutating session state."""
        decoded = []
        chunk_size = tuple(target_size) if target_size is not None else None
        for encoded in frames[-block_frames:]:
            if encoded.startswith("data:"):
                encoded = encoded.split(",", 1)[1]
            with Image.open(io.BytesIO(pybase64.b64decode(encoded, validate=True))) as image:
                image = image.convert("RGB")
                if chunk_size is None:
                    chunk_size = image.size
                elif image.size != chunk_size:
                    image = image.resize(chunk_size)
                decoded.append(np.asarray(image).copy())
        if decoded:
            return np.stack([decoded[0]] * (block_frames - len(decoded)) + decoded)
        if last_frames is not None:
            return last_frames.copy()
        raise DuplexRuntimeConfigError("The first Realization observation requires camera frames")

    def _asr_mode(self) -> str:
        mode = self.options.get("asr_mode")
        if mode is not None:
            if mode not in _ASR_VALID_MODES:
                raise DuplexRuntimeConfigError(f"Unsupported asr_mode: {mode!r}")
            return mode
        return "overlap" if self.options.get("asr_overlap_previous_chunk", False) else "none"

    def plan_append(
        self,
        *,
        request_id,
        fence,
        session_config,
        runtime_config,
        seq,
        turn_seq,
        payload,
        final,
        sampling_params,
        prepared_rgb=None,
    ):
        if not final or not isinstance(payload, Mapping):
            raise DuplexRuntimeConfigError("Realization requires committed causal observations")
        self.data_plane.begin_request(request_id)
        if payload.get("audio"):
            if payload.get("format") != "pcm_f32le" or payload.get("sample_rate_hz") != 16000:
                raise DuplexRuntimeConfigError("Realization ASR requires normalized 16 kHz float32 PCM")
            audio = np.frombuffer(pybase64.b64decode(payload["audio"], validate=True), dtype="<f4")
            if not audio.size or not np.isfinite(audio).all():
                raise DuplexRuntimeConfigError("Invalid ASR PCM")
            state = session_config["realization_session_state"]
            item_id = payload.get("realtime_item_id")
            input_samples = audio.size
            asr_mode = self._asr_mode()
            asr_preset = (
                runtime_config.get("asr_preset", "default") if isinstance(runtime_config, Mapping) else "default"
            )
            spec = _ASR_PRESETS.get(asr_preset, _ASR_PRESETS["default"])
            window_chunks, rollback_tokens = spec.window_chunks, spec.rollback_tokens
            max_history_chunks = max(0, window_chunks - 1)
            overlap_item = None
            prefix = ""
            recheck = False
            if asr_mode == _ASR_WIN4_MODE:
                items = session_config.get("input_items") or ()
                win = state.asr_window
                contiguous = (
                    bool(item_id)
                    and len(items) >= 2
                    and items[-1][0] == item_id
                    and bool(win.chunks)
                    and win.chunks[-1][0] == items[-2][0]
                )
                if not contiguous and win.pending:
                    win.clear()
                # Do not force the first fragment's language or text on the next chunk.
                recheck = self.language_prior is not None and contiguous and len(win.chunks) == 1
                if recheck:
                    audio = np.concatenate((win.chunks[0][1], audio))
                elif contiguous and win.lang_prefix:
                    prefix_body = "".join(text for _, _, text in win.chunks)
                    if prefix_body.strip():
                        prefix = win.lang_prefix + prefix_body
                        audio = np.concatenate([chunk_audio for _, chunk_audio, _ in win.chunks] + [audio])
                    elif rollback_tokens > 0 and win.pending:
                        recheck = True
                        audio = np.concatenate([chunk_audio for _, chunk_audio, _ in win.chunks] + [audio])
                if not prefix and self.language_prior:
                    self.language_prior.configure(sampling_params, state.asr_previous_language)
                cur_logprobs = getattr(sampling_params, "logprobs", None)
                if spec.conf_margin is not None and (cur_logprobs is None or cur_logprobs < 2):
                    sampling_params.logprobs = 2
                prompt_text = (
                    "<|im_start|>system\n<|im_end|>\n"
                    "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
                    f"<|im_start|>assistant\n{prefix}"
                )
            else:
                if asr_mode == "overlap" and item_id:
                    items = session_config.get("input_items") or ()
                    previous = state.asr_previous_audio
                    state.asr_previous_audio = (item_id, audio)
                    if len(items) >= 2 and items[-1][0] == item_id and previous and previous[0] == items[-2][0]:
                        overlap_item, previous_audio = previous
                        audio = np.concatenate((previous_audio, audio))
                prompt_text = (
                    "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|>"
                    "Please transcribe this speech.<|im_end|>\n<|im_start|>assistant\n"
                )
            asr_timing = dict(
                submitted_ns=time.perf_counter_ns(),
                session_id=self.model_state_session_key(fence.session_id, fence.epoch),
                fence=fence.epoch,
                item_id=item_id,
                request_id=request_id,
                input_audio_ms=input_samples * 1000 / 16000,
                asr_window_audio_ms=audio.size * 1000 / 16000,
                input_seq=seq,
                turn_seq=turn_seq,
            )
            return DuplexAppendPlan(
                prompt={
                    "prompt": prompt_text,
                    "multi_modal_data": {"audio": (audio, 16000)},
                    "additional_information": {
                        "realtime_item_id": item_id,
                        "realization_asr_overlap_item": overlap_item,
                        "realization_asr_mode": asr_mode,
                        "realization_asr_preset": asr_preset,
                        "realization_asr_max_history_chunks": max_history_chunks,
                        "realization_asr_rollback_tokens": rollback_tokens,
                        "realization_asr_tail_silence_ms": spec.tail_silence_ms,
                        "realization_asr_conf_tail_ms": spec.conf_tail_ms,
                        "realization_asr_conf_margin": spec.conf_margin,
                        "realization_asr_smart_punct_holdback": spec.smart_punct_holdback,
                        "realization_asr_prefix": prefix,
                        "realization_asr_recheck": recheck,
                        "realization_asr_input_samples": input_samples,
                        "realization_asr_timing": asr_timing,
                    },
                }
            )
        state = session_config["realization_session_state"]
        if state.fence != fence.epoch:
            self._initialize_epoch(state, request_id, fence, runtime_config)
        if state.request_id is None:
            state.request_id = request_id
            state.connector = H50Connector(request_id, fence.epoch, max_rows=self.max_rows)
        if state.connector.closed:
            raise DuplexRuntimeConfigError("This Realization epoch was invalidated; cancel or reopen before appending")
        if state.busy:
            raise DuplexRuntimeConfigError("Previous Realization clean/codec block still owns session credit")
        block_frames = self._frames_per_block()
        rgb = prepared_rgb
        if rgb is None:
            rgb = self._prepare_camera_frames(
                payload.get("video_frames") or [],
                block_frames,
                state.last_frames,
                self.options.get("camera_frame_size"),
            )
        history = session_config.get("conversation", [])
        user_text = []
        if state.next_block == 0 and runtime_config.get("initial_user_text"):
            user_text.append(runtime_config["initial_user_text"])
        input_items = session_config.get("input_items")
        selected_ids: set = set()
        if input_items is not None:
            selected = [
                (item_id, message) for item_id, message in input_items if item_id not in state.consumed_input_items
            ]
            selected_ids = {item_id for item_id, _ in selected}
            state.consumed_input_items.update(selected_ids)
            observations = [message for _, message in selected]
        else:
            observations = history[state.history_cursor :]
        for message in observations:
            if message.get("role") != "user":
                continue
            content = message.get("content", "")
            if isinstance(content, str):
                user_text.append(content)
            elif isinstance(content, list):
                user_text.extend(
                    p.get("text", p.get("transcript", ""))
                    for p in content
                    if p.get("type") in ("text", "input_text", "audio_url")
                )
        # In token-rollback ASR presets, a gated/silent chunk skips the ASR stage.
        # Treat that silent chunk as end-of-window: flush held-back tokens to Intent
        # and clear the ASR window so the next voiced chunk restarts from chunk 1.
        intent_asr_preset = runtime_config.get("asr_preset", "default")
        intent_spec = _ASR_PRESETS.get(intent_asr_preset, _ASR_PRESETS["default"])
        flushed_transcript: str | None = None
        if (
            state.asr_window.pending
            and not payload.get("is_speech")
            and state.asr_window.last_asr_item_id not in selected_ids
        ):
            flushed_tail = _norm_asr_text(state.asr_window.pending)
            state.asr_window.clear()
            if flushed_tail and not (intent_spec.smart_punct_holdback and _is_droppable_silent_punct(flushed_tail)):
                user_text.append(flushed_tail)
                flushed_transcript = flushed_tail
        generation = runtime_config.get("media_reset_generation", 0)
        state.reset_media_cache = generation > state.media_reset_generation
        state.media_reset_generation = generation
        chunk_text = "\n".join(part for part in user_text if part)
        ids = self.tokenizer.encode(chunk_text, add_special_tokens=False)
        has_text = bool(chunk_text.strip())
        if self.options.get("wait_until_first_utterance_complete", False) and not runtime_config.get(
            "wait_until_block"
        ):
            if not state.first_utterance_complete:
                # Energy VAD can stay active on background noise. After actual
                # recognized speech, a full blank ASR chunk also releases the gate.
                if has_text:
                    state.first_utterance_seen = True
                fast_open_ready = (
                    intent_spec.first_utterance_tail_ms is not None
                    and not state.asr_window.pending
                    and state.asr_window.last_tail_item_id in selected_ids
                    and (state.asr_window.last_tail_silence_ms or 0) >= intent_spec.first_utterance_tail_ms
                )
                if state.first_utterance_seen and (not has_text or not payload.get("is_speech") or fast_open_ready):
                    state.first_utterance_complete = True
                    state.waiting_for_user = False
        elif has_text:
            state.waiting_for_user = False
        hold_blank = state.native_intent and state.blank_wait.begin_block(has_text=has_text)
        state.prefilled_wait = state.native_intent and (
            state.waiting_for_user or state.next_block < runtime_config.get("wait_until_block", 0) or hold_blank
        )
        if state.native_intent:
            sampling_params.allowed_token_ids = [self.eos] if state.prefilled_wait else None
            sampling_params.max_tokens = 1 if state.prefilled_wait else runtime_config.get("max_tokens", 128) + 1
        fragment = state.serializer.fragment(rgb, frame_start=state.next_block * block_frames, user_token_ids=ids)
        if state.prefilled_wait:
            wait_id = self.tokenizer.convert_tokens_to_ids("<wait>")
            fragment.prompt["prompt_token_ids"].append(wait_id)
            fragment.expected_token_ids.append(wait_id)
            if hold_blank and state.blank_wait.seen_user:
                trace("intent_blank_wait", state, waits=state.blank_wait.waits_after_reply)
            else:
                trace("intent_opening_wait", state)
        if state.native_intent:
            from ..native_window import intent_position_fits

            if not intent_position_fits(
                state.intent_last_position,
                len(fragment.expected_token_ids),
                sampling_params.max_tokens,
                self.intent_position_limit,
            ):
                raise DuplexRuntimeConfigError(
                    "This call reached the Intent position limit. Start a new call to continue."
                )
            prefix = len(state.serializer.prefix) - len(state.serializer.separator)
            drop = 0
            while (
                len(state.ledger) - drop + len(fragment.expected_token_ids) + sampling_params.max_tokens > self.max_rows
                and state.native_turns
            ):
                drop += state.native_turns.pop(0)
                state.native_evicted += 1
            if drop:
                where = [prefix - 1, prefix + drop]
                pos = state.connector.select(where, [state.ledger[i] for i in where]).positions
                if int(pos[0].min()) != int(pos[0].max()) or int(pos[1].min()) != int(pos[1].max()):
                    raise DuplexRuntimeConfigError("Intent window cut must land on uniform text MRoPE positions")
                state.native_rope_shift = int(pos[1].max() - pos[0].max()) - 1
                del state.ledger[prefix : prefix + drop]
                state.connector.remove_window_rows(prefix, drop)
            if state.native_rope_shift:
                fragment.prompt["model_intermediate_buffer"] = {
                    "meta": {
                        "realization_prefix": prefix,
                        "realization_drop": drop,
                        "realization_rope_shift": state.native_rope_shift,
                    }
                }
        if len(state.ledger) + len(fragment.expected_token_ids) + sampling_params.max_tokens > self.max_rows:
            raise DuplexRuntimeConfigError("Realization Intent context exhausted; no silent history rebuild")
        if os.environ.get("DUO_SEGMENT_H50") == "1":
            state.connector.snapshot_rows = 0
        if state.pending_tail_token is not None:
            meta = fragment.prompt.setdefault("model_intermediate_buffer", {}).setdefault("meta", {})
            meta["drop_computed_tail_token_id"] = state.pending_tail_token
            trace("intent_tail_prefill_correction", state, removed_token_id=state.pending_tail_token)
        if state.native_intent and not state.prefilled_wait:
            # One extra sampled EOS computes the final body token's KV/H50.
            sampling_params.max_tokens = runtime_config.get("max_tokens", 128) + 1
            sampling_params.extra_args = {
                **(sampling_params.extra_args or {}),
                "realization_action": {
                    "start": len(state.ledger) + len(fragment.expected_token_ids),
                    "limit": runtime_config.get("max_tokens", 128),
                    "wait": self.tokenizer.convert_tokens_to_ids("<wait>"),
                    "speak": self.tokenizer.convert_tokens_to_ids("<speak>"),
                    "speak_bias": question_speak_bias(chunk_text, self.options.get("intent_question_speak_bias", 0.5)),
                    "eos": self.eos,
                },
            }
            if penalty := self.options.get("intent_output_repeat_penalty", 0.0):
                pairs = assistant_bigram_pairs(
                    state.recent_assistant_speech,
                    self._repeat_punctuation_ids,
                    set(ids),
                    first_retained_block=state.native_evicted,
                )
                if pairs:
                    sampling_params.extra_args["realization_action"]["output_repeat"] = (penalty, pairs)
                    trace("intent_output_repeat_penalty", state, strength=penalty, bigrams=len(pairs))
            spoken_penalty = self.options.get("intent_spoken_repetition_penalty", 1.1)
            if spoken_penalty > 1.0:
                seen = {
                    token
                    for block, speech in state.recent_assistant_speech
                    if block >= state.native_evicted
                    for token in speech
                }
                eligible = sorted(seen - self._repeat_punctuation_ids - set(ids))
                if eligible:
                    sampling_params.extra_args["realization_action"]["spoken_repetition"] = (spoken_penalty, eligible)
                    trace("intent_spoken_repetition_penalty", state, factor=spoken_penalty, tokens=len(eligible))
        else:
            sampling_params.extra_args = {
                k: v for k, v in (sampling_params.extra_args or {}).items() if k != "realization_action"
            }
        # Whole-turn evictions preserve the bootstrap boundary. Pass the
        # offset on forced waits too, which carry no action sampling config.
        if self.c2_clock_off:
            sampling_params.extra_args["intent_first_user"] = len(state.serializer.prefix)
        state.fragment, state.expected = fragment, fragment.expected_token_ids
        prompt = fragment.prompt
        state.request_id = request_id
        state.busy, state.intent_done = True, False
        state.history_cursor, state.last_frames = len(history), rgb
        self.data_plane.bind_state(request_id, state)
        trace(
            "intent_condition_prepared",
            state,
            user_text_token_count=len(ids),
            user_token_ids=ids,
            user_text=chunk_text,
        )
        return DuplexAppendPlan(prompt=prompt, flushed_transcript=flushed_transcript)

    def commit_append_plan(self, request_id):
        state = self.data_plane.states.get(request_id)
        if state is not None:
            state.context_locked = True

    def decide_output(self, **kwargs):
        return None

    def record_stage_timing(self, *, stage_id, output, stage_metrics, prompt, finished):
        if stage_id == self.codec_stage_id and finished:
            chunk = self.data_plane.states.get(output.request_id)
            if chunk is not None:
                chunk.owner.schedule.complete("codec", chunk.next_block)
            return
        if stage_id == getattr(self, "intent_stage_id", None) and finished:
            state = self.data_plane.states.get(output.request_id)
            if state is not None:
                trace(
                    "intent_engine_complete",
                    state,
                    block=state.next_block - int(state.intent_done),
                    **{
                        name: getattr(stage_metrics, name, None)
                        for name in (
                            "vllm_queued_ms",
                            "vllm_prefill_ms",
                            "vllm_decode_ms",
                            "stage_gen_time_ms",
                        )
                    },
                    h50_computed_rows=state.connector.computed_rows,
                )
            return
        if stage_id != self.asr_stage_id or not finished or not isinstance(prompt, Mapping):
            return
        chunk = self.data_plane.states.get(output.request_id)
        if chunk is not None:
            chunk.owner.schedule.complete("asr", chunk.next_block)
        info = prompt.get("additional_information", {}).get("realization_asr_timing")
        path = os.environ.get("DUO_TRACE_PATH")
        if not info or not path:
            return
        now = time.perf_counter_ns()
        metrics = {
            name: getattr(stage_metrics, name, None)
            for name in (
                "vllm_queued_ms",
                "vllm_prefill_ms",
                "vllm_decode_ms",
                "stage_gen_time_ms",
                "rx_decode_time_ms",
                "rx_in_flight_time_ms",
            )
        }
        phases = [metrics[k] for k in ("vllm_queued_ms", "vllm_prefill_ms", "vllm_decode_ms")]
        service_ms = (now - info["submitted_ns"]) / 1e6
        event = dict(
            info,
            phase="asr_complete",
            monotonic_ns=now,
            observed_service_ms=service_ms,
            engine_inference_ms=None if any(x is None for x in phases[1:]) else sum(phases[1:]),
            outside_engine_ms=None if any(x is None for x in phases) else service_ms - sum(phases),
            **metrics,
        )
        if (
            self.language_prior
            and not prompt["additional_information"].get("realization_asr_prefix")
            and output.outputs
        ):
            event.update(self.language_prior.diagnostics(output.outputs[0]))
        emit_trace_event(event, path=path)

    def user_transcript(self, *, stage_id, output, prompt, finished):
        if stage_id != self.asr_stage_id or not finished or not getattr(output, "outputs", None):
            return None
        from vllm_omni.model_executor.stage_input_processors.joyai_vl_interaction import (
            _clean_qwen3_asr_transcript,
            _extract_completed_action_text,
        )

        # A fixed audio chunk is not an utterance boundary. Qwen3-ASR often
        # invents a final period on these short fragments; do not commit it.
        raw_gen = _extract_completed_action_text(output)
        text = _clean_qwen3_asr_transcript(raw_gen).rstrip("。．.")
        info = prompt.get("additional_information") if isinstance(prompt, Mapping) else None
        asr_mode = info.get("realization_asr_mode") if isinstance(info, Mapping) else None
        if asr_mode is None:
            asr_mode = self._asr_mode()
        if asr_mode == _ASR_WIN4_MODE and isinstance(info, Mapping):
            chunk = self.data_plane.states.get(output.request_id)
            if chunk is not None and chunk.fence == chunk.owner.fence:
                win = chunk.owner.asr_window
                item_id = info.get("realtime_item_id")
                prefix = info.get("realization_asr_prefix") or ""
                input_samples = int(info.get("realization_asr_input_samples") or 0)
                max_history_chunks = int(info.get("realization_asr_max_history_chunks", _ASR_WIN4_MAX_HISTORY_CHUNKS))
                rollback_tokens = int(info.get("realization_asr_rollback_tokens", 0))
                tail_silence_ms = info.get("realization_asr_tail_silence_ms")
                conf_tail_ms = info.get("realization_asr_conf_tail_ms")
                conf_margin = info.get("realization_asr_conf_margin")
                mm_audio = (prompt.get("multi_modal_data") or {}).get("audio")
                chunk_audio = None
                if item_id and input_samples > 0 and isinstance(mm_audio, tuple) and mm_audio:
                    chunk_audio = np.asarray(mm_audio[0][-input_samples:], dtype="<f4").copy()
                raw_tail = raw_gen.rsplit(_ASR_TEXT_TAG, 1)[-1]
                raw_body = raw_tail.replace("</asr_text>", "").rstrip("。．.") if text else ""
                finish_reason = getattr(output.outputs[0], "finish_reason", None)

                if rollback_tokens <= 0:
                    if not prefix or _ASR_TEXT_TAG in raw_gen:
                        lang_prefix, _ = _parse_qwen3_asr_header(raw_gen)
                        if info.get("realization_asr_recheck") and text:
                            # Only ASR can revise the first chunk. Intent already consumed it.
                            first_id, first_audio, first_body = win.chunks[0]
                            cut = _asr_pair_boundary(first_body, raw_body)
                            win.chunks[0] = (first_id, first_audio, raw_body[:cut])
                            raw_body = raw_body[cut:]
                            text = " ".join(raw_body.split())
                            win.lang_prefix = lang_prefix
                            if lang_prefix and any(c.isalnum() for c in text):
                                language = self.language_prior.candidate(output.outputs[0])
                                if language is not None:
                                    chunk.owner.asr_previous_language = language
                        elif not prefix or lang_prefix != win.lang_prefix:
                            win.clear()
                            if text:
                                win.lang_prefix = lang_prefix
                    # Allow one empty delta, never save audio under a missing header
                    # or after a length-capped decode that could lock the prefix window.
                    if (
                        finish_reason == "length"
                        or chunk_audio is None
                        or not win.lang_prefix
                        or (not text and win.chunks and not win.chunks[-1][2])
                    ):
                        win.clear()
                    else:
                        win.last_asr_item_id = item_id
                        win.chunks.append((item_id, chunk_audio, raw_body))
                        if len(win.chunks) > max_history_chunks:
                            del win.chunks[:-max_history_chunks]
                else:
                    uncommitted_raw = raw_body
                    prev_pending = win.pending
                    is_fresh_start = False
                    if not prefix or _ASR_TEXT_TAG in raw_gen:
                        lang_prefix, _ = _parse_qwen3_asr_header(raw_gen)
                        if info.get("realization_asr_recheck") and text:
                            committed_so_far = "".join(t for _, _, t in win.chunks)
                            if committed_so_far:
                                first_id, first_audio, _ = win.chunks[0]
                                cut = _asr_pair_boundary(committed_so_far, raw_body)
                                win.chunks[0] = (first_id, first_audio, raw_body[:cut])
                                uncommitted_raw = raw_body[cut:]
                            else:
                                uncommitted_raw = raw_body
                            win.lang_prefix = lang_prefix
                            if (
                                self.language_prior is not None
                                and lang_prefix
                                and any(c.isalnum() for c in uncommitted_raw)
                            ):
                                language = self.language_prior.candidate(output.outputs[0])
                                if language is not None:
                                    chunk.owner.asr_previous_language = language
                        elif not prefix or lang_prefix != win.lang_prefix:
                            win.clear()
                            prev_pending = ""
                            is_fresh_start = True
                            if text:
                                win.lang_prefix = lang_prefix

                    if finish_reason == "length":
                        # Length-capped decode: emit uncommitted text and clear window (matches default guard).
                        text = _norm_asr_text(uncommitted_raw)
                        win.clear()
                    else:
                        quiet_ms: int | None = None
                        if tail_silence_ms is not None and chunk_audio is not None:
                            if self.asr_vad is None:
                                raise DuplexRuntimeConfigError(
                                    "Dynamic tail-silence ASR requires asr_vad_model (Silero VAD)"
                                )
                            quiet_ms, win.vad_state = _measure_trailing_silence_ms(
                                self.asr_vad, chunk_audio, win.vad_state
                            )
                            win.last_tail_silence_ms = quiet_ms
                            win.last_tail_item_id = item_id
                        cur_empty = not bool(uncommitted_raw.strip())
                        if (
                            chunk_audio is None
                            or not win.lang_prefix
                            or (cur_empty and win.last_output_empty and win.chunks)
                        ):
                            commit_raw = ""
                            win.clear()
                        else:
                            tail_released = False
                            last_margin: float | None = None
                            if not uncommitted_raw.strip():
                                commit_raw, new_pending = "", ""
                            elif (
                                not is_fresh_start
                                and prev_pending
                                and _norm_asr_text(uncommitted_raw) == _norm_asr_text(prev_pending)
                            ):
                                commit_raw, new_pending = uncommitted_raw, ""
                            else:
                                can_dynamic_release = (
                                    tail_silence_ms is not None and quiet_ms is not None and not is_fresh_start
                                )
                                if can_dynamic_release and quiet_ms >= tail_silence_ms:
                                    tail_released = True
                                elif (
                                    can_dynamic_release
                                    and conf_tail_ms is not None
                                    and conf_margin is not None
                                    and quiet_ms >= conf_tail_ms
                                ):
                                    last_margin = _last_content_token_logprob_margin(
                                        output.outputs[0], self.asr_tokenizer
                                    )
                                    terminal_punct = uncommitted_raw.rstrip().endswith(("？", "?", "！", "!"))
                                    if terminal_punct or (last_margin is not None and last_margin >= conf_margin):
                                        tail_released = True
                                if tail_released:
                                    # Keep window context intact on dynamic release (speaker may just pause).
                                    commit_raw, new_pending = uncommitted_raw, ""
                                else:
                                    commit_raw, new_pending = _split_holdback_tokens(
                                        self.asr_tokenizer, uncommitted_raw, rollback_tokens
                                    )
                            timing = info.get("realization_asr_timing")
                            if tail_silence_ms is not None and isinstance(timing, dict):
                                timing["trailing_silence_ms"] = quiet_ms
                                timing["tail_released"] = tail_released
                                if last_margin is not None:
                                    timing["last_token_margin"] = round(last_margin, 4)
                            win.last_output_empty = cur_empty
                            win.pending = new_pending
                            win.last_asr_item_id = item_id
                            win.chunks.append((item_id, chunk_audio, commit_raw))
                            if len(win.chunks) > max_history_chunks:
                                del win.chunks[:-max_history_chunks]
                        text = _norm_asr_text(commit_raw)
        elif asr_mode == "overlap" and isinstance(info, Mapping):
            chunk = self.data_plane.states.get(output.request_id)
            if chunk is not None and chunk.fence == chunk.owner.fence:
                previous = chunk.owner.asr_previous_result
                chunk.owner.asr_previous_result = (info["realtime_item_id"], text)
                if previous and previous[0] == info["realization_asr_overlap_item"]:
                    text = _new_asr_text(previous[1], text)
        return text or None

    def project_intermediate_output(self, *, stage_id, output, context):
        return stage_id == self.realization_stage_id

    def plan_partial_stage_output(self, orchestrator, stage_id, replica_id, output, req_state):
        if stage_id not in (self.intent_stage_id, self.realization_stage_id):
            return None
        state = self.data_plane.states.get(output.request_id)
        if state is None or not state.busy or output.request_id != state.request_id:
            # Cancelled projection or an older epoch of a reused session state.
            return PartialStageForward(output, is_final_update=True, forward=False)
        if stage_id == self.intent_stage_id:
            try:
                mm = multimodal_payload(output)
            except ValueError:
                mm = None
            if mm and (not self.duo_legacy or state.native_intent):
                state.connector.append_snapshot(mm, request_id=state.request_id, fence=state.fence)
            segment = req_state.streaming.segment(stage_id)
            finished = bool(output.finished) or segment.finished
            if not finished:
                return PartialStageForward(output, is_final_update=False, forward=False)
            if state.intent_done:
                raise ValueError("Duplicate Intent segment completion")
            # CUMULATIVE includes prior segments; the raw segment boundary may
            # contain only the final sampled EOS. Never use it as the body.
            generated = list(output.outputs[0].token_ids)[state.sampled_rows :]
            if state.prefilled_wait:
                if generated != [self.eos]:
                    raise ValueError("Prefilled wait must end immediately")
                body_ids = [self.tokenizer.convert_tokens_to_ids("<wait>")]
                expected = state.ledger + state.expected
                start = len(expected) - 1
            else:
                if not generated or generated[-1] != self.eos or not generated[:-1]:
                    raise ValueError("Intent must produce a computed body followed by message end")
                body_ids = generated[:-1]
                start = len(state.ledger) + len(state.expected)
                expected = state.ledger + state.expected + body_ids
            if state.connector.computed_rows != len(expected):
                if os.environ.get("DUO_TRACE_PATH"):
                    trace(
                        "intent_h50_mismatch",
                        state,
                        computed_rows=state.connector.computed_rows,
                        expected_rows=len(expected),
                        ledger_rows=len(state.ledger),
                        expected_prompt_rows=len(state.expected),
                        generated=generated,
                        computed_ids=[t[1].tolist() for t in state.connector._chunks],
                        expected_ids=expected,
                        prompt_ids=list(getattr(output, "prompt_token_ids", ()) or ()),
                    )
                raise ValueError(f"Computed H50 ledger mismatch: {state.connector.computed_rows} vs {len(expected)}")
            state.connector.select(range(len(state.ledger), len(expected)), expected[len(state.ledger) :])
            fragment = state.fragment
            shared = state.connector.select_shared_once(
                fragment.shared_offsets or state.connector._shared.offsets,
                fragment.shared_token_ids or state.connector._shared.token_ids.tolist(),
            )
            state.pending_tail_token = None
            if (
                self.options.get("strip_trailing_period", False)
                and len(body_ids) > 1
                and body_ids[-1] == self._trailing_period_id
            ):
                # Sample the complete chunk normally, then commit its body
                # without the final Chinese period. H50 and next-prefill KV
                # must describe exactly the same corrected history.
                state.pending_tail_token = body_ids[-1]
                body_ids = body_ids[:-1]
                expected = expected[:-1]
                state.connector.drop_tail()
                trace("intent_trailing_period_removed", state, removed_token_id=state.pending_tail_token)
            track_repeats = (
                self.options.get("intent_output_repeat_penalty", 0.0)
                or self.options.get("intent_spoken_repetition_penalty", 1.1) > 1.0
            )
            track_waits = state.native_intent and not state.prefilled_wait and state.blank_wait.threshold
            if track_repeats or track_waits:
                speech = tuple(token for token in body_ids if token not in self._repeat_special_ids)
                if track_repeats and any(token not in self._repeat_punctuation_ids for token in speech):
                    state.recent_assistant_speech.append((state.next_block, speech))
                # Count the current prediction before any one-block playback shift.
                if track_waits:
                    text = ""
                    if speech and state.blank_wait.waits_after_reply is None:
                        text = self.tokenizer.decode(list(speech), skip_special_tokens=True)
                    state.blank_wait.record(
                        waited=body_ids == [self.tokenizer.convert_tokens_to_ids("<wait>")], text=text
                    )
            body = state.connector.select(range(start, len(expected)), body_ids)
            state.intent_last_position = int(body.positions[-1].max())
            if state.serializer.bootstrap_offset is not None:
                # Reference v2 block 0 is the executed bootstrap <wait>. User
                # observation k conditions plan k+1; overlap its Intent execution.
                generated_hidden, generated_ids = body.hidden, body_ids
                if state.next_block == 0:
                    offset = state.serializer.bootstrap_offset
                    body = state.connector.select([offset], [self.tokenizer.convert_tokens_to_ids("<wait>")])
                    body_ids = [self.tokenizer.convert_tokens_to_ids("<wait>")]
                    body_hidden = body.hidden
                else:
                    body_hidden, body_ids = state.next_body_hidden, state.next_body_ids
                state.next_body_hidden, state.next_body_ids = generated_hidden, generated_ids
            else:
                body_hidden = body.hidden
            state.current_text = self.tokenizer.decode(body_ids, skip_special_tokens=False)
            if state.native_intent:
                pinned = (
                    len(state.serializer.prefix) - len(state.serializer.separator)
                    if not state.next_block
                    else len(state.ledger)
                )
                state.native_turns.append(len(expected) - pinned)
            state.ledger = expected
            state.sampled_rows += len(generated)
            from vllm_omni.diffusion.models.duo.assembly import assemble_condition
            from vllm_omni.diffusion.models.duo.condition import RealizationConditionTicket
            from vllm_omni.diffusion.models.duo.wire import condition_to_wire

            base_seed = state.generation_seed
            if base_seed is None:
                base_seed = self.options.get("seed", 42)
            # Keep the historical explicit-seed stream for both configured and per-call seeds.
            digest = hashlib.sha256(f"{base_seed}:explicit:{state.next_block}".encode())
            if self.duo_legacy:
                seed = int(digest.hexdigest()[:15], 16)
            else:
                seed = int.from_bytes(digest.digest()[:8], "big") % (2**63 - 1)
            final = self.options.get("finite_model_blocks") == state.next_block + 1
            condition = assemble_condition(
                RealizationConditionTicket(state.session_id, state.fence, state.next_block, state.tenant),
                reference=state.reference,
                shared=shared.hidden,
                body=body_hidden,
                shared_lengths=fragment.shared_lengths,
                seed=seed,
                final=final,
                codec_mode=self.options.get("codec_mode", "stream_4frame"),
                rope=self.options.get("realization_rope", "old"),
                reset_media_cache=state.reset_media_cache,
            )
            output.multimodal_output = {"realization_condition": condition_to_wire(condition)}
            state.intent_done = True
            trace(
                "intent_complete",
                state,
                body_token_ids=body_ids,
                noise_seed=seed,
                intent_backend="vllm",
                intent_input_tokens=len(state.ledger),
                intent_last_position=state.intent_last_position,
                evicted_chunks=state.native_evicted,
            )
            state.schedule.complete("intent", state.next_block)
            child_id = f"{state.request_id}-block{state.next_block}"
            child_state = DuoChunkState(
                child_id,
                state.request_id,
                state,
                state.session_id,
                state.fence,
                state.next_block,
                state.tenant,
                state.current_text,
                final=final,
                reset_media_cache=state.reset_media_cache,
            )
            state.inflight[state.next_block] = child_id
            self.data_plane.bind_state(child_id, child_state)
            child_request = orchestrator.fork_stage_request(state.request_id, child_id, self.realization_stage_id)
            child_output = copy.copy(output)
            child_output.request_id = child_id
            task = asyncio.create_task(
                self._dispatch_realization(orchestrator, child_request, child_output, child_state)
            )
            state.dispatch_tasks.add(task)
            task.add_done_callback(state.dispatch_tasks.discard)
            state.next_block += 1
            state.busy = False
            state.intent_ready.set()
            return PartialStageForward(output, is_final_update=True, forward=False)
        mm = multimodal_payload(output)
        meta = mm["metadata"]
        expected = (state.session_id, state.fence, state.next_block)
        if (meta.get("session_id"), meta.get("fence"), meta.get("block")) != expected or meta.get(
            "denoise_nfe"
        ) != self._realization_inference_steps():
            raise ValueError("Realization output identity/denoise budget mismatch")
        payload = mm.get("payload", mm)
        if meta.get("phase") == "latent_ready":
            if meta.get("defer_clean_until_codec", False) != state.owner.schedule.defer_clean:
                raise ValueError("Session and Realization deferred-clean settings differ")
            if not all(k in payload for k in ("video_latent", "audio_latent")):
                raise ValueError("Realization early output requires video/audio latents")
            if state.awaiting_clean or meta.get("commit_nfe") != 0:
                raise ValueError("Invalid/duplicate final Euler snapshot")
            if self.options.get("realization_joint_execution", False) and not state.clean_released:
                # Admission credit only. AV publication still requires clean ACK.
                state.clean_released = True
                state.owner.realization_credit.release()
            state.awaiting_clean = True
            mm["realization_codec_route"] = {
                "height": state.owner.reference.shape[2] * 16,
                "width": state.owner.reference.shape[3] * 16,
                "reference": state.owner.reference,
                "tenant": state.tenant,
                "dispatch_ns": time.perf_counter_ns(),
                "codec_mode": self.options.get("codec_mode", "stream_4frame"),
                "final": self.options.get("finite_model_blocks") == state.next_block + 1,
            }
            trace("latent_dispatched", state, realization_ready_ns=meta["realization_state_monotonic_ns"])
            if state.owner.schedule.defer_clean:
                state.owner.schedule.complete("latent", state.next_block)
                task = asyncio.create_task(self._resume_clean_after_codec(orchestrator, req_state, state))
                state.owner.dispatch_tasks.add(task)
                task.add_done_callback(state.owner.dispatch_tasks.discard)
            if state.owner.schedule.mode != "free":
                task = asyncio.create_task(self._dispatch_codec(orchestrator, req_state, output, state, replica_id))
                state.owner.dispatch_tasks.add(task)
                task.add_done_callback(state.owner.dispatch_tasks.discard)
                return PartialStageForward(output, is_final_update=True, forward=False)
            trace("codec_dispatched", state)
            return PartialStageForward(output, is_final_update=True)
        if (
            meta.get("phase") != "clean_committed"
            or not state.awaiting_clean
            or meta.get("clean_committed") is not True
            or meta.get("commit_nfe") != 1
        ):
            raise ValueError("Missing clean acknowledgement after final Euler")
        trace(
            "clean_result_received",
            state,
            clean_worker_finished_ns=meta["realization_state_monotonic_ns"],
            clean_handoff_ms=(time.perf_counter_ns() - meta["realization_state_monotonic_ns"]) / 1e6,
        )
        state.awaiting_clean = False
        state.owner.schedule.complete("clean", state.next_block)
        if not state.clean_released:
            state.clean_released = True
            state.owner.realization_credit.release()
        return PartialStageForward(output, is_final_update=True, forward=False)

    async def _dispatch_realization(self, orchestrator, request, output, chunk):
        try:
            if chunk.owner.connector.closed or orchestrator.request_states.get(request.request_id) is not request:
                return
            await chunk.owner.realization_credit.acquire()
            await chunk.owner.schedule.admit("realization", chunk.next_block)
            if chunk.owner.connector.closed or orchestrator.request_states.get(request.request_id) is not request:
                return
            if chunk.reset_media_cache:
                if chunk.owner.next_publish != chunk.next_block:
                    raise RuntimeError("Media reset must wait for preceding AV publication")
                trace("media_cache_reset_boundary", chunk, intent_rows=len(chunk.owner.ledger))
            trace("realization_dispatched", chunk)
            await orchestrator._forward_to_next_stage(
                request.request_id,
                self.intent_stage_id,
                output,
                request,
                is_streaming_session=True,
                is_final_update=True,
            )
            trace("stage_forward_complete", chunk, stage="realization")
            chunk.owner.schedule.complete("realization_sent", chunk.next_block)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await orchestrator._handle_forward_failure(request.request_id, self.realization_stage_id, request, exc)

    async def _resume_clean_after_codec(self, orchestrator, request, chunk):
        try:
            await chunk.owner.schedule.admit("clean", chunk.next_block)
            if chunk.owner.connector.closed or orchestrator.request_states.get(request.request_id) is not request:
                return
            trace("clean_resume_requested", chunk)
            await orchestrator.stage_pools[self.realization_stage_id].submit_interaction(
                request.request_id,
                {
                    "event_id": f"clean-{chunk.fence}-{chunk.next_block}",
                    "event": {"realization_resume_clean": [chunk.session_id, chunk.fence, chunk.next_block]},
                },
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await orchestrator._handle_forward_failure(request.request_id, self.realization_stage_id, request, exc)

    async def _dispatch_codec(self, orchestrator, request, output, chunk, replica_id):
        try:
            await chunk.owner.schedule.admit("codec", chunk.next_block)
            if chunk.owner.connector.closed or orchestrator.request_states.get(request.request_id) is not request:
                return
            output.multimodal_output["realization_codec_route"]["dispatch_ns"] = time.perf_counter_ns()
            trace("codec_dispatched", chunk)
            await orchestrator._forward_to_next_stage(
                request.request_id,
                self.realization_stage_id,
                output,
                request,
                src_replica_id=replica_id,
                is_streaming_session=True,
                is_final_update=True,
            )
            trace("stage_forward_complete", chunk, stage="codec")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await orchestrator._handle_forward_failure(request.request_id, self.codec_stage_id, request, exc)
