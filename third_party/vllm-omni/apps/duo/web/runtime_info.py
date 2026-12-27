# SPDX-License-Identifier: Apache-2.0
"""Read the prepared Duo configuration without loading the engine or its weights."""

import asyncio
import json
import math
import os
import re
import socket
from pathlib import Path
from urllib.parse import urlsplit

import yaml

# Only experiment parameters allow open-ended keys. Filter nested values too.
PRIVATE = re.compile(
    r"secret|password|passwd|credential|authorization|cookie|private.?key|api.?key|access.?key|"
    r"access.?token|bearer|(?:^|[_-])(?:key|token|auth|jwt|raw|deploy)(?:$|[_-])|adapter_module",
    re.I,
)


# A branch may nest its experimental options inside sampling.extra_args.
INTERNAL = set(
    """
    cudagraph_capture_sizes shared_graph_buckets text_graph_buckets vocab_size max_position_embeddings
    kv_cache_memory_bytes
    gpu_memory_utilization max_num_batched_tokens disable_custom_all_reduce fused_denoise compact_padding
    reuse_static_text merge_fixed_adapter reuse_time_conditioning prewarm_text_graphs kv_capacity num_blocks
    page_size max_graphs prefix_capacity max_pending_output_bytes_per_session stack_tiling audio_headroom_db
    cache_temporal_overlap next_block_lookahead role_embedding
""".split()
)


def clean(value, depth=0):
    if depth > 16:
        return None
    if isinstance(value, dict):
        return {
            key: clean(item, depth + 1)
            for key, item in value.items()
            if isinstance(key, str) and not PRIVATE.search(key) and key.removeprefix("intent_") not in INTERNAL
        }
    if isinstance(value, list):
        return [clean(item, depth + 1) for item in value]
    if isinstance(value, str):
        if re.search(r"://[^/\s]*@|[?&](?:[^=]*token|signature|[^=]*key)=|Bearer\s+", value, re.I):
            return None
        return value
    if isinstance(value, int) or isinstance(value, float) and math.isfinite(value):
        return value
    return None


def mapping(value):
    return value if isinstance(value, dict) else {}


def read_config(path):
    try:
        data = path.read_text(encoding="utf-8")
        return mapping(yaml.safe_load(data) if path.suffix == ".yaml" else json.loads(data))
    except (OSError, ValueError, yaml.YAMLError, RecursionError):
        return {}


def pick(source, fields):
    return {key: source.get(key) for key in fields.split()}


def stages_info(session, deploy, release):
    stages = deploy.get("stages")
    by_id = {str(s.get("stage_id")): s for s in stages if isinstance(s, dict)} if isinstance(stages, list) else {}
    asr, intent, realization, codec = (by_id.get(str(i), {}) for i in range(4))
    intent_session = pick(
        session,
        """
        intent_window_tokens intent_system_prompt_version conditioning_profile wait_for_user_speech
        wait_until_first_utterance_complete strip_trailing_period intent_output_repeat_penalty
        intent_spoken_repetition_penalty intent_question_speak_bias intent_blank_wait_threshold
    """,
    )
    intent_params = mapping(intent.get("default_sampling_params"))
    intent_sampling = pick(intent_params, "temperature max_tokens")
    overrides = mapping(intent.get("hf_overrides"))
    c2_path = overrides.get("intent_c2_clock_off")
    has_tight_prefix = "duo_tight_prefix_window" in overrides
    tight_prefix = bool(overrides.get("duo_tight_prefix_window", True)) if intent else None
    manifest = session.get("intent_protocol_manifest")
    protocol = read_config(Path(manifest)) if isinstance(manifest, str) else {}
    contract = mapping(mapping(protocol.get("training_options")).get("video_cache_contract"))
    pixels = contract.get("max_pixels")
    if isinstance(pixels, list) and len(pixels) == 1:
        pixels = pixels[0]
    intent_info = {
        "c2_adapter_path": c2_path,
        "c2_clock_off": bool(c2_path),
        "tight_prefix_window": tight_prefix,
        "max_pixels": pixels if type(pixels) is int else None,
        **intent_session,
        **pick(intent, "model dtype tensor_parallel_size max_model_len"),
        **intent_sampling,
        "adapter_path": overrides.get("intent_adapter_path")
        or session.get("intent_adapter_path")
        or session.get("tokenizer"),
        "extra": {
            **({"intent_tight_prefix": tight_prefix} if has_tight_prefix else {}),
            **{k: v for k, v in intent_params.items() if k not in intent_sampling and k != "detokenize"},
            **{
                k: v
                for k, v in session.items()
                if k.startswith("intent_")
                and k not in intent_session
                and k not in ("intent_protocol_manifest", "intent_backend", "intent_adapter_path")
            },
        },
    }
    duo = mapping(mapping(realization.get("model_config")).get("duo"))
    params = mapping(realization.get("default_sampling_params"))
    backbone = mapping(release.get("realization_backbone"))
    realization_info = {
        **pick(
            duo,
            """adapter_format rank alpha fp8_gemm sampling_stage flow_shift
                  first_gen_ref_chunks kv_reset_chunks reference_window_chunks""",
        ),
        **pick(realization, "model dtype"),
        **pick(mapping(realization.get("parallel_config")), "tensor_parallel_size"),
        **pick(session, "realization_rope realization_conditioning realization_scheduling latent_stream"),
        "checkpoint_id": backbone.get("checkpoint_id"),
        "adapter_path": duo.get("adapter_path", backbone.get("adapter")),
        "num_inference_steps": session.get("realization_num_inference_steps", params.get("num_inference_steps")),
        "seed": session.get("seed", params.get("seed")),
        "realization_joint_execution": session.get("realization_joint_execution", duo.get("joint_execution")),
        "defer_clean_until_codec": duo.get(
            "defer_clean_until_codec", session.get("realization_defer_clean_until_codec")
        ),
        "realization_early_codec_dispatch": mapping(params.get("extra_args")).get(
            "realization_early_codec_dispatch", session.get("realization_early_codec_dispatch")
        ),
    }
    decoder = mapping(mapping(codec.get("model_config")).get("duo_codec"))
    codec_info = {
        "dtype": codec.get("dtype"),
        **pick(mapping(codec.get("parallel_config")), "tensor_parallel_size"),
        **pick(decoder, "decode_backend width height"),
        "codec_mode": session.get("codec_mode", decoder.get("codec_mode")),
    }
    asr_params = mapping(asr.get("default_sampling_params"))
    asr_sampling = pick(asr_params, "temperature max_tokens repetition_penalty")
    asr_info = {
        **pick(asr, "model dtype"),
        **pick(session, "asr_mode asr_scheduling asr_overlap_previous_chunk asr_language_bias"),
        **asr_sampling,
        "extra": {k: v for k, v in asr_params.items() if k not in asr_sampling and k != "detokenize"},
    }
    return dict(intent=intent_info, realization=realization_info, codec=codec_info, asr=asr_info)


async def pod_ip(host):
    if ip := os.getenv("POD_IP"):
        return ip
    if match := re.match(r"gpulingjun(\d{12})(?:\.|$)", host):
        digits = match.group(1)
        return ".".join(str(int(digits[i : i + 3])) for i in range(0, 12, 3))
    try:
        return await asyncio.wait_for(asyncio.to_thread(socket.gethostbyname, host), timeout=0.3)
    except (OSError, asyncio.TimeoutError):
        return None


def port(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def runtime_config(root, engine):
    session = read_config(root / "session.json")
    deploy = read_config(root / "deploy.yaml")
    directory = os.getenv("DUO_RELEASE_DIR")
    release = read_config(Path(directory) / "release.json") if directory else {}
    commit = os.getenv("DUO_COMMIT") or release.get("commit")
    try:
        engine_port = urlsplit(engine).port
    except ValueError:
        engine_port = None
    service = {
        "branch": release.get("branch"),
        "dirty_tracked": bool(release["dirty_tracked"]) if release.get("dirty_tracked") is not None else None,
        "commit": commit,
        "record_id": os.getenv("EXECUTIONRECORD_ID") or release.get("record_id"),
        "release_name": os.getenv("DUO_RELEASE_NAME"),
        "vllm_version": os.getenv("DUO_VLLM_VERSION"),
        "web_port": port(os.getenv("DUO_WEB_PORT", "18080")),
        "backend_port": port(os.getenv("DUO_BACKEND_PORT")) or engine_port,
    }
    return clean({"service": service, **stages_info(session, deploy, release)})
