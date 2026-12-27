# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Create a new, self-contained runtime configuration for Duo."""

import argparse
import hashlib
import json
import shlex
import shutil
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory

import yaml
from PIL import Image, ImageOps

p = argparse.ArgumentParser(description=__doc__)
for name in (
    "runtime-dir",
    "model-root",
    "reference-image",
    "reference-latent",
    "engine-python",
    "web-python",
):
    p.add_argument("--" + name, type=Path, required=True)
for name in ("intent-adapter", "intent-protocol", "asr-model"):
    p.add_argument("--" + name, type=Path)
p.add_argument("--intent-c2-clock-off", type=Path, help="C2 clock checkpoint for Intent with time rotation disabled")
p.add_argument(
    "--intent-tight-prefix",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Rotate Intent system-prefix keys on KV eviction to stay adjacent to retained history (default: on)",
)
realization = p.add_mutually_exclusive_group(required=True)
realization.add_argument("--realization-adapter", type=Path, help="Fixed adapter for the BF16 Realization base")
realization.add_argument("--realization-dcp", type=Path, help="Duo release directory or its realization/DCP directory")
realization.add_argument(
    "--fp8-transformer", type=Path, help="Directory containing the serialized ModelOpt FP8 transformer"
)
p.add_argument(
    "--clean-history-chunks", type=int, help="Maximum previous AV chunks visible to the Realization clean pass"
)
p.add_argument(
    "--asr-mode",
    choices=("win4_auto_r0_nosystem", "overlap", "none"),
    default=None,
    help="ASR windowing/continuation strategy (default: win4_auto_r0_nosystem)",
)
p.add_argument(
    "--asr-language-bias",
    type=float,
    nargs=3,
    metavar=("ZH", "EN", "PREVIOUS"),
    help="Add logit offsets only to fresh win4 language labels. Omit to disable.",
)
p.add_argument("--asr-overlap-previous-chunk", action=argparse.BooleanOptionalAction, default=None)
p.add_argument(
    "--asr-vad-model",
    type=Path,
    help="Optional Silero VAD ONNX model path for dynamic tail-silence ASR rollback presets",
)
p.add_argument(
    "--intent-blank-wait-threshold",
    type=int,
    default=4,
    help="After a reply, keep waiting on blank input after this many consecutive waits (0 disables)",
)
p.add_argument(
    "--intent-question-speak-bias",
    type=float,
    default=0.5,
    help="Add to the initial <speak> logit when the current User chunk ends in ? or ？ (0 disables)",
)
p.add_argument(
    "--intent-output-repeat-penalty",
    type=float,
    default=2.0,
    help="Recent assistant bigram logit penalty; 0 disables",
)
p.add_argument(
    "--intent-system-prompt-version",
    choices=("v2", "legacy"),
    default="v2",
    help="Template for Intent persona descriptions (default: v2 for v2.1.2)",
)
p.add_argument(
    "--intent-spoken-repetition-penalty",
    type=float,
    default=1.1,
    help="Repetition penalty for recently spoken Assistant body tokens",
)
p.add_argument("--precision", choices=("bf16", "fp8"), default="bf16")
p.add_argument("--fp8-profiles", help="Profile path pattern containing {rank}")
p.add_argument("--fa3-library", type=Path, help="Optional full-API FA3 shared library for FP8")
p.add_argument("--sample-dir", type=Path)
p.add_argument("--recordings-dir", type=Path, help="Directory for call recordings (default: runtime/recordings)")
p.add_argument(
    "--personas-dir",
    type=Path,
    help="Directory containing personas.json and portraits/<key>/{portrait.jpg,reference.pt}",
)
p.add_argument("--web-host", default="127.0.0.1")
p.add_argument("--web-port", type=int, default=18080)
p.add_argument("--backend-port", type=int, default=8091)
p.add_argument("--defer-clean", action=argparse.BooleanOptionalAction, default=True)
p.add_argument("--joint-execution", action="store_true", help="Enable joint mode (requires --no-defer-clean)")
p.add_argument(
    "--latent-stream",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="Stream SolarX AV per latent for compatible live clients (default with deferred clean)",
)
p.add_argument("--decode-backend", choices=("native", "solarx"), default="solarx")
p.add_argument("--reference-window-chunks", type=int, default=21, help="Window including current; 0 = no window")
p.add_argument(
    "--first-gen-ref-chunks",
    type=int,
    default=10,
    help="Generated blocks whose clean Realization KV is never evicted (anchors); 0 disables",
)
p.add_argument(
    "--kv-reset-chunks",
    type=int,
    default=20,
    help="Every N-th block cuts the ordinary Realization history to the previous block; 0 disables",
)
p.add_argument("--alignment-python", type=Path)
p.add_argument("--alignment-pythonpath", default="")
p.add_argument("--alignment-model", type=Path)
a = p.parse_args()
base = a.model_root.resolve()
bundle = (base / "intent_adapter/serving.protocol.json").is_file()
backbone = base / "Ref2VA/transformer"
if bundle:
    backbone = base / "realization/backbone"
    a.intent_adapter = a.intent_adapter or base / "intent_adapter"
    a.intent_protocol = a.intent_protocol or a.intent_adapter / "serving.protocol.json"
    a.asr_model = a.asr_model or base / "speech/recognizer"
    for component in (
        "release.json",
        "model_index.json",
        "intent/config.json",
        "codec/audio_vae/config.json",
        "codec/audio_vae/model.safetensors",
        "codec/video_vae/source/config.json",
        "codec/video_vae/model.safetensors",
    ):
        if not (base / component).is_file():
            p.error(f"Incomplete Duo base: missing {component}")
    if not a.fp8_transformer and not (backbone / "model.safetensors.index.json").is_file():
        p.error("Incomplete Duo base: missing FL2VA backbone index")
    overlay = a.fp8_transformer or a.realization_dcp
    if overlay and (overlay / "release.json").is_file():
        release = json.loads((overlay / "release.json").read_text())
        dependency = release.get("dependency")
        if dependency:
            base_release = json.loads((base / "release.json").read_text())
            if dependency.split("/")[-1] != base_release["name"]:
                p.error(f"Realization requires {dependency}, got {base_release['name']}")
        if a.fp8_transformer:
            a.fp8_transformer /= "realization"
for option in ("intent_adapter", "intent_protocol", "asr_model"):
    if getattr(a, option) is None:
        p.error(f"--{option.replace('_', '-')} is required without a Duo base bundle")
if a.intent_protocol.is_file():
    try:
        protocol = json.loads(a.intent_protocol.read_text())
    except (OSError, ValueError) as exc:
        p.error(f"Cannot read Intent protocol {a.intent_protocol}: {exc}")
    if not isinstance(protocol, dict):
        p.error("Expected an Intent protocol JSON object")
    if bundle and a.intent_adapter.resolve() == (base / "intent_adapter").resolve():
        bundled = base / "intent_adapter/serving.protocol.json"
        if a.intent_protocol.resolve() != bundled.resolve() and protocol != json.loads(bundled.read_text()):
            p.error("Intent protocol differs from the bundled adapter. Use the bundled serving.protocol.json")
    if protocol.get("intent_version") == "2.1.3":
        clock = a.intent_c2_clock_off or a.intent_adapter / "adapters-384.pt"
        if not clock.is_file() or hashlib.sha256(clock.read_bytes()).hexdigest() != protocol.get("intent_c2_sha256"):
            p.error("Missing or mismatched Intent v2.1.3 adapters-384.pt")
        a.intent_c2_clock_off = clock
if a.asr_mode is not None:
    asr_mode = a.asr_mode
elif a.asr_overlap_previous_chunk is True:
    asr_mode = "overlap"
elif a.asr_overlap_previous_chunk is False:
    asr_mode = "none"
else:
    asr_mode = "win4_auto_r0_nosystem"
if a.asr_language_bias is not None:
    if asr_mode != "win4_auto_r0_nosystem" or not all(0 <= x < float("inf") for x in a.asr_language_bias):
        p.error("--asr-language-bias requires win4 and three finite nonnegative offsets")
if a.latent_stream is None:
    a.latent_stream = a.decode_backend == "solarx" and a.defer_clean
if a.latent_stream and (a.decode_backend != "solarx" or not a.defer_clean):
    p.error("--latent-stream requires SolarX and deferred clean")
if a.joint_execution and a.defer_clean:
    p.error("--joint-execution requires --no-defer-clean")
if a.clean_history_chunks is not None and (a.clean_history_chunks < 0 or a.joint_execution):
    p.error("--clean-history-chunks requires a nonnegative count and separate clean execution")
if a.first_gen_ref_chunks < 0 or a.kv_reset_chunks < 0:
    p.error("--first-gen-ref-chunks and --kv-reset-chunks must be nonnegative")
if (a.first_gen_ref_chunks or a.kv_reset_chunks) and (a.joint_execution or a.clean_history_chunks is not None):
    p.error("--joint-execution and --clean-history-chunks require --first-gen-ref-chunks 0 --kv-reset-chunks 0")
if a.intent_c2_clock_off is not None and not a.intent_c2_clock_off.is_file():
    p.error("--intent-c2-clock-off must be an existing file")
if a.intent_blank_wait_threshold < 0:
    p.error("--intent-blank-wait-threshold must be nonnegative")
if not 0 <= a.intent_question_speak_bias < float("inf"):
    p.error("--intent-question-speak-bias must be finite and nonnegative")
if not 0 <= a.intent_output_repeat_penalty <= 10:
    p.error("--intent-output-repeat-penalty must be between 0 and 10")
if not 1.0 <= a.intent_spoken_repetition_penalty < float("inf"):
    p.error("--intent-spoken-repetition-penalty must be finite and at least 1.0")
if a.precision == "fp8" and not (a.fp8_profiles or a.fp8_transformer):
    p.error("--precision fp8 requires --fp8-profiles")
if a.fa3_library and not a.fp8_profiles:
    p.error("--fa3-library requires --fp8-profiles")
if a.fa3_library and not a.fa3_library.is_file():
    p.error("--fa3-library must be an existing file")
if a.fp8_profiles and "{rank}" not in a.fp8_profiles:
    p.error("--fp8-profiles must contain {rank}")
if bool(a.alignment_python) != bool(a.alignment_model):
    p.error("--alignment-python and --alignment-model must be provided together")
if a.reference_window_chunks < 0:
    p.error("--reference-window-chunks must be nonnegative")
for name in (
    "model_root",
    "intent_adapter",
    "intent_protocol",
    "realization_adapter",
    "realization_dcp",
    "fp8_transformer",
    "asr_model",
    "asr_vad_model",
    "reference_image",
    "reference_latent",
    "engine_python",
    "web_python",
    "sample_dir",
    "personas_dir",
    "alignment_python",
    "alignment_model",
):
    path = getattr(a, name)
    if path is not None and not path.exists():
        p.error(f"--{name.replace('_', '-')} does not exist: {path}")
if a.fp8_transformer:
    quant_config = json.loads((a.fp8_transformer / "config.json").read_text()).get("quantization_config")
    if not quant_config or quant_config.get("quant_algo") != "FP8_PER_CHANNEL_PER_TOKEN":
        p.error("--fp8-transformer must provide FP8_PER_CHANNEL_PER_TOKEN quantization_config in config.json")

root = Path(__file__).resolve().parent
repo = root.parents[1]
runtime = a.runtime_dir.resolve()
if a.realization_dcp:
    from duo_dcp import export_dcp_adapter, read_dcp_manifest

    if runtime.exists():
        p.error(f"--runtime-dir already exists: {runtime}")
    try:
        realization, manifest = read_dcp_manifest(a.realization_dcp)
        dcp_steps = manifest["inference"]["sampling_steps"]
        if a.joint_execution and dcp_steps != 4:
            p.error("--joint-execution requires a four-step DCP")
        runtime.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=runtime.parent) as temporary:
            exported = Path(temporary) / "realization_adapter.safetensors"
            dcp_modules = export_dcp_adapter(realization, manifest, backbone, exported)
            runtime.mkdir()
            a.realization_adapter = runtime / exported.name
            exported.replace(a.realization_adapter)
    except (OSError, ValueError, KeyError) as exc:
        p.error(f"--realization-dcp: {exc}")
else:
    runtime.mkdir(parents=True, exist_ok=False)
partition = "Ref2VA"
if bundle:
    # Preserve the native loader's directory structure without duplicating weights.
    a.model_root = runtime / "model"
    partition = "FL2VA"
    model_dir = a.model_root / partition
    model_dir.mkdir(parents=True)
    for name, source in {
        "text_encoder": base / "intent",
        "transformer": backbone,
        "model_index.json": base / "model_index.json",
        "audio_vae": base / "codec/audio_vae",
    }.items():
        (model_dir / name).symlink_to(source)
    video = model_dir / "video_vae"
    (video / "source").mkdir(parents=True)
    for component in (base / "codec/video_vae").iterdir():
        if component.is_file() and component.name != "model.safetensors":
            (video / component.name).symlink_to(component)
    for filename in ("source/config.json", "model.safetensors"):
        (video / "source" / Path(filename).name).symlink_to(base / "codec/video_vae" / filename)
shutil.copytree(root / "web", runtime / "web")
# The standalone web environment does not install vllm_omni.
shutil.copyfile(
    root.parents[1] / "vllm_omni/model_executor/models/duo/intent_prompt.py", runtime / "web/intent_prompt.py"
)
(runtime / "assets").mkdir()
(runtime / "personas").mkdir()
reference_image = runtime / "assets" / ("reference" + a.reference_image.suffix)
reference_latent = runtime / "assets" / "reference.pt"
shutil.copyfile(a.reference_image, reference_image)
shutil.copyfile(a.reference_latent, reference_latent)
portraits = runtime / "web" / "portraits"
if a.personas_dir:
    presets = json.loads((a.personas_dir / "personas.json").read_text())
    if not isinstance(presets, dict) or not presets:
        p.error("personas.json must contain at least one preset")
    for key, preset in presets.items():
        if not key or Path(key).name != key or key in (".", ".."):
            p.error("preset keys must be simple directory names")
        if (
            not isinstance(preset, dict)
            or not preset.get("label")
            or not (
                preset.get("system_prompt")
                or any(
                    isinstance(preset.get(k), str) and preset[k].strip()
                    for k in ("appearance", "environment", "voice", "initial_pose")
                )
            )
        ):
            p.error(f"preset {key!r} needs a label and system_prompt or valid persona fields")
        for file in ("portrait.jpg", "reference.pt"):
            if not (a.personas_dir / "portraits" / key / file).is_file():
                p.error(f"preset {key!r} is missing {file}")
    shutil.copyfile(a.personas_dir / "personas.json", runtime / "web" / "personas.json")
    shutil.copytree(a.personas_dir / "portraits", portraits, dirs_exist_ok=True)
else:
    (portraits / "default").mkdir(parents=True)
    with Image.open(a.reference_image) as image:
        ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (576, 768)).save(
            portraits / "default" / "portrait.jpg", quality=94
        )
    shutil.copyfile(reference_latent, portraits / "default" / "reference.pt")
paths = dict(
    RUNTIME_DIR=str(runtime),
    MODEL_ROOT=str(a.model_root.resolve()),
    INTENT_ADAPTER=str(a.intent_adapter.resolve()),
    INTENT_PROTOCOL=str(a.intent_protocol.resolve()),
    REALIZATION_ADAPTER=str(a.realization_adapter.resolve()) if a.realization_adapter else "",
    ASR_MODEL=str(a.asr_model.resolve()),
)
session_values = {k: json.dumps(v)[1:-1] for k, v in paths.items()}
(runtime / "session.json").write_text(Template((root / "session.template.json").read_text()).substitute(session_values))


def render_yaml(value):
    if isinstance(value, str):
        return Template(value).substitute(paths)
    if isinstance(value, list):
        return [render_yaml(item) for item in value]
    if isinstance(value, dict):
        return {key: render_yaml(item) for key, item in value.items()}
    return value


deployment = render_yaml(yaml.safe_load((root / "deploy.template.yaml").read_text()))
if a.intent_c2_clock_off is not None:
    deployment["stages"][1]["hf_overrides"]["intent_c2_clock_off"] = str(a.intent_c2_clock_off.resolve())
deployment["stages"][1]["hf_overrides"]["duo_tight_prefix_window"] = bool(a.intent_tight_prefix)
session = json.loads((runtime / "session.json").read_text())
if a.asr_language_bias is not None:
    session["asr_language_bias"] = a.asr_language_bias
    session["asr_tokenizer"] = paths["ASR_MODEL"]
    deployment["stages"][0].update(
        model_runner="v1",
        logits_processors=["vllm_omni.model_executor.models.duo.asr_language:LanguageBias"],
        logprobs_mode="raw_logprobs",
    )
session.update(
    reference_image=str(reference_image),
    reference_latent=str(reference_latent),
    reference_image_sha256=hashlib.sha256(reference_image.read_bytes()).hexdigest(),
    realization_defer_clean_until_codec=a.defer_clean,
    latent_stream=a.latent_stream,
    realization_joint_execution=a.joint_execution,
    asr_mode=asr_mode,
    asr_overlap_previous_chunk=asr_mode == "overlap",
    asr_tokenizer=paths["ASR_MODEL"],
    intent_blank_wait_threshold=a.intent_blank_wait_threshold,
    intent_system_prompt_version=a.intent_system_prompt_version,
    intent_question_speak_bias=a.intent_question_speak_bias,
    intent_output_repeat_penalty=a.intent_output_repeat_penalty,
    intent_spoken_repetition_penalty=a.intent_spoken_repetition_penalty,
)
if a.asr_vad_model is not None:
    session["asr_vad_model"] = str(a.asr_vad_model.resolve())
if a.realization_dcp:
    session["realization_num_inference_steps"] = dcp_steps
if a.joint_execution:
    session["realization_scheduling"] = "free"
(runtime / "session.json").write_text(json.dumps(session, ensure_ascii=False, indent=2) + "\n")
stage = deployment["stages"][2]
if bundle:
    stage["model"] = str(model_dir)
realization_config = stage["model_config"]["duo"]
realization_config.update(
    defer_clean_until_codec=a.defer_clean,
    joint_execution=a.joint_execution,
    fp8_gemm=a.precision == "fp8" and a.fp8_transformer is None,
)
if a.asr_vad_model is not None:
    session["asr_vad_model"] = str(a.asr_vad_model.resolve())
if a.realization_dcp:
    realization_config.update(
        sampling_stage=manifest["stage"], flow_shift=manifest["inference"]["flow_shift"], adapter_modules=dcp_modules
    )
    stage["default_sampling_params"]["num_inference_steps"] = dcp_steps
    if dcp_steps != 4:
        realization_config.update(fused_denoise=False, reuse_static_text=False)
        realization_config.pop("text_graph_buckets", None)
if a.fp8_transformer:
    model = runtime / "realization"
    model.mkdir()
    (model / "transformer").symlink_to(a.fp8_transformer.resolve(), target_is_directory=True)
    shutil.copyfile(a.model_root / partition / "model_index.json", model / "model_index.json")
    stage.update(model=str(model), quantization_config=quant_config)
    realization_config.pop("adapter_path")
    realization_config["merge_fixed_adapter"] = False
if a.clean_history_chunks is not None:
    realization_config["clean_history_chunks"] = a.clean_history_chunks
if a.joint_execution:
    deployment["stages"][2]["max_num_seqs"] = 2
    realization_config.pop("text_graph_buckets", None)
if not realization_config.get("text_graph_buckets"):
    realization_config.pop("shared_graph_buckets", None)
codec = deployment["stages"][3]
codec["model_config"]["duo_codec"].update(next_block_lookahead=False, decode_backend=a.decode_backend)
if a.latent_stream:
    codec.update(
        step_execution=True,
        streaming_output=True,
        max_num_seqs=1,
        diffusion_model_runner_cls="vllm_omni.diffusion.models.duo.model_runner.DuoCodecRunner",
    )
if a.reference_window_chunks:
    realization_config["reference_window_chunks"] = a.reference_window_chunks
else:
    realization_config.pop("reference_window_chunks", None)
realization_config.update(first_gen_ref_chunks=a.first_gen_ref_chunks, kv_reset_chunks=a.kv_reset_chunks)
(runtime / "deploy.yaml").write_text(yaml.safe_dump(deployment, sort_keys=False))
preset_path = runtime / "web" / "preset.json"
preset = json.loads(preset_path.read_text())
preset["model"] = paths["ASR_MODEL"]
preset_path.write_text(json.dumps(preset, ensure_ascii=False, indent=2) + "\n")
env = dict(
    DUO_REPO=str(repo),
    DUO_RUNTIME_DIR=str(runtime),
    DUO_MODEL_ROOT=paths["MODEL_ROOT"],
    DUO_ASR_MODEL=paths["ASR_MODEL"],
    DUO_ENGINE_PYTHON=str(a.engine_python.absolute()),
    DUO_WEB_PYTHON=str(a.web_python.absolute()),
    DUO_ENGINE_PYTHONPATH=str(repo),
    DUO_PRECISION=a.precision,
    DUO_ENGINE_URL="http://127.0.0.1:" + str(a.backend_port),
    DUO_BACKEND_PORT=str(a.backend_port),
    DUO_WEB_HOST=a.web_host,
    DUO_WEB_PORT=str(a.web_port),
    DUO_RECORDINGS_DIR=str(a.recordings_dir.resolve() if a.recordings_dir else runtime / "recordings"),
)
if a.sample_dir:
    env["DUO_SAMPLE_DIR"] = str(a.sample_dir.resolve())
if a.fp8_profiles:
    env["DUO_FP8_PROFILES"] = str(Path(a.fp8_profiles).absolute())
if a.fa3_library:
    env["DUO_FA3_LIBRARY"] = str(a.fa3_library.resolve())
if a.alignment_python:
    env.update(
        DUO_ALIGNMENT_PYTHON=str(a.alignment_python.absolute()),
        DUO_ALIGNMENT_PYTHONPATH=a.alignment_pythonpath,
        DUO_ALIGNMENT_MODEL=str(a.alignment_model.resolve()),
        DUO_INTENT_ADAPTER=paths["INTENT_ADAPTER"],
    )
(runtime / "environment.sh").write_text("\n".join("export " + k + "=" + shlex.quote(v) for k, v in env.items()) + "\n")
for name in ("serve.sh", "run-web.sh"):
    shutil.copy2(root / name, runtime / name)
print(runtime)
