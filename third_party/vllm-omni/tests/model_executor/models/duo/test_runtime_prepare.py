# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks of prepared Realization FA3 configuration and launcher isolation."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

PREPARE = Path(__file__).resolve().parents[4] / "apps/duo/prepare.py"


@pytest.fixture
def inputs(tmp_path):
    image = tmp_path / "reference.png"
    Image.new("RGB", (4, 4)).save(image)
    artifact = tmp_path / "artifact"
    artifact.write_text("{}")
    engine = tmp_path / "fake engine"
    engine.write_text('#!/bin/sh\nprintf "%s\\n" "${DUO_FP8_FA3_LIBRARY-unset}" "${DUO_FP8_ATTENTION-unset}"\n')
    engine.chmod(0o755)
    library = tmp_path / "library with spaces.so"
    library.write_text("dummy")
    args = []
    for name in (
        "model-root",
        "intent-adapter",
        "intent-protocol",
        "realization-adapter",
        "asr-model",
        "reference-latent",
    ):
        args += ["--" + name, str(artifact)]
    args += ["--reference-image", str(image), "--engine-python", str(engine), "--web-python", sys.executable]
    return args, library


@pytest.mark.parametrize("options,expected", [([], 0.5), (["--intent-question-speak-bias", "0"], 0.0)])
def test_question_speak_bias_session(tmp_path, inputs, options, expected):
    args, _ = inputs
    runtime = tmp_path / "runtime"
    cmd = [sys.executable, str(PREPARE), "--runtime-dir", str(runtime), *args, *options]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert json.loads((runtime / "session.json").read_text())["intent_question_speak_bias"] == expected


@pytest.mark.parametrize("precision,configured", [("bf16", False), ("fp8", False), ("fp8", True)])
def test_prepared_launcher_does_not_inherit_library(tmp_path, inputs, precision, configured):
    args, library = inputs
    runtime = tmp_path / "runtime"
    cmd = [sys.executable, str(PREPARE), "--runtime-dir", str(runtime), *args, "--precision", precision]
    if precision == "fp8":
        cmd += ["--fp8-profiles", str(tmp_path / "profile.rank{rank}.pt")]
    if configured:
        cmd += ["--fa3-library", str(library)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    env = os.environ.copy()
    env.update(DUO_FA3_LIBRARY="/inherited/duo.so", DUO_FP8_FA3_LIBRARY="/inherited/runtime.so")
    result = subprocess.run(["bash", str(runtime / "serve.sh")], env=env, check=True, capture_output=True, text=True)
    assert result.stdout.splitlines() == [
        str(library.resolve()) if configured else "unset",
        "1" if precision == "fp8" else "unset",
    ]
    assert ("DUO_FA3_LIBRARY=" in (runtime / "environment.sh").read_text()) is configured


@pytest.mark.parametrize("precision,library_kind", [("bf16", "file"), ("fp8", "directory"), ("fp8", "missing")])
def test_fa3_library_validation(tmp_path, inputs, precision, library_kind):
    args, library = inputs
    path = {"file": library, "directory": tmp_path, "missing": tmp_path / "missing.so"}[library_kind]
    cmd = [
        sys.executable,
        str(PREPARE),
        "--runtime-dir",
        str(tmp_path / "runtime"),
        *args,
        "--precision",
        precision,
        "--fa3-library",
        str(path),
    ]
    if precision == "fp8":
        cmd += ["--fp8-profiles", str(tmp_path / "profile.rank{rank}.pt")]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode != 0
    assert "--fa3-library" in result.stderr
    assert not (tmp_path / "runtime").exists()


@pytest.mark.parametrize("threshold", [None, 0, 6, -1])
def test_blank_wait_threshold(tmp_path, inputs, threshold):
    args, _ = inputs
    runtime = tmp_path / "runtime"
    cmd = [sys.executable, str(PREPARE), "--runtime-dir", str(runtime), *args]
    if threshold is not None:
        cmd.extend(["--intent-blank-wait-threshold", str(threshold)])
    result = subprocess.run(cmd, capture_output=True, text=True)
    if threshold == -1:
        assert result.returncode and "--intent-blank-wait-threshold" in result.stderr
    else:
        result.check_returncode()
        config = json.loads((runtime / "session.json").read_text())
        assert config["intent_blank_wait_threshold"] == (4 if threshold is None else threshold)


@pytest.mark.parametrize(
    "options,version,penalty",
    [
        ([], "v2", 1.1),
        (["--intent-system-prompt-version", "legacy", "--intent-spoken-repetition-penalty", "1"], "legacy", 1.0),
    ],
)
def test_intent_prompt_and_penalty(tmp_path, inputs, options, version, penalty):
    args, _ = inputs
    runtime = tmp_path / "runtime"
    subprocess.run([sys.executable, str(PREPARE), "--runtime-dir", str(runtime), *args, *options], check=True)
    session = json.loads((runtime / "session.json").read_text())
    assert session["intent_system_prompt_version"] == version
    assert session["intent_spoken_repetition_penalty"] == penalty
    assert session["intent_output_repeat_penalty"] == 2.0
    check = """
import asyncio, json, sys
import persona
from intent_prompt import FIELDS, parse_prompt, render_prompt

version = sys.argv[1]
message = persona.PRESETS['default']['system_prompt']
folder = asyncio.run(persona.prepare(dict(preset='default', prompt_mode='system', system_prompt=message)))
assert (folder / 'system_message.txt').read_text() == message
saved = json.loads((folder / 'description.json').read_text())
separator = " " if version == "v2" else chr(10)
assert saved == separator.join(["参考图中的人物。", "参考图中的场景。", "面向镜头。"])
assert ('USER camera' in message) == (version == 'v2')
assert message.endswith('In this chunk, the assistant should say:') == (version == 'legacy')
for mask in range(1, 1 << len(FIELDS)):
    fields = {k: k if mask & (1 << i) else "  " for i, k in enumerate(FIELDS)}
    expected = [k for k in FIELDS if fields[k].strip()]
    folder = asyncio.run(persona.prepare(dict(preset="default", **fields)))
    assert json.loads((folder / "description.json").read_text()) == chr(10).join(expected)
    prompt = render_prompt(dict(reversed(list(fields.items()))), version)
    assert parse_prompt(prompt.text) == prompt
    assert persona._prompt_input(prompt.text) == (separator.join(expected), prompt.text)
    edited = prompt.text + " Custom rule."
    assert parse_prompt(edited).text == edited
for invalid in ({}, {"voice": "   "}, {"voice": "<speak>"}):
    try:
        render_prompt(invalid, version)
    except ValueError:
        pass
    else:
        raise AssertionError(invalid)
"""
    subprocess.run([sys.executable, "-c", check, version], cwd=runtime / "web", check=True)


@pytest.mark.parametrize(
    "flags,enabled",
    [
        ([], True),
        (["--no-latent-stream"], False),
        (["--decode-backend", "native"], False),
        (["--no-defer-clean"], False),
    ],
)
def test_latent_stream_config(tmp_path, inputs, flags, enabled):
    import yaml

    runtime = tmp_path / "runtime"
    subprocess.run(
        [sys.executable, str(PREPARE), "--runtime-dir", str(runtime), *inputs[0], *flags],
        check=True,
        capture_output=True,
        text=True,
    )
    codec = yaml.safe_load((runtime / "deploy.yaml").read_text())["stages"][3]
    assert json.loads((runtime / "session.json").read_text())["latent_stream"] is enabled
    assert codec["streaming_output"] is codec["step_execution"] is enabled
    assert codec["diffusion_model_runner_cls"].endswith("DuoCodecRunner") is enabled


@pytest.mark.parametrize("enabled", [False, True])
def test_c2_only_changes_intent(tmp_path, inputs, enabled):
    import yaml

    args, _ = inputs
    path = tmp_path / "adapters-96.pt"
    path.touch()
    runtime = tmp_path / "runtime"
    cmd = [sys.executable, str(PREPARE), "--runtime-dir", str(runtime), *args]
    if enabled:
        cmd.extend(["--intent-c2-clock-off", str(path)])
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    stages = yaml.safe_load((runtime / "deploy.yaml").read_text())["stages"]
    paths = [stage.get("hf_overrides", {}).get("intent_c2_clock_off") for stage in stages]
    assert paths[1] == (str(path) if enabled else None)
    assert sum(value is not None for value in paths) == int(enabled)


@pytest.mark.parametrize("quantized", [False, True])
def test_release_bundle(tmp_path, inputs, quantized):
    import hashlib

    import yaml

    args, _ = inputs
    base = tmp_path / "base"
    for item in (
        "intent/config.json",
        "model_index.json",
        "codec/audio_vae/config.json",
        "codec/audio_vae/model.safetensors",
        "realization/backbone/model.safetensors.index.json",
        "codec/video_vae/source/config.json",
        "codec/video_vae/model.safetensors",
        "speech/recognizer/config.json",
        "intent_adapter/adapters-384.pt",
    ):
        file = base / item
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"dummy")
    (base / "release.json").write_text(json.dumps({"name": "Duo-1.2-causal-base"}))
    adapter = base / "intent_adapter"
    (adapter / "serving.protocol.json").write_text(
        json.dumps({"intent_version": "2.1.3", "intent_c2_sha256": hashlib.sha256(b"dummy").hexdigest()})
    )
    runtime = tmp_path / "runtime"
    cmd = [sys.executable, str(PREPARE), "--runtime-dir", str(runtime), "--model-root", str(base)]
    for flag in ("--realization-adapter", "--reference-latent", "--reference-image", "--engine-python", "--web-python"):
        cmd.extend([flag, args[args.index(flag) + 1]])
    if quantized:
        quant = tmp_path / "Duo-1.2-distill-quant"
        (quant / "realization").mkdir(parents=True)
        (quant / "release.json").write_text(json.dumps({"dependency": "inclusionAI/Duo-1.2-causal-base"}))
        (quant / "realization/config.json").write_text(
            json.dumps({"quantization_config": {"quant_algo": "FP8_PER_CHANNEL_PER_TOKEN"}})
        )
        index = cmd.index("--realization-adapter")
        cmd[index : index + 2] = ["--fp8-transformer", str(quant)]
    subprocess.run(cmd, check=True)
    stages = yaml.safe_load((runtime / "deploy.yaml").read_text())["stages"]
    assert stages[1]["hf_overrides"]["intent_c2_clock_off"] == str(adapter / "adapters-384.pt")
    if quantized:
        assert (Path(stages[2]["model"]) / "transformer").samefile(quant / "realization")
        (quant / "release.json").write_text(json.dumps({"dependency": "inclusionAI/Duo-1.0-causal-base"}))
        result = subprocess.run(cmd, capture_output=True, text=True)
        assert result.returncode != 0 and "Realization requires" in result.stderr
        (quant / "release.json").write_text(json.dumps({"dependency": "inclusionAI/Duo-1.2-causal-base"}))
    else:
        assert Path(stages[2]["model"]).name == "FL2VA"
    assert (runtime / "model/FL2VA/video_vae/source/model.safetensors").samefile(
        base / "codec/video_vae/model.safetensors"
    )
    override = tmp_path / "custom.json"
    override.write_text("{}")
    custom_cmd = [*cmd, "--intent-protocol", str(override)]
    result = subprocess.run(custom_cmd, capture_output=True, text=True)
    assert result.returncode != 0 and "differs from the bundled adapter" in result.stderr
    override.write_bytes((adapter / "serving.protocol.json").read_bytes())
    (adapter / "adapters-384.pt").write_bytes(b"wrong")
    result = subprocess.run(custom_cmd, capture_output=True, text=True)
    assert result.returncode != 0 and "mismatched Intent" in result.stderr
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode != 0 and "mismatched Intent" in result.stderr
