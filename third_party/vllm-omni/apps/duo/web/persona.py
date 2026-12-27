# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import asyncio
import base64
import hashlib
import io
import json
import os
import re
import shutil
import sys
import uuid
from pathlib import Path

from display_geometry import OUTPUT_SIZES, nearest_orientation, normalize_portrait_image
from intent_prompt import FIELDS, normalize_description, parse_prompt, render_prompt
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
SESSIONS = ROOT.parent / "personas"
try:
    PROMPT_VERSION = json.loads((ROOT.parent / "session.json").read_text()).get("intent_system_prompt_version", "v2")
except FileNotFoundError:
    PROMPT_VERSION = "v2"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
DEFAULT_DESC = {
    "appearance": "参考图中的人物。",
    "environment": "参考图中的场景。",
    "initial_pose": "面向镜头。",
}


def _hot_dir() -> Path | None:
    raw = os.environ.get("DUO_HOT_PERSONAS_DIR", "").strip()
    return Path(raw) if raw else None


def _portrait_cache_dir() -> Path:
    raw = os.environ.get("DUO_PORTRAIT_CACHE_DIR", "").strip()
    return Path(raw) if raw else (SESSIONS.parent / "portrait-cache")


def _prompt_input(value):
    """Return the raw description and, only for edited templates, the full message."""
    if isinstance(value, str):
        if len(value) > 16000:
            raise ValueError("System prompt 最多 16000 字")
        if value.lstrip().startswith(("<chunk_", "<|im_start|>")):
            prompt = parse_prompt(value)
            start, end = prompt.shared_span
            return prompt.text[start + 1 : end], prompt.text
    return normalize_description(value), None


def _image_orientation(path: Path) -> str:
    try:
        with Image.open(path) as img:
            width, height = img.size
            if img.getexif().get(274) in (5, 6, 7, 8):
                width, height = height, width
        return nearest_orientation(width, height)
    except Exception:
        return "portrait"


def _public_preset(key, item, *, orientation: str = "portrait"):
    entry = {k: item[k] for k in FIELDS if isinstance(item.get(k), str) and item[k].strip()}
    value = item.get("system_prompt")
    if not isinstance(value, str) or not value.strip():
        value = entry or DEFAULT_DESC
    description, message = _prompt_input(value)
    return {
        **entry,
        "label": str(item.get("label") or key),
        "orientation": orientation if orientation in OUTPUT_SIZES else "portrait",
        "prompt_input": message or description,
        "system_prompt": message or render_prompt(description, PROMPT_VERSION).text,
    }


def _sort_key(name: str):
    # Order: numeric prefix (e.g. 01_xxx) -> named personas -> r0, r1, r3...r13 natural order.
    m_num = re.match(r"^(\d+)[_-]", name)
    if m_num:
        return (0, int(m_num.group(1)), name.lower())
    m_r = re.fullmatch(r"r(\d+)", name, re.IGNORECASE)
    if m_r:
        return (2, int(m_r.group(1)), name.lower())
    return (1, 0, name.lower())


def _find_image(folder: Path) -> Path | None:
    for stem in ("portrait", folder.name):
        for ext in IMAGE_EXTS:
            for candidate in (folder / f"{stem}{ext}", folder / f"{stem}{ext.upper()}"):
                if candidate.name.lower() != "thumbnail.webp" and candidate.is_file():
                    return candidate
    for child in sorted(folder.iterdir()):
        if (
            child.name.lower() != "thumbnail.webp"
            and child.is_file()
            and not child.name.startswith(".")
            and child.suffix.lower() in IMAGE_EXTS
        ):
            return child
    return None


def _load_folder_fields(folder: Path) -> dict:
    # Prefer structured JSON (description.json, <folder>.json, or first *.json).
    json_candidates = [folder / "description.json", folder / f"{folder.name}.json"]
    json_candidates += sorted(
        p for p in folder.iterdir() if p.is_file() and not p.name.startswith(".") and p.suffix.lower() == ".json"
    )
    seen = set()
    for path in json_candidates:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    # Text files contain a single description. Line breaks have no field semantics.
    txt_candidates = [folder / f"{folder.name}.txt"] + sorted(
        p for p in folder.iterdir() if p.is_file() and not p.name.startswith(".") and p.suffix.lower() == ".txt"
    )
    seen.clear()
    for path in txt_candidates:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        text = path.read_bytes().decode()
        if text.strip():
            return {"appearance": text}
    return dict(DEFAULT_DESC)


def _scan_presets() -> tuple[dict[str, dict], dict[str, dict]]:
    hot_dir = _hot_dir()
    if hot_dir is None or not hot_dir.is_dir():
        raw = json.loads((ROOT / "personas.json").read_text(encoding="utf-8"))
        public, assets = {}, {}
        for key, item in raw.items():
            image = ROOT / "portraits" / key / "portrait.jpg"
            public[key] = _public_preset(key, item, orientation=_image_orientation(image))
            assets[key] = {
                "image": image,
                "latent": ROOT / "portraits" / key / "reference.pt",
            }
        return public, assets

    overrides = {}
    manifest_file = hot_dir / "personas.json"
    if manifest_file.is_file():
        try:
            loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                overrides = loaded
        except Exception as exc:
            print(f"Warning: failed to read {manifest_file}: {exc}", file=sys.stderr, flush=True)

    public, assets = {}, {}
    subdirs = [p for p in hot_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
    for folder in sorted(subdirs, key=lambda p: _sort_key(p.name)):
        key = folder.name
        if "/" in key or "\\" in key or key in (".", ".."):
            continue
        image = _find_image(folder)
        if image is None:
            continue
        try:
            raw_fields = _load_folder_fields(folder)
            if isinstance(overrides.get(key), dict):
                raw_fields = {**raw_fields, **overrides[key]}
            public[key] = _public_preset(key, raw_fields, orientation=_image_orientation(image))
            latent = folder / "reference.pt"
            assets[key] = {"image": image, "latent": latent if latent.is_file() else None}
        except Exception as exc:
            print(f"Warning: skipping invalid persona {folder}: {exc}", file=sys.stderr, flush=True)

    # Support legacy portraits/<key>/ layout inside hot_dir if personas.json lists entries not matched above.
    portraits_root = hot_dir / "portraits"
    if overrides and portraits_root.is_dir():
        for key, item in overrides.items():
            if key in public or not isinstance(item, dict):
                continue
            pdir = portraits_root / key
            if not pdir.is_dir():
                continue
            image = _find_image(pdir)
            if image is None:
                continue
            try:
                public[key] = _public_preset(key, item, orientation=_image_orientation(image))
                latent = pdir / "reference.pt"
                assets[key] = {"image": image, "latent": latent if latent.is_file() else None}
            except Exception as exc:
                print(f"Warning: skipping invalid persona preset {key}: {exc}", file=sys.stderr, flush=True)

    if not public:
        # Fallback to bundled static preset if hot_dir is temporarily empty.
        raw = json.loads((ROOT / "personas.json").read_text(encoding="utf-8"))
        for key, item in raw.items():
            image = ROOT / "portraits" / key / "portrait.jpg"
            public[key] = _public_preset(key, item, orientation=_image_orientation(image))
            assets[key] = {
                "image": image,
                "latent": ROOT / "portraits" / key / "reference.pt",
            }
    return public, assets


def load_presets() -> dict[str, dict]:
    public, _ = _scan_presets()
    return public


def portrait_path(key: str) -> Path | None:
    if not key or "/" in key or "\\" in key or key in (".", ".."):
        return None
    _, assets = _scan_presets()
    info = assets.get(key)
    if not info:
        return None
    path = info["image"]
    return path if path and path.is_file() else None


def portrait_jpeg_bytes(key: str) -> bytes:
    path = portrait_path(key)
    if path is None:
        raise FileNotFoundError(f"Unknown persona portrait: {key}")
    if path.suffix.lower() in (".jpg", ".jpeg"):
        return path.read_bytes()
    buf = io.BytesIO()
    with Image.open(path) as img:
        ImageOps.exif_transpose(img).convert("RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


PRESETS = load_presets()


async def prepare(packet):
    public, assets = _scan_presets()
    key = packet["preset"]
    if key not in public:
        raise ValueError("未知人物预设")
    requested_orientation = packet.get("orientation")
    if requested_orientation in (None, "", "auto"):
        orientation = None if packet.get("image") else public[key].get("orientation", "portrait")
    elif requested_orientation in OUTPUT_SIZES:
        orientation = requested_orientation
    else:
        raise ValueError("未知画面方向")
    if packet.get("prompt_mode") == "system":
        description, system_message = _prompt_input(packet["system_prompt"])
    else:
        if any(isinstance(packet.get(k), str) and len(packet[k]) > 800 for k in FIELDS):
            raise ValueError("每项人物设定最多 800 字")
        description, system_message = _prompt_input(packet)
    folder = SESSIONS / uuid.uuid4().hex
    folder.mkdir(mode=0o700)
    try:
        asset = assets[key]
        image_path = asset["image"]
        latent_path = asset["latent"]
        use_precomputed = (
            not packet.get("image")
            and orientation == "portrait"
            and latent_path is not None
            and latent_path.is_file()
            and latent_path.stat().st_mtime >= image_path.stat().st_mtime
        )
        if not use_precomputed:
            if packet.get("image"):
                raw = base64.b64decode(packet["image"], validate=True)
                if len(raw) > 3 << 20:
                    raise ValueError("参考图过大")
                source = io.BytesIO(raw)
            else:
                source = image_path
            with Image.open(source) as img:
                if img.width * img.height > 24_000_000:
                    raise ValueError("图片像素过多")
                img, orientation = normalize_portrait_image(img, orientation=orientation)
                img.save(folder / "portrait.jpg", quality=94)
                pixels = (folder / "portrait.jpg").read_bytes()
            model_root = Path(os.environ["DUO_MODEL_ROOT"]).resolve()
            weights = (model_root / "FL2VA/video_vae/source/model.safetensors").stat()
            identity = f"{model_root}:{weights.st_size}:{weights.st_mtime_ns}".encode()
            cache_key = hashlib.sha256(
                identity
                + pixels
                + (model_root / "FL2VA/video_vae/config.json").read_bytes()
                + (ROOT / "encode_portrait.py").read_bytes()
            ).hexdigest()
            cache = _portrait_cache_dir()
            cache.mkdir(parents=True, exist_ok=True)
            cached = cache / (cache_key + ".pt")
            if cached.exists():
                shutil.copyfile(cached, folder / "reference.pt")
            else:
                await encode_portrait(folder)
                temporary = cache / f"{cache_key}.{uuid.uuid4().hex}.pending"
                shutil.copyfile(folder / "reference.pt", temporary)
                temporary.replace(cached)
        else:
            shutil.copyfile(latent_path, folder / "reference.pt")
        (folder / "description.json").write_text(json.dumps(description, ensure_ascii=False))
        if system_message is not None:
            (folder / "system_message.txt").write_text(system_message)
        return folder
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


_encoder = None
_encoder_lock = asyncio.Lock()


async def start_encoder():
    global _encoder
    if _encoder is None:
        _encoder = await asyncio.create_subprocess_exec(
            os.environ["DUO_ENGINE_PYTHON"],
            str(ROOT / "encode_portrait.py"),
            "--serve",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            env={**os.environ, "PYTHONPATH": os.environ["DUO_ENGINE_PYTHONPATH"]},
        )


async def encode_portrait(folder):
    async with _encoder_lock:
        await start_encoder()

        async def exchange():
            _encoder.stdin.write((json.dumps(dict(folder=str(folder))) + "\n").encode())
            await _encoder.stdin.drain()
            line = await _encoder.stdout.readline()
            if not line:
                raise RuntimeError("参考图编码器已退出，请查看网关日志")
            reply = json.loads(line)
            if reply["folder"] != str(folder):
                raise RuntimeError("参考图编码结果不属于当前请求")
            if "error" in reply:
                raise ValueError(reply["error"])
            print("Portrait encoded", reply, flush=True)

        job = asyncio.create_task(exchange())
        try:
            await asyncio.shield(job)
        except asyncio.CancelledError:
            # Drain this reply before another request can reuse the same pipe.
            await job
            raise


async def close_encoder():
    if _encoder is not None:
        _encoder.stdin.close()
        await _encoder.wait()
