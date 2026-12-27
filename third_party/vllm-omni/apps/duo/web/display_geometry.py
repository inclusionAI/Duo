# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Supported assistant output dimensions, width first."""

from PIL import Image, ImageOps

OUTPUT_SIZES = {"portrait": (576, 768), "landscape": (768, 576)}


def nearest_orientation(width: int, height: int) -> str:
    """Pick the nearest fixed output bucket (576x768 portrait or 768x576 landscape)."""
    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions")
    return "landscape" if width > height else "portrait"


def normalize_portrait_image(image: Image.Image, orientation: str | None = None) -> tuple[Image.Image, str]:
    """EXIF-normalize an image and passthrough 576x768/768x576 directly, or fit-scale to the nearest bucket."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    if orientation in (None, "", "auto"):
        target_orientation = nearest_orientation(rgb.width, rgb.height)
    elif orientation in OUTPUT_SIZES:
        target_orientation = orientation
    else:
        raise ValueError("未知画面方向")
    target_size = OUTPUT_SIZES[target_orientation]
    if rgb.size == target_size:
        return rgb, target_orientation
    return ImageOps.fit(rgb, target_size, method=Image.Resampling.LANCZOS), target_orientation
