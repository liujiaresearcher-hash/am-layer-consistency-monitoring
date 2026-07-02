"""Generate clearly synthetic AM layer demonstration images."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .config import IMAGE_HEIGHT, IMAGE_WIDTH, SYNTHETIC_CASES, SYNTHETIC_DIR


def _make_layer_mask(kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.arange(IMAGE_WIDTH, dtype=float)
    y = np.arange(IMAGE_HEIGHT, dtype=float)[:, None]

    center = 216 + 6 * np.sin(2 * np.pi * x / IMAGE_WIDTH * 1.15)
    width = np.full_like(x, 74.0)

    if kind == "width_variation":
        width += 22 * np.sin(2 * np.pi * x / IMAGE_WIDTH * 1.65)
        width += 9 * np.sin(2 * np.pi * x / IMAGE_WIDTH * 4.10)
    elif kind == "gap_discontinuity":
        center += 4 * np.sin(2 * np.pi * x / IMAGE_WIDTH * 2.30)
    elif kind == "over_extrusion_bulging":
        width += 42 * np.exp(-((x - 470) / 82) ** 2)
        width += 14 * np.exp(-((x - 548) / 42) ** 2)

    width = np.clip(width, 32, 138)
    top = center - width / 2
    bottom = center + width / 2
    mask = (y >= top[None, :]) & (y <= bottom[None, :])

    side_margin = (x < 58) | (x > IMAGE_WIDTH - 58)
    mask[:, side_margin] = False

    if kind == "gap_discontinuity":
        gaps = ((x > 255) & (x < 326)) | ((x > 535) & (x < 584))
        mask[:, gaps] = False

    return mask, top, bottom


def _render_image(kind: str, label: str, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    mask, top, bottom = _make_layer_mask(kind)

    image = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
    image[:, :] = np.array([238, 240, 236], dtype=np.uint8)

    for x_index in range(0, IMAGE_WIDTH, 40):
        image[:, x_index : x_index + 1] = [224, 228, 225]
    for y_index in range(0, IMAGE_HEIGHT, 40):
        image[y_index : y_index + 1, :] = [224, 228, 225]

    texture = rng.normal(0, 8, size=(IMAGE_HEIGHT, IMAGE_WIDTH, 1))
    material = np.array([126, 123, 116], dtype=float) + texture
    image[mask] = np.clip(material[mask], 80, 168).astype(np.uint8)

    for x_index in range(IMAGE_WIDTH):
        if not mask[:, x_index].any():
            continue
        top_y = int(round(top[x_index]))
        bottom_y = int(round(bottom[x_index]))
        top_y = int(np.clip(top_y, 0, IMAGE_HEIGHT - 1))
        bottom_y = int(np.clip(bottom_y, 0, IMAGE_HEIGHT - 1))
        image[max(0, top_y - 1) : min(IMAGE_HEIGHT, top_y + 2), x_index] = [75, 77, 74]
        image[max(0, bottom_y - 1) : min(IMAGE_HEIGHT, bottom_y + 2), x_index] = [75, 77, 74]

    pil_image = Image.fromarray(image, mode="RGB")
    draw = ImageDraw.Draw(pil_image)
    draw.rectangle([14, 14, 252, 50], outline=(198, 210, 222), width=1)
    draw.text((24, 22), "SYNTHETIC DEMO IMAGE", fill=(192, 202, 214))
    draw.text((24, 55), label.upper(), fill=(190, 200, 212))

    if kind == "gap_discontinuity":
        draw.text((255, 164), "synthetic gap", fill=(190, 200, 212))
    elif kind == "over_extrusion_bulging":
        draw.text((436, 142), "synthetic bulge", fill=(190, 200, 212))
    elif kind == "width_variation":
        draw.text((418, 145), "synthetic width change", fill=(190, 200, 212))

    return pil_image


def generate_synthetic_dataset(output_dir: Path = SYNTHETIC_DIR) -> list[dict[str, str]]:
    """Create the v0.1 synthetic image set and return image metadata."""

    output_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    for index, case in enumerate(SYNTHETIC_CASES):
        image = _render_image(case["kind"], case["label"], seed=100 + index)
        path = output_dir / case["filename"]
        image.save(path)
        generated.append({**case, "path": str(path)})

    return generated
