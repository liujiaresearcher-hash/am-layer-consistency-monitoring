"""Minimal preprocessing for synthetic demonstration images."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .config import MATERIAL_THRESHOLD_GRAY


def load_rgb_image(path: Path) -> np.ndarray:
    """Load an image as an RGB numpy array."""

    return np.asarray(Image.open(path).convert("RGB"))


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert RGB image data to luminance."""

    red = image[:, :, 0].astype(float)
    green = image[:, :, 1].astype(float)
    blue = image[:, :, 2].astype(float)
    return 0.299 * red + 0.587 * green + 0.114 * blue


def extract_layer_mask(image: np.ndarray) -> np.ndarray:
    """Extract the synthetic layer region using a fixed demo threshold."""

    gray = to_grayscale(image)
    mask = gray < MATERIAL_THRESHOLD_GRAY

    column_counts = mask.sum(axis=0)
    row_counts = mask.sum(axis=1)
    active_columns = column_counts > 10
    active_rows = row_counts > 30

    if active_columns.any() and active_rows.any():
        x_min, x_max = np.where(active_columns)[0][[0, -1]]
        y_min, y_max = np.where(active_rows)[0][[0, -1]]
        region = np.zeros_like(mask, dtype=bool)
        region[max(0, y_min - 8) : min(mask.shape[0], y_max + 9), x_min : x_max + 1] = True
        mask &= region

    return mask
