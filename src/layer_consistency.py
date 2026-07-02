"""Layer-width and continuity metrics for the synthetic demo."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import DEMO_SCORE_LIMITS
from .preprocessing import extract_layer_mask, load_rgb_image


def _layer_profile(mask: np.ndarray) -> dict[str, np.ndarray | int]:
    _, width = mask.shape
    widths = np.full(width, np.nan, dtype=float)
    centers = np.full(width, np.nan, dtype=float)
    top = np.full(width, np.nan, dtype=float)
    bottom = np.full(width, np.nan, dtype=float)

    for x_index in range(width):
        y_values = np.flatnonzero(mask[:, x_index])
        if y_values.size < 8:
            continue
        top[x_index] = float(y_values.min())
        bottom[x_index] = float(y_values.max())
        widths[x_index] = bottom[x_index] - top[x_index] + 1.0
        centers[x_index] = (top[x_index] + bottom[x_index]) / 2.0

    valid_columns = np.flatnonzero(np.isfinite(widths))
    if valid_columns.size == 0:
        return {
            "x": np.arange(width),
            "widths": widths,
            "centers": centers,
            "top": top,
            "bottom": bottom,
            "x_min": 0,
            "x_max": width - 1,
            "gap_columns": np.ones(width, dtype=bool),
        }

    x_min = int(valid_columns.min())
    x_max = int(valid_columns.max())
    domain = np.arange(x_min, x_max + 1)
    gap_columns = np.zeros(width, dtype=bool)
    gap_columns[domain] = ~np.isfinite(widths[domain])

    return {
        "x": np.arange(width),
        "widths": widths,
        "centers": centers,
        "top": top,
        "bottom": bottom,
        "x_min": x_min,
        "x_max": x_max,
        "gap_columns": gap_columns,
    }


def _centerline_deviation(x_values: np.ndarray, centers: np.ndarray) -> float:
    valid = np.isfinite(centers)
    if valid.sum() < 3:
        return float("nan")
    fit = np.polyfit(x_values[valid], centers[valid], deg=1)
    baseline = np.polyval(fit, x_values[valid])
    residuals = centers[valid] - baseline
    return float(np.sqrt(np.mean(residuals**2)))


def _consistency_score(width_cv: float, gap_ratio: float, centerline_deviation: float) -> float:
    width_ref = DEMO_SCORE_LIMITS["width_cv_reference"]
    gap_ref = DEMO_SCORE_LIMITS["gap_ratio_reference"]
    center_ref = DEMO_SCORE_LIMITS["centerline_deviation_reference_px"]

    width_component = max(0.0, 1.0 - width_cv / width_ref) if np.isfinite(width_cv) else 0.0
    gap_component = max(0.0, 1.0 - gap_ratio / gap_ref) if np.isfinite(gap_ratio) else 0.0
    center_component = (
        max(0.0, 1.0 - centerline_deviation / center_ref)
        if np.isfinite(centerline_deviation)
        else 0.0
    )

    score = 100.0 * (0.50 * width_component + 0.35 * gap_component + 0.15 * center_component)
    return float(np.clip(score, 0.0, 100.0))


def analyze_layer_image(path: Path, case_id: str, label: str) -> dict:
    """Analyze one synthetic layer image."""

    image = load_rgb_image(path)
    mask = extract_layer_mask(image)
    profile = _layer_profile(mask)

    x_min = profile["x_min"]
    x_max = profile["x_max"]
    domain = slice(x_min, x_max + 1)
    widths = profile["widths"][domain]
    centers = profile["centers"][domain]
    x_values = profile["x"][domain]

    finite_widths = widths[np.isfinite(widths)]
    if finite_widths.size:
        estimated_width = float(np.nanmedian(finite_widths))
        width_mean = float(np.nanmean(finite_widths))
        width_std = float(np.nanstd(finite_widths))
        width_cv = float(width_std / width_mean) if width_mean else float("nan")
    else:
        estimated_width = width_mean = width_std = width_cv = float("nan")

    gap_columns = profile["gap_columns"][domain]
    gap_ratio = float(np.mean(gap_columns)) if gap_columns.size else float("nan")
    centerline_deviation = _centerline_deviation(x_values, centers)
    score = _consistency_score(width_cv, gap_ratio, centerline_deviation)

    return {
        "case_id": case_id,
        "label": label,
        "image_name": path.name,
        "image_path": str(path),
        "image": image,
        "mask": mask,
        "profile": profile,
        "estimated_layer_width_px": estimated_width,
        "width_mean_px": width_mean,
        "width_std_px": width_std,
        "width_cv": width_cv,
        "gap_discontinuity_ratio": gap_ratio,
        "centerline_deviation_px": centerline_deviation,
        "consistency_score": score,
    }


def summarize_for_csv(result: dict) -> dict[str, str]:
    """Return CSV-safe metric values."""

    fields = (
        "case_id",
        "label",
        "image_name",
        "estimated_layer_width_px",
        "width_mean_px",
        "width_std_px",
        "width_cv",
        "gap_discontinuity_ratio",
        "centerline_deviation_px",
        "consistency_score",
    )
    row = {}
    for field in fields:
        value = result[field]
        if isinstance(value, float):
            row[field] = f"{value:.4f}" if np.isfinite(value) else ""
        else:
            row[field] = str(value)
    return row
