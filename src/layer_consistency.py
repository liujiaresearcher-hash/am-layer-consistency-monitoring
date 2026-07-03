"""Layer-width and continuity metrics for the synthetic demo."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import PROCESS_CONSISTENCY_CONTROL_LIMIT_K, PROCESS_CONSISTENCY_WINDOW_SIZE
from .preprocessing import extract_layer_mask, load_rgb_image
from .process_consistency import compute_process_consistency_index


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


def _max_consecutive_true(values: np.ndarray) -> int:
    max_run = 0
    current_run = 0
    for value in values:
        if bool(value):
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 0
    return max_run


def _true_segment_count(values: np.ndarray) -> int:
    if values.size == 0:
        return 0
    padded = np.concatenate(([False], values.astype(bool), [False]))
    starts = padded[1:] & ~padded[:-1]
    return int(np.sum(starts))


def analyze_layer_image(
    path: Path,
    case_id: str,
    label: str,
    *,
    target_width_px: float | None = None,
    tolerance_px: float | None = None,
    baseline_mean_px: float | None = None,
    baseline_std_px: float | None = None,
    sliding_window_size: int = PROCESS_CONSISTENCY_WINDOW_SIZE,
    control_limit_k: float = PROCESS_CONSISTENCY_CONTROL_LIMIT_K,
) -> dict:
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
    gap_count = _true_segment_count(gap_columns)
    max_gap_length = _max_consecutive_true(gap_columns)
    max_consecutive_gap_ratio = (
        float(max_gap_length / gap_columns.size) if gap_columns.size else float("nan")
    )
    centerline_deviation = _centerline_deviation(x_values, centers)
    process_metrics = compute_process_consistency_index(
        widths,
        target_width_px=target_width_px,
        tolerance_px=tolerance_px,
        baseline_mean_px=baseline_mean_px,
        baseline_std_px=baseline_std_px,
        sliding_window_size=sliding_window_size,
        control_limit_k=control_limit_k,
        discontinuity_ratio=gap_ratio,
        max_consecutive_gap_ratio=max_consecutive_gap_ratio,
        gap_count=gap_count,
    )

    result = {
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
        "discontinuity_ratio": gap_ratio,
        "max_consecutive_gap_ratio": max_consecutive_gap_ratio,
        "gap_count": gap_count,
        "centerline_deviation_px": centerline_deviation,
    }
    result.update(process_metrics)
    return result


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
        "discontinuity_ratio",
        "max_consecutive_gap_ratio",
        "gap_count",
        "centerline_deviation_px",
        "process_consistency_index",
        "sliding_window_size",
        "control_abnormal_ratio",
        "cpk",
        "out_of_window_ratio",
        "max_consecutive_out_of_window_ratio",
        "window_risk",
        "continuity_score",
        "critical_defect_cap_applied",
        "scoring_components_used",
    )
    row = {}
    for field in fields:
        value = result[field]
        if value is None:
            row[field] = ""
        elif isinstance(value, int):
            row[field] = str(value)
        elif isinstance(value, float):
            if np.isposinf(value):
                row[field] = "inf"
            elif np.isneginf(value):
                row[field] = "-inf"
            else:
                row[field] = f"{value:.4f}" if np.isfinite(value) else ""
        else:
            row[field] = str(value)
    return row
