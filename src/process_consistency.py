"""Process consistency index from image-derived local-width samples.

This module implements the public demo's simplified image-geometry subset of
the process stability consistency evaluation logic. The input indicator is a
one-dimensional local layer/strip width signal in pixels.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

DEFAULT_COMPONENT_WEIGHTS = {
    "control": 0.30,
    "capability": 0.40,
    "window_risk": 0.30,
}

DEFAULT_WINDOW_RISK_WEIGHTS = {
    "out_of_window": 0.70,
    "sequence": 0.30,
}

CPK_REFERENCE = 1.33


def sliding_window_statistics(
    local_width_px: np.ndarray | list[float],
    sliding_window_size: int,
) -> dict[str, np.ndarray | int]:
    """Compute sliding-window mean and standard deviation for width samples."""

    samples = np.asarray(local_width_px, dtype=float).reshape(-1)
    if sliding_window_size < 1:
        raise ValueError("sliding_window_size must be at least 1")

    if samples.size == 0:
        return {
            "mean_px": np.array([], dtype=float),
            "std_px": np.array([], dtype=float),
            "valid_counts": np.array([], dtype=int),
            "window_size": int(sliding_window_size),
        }

    window_size = min(int(sliding_window_size), int(samples.size))
    total_windows = samples.size - window_size + 1
    means = np.full(total_windows, np.nan, dtype=float)
    stds = np.full(total_windows, np.nan, dtype=float)
    valid_counts = np.zeros(total_windows, dtype=int)

    for start in range(total_windows):
        window = samples[start : start + window_size]
        finite = np.isfinite(window)
        valid_counts[start] = int(finite.sum())
        if valid_counts[start] == 0:
            continue
        valid_window = window[finite]
        means[start] = float(np.mean(valid_window))
        stds[start] = float(np.std(valid_window))

    return {
        "mean_px": means,
        "std_px": stds,
        "valid_counts": valid_counts,
        "window_size": window_size,
    }


def _optional_float(value: float | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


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


def _capability_index(
    samples: np.ndarray,
    target_width_px: float,
    tolerance_px: float,
) -> float | None:
    finite_samples = samples[np.isfinite(samples)]
    if finite_samples.size == 0:
        return None

    mean_width = float(np.mean(finite_samples))
    std_width = float(np.std(finite_samples))
    usl = target_width_px + tolerance_px
    lsl = target_width_px - tolerance_px

    if std_width <= 0:
        return float("inf") if lsl <= mean_width <= usl else 0.0

    return float(
        min(
            (usl - mean_width) / (3.0 * std_width),
            (mean_width - lsl) / (3.0 * std_width),
        )
    )


def _score_from_cpk(cpk: float | None) -> float | None:
    if cpk is None:
        return None
    if np.isposinf(cpk):
        return 100.0
    if not np.isfinite(cpk):
        return None
    return float(100.0 * min(1.0, max(0.0, cpk / CPK_REFERENCE)))


def _renormalized_index(
    component_scores: Mapping[str, float | None],
    component_weights: Mapping[str, float],
) -> tuple[float | None, list[str]]:
    used: list[str] = []
    weighted_total = 0.0
    weight_total = 0.0

    for component_name, component_value in component_scores.items():
        if component_value is None or not np.isfinite(component_value):
            continue
        component_weight = max(0.0, float(component_weights.get(component_name, 0.0)))
        if component_weight <= 0:
            continue
        used.append(component_name)
        weighted_total += component_weight * component_value
        weight_total += component_weight

    if weight_total <= 0:
        return None, []

    return float(np.clip(weighted_total / weight_total, 0.0, 100.0)), used


def compute_process_consistency_index(
    local_width_px: np.ndarray | list[float],
    *,
    target_width_px: float | None = None,
    tolerance_px: float | None = None,
    baseline_mean_px: float | None = None,
    baseline_std_px: float | None = None,
    sliding_window_size: int = 25,
    control_limit_k: float = 3.0,
    component_weights: Mapping[str, float] | None = None,
    window_risk_weights: Mapping[str, float] | None = None,
) -> dict:
    """Compute a simplified process consistency index from width samples."""

    if control_limit_k <= 0:
        raise ValueError("control_limit_k must be greater than 0")

    samples = np.asarray(local_width_px, dtype=float).reshape(-1)
    target = _optional_float(target_width_px)
    tolerance = _optional_float(tolerance_px)
    baseline_mean = _optional_float(baseline_mean_px)
    baseline_std = _optional_float(baseline_std_px)

    limits_available = target is not None and tolerance is not None and tolerance > 0
    stats = sliding_window_statistics(samples, sliding_window_size)
    window_means = stats["mean_px"]
    valid_counts = stats["valid_counts"]
    actual_window_size = int(stats["window_size"])
    total_windows = int(window_means.size)

    component_weights = {
        **DEFAULT_COMPONENT_WEIGHTS,
        **(dict(component_weights) if component_weights is not None else {}),
    }
    window_risk_weights = {
        **DEFAULT_WINDOW_RISK_WEIGHTS,
        **(dict(window_risk_weights) if window_risk_weights is not None else {}),
    }

    window_has_missing_sample = valid_counts < actual_window_size
    finite_window_mean = np.isfinite(window_means)

    ucl = None
    lcl = None
    control_limit_source = "N/A"
    control_abnormal_ratio = None
    if baseline_mean is not None and baseline_std is not None and baseline_std >= 0:
        ucl = baseline_mean + control_limit_k * baseline_std
        lcl = baseline_mean - control_limit_k * baseline_std
        control_limit_source = "baseline"
    elif limits_available:
        demo_baseline_std = tolerance / control_limit_k
        ucl = target + control_limit_k * demo_baseline_std
        lcl = target - control_limit_k * demo_baseline_std
        control_limit_source = "target_tolerance_demo_assumption"

    if ucl is not None and lcl is not None and total_windows > 0:
        abnormal_windows = (
            window_has_missing_sample
            | ~finite_window_mean
            | (window_means > ucl)
            | (window_means < lcl)
        )
        control_abnormal_ratio = float(np.mean(abnormal_windows))

    cpk = None
    if limits_available:
        cpk = _capability_index(samples, target, tolerance)

    out_of_window_ratio = None
    max_consecutive_out_of_window_ratio = None
    window_risk = None
    usl = target + tolerance if limits_available else None
    lsl = target - tolerance if limits_available else None
    if limits_available and total_windows > 0:
        out_of_window = (
            window_has_missing_sample
            | ~finite_window_mean
            | (window_means > usl)
            | (window_means < lsl)
        )
        out_of_window_ratio = float(np.mean(out_of_window))
        max_run = _max_consecutive_true(out_of_window)
        max_consecutive_out_of_window_ratio = float(max_run / total_windows)
        rho_1 = float(window_risk_weights["out_of_window"])
        rho_2 = float(window_risk_weights["sequence"])
        rho_total = rho_1 + rho_2
        if rho_total > 0:
            window_risk = float(
                (rho_1 * out_of_window_ratio + rho_2 * max_consecutive_out_of_window_ratio)
                / rho_total
            )

    p_ctrl = (
        float(100.0 * max(0.0, 1.0 - control_abnormal_ratio))
        if control_abnormal_ratio is not None
        else None
    )
    p_cpk = _score_from_cpk(cpk)
    p_win = (
        float(100.0 * max(0.0, 1.0 - window_risk)) if window_risk is not None else None
    )

    process_consistency_index, components_used = _renormalized_index(
        {
            "control": p_ctrl,
            "capability": p_cpk,
            "window_risk": p_win,
        },
        component_weights,
    )

    return {
        "process_consistency_index": process_consistency_index,
        "sliding_window_size": actual_window_size,
        "sliding_window_mean_px": stats["mean_px"],
        "sliding_window_std_px": stats["std_px"],
        "control_abnormal_ratio": control_abnormal_ratio,
        "control_limit_source": control_limit_source,
        "ucl_px": ucl,
        "lcl_px": lcl,
        "cpk": cpk,
        "out_of_window_ratio": out_of_window_ratio,
        "max_consecutive_out_of_window_ratio": max_consecutive_out_of_window_ratio,
        "window_risk": window_risk,
        "control_component": p_ctrl,
        "capability_component": p_cpk,
        "window_risk_component": p_win,
        "scoring_components_used": ";".join(components_used) if components_used else "N/A",
    }
