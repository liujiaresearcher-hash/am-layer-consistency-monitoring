"""Process consistency index from image-derived local-width samples.

This module implements the public demo's simplified image-geometry subset of
the process stability consistency evaluation logic. The input indicator is a
one-dimensional local layer/strip width signal in pixels.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

DEFAULT_COMPONENT_WEIGHTS = {
    "control": 0.25,
    "capability": 0.35,
    "window_risk": 0.25,
    "continuity": 0.15,
}

DEFAULT_WINDOW_RISK_WEIGHTS = {
    "out_of_window": 0.70,
    "sequence": 0.30,
}

DEFAULT_CONTINUITY_RISK_WEIGHTS = {
    "discontinuity": 0.60,
    "sequence": 0.40,
}

CONTINUITY_REFERENCE = 0.15
CPK_REFERENCE = 1.33

# Demonstration assumptions only; not calibrated engineering acceptance criteria.
CRITICAL_DEFECT_CAPS = (
    {
        "name": "any_discontinuity",
        "min_discontinuity_ratio": 0.0,
        "min_max_consecutive_gap_ratio": None,
        "cap": 70.0,
        "inclusive": False,
    },
    {
        "name": "moderate_discontinuity",
        "min_discontinuity_ratio": 0.05,
        "min_max_consecutive_gap_ratio": 0.03,
        "cap": 55.0,
        "inclusive": True,
    },
    {
        "name": "severe_discontinuity",
        "min_discontinuity_ratio": 0.10,
        "min_max_consecutive_gap_ratio": 0.06,
        "cap": 40.0,
        "inclusive": True,
    },
)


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


def _continuity_component(
    *,
    discontinuity_ratio: float | None,
    max_consecutive_gap_ratio: float | None,
    gap_window_ratio: float | None,
    continuity_reference: float,
    continuity_risk_weights: Mapping[str, float],
) -> tuple[float | None, float | None, float | None, float | None]:
    if continuity_reference <= 0:
        raise ValueError("continuity_reference must be greater than 0")

    r_gap = discontinuity_ratio if discontinuity_ratio is not None else gap_window_ratio
    r_gap_seq = max_consecutive_gap_ratio
    if r_gap is None and r_gap_seq is None:
        return None, None, r_gap, r_gap_seq

    r_gap = max(0.0, float(r_gap if r_gap is not None else 0.0))
    r_gap_seq = max(0.0, float(r_gap_seq if r_gap_seq is not None else 0.0))

    alpha_1 = max(0.0, float(continuity_risk_weights["discontinuity"]))
    alpha_2 = max(0.0, float(continuity_risk_weights["sequence"]))
    alpha_total = alpha_1 + alpha_2
    if alpha_total <= 0:
        return None, None, r_gap, r_gap_seq

    continuity_risk = (alpha_1 * r_gap + alpha_2 * r_gap_seq) / alpha_total
    continuity_score = 100.0 * max(0.0, 1.0 - continuity_risk / continuity_reference)
    return float(continuity_score), float(continuity_risk), r_gap, r_gap_seq


def _apply_critical_defect_cap(
    process_consistency_index: float | None,
    *,
    discontinuity_ratio: float | None,
    max_consecutive_gap_ratio: float | None,
    critical_defect_caps: tuple[Mapping[str, float | str | bool | None], ...],
) -> tuple[float | None, str]:
    if process_consistency_index is None or discontinuity_ratio is None:
        return process_consistency_index, "N/A"

    gap_ratio = max(0.0, float(discontinuity_ratio))
    gap_sequence = max(0.0, float(max_consecutive_gap_ratio or 0.0))

    active_cap: float | None = None
    active_name = "N/A"
    for cap_rule in critical_defect_caps:
        cap_value = float(cap_rule["cap"])
        min_gap = cap_rule["min_discontinuity_ratio"]
        min_sequence = cap_rule["min_max_consecutive_gap_ratio"]
        inclusive = bool(cap_rule.get("inclusive", True))

        gap_triggered = False
        if min_gap is not None:
            threshold = float(min_gap)
            gap_triggered = gap_ratio >= threshold if inclusive else gap_ratio > threshold

        sequence_triggered = False
        if min_sequence is not None:
            threshold = float(min_sequence)
            sequence_triggered = (
                gap_sequence >= threshold if inclusive else gap_sequence > threshold
            )

        if gap_triggered or sequence_triggered:
            if active_cap is None or cap_value < active_cap:
                active_cap = cap_value
                active_name = str(cap_rule["name"])

    if active_cap is None:
        return process_consistency_index, "N/A"

    capped_index = min(process_consistency_index, active_cap)
    return capped_index, active_name


def compute_process_consistency_index(
    local_width_px: np.ndarray | list[float],
    *,
    target_width_px: float | None = None,
    tolerance_px: float | None = None,
    baseline_mean_px: float | None = None,
    baseline_std_px: float | None = None,
    sliding_window_size: int = 25,
    control_limit_k: float = 3.0,
    discontinuity_ratio: float | None = None,
    max_consecutive_gap_ratio: float | None = None,
    gap_count: int | None = None,
    gap_window_ratio: float | None = None,
    component_weights: Mapping[str, float] | None = None,
    window_risk_weights: Mapping[str, float] | None = None,
    continuity_risk_weights: Mapping[str, float] | None = None,
    continuity_reference: float = CONTINUITY_REFERENCE,
    critical_defect_caps: tuple[Mapping[str, float | str | bool | None], ...] = CRITICAL_DEFECT_CAPS,
) -> dict:
    """Compute a simplified process consistency index from width samples."""

    if control_limit_k <= 0:
        raise ValueError("control_limit_k must be greater than 0")

    samples = np.asarray(local_width_px, dtype=float).reshape(-1)
    target = _optional_float(target_width_px)
    tolerance = _optional_float(tolerance_px)
    baseline_mean = _optional_float(baseline_mean_px)
    baseline_std = _optional_float(baseline_std_px)
    discontinuity_ratio_value = _optional_float(discontinuity_ratio)
    max_consecutive_gap_ratio_value = _optional_float(max_consecutive_gap_ratio)
    gap_window_ratio_value = _optional_float(gap_window_ratio)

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
    continuity_risk_weights = {
        **DEFAULT_CONTINUITY_RISK_WEIGHTS,
        **(dict(continuity_risk_weights) if continuity_risk_weights is not None else {}),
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
    p_continuity, continuity_risk, r_gap, r_gap_seq = _continuity_component(
        discontinuity_ratio=discontinuity_ratio_value,
        max_consecutive_gap_ratio=max_consecutive_gap_ratio_value,
        gap_window_ratio=gap_window_ratio_value,
        continuity_reference=continuity_reference,
        continuity_risk_weights=continuity_risk_weights,
    )

    process_consistency_index, components_used = _renormalized_index(
        {
            "control": p_ctrl,
            "capability": p_cpk,
            "window_risk": p_win,
            "continuity": p_continuity,
        },
        component_weights,
    )
    process_consistency_index, critical_defect_cap_applied = _apply_critical_defect_cap(
        process_consistency_index,
        discontinuity_ratio=r_gap,
        max_consecutive_gap_ratio=r_gap_seq,
        critical_defect_caps=critical_defect_caps,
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
        "discontinuity_ratio": r_gap,
        "max_consecutive_gap_ratio": r_gap_seq,
        "gap_count": gap_count,
        "gap_window_ratio": gap_window_ratio_value,
        "continuity_risk": continuity_risk,
        "control_component": p_ctrl,
        "capability_component": p_cpk,
        "window_risk_component": p_win,
        "continuity_score": p_continuity,
        "critical_defect_cap_applied": critical_defect_cap_applied,
        "scoring_components_used": ";".join(components_used) if components_used else "N/A",
    }
