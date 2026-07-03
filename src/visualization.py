"""Visualization helpers for the synthetic AM layer demo."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

_MPL_CONFIG_DIR = Path(tempfile.gettempdir()) / "am_layer_consistency_mpl"
_MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CONFIG_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _finite_domain(profile: dict) -> slice:
    return slice(profile["x_min"], profile["x_max"] + 1)


def _format_index(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"{value:.1f}"


def save_synthetic_overlay(results: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)

    for ax, result in zip(axes.ravel(), results):
        image = result["image"]
        mask = result["mask"]
        profile = result["profile"]
        domain = _finite_domain(profile)
        x_values = profile["x"][domain]
        centers = profile["centers"][domain]

        ax.imshow(image)
        ax.contour(mask, levels=[0.5], colors=["#00A6D6"], linewidths=1.2)
        valid = np.isfinite(centers)
        ax.plot(x_values[valid], centers[valid], color="#F2C14E", linewidth=1.5)
        index_text = _format_index(result.get("process_consistency_index"))
        ax.set_title(
            f"{result['label']} | process consistency index {index_text}",
            fontsize=9,
        )
        ax.set_axis_off()

    fig.suptitle("Synthetic layer overlays", fontsize=14)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_width_profile(results: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5.2), constrained_layout=True)

    for result in results:
        profile = result["profile"]
        domain = _finite_domain(profile)
        x_values = profile["x"][domain]
        widths = profile["widths"][domain]
        relative_x = x_values - x_values[0]
        ax.plot(relative_x, widths, linewidth=1.8, label=result["label"])

    ax.set_title("Layer width profile from synthetic images")
    ax.set_xlabel("Horizontal position within detected layer (px)")
    ax.set_ylabel("Estimated layer width (px)")
    ax.grid(True, color="#D7DCE0", linewidth=0.8)
    ax.legend(loc="best")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_consistency_summary(results: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [result["label"] for result in results]
    indices = [
        np.nan
        if result.get("process_consistency_index") is None
        else result["process_consistency_index"]
        for result in results
    ]
    width_cv = [result["width_cv"] for result in results]
    gaps = [result["gap_discontinuity_ratio"] for result in results]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), constrained_layout=True)
    x_positions = np.arange(len(labels))
    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]

    axes[0].bar(x_positions, indices, color=colors)
    axes[0].set_ylim(0, 100)
    axes[0].set_title("Process consistency index")
    axes[0].set_ylabel("Index (0-100)")

    axes[1].bar(x_positions, width_cv, color=colors)
    axes[1].set_title("Width coefficient of variation")
    axes[1].set_ylabel("Ratio")

    axes[2].bar(x_positions, gaps, color=colors)
    axes[2].set_title("Gap / discontinuity ratio")
    axes[2].set_ylabel("Ratio")

    for ax in axes:
        ax.set_xticks(x_positions)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.grid(axis="y", color="#D7DCE0", linewidth=0.8)

    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_all_visualizations(results: list[dict], figures_dir: Path) -> list[Path]:
    figure_paths = [
        figures_dir / "synthetic_layer_overlay.png",
        figures_dir / "layer_width_profile.png",
        figures_dir / "consistency_summary.png",
    ]
    save_synthetic_overlay(results, figure_paths[0])
    save_width_profile(results, figure_paths[1])
    save_consistency_summary(results, figure_paths[2])
    return figure_paths
