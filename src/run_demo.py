"""Run the public synthetic-only layer consistency demo."""

from __future__ import annotations

import csv
from pathlib import Path

from .config import (
    FIGURES_DIR,
    SANITIZED_DIR,
    SYNTHETIC_DIR,
    SYNTHETIC_TARGET_WIDTH_PX,
    SYNTHETIC_TOLERANCE_PX,
    TABLES_DIR,
)
from .layer_consistency import analyze_layer_image, summarize_for_csv
from .synthetic_data import generate_synthetic_dataset
from .visualization import save_all_visualizations


def _ensure_directories() -> None:
    for directory in (SYNTHETIC_DIR, SANITIZED_DIR, FIGURES_DIR, TABLES_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def _write_summary_csv(results: list[dict], output_path: Path) -> None:
    rows = [summarize_for_csv(result) for result in results]
    fieldnames = list(rows[0].keys())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    _ensure_directories()

    generated = generate_synthetic_dataset(SYNTHETIC_DIR)
    results = []
    for item in generated:
        result = analyze_layer_image(
            Path(item["path"]),
            item["case_id"],
            item["label"],
            target_width_px=SYNTHETIC_TARGET_WIDTH_PX,
            tolerance_px=SYNTHETIC_TOLERANCE_PX,
        )
        results.append(result)

    figure_paths = save_all_visualizations(results, FIGURES_DIR)
    summary_path = TABLES_DIR / "summary_metrics.csv"
    _write_summary_csv(results, summary_path)

    print("AM Layer Consistency Monitoring Demo")
    print("Synthetic images:")
    for item in generated:
        print(f"  {item['path']}")
    print("Generated figures:")
    for path in figure_paths:
        print(f"  {path}")
    print(f"Generated table:\n  {summary_path}")


if __name__ == "__main__":
    main()
