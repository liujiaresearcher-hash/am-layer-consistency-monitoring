"""Path and demo settings for the public synthetic-only demo."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

EXAMPLES_DIR = REPO_ROOT / "examples"
SYNTHETIC_DIR = EXAMPLES_DIR / "synthetic"
SANITIZED_DIR = EXAMPLES_DIR / "sanitized"

OUTPUTS_DIR = REPO_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"

IMAGE_WIDTH = 760
IMAGE_HEIGHT = 420

SYNTHETIC_CASES = (
    {
        "case_id": "normal",
        "label": "Normal layer",
        "filename": "normal_layer.png",
        "kind": "normal",
    },
    {
        "case_id": "width_variation",
        "label": "Layer-width variation",
        "filename": "width_variation_layer.png",
        "kind": "width_variation",
    },
    {
        "case_id": "gap_discontinuity",
        "label": "Gap / discontinuity",
        "filename": "gap_discontinuity_layer.png",
        "kind": "gap_discontinuity",
    },
    {
        "case_id": "over_extrusion_bulging",
        "label": "Over-extrusion / bulging",
        "filename": "over_extrusion_bulging_layer.png",
        "kind": "over_extrusion_bulging",
    },
)

DEMO_SCORE_LIMITS = {
    "width_cv_reference": 0.20,
    "gap_ratio_reference": 0.12,
    "centerline_deviation_reference_px": 24.0,
}

MATERIAL_THRESHOLD_GRAY = 185
