# Method Overview

This v0.1 demo is a small image-processing pipeline for synthetic additive-manufacturing layer images.

## Pipeline

1. Synthetic image generation
2. Image preprocessing
3. Layer region extraction
4. Width and continuity metric calculation
5. Consistency summary
6. Visualization

## Synthetic Image Generation

`src/synthetic_data.py` creates four clearly synthetic layer cases: normal, width variation, gap/discontinuity, and over-extrusion/bulging.

## Image Preprocessing

`src/preprocessing.py` loads RGB images, converts them to grayscale, and extracts the synthetic layer region with a fixed demo threshold.

## Layer Region Extraction

The extracted mask is a simple foreground/background representation of the synthetic layer. It is designed for demonstration and is not a validated segmentation method.

## Metric Calculation

`src/layer_consistency.py` estimates a layer width profile column by column. It then calculates mean width, width standard deviation, coefficient of variation, gap/discontinuity ratio, centerline deviation, and a simplified consistency score.

## Consistency Summary

The score combines width variation, continuity, and centerline deviation with demo-only reference values. These values are not engineering acceptance criteria.

## Visualization

`src/visualization.py` produces overlay, width-profile, and summary figures from the synthetic images only.
