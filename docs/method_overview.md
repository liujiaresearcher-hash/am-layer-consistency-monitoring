# Method Overview

This v0.1 demo is a small image-processing pipeline for synthetic additive-manufacturing layer images.

## Pipeline

1. Synthetic image generation
2. Image preprocessing
3. Layer region extraction
4. Width and continuity metric calculation
5. Process consistency index calculation
6. Visualization

## Synthetic Image Generation

`src/synthetic_data.py` creates four clearly synthetic layer cases: normal, width variation, gap/discontinuity, and over-extrusion/bulging.

## Image Preprocessing

`src/preprocessing.py` loads RGB images, converts them to grayscale, and extracts the synthetic layer region with a fixed demo threshold.

## Layer Region Extraction

The extracted mask is a simple foreground/background representation of the synthetic layer. It is designed for demonstration and is not a validated segmentation method.

## Metric Calculation

`src/layer_consistency.py` estimates a layer width profile column by column. It then calculates mean width, width standard deviation, coefficient of variation, gap/discontinuity ratio, maximum consecutive gap ratio, gap count, and centerline deviation.

## Process Consistency Index

`src/process_consistency.py` computes the process consistency index from local width samples using sliding-window mean and standard deviation, control-chart abnormal ratio, process capability index Cpk, out-of-window risk, and an explicit continuity/discontinuity component.

For synthetic examples, the control-chart baseline is approximated from the known target width and tolerance as a transparent demo assumption. Gap/discontinuity defects are also treated as critical process defects: the demo applies a continuity penalty and configurable critical-defect caps so that a disconnected strip cannot receive a high process consistency index only because the remaining valid segments have stable local width.

The cap thresholds are demonstration assumptions, not calibrated engineering acceptance criteria. For custom images without target width, tolerance, and discontinuity information, the full process consistency index is left unavailable and only descriptive pixel-width metrics are reported.

This public implementation covers only image-derived geometric indicators and remains a simplified subset of full process stability consistency evaluation.

## Visualization

`src/visualization.py` produces overlay, width-profile, and summary figures from the synthetic images only.
