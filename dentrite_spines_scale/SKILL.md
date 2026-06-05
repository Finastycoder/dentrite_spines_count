---
name: dentrite_spines_scale
version: 2.0.0
description: >-
  Calibrated dendritic spine density analysis with v2 selected-dendrite density
  correction. Use this skill when the user wants spine density values comparable
  to manual ImageJ line tracing and Cell Counter measurements on selected clear
  dendrites.
---

# Dendritic Spine Density - Calibrated

## Overview

This skill uses the same core pipeline as `dentrite_spines`, then reports a
calibrated selected-dendrite density estimate. By default it selects the highest
density dendrite segments as follows:

- Small non-tiled images: 2 dendrite segments
- Large stitched/tiled images: 10 dendrite segments

The recommended output is:

```text
manual_like_density_per_100um =
    selected_dendrite_pooled_density_per_100um * correction
```

The v2 default correction is `1.13`, selected as an equal-batch compromise
between the current old and new 60x validation batches. The goal is broad
batch-level agreement with manual means, not overfitting one batch.
The correction applies to density metrics only. It does not change detected
spine coordinates or raw spine counts.

## When to Use

- Manual-count-comparable spine density reporting
- 60x Golgi-stained hippocampal neuron images at about 4.8272 px/um
- Mixed single-field and stitched CA1/CA3/DG images
- Batch processing where TIFF and OIR duplicates may exist

Use `dentrite_spines` instead when you need uncalibrated raw metrics for
relative comparisons or method development.

## Quick Start

```bash
# Single image
python scripts/spine_pipeline_scaled.py \
    --single neuron.tif \
    --px-per-um 4.8272 \
    --output results/

# Batch directory, faster without diagnostic PNGs
python scripts/spine_pipeline_scaled.py \
    --input images/ \
    --px-per-um 4.8272 \
    --no-plot \
    --output results/

# Custom correction
python scripts/spine_pipeline_scaled.py \
    --input images/ \
    --px-per-um 4.8272 \
    --correction 1.13 \
    --output results/
```

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--correction` | 1.13 | Batch-balanced calibration factor for selected-dendrite density |
| `--px-per-um` | 4.8272 | Pixel scale for your microscope |
| `--bg-method` | gaussian | Fast background subtraction; use `opening` for v1-style outputs |
| `--bg-radius` | 50 | Background subtraction radius in pixels |
| `--prominence` | 0.02 | Spine detection sensitivity |
| `--otsu-factor` | 0.7 | Multiplier applied to the Otsu mask threshold |
| `--min-obj-size` | 500 | Minimum binary-mask object size in pixels |
| `--tile-size` | 2048 | Tile size for large stitched images |
| `--tile-overlap` | 128 | Tile overlap for large stitched images |
| `--selected-dendrites` | auto | Override selected segment count; auto is 2 for small images and 10 for tiled images |
| `--no-plot` | false | Skip diagnostic PNG generation for faster batch runs |

## Output Fields

All standard outputs from `dentrite_spines` plus:

| Field | Description |
|-------|-------------|
| `manual_like_density_per_100um` | Recommended v2 calibrated selected-dendrite density |
| `selected_dendrite_count` | Number of dendrite segments actually selected |
| `selected_dendrite_pooled_density_per_100um` | Raw selected-segment pooled density |
| `selected_dendrite_calibrated_pooled_density_per_100um` | Selected pooled density times correction |
| `calibrated_top1_seg_density_per_100um` | Top-1 segment density times correction |
| `calibrated_top3_mean_seg_density_per_100um` | Top-3 mean density times correction |
| `calibrated_top5_mean_seg_density_per_100um` | Top-5 mean density times correction |
| `calibrated_p95_seg_density_per_100um` | P95 segment density times correction |
| `calibrated_density_per_100um` | Per-segment calibrated density in segments CSV |

## Calibration Notes

The v2 default was selected from the original 20-image reference set plus
additional 60x single-field CA1 images and stitched CA3/DG images. Manual
reference measurements used ImageJ line tracing and Cell Counter. The objective
is overall/group mean agreement with manual counting, not exact matching of each
individual manually selected dendrite.

Manual density depends on which dendrite segments are selected. Automatic
whole-field analysis cannot exactly reproduce manual segment choice when the
manual reference includes unusually low- or high-density dendrites. For new
imaging protocols, validate with representative manual counts and adjust
`--correction` if needed.

## References

- Core parameters: `dentrite_spines/references/parameters.md`
- Calibration details: `references/calibration.md`
