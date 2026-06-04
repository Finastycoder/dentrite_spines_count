---
name: dentrite_spines_scale
version: 1.0.0
description: >-
  Calibrated dendritic spine counting with 1.25x correction factor to match
  manual expert counts. Use this skill when the user wants spine density
  values comparable to manual ImageJ counting on selected clear dendrites.
  Triggers on "calibrated spine count", "spine density matching manual",
  "corrected spine analysis", or when the user needs spine counts that
  match their manual reference data.
---

# Dendritic Spine Density — Calibrated

## Overview

Same as `dentrite_spines` but applies a **1.25× correction factor** to density
values. This calibration was derived by comparing automated detection against
manual expert counting (ImageJ line tool + Cell Counter) on Golgi-stained
C57 mouse hippocampal neurons at 60x (4.8272 px/μm).

**Without calibration:** automated Top-1 segment density reaches ~80% of
manual counts on the clearest dendrite.

**With calibration (×1.25):** automated values match manual reference values
within measurement error.

## When to Use

- When you need spine density values **comparable to manual counting**
- When comparing automated results against published manual-count data
- When presenting results to colleagues who expect manual-count-equivalent numbers
- Use `dentrite_spines` (uncalibrated) instead if you only need relative
  comparisons between groups without absolute calibration

## Quick Start

```bash
# Install dependencies
pip install -r scripts/requirements.txt

# Single image (calibrated)
python scripts/spine_pipeline_scaled.py \
    --single neuron.tif \
    --px-per-um 4.8272 \
    --output results/

# Batch with custom correction
python scripts/spine_pipeline_scaled.py \
    --input images/ \
    --px-per-um 4.8272 \
    --correction 1.25 \
    --output results/
```

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--correction` | 1.25 | Calibration factor (auto × factor = manual-equivalent) |
| `--px-per-um` | 4.8272 | Pixel scale for your microscope |
| `--prominence` | 0.02 | Spine detection sensitivity |

## Output Fields (additional vs uncalibrated)

All standard outputs from `dentrite_spines` plus:

| Field | Description |
|-------|-------------|
| `calibrated_overall_density_per_100um` | Overall density × correction |
| `calibrated_top1_seg_density_per_100um` | Top-1 segment density × correction |
| `calibrated_median_seg_density_per_100um` | Median segment density × correction |
| `calibrated_density_per_100um` | Per-segment calibrated density (in segments CSV) |

## Calibration Details

The 1.25× factor was calibrated on:
- **Tissue**: C57BL/6 mouse hippocampus (CA1, CA3, DG)
- **Staining**: Golgi staining
- **Microscope**: Olympus FV1000 confocal, 60× objective
- **Scale**: 4.8272 pixels/μm
- **Reference**: Manual counts using ImageJ line tool + Cell Counter plugin
- **Method**: 20 images × 30 dendrite segments manually counted

### Adjusting the correction factor

If your images differ from the calibration conditions, you can:
1. Manually count spines on 5-10 representative dendrite segments
2. Run the automated pipeline on the same images
3. Compute: `correction = manual_density / auto_top1_density`
4. Use `--correction <your_value>`

## References

- The core (uncalibrated) pipeline is available as the `dentrite_spines` skill
- See `dentrite_spines/references/parameters.md` for parameter tuning
- Calibration data is available in `references/calibration.md`
