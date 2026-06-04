---
name: dentrite_spines
version: 1.0.0
description: >-
  Automated dendritic spine counting and density analysis for Golgi-stained
  or fluorescent confocal microscopy neuron images. Use this skill when the
  user wants to count spines, measure spine density, analyze dendrite morphology,
  or batch-process .oir/.tif neuron images. Triggers on requests like
  "count spines", "spine density", "dendritic spine analysis", "neuron morphology",
  "Golgi staining analysis", "confocal neuron images".
---

# Dendritic Spine Density Analysis

## Overview

Automatically count dendritic spines and compute spine density (spines per 100 μm of dendrite) from Golgi-stained or fluorescent confocal microscopy images. The pipeline mimics manual counting methodology:
1. Segment the dendritic tree via thresholding
2. Skeletonize and trace individual dendrite segments
3. Detect spines as intensity peaks along each segment
4. Report spine count, dendrite length, and density per segment

## When to Use

- Counting dendritic spines in Golgi-stained confocal images (.tif, .oir)
- Measuring spine density (spines/100μm) for neuroscience research
- Batch processing neuron morphology images
- Comparing spine density between experimental groups
- Any task involving quantification of neuronal dendritic spines

## Supported Formats

- **TIFF** (.tif, .tiff) — natively supported
- **Olympus OIR** (.oir) — requires `bfio` (auto-installed if needed)

## Prerequisites

The pipeline needs these Python packages:

```bash
pip install numpy scipy scikit-image matplotlib pandas networkx openpyxl
```

For Olympus .oir files:
```bash
pip install bfio
```

## Quick Start

### Single image
```bash
python scripts/spine_pipeline.py \
    --single /path/to/neuron.tif \
    --px-per-um 4.8272 \
    --output results/
```

### Batch directory
```bash
python scripts/spine_pipeline.py \
    --input /path/to/images/ \
    --px-per-um 4.8272 \
    --output results/
```

### Key parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--px-per-um` | 4.8272 | Pixel scale (60x Olympus: 4.8272, 40x: ~3.2, 100x: ~8.0) |
| `--min-len-um` | 5.0 | Minimum dendrite segment length (μm) |
| `--max-len-um` | 100.0 | Maximum dendrite segment length (μm) |
| `--prominence` | 0.02 | Spine detection sensitivity (lower = more spines) |
| `--bg-radius` | 50 | Background subtraction radius (px) |

## Output Files

For each image, the pipeline produces:

| File | Contents |
|------|----------|
| `*_spines.csv` | Each detected spine: coordinates (y, x), signal strength |
| `*_segments.csv` | Each dendrite segment: length (μm), spine count, density (/100μm) |
| `*_summary.json` | Per-image summary statistics |
| `*_analysis.png` | Visualization: spine positions + density histogram |

Batch mode also produces `batch_summary.json` with aggregated results.

## Understanding the Results

### Density metrics

- **overall_density_per_100um**: Total spines ÷ total dendrite length × 100
- **median_seg_density_per_100um**: Median density across all segments with spines
- **top1_seg_density_per_100um**: Density of the single highest-density segment
  (closest to what manual counting on the clearest dendrite would yield)

### Which metric to use?

- **Group comparisons (e.g., shocked vs unshocked)**: Use `top1_seg_density_per_100um`
  or `total_spines` (when FOV is consistent across images)
- **Literature comparison**: `overall_density_per_100um` is most comparable to
  published spine density values (typically 10-30/100μm for hippocampal neurons)
- **QA/QC**: Check `density_per_100um` in `*_segments.csv` for outlier segments

### Limitations

- Single optical sections only capture spines in the focal plane; Z-stack
  maximum projections will show more spines
- Golgi staining marks all structures; the mask includes cell bodies and glia,
  which inflates total dendrite length (hence the segment-level analysis)
- Automatic detection is ~80% as sensitive as expert manual counting on
  selected clear dendrites

## Troubleshooting

| Problem | Likely Cause | Solution |
|---------|-------------|----------|
| Too few spines | `--prominence` too high | Lower to 0.01 or 0.005 |
| Too many false positives | `--prominence` too low | Raise to 0.03-0.05 |
| Mask covers too much | Golgi stains non-dendrite structures | Increase `--bg-radius` |
| .oir files not loading | bfio not installed | `pip install bfio` |
| Memory error on large images | Image too large | Downsample or crop first |

## References

- The pipeline is based on the graph-tracing approach that mimics manual
  dendrite segment selection in ImageJ/Fiji
- See `references/parameters.md` for detailed parameter tuning guidance
