# Dendritic Spine Counting Skills

> Automated dendritic spine density analysis for Golgi-stained confocal microscopy neuron images.

[![Version](https://img.shields.io/badge/version-2.0.0-blue)]()

Two Claude Code / Agent skills for automated counting of dendritic spines and measurement of dendrite length, producing spine density values (spines per 100 μm of dendrite).

---

## Skills Overview

### `dentrite_spines` (v2.0.0)

Core automated pipeline. Produces **raw (uncalibrated)** spine density values.

```bash
npx skills add Finastycoder/dentrite_spines_count@dentrite_spines
```

### `dentrite_spines_scale` (v2.0.0)

Same pipeline with a **v2 ×1.13 selected-dendrite density calibration** applied.
Produces values comparable to manual expert counting (ImageJ line tool + Cell
Counter). Calibrated on C57BL/6 mouse hippocampal Golgi-stained neurons and
additional 60× stitched/single-field validation images.

```bash
npx skills add Finastycoder/dentrite_spines_count@dentrite_spines_scale
```

### Which one should I use?

| Use case | Skill |
|----------|-------|
| Relative comparison between experimental groups | `dentrite_spines` |
| Absolute values to report alongside manual counts | `dentrite_spines_scale` |
| Your images differ from calibration conditions | Run `dentrite_spines`, then use `dentrite_spines_scale --correction <value>` |

---

## What This Does

The pipeline mimics the **manual counting workflow** used in neuroscience research:

1. **Background subtraction** — rolling ball filter removes large-scale intensity variations
2. **Dendrite segmentation** — Otsu thresholding creates a binary mask of Golgi-stained structures
3. **Skeletonization + graph tracing** — converts the dendrite mask into individual linear segments
4. **Spine detection** — perpendicular intensity scanning along each segment with peak detection
5. **Density calculation** — spine count ÷ segment length, reported per 100 μm

### Key outputs per image

| File | Contents |
|------|----------|
| `*_spines.csv` | Coordinates (y, x) and signal strength of each detected spine |
| `*_segments.csv` | Each dendrite segment: length (μm), spine count, density (/100μm) |
| `*_summary.json` | Per-image aggregate statistics |
| `*_analysis.png` | Diagnostic visualization: spine positions + density histogram |

---

## Important Limitations

### What this skill CAN do

- Count spines across the entire field of view
- Measure total dendrite length via skeleton tracing
- Report spine density per segment and overall
- Produce consistent, reproducible results across images
- Detect **relative differences** between experimental groups

### What this skill CANNOT do

- **Match manual single-dendrite counts exactly.** Manual counting selects only the clearest, most spine-dense dendrite; the automated method measures all visible dendrites. The automated method reaches ~80% of manual density on the best-matched segments (Top-1 segment density).
- **Count spines in 3D.** Single confocal optical sections only capture spines in the focal plane. Z-stack maximum projections will show more spines.
- **Distinguish dendrites from other Golgi-stained structures.** Cell bodies and glial cells are included in the mask, which inflates total dendrite length. This is why segment-level (rather than overall) density is recommended.

### When manual counting is still better

- You only need to count spines on a few specific dendrites
- Your images have very low contrast or high background
- You need the absolute highest accuracy for a small dataset

---

## Calibration Details

The v2 correction factor in `dentrite_spines_scale` was derived from:

| Parameter | Value |
|-----------|-------|
| **Tissue** | C57BL/6 mouse hippocampus (CA1, CA3, DG) |
| **Staining** | Golgi staining |
| **Microscope** | Olympus FV1000 confocal, 60× objective |
| **Pixel scale** | 4.8272 px/μm |
| **Reference method** | ImageJ line tool + Cell Counter plugin |
| **Calibration dataset** | 20 images, 30 manually counted dendrite segments |
| **Agreement** | Selected dendrite pooled density × 1.13 ≈ manual expert batch mean density |

### Adjusting for your images

If your imaging conditions differ, recalibrate:

1. Manually count spines on 5–10 representative dendrite segments
2. Run `dentrite_spines` on the same images
3. Compute: `correction = mean(manual_density) / mean(selected_dendrite_pooled_density)`
4. Use `dentrite_spines_scale --correction <your_value>`

The correction factor applies to density metrics only. It does not change the
detected spine coordinates or the raw spine count.

---

## Usage

### Prerequisites

```bash
pip install numpy scipy scikit-image matplotlib pandas networkx openpyxl
# For .oir (Olympus) files:
pip install bfio
```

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
| `--px-per-um` | 4.8272 | **Critical.** Your microscope's pixel scale. 60× Olympus = 4.8272 |
| `--prominence` | 0.02 | Spine detection sensitivity. Lower = more spines detected |
| `--min-len-um` | 5.0 | Minimum dendrite segment to analyze (μm) |
| `--max-len-um` | 100.0 | Maximum dendrite segment to analyze (μm) |
| `--bg-radius` | 50 | Background subtraction radius (px) |
| `--bg-method` | gaussian | Fast background subtraction; use `opening` to reproduce v1 |
| `--otsu-factor` | 0.7 | Multiplier applied to the Otsu mask threshold |
| `--min-obj-size` | 500 | Minimum binary-mask object size in pixels |
| `--tile-size` | 2048 | Tile size for large stitched images |
| `--tile-overlap` | 128 | Tile overlap for large stitched images |
| `--no-plot` | false | Skip diagnostic PNG generation for faster runs |
| `--selected-dendrites` | auto | Override selected segment count; auto is 2 for small images and 10 for tiled images |
| `--correction` | 1.13 | *(scale version only)* Batch-balanced selected-dendrite density calibration factor |

### Finding your pixel scale

| Objective | Approximate px/μm |
|-----------|-------------------|
| 20× | 1.6 – 2.4 |
| 40× | 3.2 – 4.8 |
| 60× (Olympus) | **4.8272** |
| 100× | 8.0 – 12.0 |

Photograph a stage micrometer and measure pixels per 10 μm for exact values.

---

## Understanding the Results

### Density metrics explained

| Metric | What it means | When to use |
|--------|--------------|-------------|
| `overall_density_per_100um` | Total spines ÷ total dendrite length × 100 | Literature comparison (typically 10–30/100μm for hippocampal neurons) |
| `median_seg_density_per_100um` | Median density across all segments with spines | Robust to outlier segments |
| `top1_seg_density_per_100um` | Density of the single highest-density segment | Closest to manual counting on the clearest dendrite, but sensitive to outliers |
| `top3_mean_seg_density_per_100um` | Mean density of the three highest-density active segments | More stable manual-like candidate metric |
| `top5_mean_seg_density_per_100um` | Mean density of the five highest-density active segments | More conservative high-density metric |
| `p95_seg_density_per_100um` | 95th percentile active-segment density | Robust high-density summary |
| `selected_dendrite_pooled_density_per_100um` | Density pooled across selected dendrite segments | Raw selected-dendrite estimate |
| `manual_like_density_per_100um` | `selected_dendrite_pooled_density_per_100um × correction` | Recommended v2 calibrated output |

### Interpreting the numbers

- For **group comparisons** (e.g., Shocked vs Unshocked): use `total_spines` (when FOV is consistent), `top1_seg_density_per_100um`, or the more stable `top3_mean_seg_density_per_100um`/`p95_seg_density_per_100um`
- For **literature comparison**: use `overall_density_per_100um`
- For **QA/QC**: examine `density_per_100um` in `*_segments.csv` for outlier segments
- **Typical hippocampal spine density** (Golgi, single confocal slice): 10–30/100μm for overall, 30–60/100μm for selected clear dendrites

---

## Troubleshooting

| Problem | Likely cause | Solution |
|---------|-------------|----------|
| Too few spines detected | `--prominence` too high | Lower to 0.01 or 0.005 |
| Too many false positives | `--prominence` too low | Raise to 0.03–0.05 |
| Mask covers too much area | Golgi stains non-dendrite structures | Increase `--bg-radius` to 80–120 |
| `.oir` files won't load | bfio not installed | `pip install bfio` |
| Memory error on large images | Image too large | Downsample or crop first |
| Zero segments found | `--min-len-um` too restrictive | Lower to 3.0 |

---

## Supported Formats

- **TIFF** (.tif, .tiff) — natively supported via scikit-image
- **Olympus OIR** (.oir) — supported via `bfio` (Bio-Formats Python wrapper)
- **Grayscale or multichannel** — pipeline converts to single-channel

---

## Repository Structure

```
├── dentrite_spines/              # Skill 1: raw (uncalibrated) pipeline
│   ├── SKILL.md                  #   Skill definition (v2.0.0)
│   ├── scripts/
│   │   ├── spine_pipeline.py     #   Core analysis pipeline
│   │   └── requirements.txt
│   └── references/
│       └── parameters.md         #   Parameter tuning guide
│
├── dentrite_spines_scale/        # Skill 2: calibrated pipeline
│   ├── SKILL.md                  #   Skill definition (v2.0.0)
│   ├── scripts/
│   │   ├── spine_pipeline_scaled.py
│   │   ├── spine_pipeline_core.py
│   │   └── requirements.txt
│   └── references/
│       └── calibration.md        #   Calibration data & methodology
│
├── dentrite_spines.skill         # Distributable package (v2.0.0)
├── dentrite_spines_scale.skill   # Distributable package (v2.0.0)
├── spine_density_final.py        # Standalone development reference
└── convert_oir_to_tiff.py        # OIR → TIFF conversion utility
```

---

## Version History

| Version | Date | Changes |
|---------|------|---------|
| **2.0.0** | 2026-06-05 | Fast Gaussian background subtraction, duplicate-aware batch input, automatic tiled analysis for large stitched 60× images, selected-dendrite density output, and Top-3/Top-5/P95 support metrics. |
| **1.0.0** | 2026-06-04 | Initial release. Graph-tracing pipeline with perpendicular intensity scan. Calibrated against manual ImageJ counts on C57BL/6 mouse hippocampus (CA1, CA3, DG). |

---

## Citation

If you use these skills in your research, please cite:

```
Finastycoder. (2026). dentrite_spines_count: Automated Dendritic Spine Counting
for Golgi-Stained Confocal Microscopy (v2.0.0).
https://github.com/Finastycoder/dentrite_spines_count
```

## License

This project is provided for academic and research use.
