# Dendritic Spine Counting Skills

> Automated dendritic spine density analysis for Golgi-stained confocal microscopy neuron images.

[![Version](https://img.shields.io/badge/version-1.0.0-blue)]()

Two Claude Code / Agent skills for automated counting of dendritic spines and measurement of dendrite length, producing spine density values (spines per 100 μm of dendrite).

---

## Skills Overview

### `dentrite_spines` (v1.0.0)

Core automated pipeline. Produces **raw (uncalibrated)** spine density values.

```bash
npx skills add Finastycoder/dentrite_spines_count@dentrite_spines
```

### `dentrite_spines_scale` (v1.0.0)

Same pipeline with a **×1.25 calibration factor** applied. Produces values comparable to manual expert counting (ImageJ line tool + Cell Counter). Calibrated on C57BL/6 mouse hippocampal Golgi-stained neurons.

```bash
npx skills add Finastycoder/dentrite_spines_count@dentrite_spines_scale
```

### Which one should I use?

| Use case | Skill |
|----------|-------|
| Relative comparison between experimental groups | `dentrite_spines` |
| Absolute values to report alongside manual counts | `dentrite_spines_scale` |
| Your images differ from calibration conditions | `dentrite_spines` + manually adjust `--correction` |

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

The ×1.25 correction factor in `dentrite_spines_scale` was derived from:

| Parameter | Value |
|-----------|-------|
| **Tissue** | C57BL/6 mouse hippocampus (CA1, CA3, DG) |
| **Staining** | Golgi staining |
| **Microscope** | Olympus FV1000 confocal, 60× objective |
| **Pixel scale** | 4.8272 px/μm |
| **Reference method** | ImageJ line tool + Cell Counter plugin |
| **Calibration dataset** | 20 images, 30 manually counted dendrite segments |
| **Agreement** | Auto Top-1 segment density × 1.25 ≈ Manual expert density |

### Adjusting for your images

If your imaging conditions differ, recalibrate:

1. Manually count spines on 5–10 representative dendrite segments
2. Run `dentrite_spines` on the same images
3. Compute: `correction = mean(manual_density) / mean(auto_top1_density)`
4. Use `dentrite_spines_scale --correction <your_value>`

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
| `--bg-radius` | 50 | Background subtraction rolling ball radius (px) |
| `--correction` | 1.25 | *(scale version only)* Calibration factor |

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
| `top1_seg_density_per_100um` | Density of the single highest-density segment | **Closest to manual counting** on the clearest dendrite |

### Interpreting the numbers

- For **group comparisons** (e.g., Shocked vs Unshocked): use `total_spines` (when FOV is consistent) or `top1_seg_density_per_100um`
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
│   ├── SKILL.md                  #   Skill definition (v1.0.0)
│   ├── scripts/
│   │   ├── spine_pipeline.py     #   Core analysis pipeline
│   │   └── requirements.txt
│   └── references/
│       └── parameters.md         #   Parameter tuning guide
│
├── dentrite_spines_scale/        # Skill 2: calibrated (×1.25) pipeline
│   ├── SKILL.md                  #   Skill definition (v1.0.0)
│   ├── scripts/
│   │   ├── spine_pipeline_scaled.py
│   │   ├── spine_pipeline_core.py
│   │   └── requirements.txt
│   └── references/
│       └── calibration.md        #   Calibration data & methodology
│
├── dentrite_spines.skill         # Distributable package (v1.0.0)
├── dentrite_spines_scale.skill   # Distributable package (v1.0.0)
├── spine_density_final.py        # Standalone development reference
└── convert_oir_to_tiff.py        # OIR → TIFF conversion utility
```

---

## Version History

| Version | Date | Changes |
|---------|------|---------|
| **1.0.0** | 2026-06-04 | Initial release. Graph-tracing pipeline with perpendicular intensity scan. Calibrated against manual ImageJ counts on C57BL/6 mouse hippocampus (CA1, CA3, DG). |

---

## Citation

If you use these skills in your research, please cite:

```
Finastycoder. (2026). dentrite_spines_count: Automated Dendritic Spine Counting
for Golgi-Stained Confocal Microscopy (v1.0.0).
https://github.com/Finastycoder/dentrite_spines_count
```

## License

This project is provided for academic and research use.
