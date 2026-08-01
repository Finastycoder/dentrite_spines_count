# Dendrite Spines v3.1 Model Card

## Intended Use

The bundled checkpoints generate review proposals for Golgi-stained 60x dendrite images. They are intended to reduce navigation and point-localization effort inside the human-reviewed v3.1 workflow.

They are not autonomous biological measurement models. Both checkpoints are distributed with `production_ready=false`.

## Distributed Artifacts

| Artifact | SHA256 | Role |
| --- | --- | --- |
| `models/raw_spine_cnn.pt` | `c2462adc3825169aae83c128d1093d7f1ffce0760bf9f671d36c4169c9f50086` | High-recall raw spine-point proposal generator |
| `models/shaft_aware_reviewed_spine_model.pt` | `2d6a5ab8b3fc283d1d8d78b42741f77c73e4f7a9b240a64ce5e4f951663a9f04` | Shaft-aware reviewed-point research/QC model |
| `multiregion_roi_prior.json` | canonical JSON SHA256 `4ab9ea21e0ee67b751b62534549d5c0dc882e5265924473d3fc0aa3fe740bd3f` | Low-confidence aggregate CA1/CA3/DG starting polygons |

The model files contain learned parameters, not raw microscopy images or review-state JSON. Aggregate ROI polygons are distributed without their source paths.

## Inputs

The spine models use local image and centerline-derived features. Forbidden inputs include mouse identity, experimental condition, brain region, folder/source path, manual count, manual density, and numerical correction factors.

The reviewed shaft-aware model uses oriented local patches containing normalized intensity, multiscale local contrast, shaft mask, and signed shaft distance.

## Historical Grouped Validation

The final reviewed development set contained 210 unique reviewed dendrites grouped into 27 conservative acquisition families. Five-fold nested acquisition-family validation kept related sources and repeated focus panels in the same family.

At a 5-pixel point-matching tolerance:

| Metric | Raw proposal baseline | Reviewed model |
| --- | ---: | ---: |
| Precision | 0.7708 | 0.8529 |
| Recall | 0.8889 | 0.8518 |
| F1 | 0.8257 | 0.8523 |
| Count MAE | 4.6905 | 2.6095 |
| Count bias | 4.4619 | -0.0381 |
| Density MAE per 1000 um | 120.0976 | 68.5824 |
| Density bias per 1000 um | 113.7744 | -1.9460 |

The family-bootstrap F1 gain was 0.0267 with a historical 95% interval of 0.0212 to 0.0326.

## Failed Autonomous-Action Gates

Aggregate improvement did not authorize automatic edits:

- Deletion precision was 0.6921; the family-bootstrap lower bound was 0.6536.
- Every calibration fold disabled automatic additions.
- Moved-target median and P90 localization errors were 6.93 and 12.21 pixels.
- Median paired movement improvement was zero.
- End-to-end independent validation on a new acquisition batch has not been completed.

Therefore automatic deletion, addition, movement, unattended acceptance, and model-only final workbook export remain disabled. The frozen promotion criteria are stored in `scripts/runtime/action_gate_spec.json`.

## Limitations

- Historical training coverage does not represent every microscope, stain, focus quality, brain region, tissue thickness, or image-processing pipeline.
- Local nearby dark objects can belong to another neurite; ownership must be checked against visible attachment to the reviewed shaft.
- One clear protrusion should normally become one spine point, while separated protrusions along a continuous shaft should remain distinct.
- A wrong or ambiguous dendrite centerline invalidates downstream point ownership and must be routed back to Module 1.
- The bundled CA1/CA3/DG prior is orientation-dependent and is not atlas registration or anatomical segmentation.

## Required Human Oversight

1. Confirm or redraw every brain-region ROI.
2. Retain/exclude image-refined dendrite paths and resolve repeated fields.
3. Review final spine points, including additions, removals, and moved points.
4. Validate the completed project before export.
5. Treat dendrites as nested measurements within biological subjects during statistics.

## Scale And Density

Physical scale is read per image. A measured explicit value may override TIFF placeholder metadata and fill missing calibration, while OIR physical metadata remain authoritative. For example, `4.8272 px/um` equals approximately `0.20716 um/px`; it must never be labeled `4.8272 um/px`.

The output formula is:

`density = reviewed_spine_count / refined_centerline_length_um * 1000`

The correction factor is always `1.0`.
