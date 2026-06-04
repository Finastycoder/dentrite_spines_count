# Parameter Tuning Guide

## Pixel Scale (`--px-per-um`)

The most important parameter. Determined by your microscope objective and camera.

| Objective | Typical px/μm |
|-----------|---------------|
| 20× | 1.6 - 2.4 |
| 40× | 3.2 - 4.8 |
| 60× (Olympus) | 4.8272 |
| 100× | 8.0 - 12.0 |

To find your scale: photograph a stage micrometer and measure pixels per 10 μm.

## Spine Detection Sensitivity (`--prominence`)

Controls how sensitive the peak detector is.

| Value | Effect | Use case |
|-------|--------|----------|
| 0.005 | Very sensitive, many false positives | Low-contrast spines, preliminary scan |
| 0.01 | Moderate sensitivity | Typical Golgi staining |
| 0.02 | Default, balanced | Good starting point |
| 0.05 | Conservative, fewer false positives | High-contrast images, clean staining |
| 0.10 | Very strict | Only the most obvious spines |

**How to choose**: Run on one representative image at different values.
Plot spine count vs prominence. Choose the value where count starts
to plateau (the "elbow").

## Dendrite Segment Length (`--min-len-um`, `--max-len-um`)

Only segments between these lengths are analyzed.

- `--min-len-um` (default 5): Shorter segments are often noise/junctions
- `--max-len-um` (default 100): Longer segments are rare in single FOV

For manual-count comparison, 5-100 μm captures the range of manually
selected dendrite segments (typically 5-25 μm).

## Background Subtraction (`--bg-radius`)

Rolling ball radius for background subtraction. Should be larger than
the widest dendrite in your image.

| Dendrite width | Recommended radius |
|----------------|-------------------|
| < 5 μm | 30-40 px |
| 5-15 μm | 50-80 px |
| > 15 μm | 80-120 px |

At 4.8272 px/μm (60×), dendrites are typically 5-15 μm wide → 50 px radius.
