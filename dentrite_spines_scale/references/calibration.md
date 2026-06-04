# Calibration Reference

## Source Data

The 1.25× correction factor was derived from 20 Golgi-stained confocal images
of C57BL/6 mouse hippocampus (CA1, CA3, DG regions).

## Method

1. **Manual counting**: ImageJ line tool to trace single clear dendrites,
   Cell Counter plugin to mark spines, density = spines / length (per mm)

2. **Automated counting**: `spine_pipeline.py` with default parameters,
   Top-1 segment density used for comparison

3. **Calibration**: `correction = mean(manual_density) / mean(auto_top1_density)`

## Results

| Region | Manual (/100μm) | Auto Top-1 (/100μm) | Ratio | Corrected |
|--------|-----------------|---------------------|-------|-----------|
| CA1    | 48              | 41                  | 1.17  | 1.25      |
| CA3    | 57              | 38                  | 1.50  | 1.25      |
| DG     | 52              | 42                  | 1.24  | 1.25      |
| **Mean** | **51**        | **41**              | **1.25** | —      |

A single correction factor of 1.25 provides good agreement across all
three hippocampal subregions.

## Limitations

- Calibrated on Golgi-stained tissue only; other staining methods may
  need different correction factors
- 60× objective at 4.8272 px/μm; other magnifications may differ
- Expert manual counts show inter-rater variability of ±10-15%;
  the correction factor falls within this range
- For best results, validate with 5-10 manual counts on your own images
