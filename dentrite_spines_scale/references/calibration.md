# Calibration Reference

## Version 2 Default

Version 2 reports `manual_like_density_per_100um` as the recommended calibrated
selected-dendrite density estimate:

```text
manual_like_density = selected_dendrite_pooled_density * 1.13
```

The correction applies to density metrics only. It does not change detected
spine coordinates or raw spine counts.

## Source Data

The v2 default was selected from:

- The original 20 C57BL/6 hippocampal Golgi-stained 60x images covering CA1,
  CA3, and DG.
- Additional 60x validation images at 4.8272 px/um, including single-field CA1
  images and stitched CA3/DG fields.
- Manual reference counting with ImageJ line tracing and Cell Counter.

The calibration target is broad agreement of batch-level mean density with
manual counting. The default factor is an equal-batch compromise between the
current old and new 60x validation batches, rather than a fit dominated by one
batch. It is not intended to reproduce each individually selected manual
dendrite segment.

## Historical v1 Calibration

Version 1 used:

```text
manual_density ~= auto_top1_density * 1.25
```

That factor was derived from the original 20-image dataset. It remains useful
as historical context, but v2 defaults to the faster Gaussian background method,
large-image tiling, and the selected-dendrite 1.13 formula above.

## Limitations

- The calibration is specific to 60x Golgi-stained hippocampal images at
  approximately 4.8272 px/um.
- Manual density depends on which dendrite segments are selected. Version 2
  intentionally targets overall/group mean agreement rather than exact per-
  dendrite agreement.
- Validate with representative manual counts when applying the skill to a new
  imaging protocol or staining condition.
