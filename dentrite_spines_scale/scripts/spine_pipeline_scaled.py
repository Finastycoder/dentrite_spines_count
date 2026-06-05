#!/usr/bin/env python3
"""
Dendritic Spine Density Analysis — Calibrated Version
=======================================================
Same as dentrite_spines pipeline but applies the v2 selected-dendrite
correction factor to density metrics only, matching manual expert mean density
across validation batches.

The correction factor was calibrated against manual ImageJ counts on
Golgi-stained C57 mouse hippocampal neurons (60x confocal, 4.8272 px/um).
Calibration: selected_dendrite_pooled_density * 1.13 ~= manual batch mean.

Usage:
  python spine_pipeline_scaled.py --input <dir> --px-per-um 4.8272
  python spine_pipeline_scaled.py --single <file.tif> --px-per-um 4.8272
"""

import sys
from pathlib import Path

# Import the core pipeline from the dentrite_spines skill
_SCRIPT_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _SCRIPT_DIR.parent.parent

# Try importing from the sibling skill
sys.path.insert(0, str(_PARENT_DIR / "dentrite_spines" / "scripts"))
try:
    from spine_pipeline import (
        load_image, background_subtract, make_dendrite_mask,
        skeleton_to_graph, trace_segments, detect_spines_on_segment,
        _visualize, analyze_image, collect_image_files,
    )
except ImportError:
    # Fallback: copy of the core pipeline is expected alongside
    from spine_pipeline_core import *  # noqa: F403

import numpy as np
import pandas as pd
import json
import argparse
import warnings
warnings.filterwarnings('ignore')

# Calibration factor for v2 selected-dendrite density metrics.
CORRECTION_FACTOR = 1.13


def analyze_image_scaled(filepath, px_per_um=4.8272, correction=CORRECTION_FACTOR,
                          **kwargs):
    """
    Run spine analysis with calibration correction.

    Same as analyze_image() but adds calibrated density values.
    """
    result = analyze_image(
        filepath, px_per_um=px_per_um, **kwargs
    )

    # Apply correction factor to density values only.
    result['correction_factor'] = correction
    result['calibrated_overall_density_per_100um'] = round(
        result['overall_density_per_100um'] * correction, 1)
    result['calibrated_median_seg_density_per_100um'] = round(
        result['median_seg_density_per_100um'] * correction, 1)
    result['calibrated_mean_seg_density_per_100um'] = round(
        result['mean_seg_density_per_100um'] * correction, 1)
    result['calibrated_top1_seg_density_per_100um'] = round(
        result['top1_seg_density_per_100um'] * correction, 1)
    result['calibrated_top3_mean_seg_density_per_100um'] = round(
        result['top3_mean_seg_density_per_100um'] * correction, 1)
    result['calibrated_top5_mean_seg_density_per_100um'] = round(
        result['top5_mean_seg_density_per_100um'] * correction, 1)
    result['calibrated_p95_seg_density_per_100um'] = round(
        result['p95_seg_density_per_100um'] * correction, 1)
    result['selected_dendrite_calibrated_mean_density_per_100um'] = round(
        result['selected_dendrite_mean_density_per_100um'] * correction, 1)
    result['selected_dendrite_calibrated_pooled_density_per_100um'] = round(
        result['selected_dendrite_pooled_density_per_100um'] * correction, 1)
    result['manual_like_density_per_100um'] = (
        result['selected_dendrite_calibrated_pooled_density_per_100um']
    )

    # Add calibrated columns to segments dataframe
    seg_df = result['segments_df']
    seg_df['calibrated_density_per_100um'] = (
        seg_df['density_per_100um'] * correction
    ).round(1)
    result['segments_df'] = seg_df

    return result


def analyze_and_save(filepath, output_dir, px_per_um=4.8272,
                      correction=CORRECTION_FACTOR, save_plot=True,
                      **kwargs):
    """Run scaled analysis and save outputs."""
    filepath = Path(filepath)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result = analyze_image_scaled(
        filepath, px_per_um=px_per_um, correction=correction, **kwargs
    )

    stem = filepath.stem

    # Save CSVs (include calibrated columns)
    if not result['spines_df'].empty:
        result['spines_df'].to_csv(
            output_dir / f"{stem}_spines.csv", index=False)
    result['segments_df'].to_csv(
        output_dir / f"{stem}_segments.csv", index=False)

    # Save JSON summary
    summary = {k: v for k, v in result.items()
               if not isinstance(v, pd.DataFrame)}
    with open(output_dir / f"{stem}_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    # Visualization with calibrated values
    if save_plot:
        _visualize_scaled(filepath, result,
                          output_dir / f"{stem}_analysis.png")

    return result


def _visualize_scaled(filepath, result, out_path):
    """Visualization showing both raw and calibrated density."""
    from skimage import exposure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    img = load_image(filepath)
    p2, p98 = np.percentile(img.astype(float), (2, 98))
    im = exposure.rescale_intensity(img.astype(float),
                                     in_range=(p2, p98), out_range=(0, 1))

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # 1. Original with spines
    axes[0].imshow(im, cmap='gray')
    if not result['spines_df'].empty:
        axes[0].scatter(result['spines_df']['x'], result['spines_df']['y'],
                        c='red', s=6, alpha=0.7, edgecolors='white',
                        linewidths=0.2)
    axes[0].set_title(
        f"Detected spines: {result['total_spines']} "
        f"(density correction only)",
        fontsize=12
    )
    axes[0].axis('off')

    # 2. Density histogram (raw + calibrated)
    segs = result['segments_df']
    dens = segs[segs['spine_count'] > 0]['density_per_100um']
    cal_dens = segs[segs['spine_count'] > 0]['calibrated_density_per_100um']
    if len(dens) > 0:
        axes[1].hist(dens, bins=30, color='steelblue', edgecolor='white',
                     alpha=0.6, label='Raw')
        axes[1].hist(cal_dens, bins=30, color='darkorange', edgecolor='white',
                     alpha=0.6, label=f'Calibrated (×{result["correction_factor"]})')
        axes[1].axvline(np.median(cal_dens), color='red', linestyle='--',
                        label=f"Cal. median: {np.median(cal_dens):.0f}")
        axes[1].legend(fontsize=8)
    axes[1].set_xlabel('Spine density /100um')
    axes[1].set_ylabel('N segments')
    axes[1].set_title(f"Segment Density (n={len(dens)})", fontsize=12)

    # 3. Summary
    axes[2].axis('off')
    cf = result['correction_factor']
    txt = (
        f"SPINE ANALYSIS (CALIBRATED)\n"
        f"{'=' * 30}\n\n"
        f"File: {result['file']}\n"
        f"Scale: {result['px_per_um']} px/um\n"
        f"Density calibration: ×{cf}\n\n"
        f"Segments:     {result['n_segments']}\n"
        f"Total spines: {result['total_spines']}\n"
        f"Length:       {result['total_dendrite_um']} um\n\n"
        f"{'─' * 30}\n"
        f"         RAW    CALIBRATED\n"
        f"Overall: {result['overall_density_per_100um']:>5}  "
        f"{result['calibrated_overall_density_per_100um']:>5} /100um\n"
        f"Selected: {result['selected_dendrite_pooled_density_per_100um']:>5}  "
        f"{result['manual_like_density_per_100um']:>5} /100um\n"
        f"Top 1:   {result['top1_seg_density_per_100um']:>5}  "
        f"{result['calibrated_top1_seg_density_per_100um']:>5} /100um\n"
        f"Top 3:   {result['top3_mean_seg_density_per_100um']:>5}  "
        f"{result['calibrated_top3_mean_seg_density_per_100um']:>5} /100um\n"
        f"Top 5:   {result['top5_mean_seg_density_per_100um']:>5}  "
        f"{result['calibrated_top5_mean_seg_density_per_100um']:>5} /100um\n"
        f"P95:     {result['p95_seg_density_per_100um']:>5}  "
        f"{result['calibrated_p95_seg_density_per_100um']:>5} /100um\n"
        f"Median:  {result['median_seg_density_per_100um']:>5}  "
        f"{result['calibrated_median_seg_density_per_100um']:>5} /100um\n"
    )
    axes[2].text(0.05, 0.95, txt, transform=axes[2].transAxes,
                 fontsize=10, va='top', fontfamily='monospace')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


# ── CLI ────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Dendritic Spine Density — Calibrated v2 manual-like density"
    )
    parser.add_argument('--input', '-i', default=None)
    parser.add_argument('--single', '-s', default=None)
    parser.add_argument('--output', '-o', default='spine_results_calibrated')
    parser.add_argument('--px-per-um', type=float, default=4.8272)
    parser.add_argument('--bg-radius', type=int, default=50)
    parser.add_argument('--bg-method', choices=['gaussian', 'opening'],
                        default='gaussian')
    parser.add_argument('--otsu-factor', type=float, default=0.7)
    parser.add_argument('--min-obj-size', type=int, default=500)
    parser.add_argument('--min-len-um', type=float, default=5.0)
    parser.add_argument('--max-len-um', type=float, default=100.0)
    parser.add_argument('--prominence', type=float, default=0.02)
    parser.add_argument('--tile-size', type=int, default=2048)
    parser.add_argument('--tile-overlap', type=int, default=128)
    parser.add_argument('--max-pixels-auto-tile', type=int, default=4000000)
    parser.add_argument('--selected-dendrites', type=int, default=None)
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--correction', type=float, default=CORRECTION_FACTOR,
                        help=f'Calibration correction factor (default: {CORRECTION_FACTOR})')
    args = parser.parse_args()

    if args.single:
        result = analyze_and_save(
            args.single, args.output, args.px_per_um,
            correction=args.correction,
            bg_radius=args.bg_radius,
            bg_method=args.bg_method,
            otsu_factor=args.otsu_factor,
            min_obj_size=args.min_obj_size,
            min_len_um=args.min_len_um, max_len_um=args.max_len_um,
            prominence=args.prominence,
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
            max_pixels_auto_tile=args.max_pixels_auto_tile,
            selected_dendrites=args.selected_dendrites,
            save_plot=not args.no_plot,
        )
        print(f"\nDone: {result['total_spines']} spines, "
              f"manual-like density: "
              f"{result['manual_like_density_per_100um']:.1f}/100um")
    elif args.input:
        input_dir = Path(args.input)
        files = collect_image_files(input_dir)
        if not files:
            sys.exit(f"No .tif/.oir files found in {args.input}")

        print(f"Processing {len(files)} files (calibration ×{args.correction})...")
        all_summaries = []
        for f in files:
            print(f"  {f.name}...", end=' ', flush=True)
            r = analyze_and_save(f, args.output, args.px_per_um,
                                  correction=args.correction,
                                  bg_radius=args.bg_radius,
                                  bg_method=args.bg_method,
                                  otsu_factor=args.otsu_factor,
                                  min_obj_size=args.min_obj_size,
                                  min_len_um=args.min_len_um,
                                  max_len_um=args.max_len_um,
                                  prominence=args.prominence,
                                  tile_size=args.tile_size,
                                  tile_overlap=args.tile_overlap,
                                  max_pixels_auto_tile=args.max_pixels_auto_tile,
                                  selected_dendrites=args.selected_dendrites,
                                  save_plot=not args.no_plot)
            s = {k: v for k, v in r.items() if not isinstance(v, pd.DataFrame)}
            all_summaries.append(s)
            print(f"{r['total_spines']} spines, "
                  f"manual-like dens: {s['manual_like_density_per_100um']:.1f}/100um")

        with open(Path(args.output) / "batch_summary.json", 'w') as f:
            json.dump(all_summaries, f, indent=2)

        df = pd.DataFrame(all_summaries)
        print(f"\n{'─' * 60}")
        print(f"BATCH SUMMARY ({len(files)} images, ×{args.correction})")
        print(f"{'─' * 60}")
        print(f"Total spines:             {df['total_spines'].sum()}")
        print(f"Manual-like mean density: "
              f"{df['manual_like_density_per_100um'].mean():.1f}/100um")
        print(f"Calibrated Top-3 mean:    "
              f"{df['calibrated_top3_mean_seg_density_per_100um'].mean():.1f}/100um")
        print(f"Calibrated P95 mean:      "
              f"{df['calibrated_p95_seg_density_per_100um'].mean():.1f}/100um")
        print(f"\nResults: {args.output}/")
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
