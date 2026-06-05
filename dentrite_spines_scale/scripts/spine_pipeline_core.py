#!/usr/bin/env python3
"""
Dendritic Spine Density Analysis Pipeline
==========================================
For Golgi-stained / fluorescent confocal microscopy images.

Mimics manual counting: traces individual dendrite segments along the
skeleton, then detects spines as intensity peaks near each segment.

Input:  TIFF (.tif) or Olympus (.oir) images
Output: CSV of spine positions, CSV of segment-level density,
        PNG visualization, JSON summary

Scale:  Provide --px-per-um for your microscope configuration.
        Default: 4.8272 px/um (60x Olympus confocal)

Pipeline:
  1. Background subtraction (fast Gaussian by default; opening available)
  2. Otsu threshold → dendrite mask
  3. Skeletonization + graph pruning
  4. Trace linear dendrite segments (5-100 um)
  5. Perpendicular intensity scan along each segment
  6. Peak detection → spines
  7. Density = spines / segment_length

Usage:
  python spine_pipeline.py --input <dir> --px-per-um 4.8272
  python spine_pipeline.py --single <file.tif> --px-per-um 4.8272
"""

import numpy as np
from pathlib import Path
from skimage import io, filters, morphology, exposure, segmentation
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import json
import warnings
import argparse
import sys

warnings.filterwarnings('ignore')

# ── Image I/O ──────────────────────────────────────────────

def load_image(filepath):
    """Load TIFF or OIR image. Returns 2D numpy array."""
    fp = Path(filepath)
    if fp.suffix.lower() in ('.oir',):
        try:
            import bfio
            with bfio.BioReader(str(fp)) as reader:
                img = reader[:].squeeze()
        except ImportError:
            sys.exit("ERROR: bfio needed for .oir files. Run: pip install bfio")
    else:
        img = io.imread(str(fp))
    if img.ndim > 2:
        img = img.squeeze()
    if img.ndim == 3:
        if img.shape[-1] in (3, 4):
            img = img[..., :3].max(axis=-1)
        else:
            img = img.max(axis=0)
    return img


# ── Preprocessing ──────────────────────────────────────────

def background_subtract(img, radius=50, method='gaussian'):
    """Background subtraction using fast Gaussian or rolling-ball opening."""
    f = img.astype(np.float64)
    if method == 'opening':
        se = morphology.disk(radius)
        bg = f - ndi.grey_opening(f, footprint=se)
    elif method == 'gaussian':
        bg = f - ndi.gaussian_filter(f, sigma=max(radius / 3.0, 1.0))
    else:
        raise ValueError(f"Unknown bg method: {method}")
    bg = (bg - bg.min()) / (bg.max() - bg.min() + 1e-10)
    return bg


def make_dendrite_mask(bg, otsu_factor=0.7, min_obj_size=500):
    """Otsu threshold to create binary dendrite mask."""
    t = filters.threshold_otsu(bg)
    m = bg > t * otsu_factor
    m = morphology.remove_small_objects(m, min_size=min_obj_size)
    m = morphology.binary_closing(m, morphology.disk(2))
    return m


# ── Skeleton → Graph → Segments ────────────────────────────

def skeleton_to_graph(skeleton):
    """Convert binary skeleton to NetworkX graph (8-connected)."""
    ys, xs = np.where(skeleton)
    coords = set(zip(ys, xs))
    G = nx.Graph()
    for y, x in coords:
        G.add_node((y, x))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx_ = y + dy, x + dx
                if (ny, nx_) in coords:
                    w = np.sqrt(dy ** 2 + dx ** 2)
                    G.add_edge((y, x), (ny, nx_), weight=w)
    return G


def trace_segments(G, min_len_px, max_len_px):
    """
    Trace linear dendrite segments through the skeleton graph.
    A segment runs from one junction/endpoint to another along degree-2 nodes.
    """
    junctions = {n for n in G.nodes() if G.degree(n) != 2}
    segments = []
    visited = set()

    for start in junctions:
        for nb in G.neighbors(start):
            edge = (start, nb)
            if edge in visited:
                continue

            path = [start]
            cur, nxt = start, nb
            while True:
                path.append(nxt)
                visited.add((cur, nxt))
                visited.add((nxt, cur))
                if nxt in junctions and len(path) > 1:
                    break
                neighbors = [n for n in G.neighbors(nxt) if n != cur]
                if not neighbors:
                    break
                cur, nxt = nxt, neighbors[0]

            # Path length (Euclidean along pixels)
            path_len = sum(
                np.sqrt((path[i + 1][0] - path[i][0]) ** 2 +
                        (path[i + 1][1] - path[i][1]) ** 2)
                for i in range(len(path) - 1)
            )

            if min_len_px <= path_len <= max_len_px:
                segments.append((path, path_len))

    return segments


# ── Spine Detection Along Segments ─────────────────────────

def detect_spines_on_segment(img, path, px_per_um, window=5, prominence=0.02):
    """
    Detect spines along one dendrite segment.
    Samples intensity perpendicular to the path at each point,
    then finds local maxima in the profile.
    """
    if len(path) < 3:
        return []

    fn = img.astype(np.float64)
    if fn.max() > 1.0 or fn.min() < 0.0:
        p2, p98 = np.percentile(fn, (2, 98))
        fn = exposure.rescale_intensity(fn, in_range=(p2, p98), out_range=(0, 1))
    h, w = fn.shape

    profile = []
    profile_coords = []

    for i, (y, x) in enumerate(path):
        y, x = int(y), int(x)
        if y < window or y >= h - window or x < window or x >= w - window:
            profile.append(0.0)
            profile_coords.append((y, x))
            continue

        # Tangent direction
        if i == 0:
            dy = path[1][0] - path[0][0]
            dx = path[1][1] - path[0][1]
        elif i == len(path) - 1:
            dy = path[-1][0] - path[-2][0]
            dx = path[-1][1] - path[-2][1]
        else:
            dy = path[i + 1][0] - path[i - 1][0]
            dx = path[i + 1][1] - path[i - 1][1]

        norm = np.sqrt(dy ** 2 + dx ** 2)
        if norm < 1e-6:
            profile.append(0.0)
            profile_coords.append((y, x))
            continue

        ny, nx = -dx / norm, dy / norm

        # Perpendicular sampling
        samples = []
        for s in range(-window, window + 1):
            sy = int(y + ny * s)
            sx = int(x + nx * s)
            if 0 <= sy < h and 0 <= sx < w:
                samples.append(fn[sy, sx])

        if samples:
            center_val = fn[y, x]
            max_val = max(samples)
            signal = max(0.0, max_val - center_val)
            profile.append(signal)
        else:
            profile.append(0.0)
        profile_coords.append((y, x))

    # Smooth and find peaks
    profile = np.array(profile)
    profile_smooth = gaussian_filter1d(profile.astype(float), sigma=2.0)
    peaks, _ = find_peaks(profile_smooth, prominence=prominence, distance=3)

    spines = []
    for p in peaks:
        if p < len(profile_coords):
            spines.append({
                'y': float(profile_coords[p][0]),
                'x': float(profile_coords[p][1]),
                'signal': float(profile_smooth[p]),
            })
    return spines


# ── Main Pipeline ──────────────────────────────────────────

def _summarize_analysis(file_name, image_shape, all_spines, segment_stats,
                        px_per_um, bg_radius, otsu_factor, min_obj_size,
                        min_len_um, max_len_um, window, prominence,
                        bg_method='gaussian', tiled=False, n_tiles=1,
                        selected_dendrites=None):
    """Build aggregate metrics and output tables from segment detections."""
    n_segments = len(segment_stats)
    total_spines = len(all_spines)
    total_len_um = sum(s['length_um'] for s in segment_stats)
    n_active = sum(1 for s in segment_stats if s['spine_count'] > 0)

    overall_density = (total_spines / total_len_um * 100) if total_len_um > 0 else 0

    seg_densities = [s['density_per_100um'] for s in segment_stats
                     if s['spine_count'] > 0]
    median_seg = float(np.median(seg_densities)) if seg_densities else 0.0
    mean_seg = float(np.mean(seg_densities)) if seg_densities else 0.0
    sorted_densities = sorted(seg_densities, reverse=True)

    def mean_top_n(n):
        if not sorted_densities:
            return 0.0
        return float(np.mean(sorted_densities[:min(n, len(sorted_densities))]))

    top1_seg = round(sorted_densities[0], 1) if sorted_densities else 0.0
    top3_mean = round(mean_top_n(3), 1)
    top5_mean = round(mean_top_n(5), 1)
    p95_seg = float(np.percentile(seg_densities, 95)) if seg_densities else 0.0
    manual_like_base = round(0.9 * top1_seg + 0.1 * top5_mean, 1)
    selected_n = selected_dendrites if selected_dendrites is not None else (10 if tiled else 2)
    selected_segments = sorted(
        [s for s in segment_stats if s['spine_count'] > 0],
        key=lambda s: s['density_per_100um'],
        reverse=True,
    )[:selected_n]
    selected_spines = sum(s['spine_count'] for s in selected_segments)
    selected_length = sum(s['length_um'] for s in selected_segments)
    selected_mean_density = (
        float(np.mean([s['density_per_100um'] for s in selected_segments]))
        if selected_segments else 0.0
    )
    selected_pooled_density = (
        selected_spines / selected_length * 100 if selected_length > 0 else 0.0
    )

    spines_df = pd.DataFrame(all_spines) if all_spines else pd.DataFrame()
    segments_df = pd.DataFrame(segment_stats)

    return {
        'file': file_name,
        'n_segments': n_segments,
        'n_active_segments': n_active,
        'total_spines': total_spines,
        'total_dendrite_um': round(total_len_um, 1),
        'overall_density_per_100um': round(overall_density, 1),
        'median_seg_density_per_100um': round(median_seg, 1),
        'mean_seg_density_per_100um': round(mean_seg, 1),
        'top1_seg_density_per_100um': top1_seg,
        'top3_mean_seg_density_per_100um': top3_mean,
        'top5_mean_seg_density_per_100um': top5_mean,
        'p95_seg_density_per_100um': round(p95_seg, 1),
        'manual_like_base_density_per_100um': manual_like_base,
        'manual_like_top1_weight': 0.9,
        'selected_dendrite_count': len(selected_segments),
        'selected_dendrite_target_count': selected_n,
        'selected_dendrite_spines': selected_spines,
        'selected_dendrite_length_um': round(selected_length, 1),
        'selected_dendrite_mean_density_per_100um': round(selected_mean_density, 1),
        'selected_dendrite_pooled_density_per_100um': round(selected_pooled_density, 1),
        'px_per_um': px_per_um,
        'bg_radius': bg_radius,
        'bg_method': bg_method,
        'otsu_factor': otsu_factor,
        'min_obj_size': min_obj_size,
        'min_len_um': min_len_um,
        'max_len_um': max_len_um,
        'window': window,
        'prominence': prominence,
        'tiled': tiled,
        'n_tiles': n_tiles,
        'spines_df': spines_df,
        'segments_df': segments_df,
        'image_shape': image_shape,
    }


def _analyze_image_array(img, file_name, px_per_um=4.8272, bg_radius=50,
                         min_len_um=5.0, max_len_um=100.0,
                         window=5, prominence=0.02,
                         otsu_factor=0.7, min_obj_size=500,
                         bg_method='gaussian', tile_origin=None,
                         selected_dendrites=None):
    """Run full spine density analysis on a loaded 2D image array."""

    # Preprocess
    bg = background_subtract(img, radius=bg_radius, method=bg_method)
    mask = make_dendrite_mask(
        bg, otsu_factor=otsu_factor, min_obj_size=min_obj_size
    )
    raw = img.astype(np.float64)
    p2, p98 = np.percentile(raw, (2, 98))
    img_norm = exposure.rescale_intensity(
        raw, in_range=(p2, p98), out_range=(0, 1)
    )

    # Skeletonize
    skeleton = morphology.skeletonize(mask)

    # Build graph and trace segments
    G = skeleton_to_graph(skeleton)
    min_px = min_len_um * px_per_um
    max_px = max_len_um * px_per_um
    segments = trace_segments(G, min_px, max_px)

    # Detect spines on each segment
    all_spines = []
    segment_stats = []

    for path, path_len_px in segments:
        spines = detect_spines_on_segment(img_norm, path, px_per_um,
                                           window=window,
                                           prominence=prominence)
        path_len_um = path_len_px / px_per_um
        n = len(spines)

        for s in spines:
            s['segment_len_um'] = path_len_um
            all_spines.append(s)

        segment_stats.append({
            'length_um': round(path_len_um, 2),
            'length_px': round(path_len_px, 1),
            'spine_count': n,
            'density_per_100um': round(n / path_len_um * 100, 1) if path_len_um > 0 else 0,
        })

    if tile_origin is not None:
        y0, x0 = tile_origin
        for spine in all_spines:
            spine['y'] += y0
            spine['x'] += x0
        for segment in segment_stats:
            segment['tile_y'] = y0
            segment['tile_x'] = x0

    return _summarize_analysis(
        file_name, img.shape, all_spines, segment_stats,
        px_per_um, bg_radius, otsu_factor, min_obj_size,
        min_len_um, max_len_um, window, prominence,
        bg_method=bg_method,
        selected_dendrites=selected_dendrites,
    )


def _tile_starts(size, tile_size, step):
    starts = list(range(0, max(size - tile_size + 1, 1), step))
    last = max(size - tile_size, 0)
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def collect_image_files(input_dir):
    """Collect image files, preferring TIFF over same-stem OIR duplicates."""
    input_dir = Path(input_dir)
    candidates = (list(input_dir.glob("*.tif")) +
                  list(input_dir.glob("*.tiff")) +
                  list(input_dir.glob("*.oir")))
    priority = {'.tif': 0, '.tiff': 0, '.oir': 1}
    by_stem = {}
    for path in candidates:
        key = path.stem
        current = by_stem.get(key)
        if current is None or priority[path.suffix.lower()] < priority[current.suffix.lower()]:
            by_stem[key] = path
    return sorted(by_stem.values())


def _analyze_tiled_image(img, file_name, px_per_um=4.8272, bg_radius=50,
                         min_len_um=5.0, max_len_um=100.0,
                         window=5, prominence=0.02,
                         otsu_factor=0.7, min_obj_size=500,
                         bg_method='gaussian',
                         tile_size=2048, tile_overlap=128,
                         selected_dendrites=None):
    """Analyze a large stitched image as overlapping tiles."""
    h, w = img.shape
    step = max(1, tile_size - tile_overlap)
    y_starts = _tile_starts(h, tile_size, step)
    x_starts = _tile_starts(w, tile_size, step)

    all_spines = []
    segment_stats = []
    n_tiles = 0
    for y0 in y_starts:
        for x0 in x_starts:
            tile = img[y0:min(y0 + tile_size, h), x0:min(x0 + tile_size, w)]
            if tile.size == 0 or min(tile.shape) < 128:
                continue
            result = _analyze_image_array(
                tile, file_name, px_per_um=px_per_um, bg_radius=bg_radius,
                min_len_um=min_len_um, max_len_um=max_len_um,
                window=window, prominence=prominence,
                otsu_factor=otsu_factor, min_obj_size=min_obj_size,
                bg_method=bg_method,
                tile_origin=(y0, x0),
            )
            if not result['spines_df'].empty:
                all_spines.extend(result['spines_df'].to_dict('records'))
            segment_stats.extend(result['segments_df'].to_dict('records'))
            n_tiles += 1

    return _summarize_analysis(
        file_name, img.shape, all_spines, segment_stats,
        px_per_um, bg_radius, otsu_factor, min_obj_size,
        min_len_um, max_len_um, window, prominence,
        bg_method=bg_method,
        tiled=True, n_tiles=n_tiles,
        selected_dendrites=selected_dendrites,
    )


def analyze_image(filepath, px_per_um=4.8272, bg_radius=50,
                  min_len_um=5.0, max_len_um=100.0,
                  window=5, prominence=0.02,
                  otsu_factor=0.7, min_obj_size=500,
                  bg_method='gaussian',
                  tile_size=2048, tile_overlap=128,
                  max_pixels_auto_tile=4_000_000,
                  selected_dendrites=None):
    """Run full spine density analysis on one image."""
    img = load_image(filepath)
    if tile_size and img.size > max_pixels_auto_tile:
        return _analyze_tiled_image(
            img, Path(filepath).name, px_per_um=px_per_um,
            bg_radius=bg_radius, min_len_um=min_len_um,
            max_len_um=max_len_um, window=window, prominence=prominence,
            otsu_factor=otsu_factor, min_obj_size=min_obj_size,
            bg_method=bg_method,
            tile_size=tile_size, tile_overlap=tile_overlap,
            selected_dendrites=selected_dendrites,
        )
    return _analyze_image_array(
        img, Path(filepath).name, px_per_um=px_per_um,
        bg_radius=bg_radius, min_len_um=min_len_um,
        max_len_um=max_len_um, window=window, prominence=prominence,
        otsu_factor=otsu_factor, min_obj_size=min_obj_size,
        bg_method=bg_method,
        selected_dendrites=selected_dendrites,
    )


def analyze_and_save(filepath, output_dir, px_per_um=4.8272,
                     save_plot=True, **kwargs):
    """Run analysis and save all outputs."""
    filepath = Path(filepath)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result = analyze_image(filepath, px_per_um=px_per_um, **kwargs)

    stem = filepath.stem

    # Save CSVs
    if not result['spines_df'].empty:
        result['spines_df'].to_csv(output_dir / f"{stem}_spines.csv", index=False)
    result['segments_df'].to_csv(output_dir / f"{stem}_segments.csv", index=False)

    # Save JSON summary (without DataFrames)
    summary = {k: v for k, v in result.items()
               if not isinstance(v, pd.DataFrame)}
    with open(output_dir / f"{stem}_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    # Visualization
    if save_plot:
        _visualize(filepath, result, output_dir / f"{stem}_analysis.png")

    return result


def _visualize(filepath, result, out_path):
    """Generate diagnostic figure."""
    img = load_image(filepath)
    p2, p98 = np.percentile(img.astype(float), (2, 98))
    im = exposure.rescale_intensity(img.astype(float),
                                     in_range=(p2, p98), out_range=(0, 1))

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # 1. Original with spine positions
    axes[0].imshow(im, cmap='gray')
    if not result['spines_df'].empty:
        axes[0].scatter(result['spines_df']['x'], result['spines_df']['y'],
                        c='red', s=6, alpha=0.7, edgecolors='white',
                        linewidths=0.2)
    axes[0].set_title(f"Spines: {result['total_spines']}", fontsize=12)
    axes[0].axis('off')

    # 2. Density distribution
    segs = result['segments_df']
    dens = segs[segs['spine_count'] > 0]['density_per_100um']
    if len(dens) > 0:
        axes[1].hist(dens, bins=30, color='steelblue', edgecolor='white',
                     alpha=0.8)
        axes[1].axvline(np.median(dens), color='red', linestyle='--',
                        label=f"Median: {np.median(dens):.0f}")
        axes[1].axvline(np.mean(dens), color='green', linestyle='--',
                        label=f"Mean: {np.mean(dens):.0f}")
        axes[1].legend()
    axes[1].set_xlabel('Spine density /100um')
    axes[1].set_ylabel('N segments')
    axes[1].set_title(f"Segment Density Distribution (n={len(dens)})",
                      fontsize=12)

    # 3. Summary text
    axes[2].axis('off')
    txt = (
        f"SPINE ANALYSIS RESULTS\n"
        f"{'=' * 30}\n\n"
        f"File: {result['file']}\n"
        f"Scale: {result['px_per_um']} px/um\n\n"
        f"Segments traced:  {result['n_segments']}\n"
        f"With spines:      {result['n_active_segments']}\n"
        f"Total spines:     {result['total_spines']}\n"
        f"Dendrite length:  {result['total_dendrite_um']} um\n\n"
        f"{'-' * 30}\n"
        f"Overall density:  {result['overall_density_per_100um']}/100um\n"
        f"Median segment:   {result['median_seg_density_per_100um']}/100um\n"
        f"Mean segment:     {result['mean_seg_density_per_100um']}/100um\n"
        f"Top 1 segment:    {result['top1_seg_density_per_100um']}/100um\n"
        f"Top 3 mean:       {result['top3_mean_seg_density_per_100um']}/100um\n"
        f"Top 5 mean:       {result['top5_mean_seg_density_per_100um']}/100um\n"
        f"P95 segment:      {result['p95_seg_density_per_100um']}/100um\n"
        f"Manual-like base: {result['manual_like_base_density_per_100um']}/100um\n"
        f"Selected dend.:   {result['selected_dendrite_mean_density_per_100um']}/100um\n"
    )
    axes[2].text(0.05, 0.95, txt, transform=axes[2].transAxes,
                 fontsize=11, va='top', fontfamily='monospace')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


# ── CLI ────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Dendritic Spine Density Analysis Pipeline"
    )
    parser.add_argument('--input', '-i', default=None,
                        help='Directory with .tif/.oir images (batch mode)')
    parser.add_argument('--single', '-s', default=None,
                        help='Process a single image file')
    parser.add_argument('--output', '-o', default='spine_results',
                        help='Output directory')
    parser.add_argument('--px-per-um', type=float, default=4.8272,
                        help='Pixel scale (px/um, default: 4.8272 for 60x Olympus)')
    parser.add_argument('--bg-radius', type=int, default=50,
                        help='Rolling ball radius (px, default: 50)')
    parser.add_argument('--bg-method', choices=['gaussian', 'opening'],
                        default='gaussian',
                        help='Background subtraction method (default: gaussian)')
    parser.add_argument('--otsu-factor', type=float, default=0.7,
                        help='Otsu threshold multiplier for mask (default: 0.7)')
    parser.add_argument('--min-obj-size', type=int, default=500,
                        help='Minimum mask object size in pixels (default: 500)')
    parser.add_argument('--min-len-um', type=float, default=5.0,
                        help='Min dendrite segment length (um, default: 5)')
    parser.add_argument('--max-len-um', type=float, default=100.0,
                        help='Max dendrite segment length (um, default: 100)')
    parser.add_argument('--prominence', type=float, default=0.02,
                        help='Peak prominence for spine detection (default: 0.02)')
    parser.add_argument('--tile-size', type=int, default=2048,
                        help='Tile size for large stitched images (default: 2048)')
    parser.add_argument('--tile-overlap', type=int, default=128,
                        help='Tile overlap for large stitched images (default: 128)')
    parser.add_argument('--max-pixels-auto-tile', type=int, default=4000000,
                        help='Use tiled analysis above this pixel count (default: 4000000)')
    parser.add_argument('--selected-dendrites', type=int, default=None,
                        help='Number of high-density dendrite segments to select; default auto is 2 for small images and 10 for tiled images')
    parser.add_argument('--no-plot', action='store_true',
                        help='Skip diagnostic PNG generation')
    args = parser.parse_args()

    if args.single:
        result = analyze_and_save(
            args.single, args.output, args.px_per_um,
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
              f"{result['total_dendrite_um']:.0f} um dendrite, "
              f"{result['overall_density_per_100um']:.1f}/100um")
    elif args.input:
        input_dir = Path(args.input)
        files = collect_image_files(input_dir)
        if not files:
            sys.exit(f"No .tif/.oir files found in {args.input}")

        print(f"Processing {len(files)} files...")
        all_summaries = []
        for f in files:
            print(f"  {f.name}...", end=' ', flush=True)
            r = analyze_and_save(f, args.output, args.px_per_um,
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
            all_summaries.append({k: v for k, v in r.items()
                                  if not isinstance(v, pd.DataFrame)})
            print(f"{r['total_spines']} spines, "
                  f"{r['overall_density_per_100um']:.1f}/100um")

        # Batch summary
        with open(Path(args.output) / "batch_summary.json", 'w') as f:
            json.dump(all_summaries, f, indent=2)

        df = pd.DataFrame(all_summaries)
        print(f"\n{'─' * 60}")
        print(f"BATCH SUMMARY ({len(files)} images)")
        print(f"{'─' * 60}")
        print(f"Total spines:       {df['total_spines'].sum()}")
        print(f"Total dendrite:     {df['total_dendrite_um'].sum():.0f} um")
        print(f"Mean density:       {df['overall_density_per_100um'].mean():.1f}/100um")
        print(f"Mean Top-1 density: {df['top1_seg_density_per_100um'].mean():.1f}/100um")
        print(f"Mean Top-3 density: {df['top3_mean_seg_density_per_100um'].mean():.1f}/100um")
        print(f"Mean P95 density:   {df['p95_seg_density_per_100um'].mean():.1f}/100um")
        print(f"\nAll results: {args.output}/")
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
