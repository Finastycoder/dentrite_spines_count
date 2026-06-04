"""
Spine density — final version.
Mimics manual counting: trace along each dendrite skeleton segment
and count intensity peaks as spines.

Pipeline:
1. Skeleton + prune → get dendrite centerlines
2. Break skeleton into linear segments (concatenate degree-2 paths)
3. For each segment >= min_length: sample intensity profile perpendicularly
4. Detect spine heads as local intensity peaks along the segment
5. Report: spines per segment, density per 100um
"""

import numpy as np
from pathlib import Path
from skimage import io, filters, morphology, exposure, segmentation
from scipy import ndimage as ndi
from skan import Skeleton, summarize
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import json
import warnings
warnings.filterwarnings('ignore')

PX_PER_UM = 4.8272
UM_PER_PX = 1.0 / PX_PER_UM


def load_tiff(fp):
    img = io.imread(str(fp))
    return img.squeeze() if img.ndim > 2 else img


def prep_image(img):
    f = img.astype(np.float64)
    se = morphology.disk(50)
    bg = f - ndi.grey_opening(f, footprint=se)
    return (bg - bg.min()) / (bg.max() - bg.min() + 1e-10)


def make_mask(bg):
    t = filters.threshold_otsu(bg)
    m = bg > t * 0.7
    m = morphology.remove_small_objects(m, min_size=500)
    m = morphology.binary_closing(m, morphology.disk(2))
    return m


def get_skeleton_graph(skeleton):
    """
    Convert skeleton to a NetworkX graph for path analysis.
    Each skeleton pixel is a node; edges connect adjacent pixels.
    """
    # Get all skeleton pixel coordinates
    ys, xs = np.where(skeleton)
    coords = set(zip(ys, xs))

    G = nx.Graph()
    for y, x in coords:
        G.add_node((y, x))
        # Check 8-connected neighbors
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dy == 0 and dx == 0:
                    continue
                ny, nx_ = y + dy, x + dx
                if (ny, nx_) in coords:
                    # Diagonal edges have length sqrt(2), orthogonal = 1
                    w = np.sqrt(dy**2 + dx**2)
                    G.add_edge((y, x), (ny, nx_), weight=w)

    return G, coords


def trace_dendrite_segments(G, min_length_um=5.0, max_length_um=100.0):
    """
    Trace linear dendrite segments through the skeleton graph.

    A 'segment' is a path that:
    - Starts at an endpoint (degree=1) or junction (degree>=3)
    - Follows degree-2 nodes
    - Ends at another endpoint or junction
    - Is between min_length_um and max_length_um

    Returns list of paths, each being a list of (y, x) coordinates.
    """
    min_len_px = min_length_um * PX_PER_UM  # ~24 px for 5 um
    max_len_px = max_length_um * PX_PER_UM

    # Find junction points (degree != 2)
    junctions = {n for n in G.nodes() if G.degree(n) != 2}

    segments = []
    visited_edges = set()

    # Start from each endpoint/junction, follow until next junction
    for start_node in junctions:
        for neighbor in G.neighbors(start_node):
            edge = (start_node, neighbor)
            if edge in visited_edges:
                continue

            # Trace a path
            path = [start_node]
            current = start_node
            nxt = neighbor

            while True:
                path.append(nxt)
                edge = (current, nxt)
                visited_edges.add(edge)
                visited_edges.add((nxt, current))

                if nxt in junctions and len(path) > 1:
                    break  # reached next junction

                # Get next node (excluding the one we came from)
                neighbors = [n for n in G.neighbors(nxt) if n != current]
                if len(neighbors) == 0:
                    break
                current = nxt
                nxt = neighbors[0]  # follows degree-2 path

            # Compute path length
            path_len = 0.0
            for i in range(len(path) - 1):
                dy = path[i+1][0] - path[i][0]
                dx = path[i+1][1] - path[i][1]
                path_len += np.sqrt(dy**2 + dx**2)

            if min_len_px <= path_len <= max_len_px:
                segments.append((path, path_len))

    return segments


def detect_spines_on_segment(img, path_coords, window=5, prominence=0.02):
    """
    Detect spines along a dendrite segment by sampling intensity perpendicular
    to the path and finding local maxima.

    Parameters
    ----------
    img : np.ndarray (2D, normalized 0-1)
    path_coords : list of (y, x) tuples
    window : int, half-width of perpendicular sampling
    prominence : float, minimum peak prominence for spine detection

    Returns
    -------
    spine_positions : list of (y, x) along the path
    """
    if len(path_coords) < 3:
        return []

    f = img.astype(np.float64)
    p2, p98 = np.percentile(f, (2, 98))
    fn = exposure.rescale_intensity(f, in_range=(p2, p98), out_range=(0, 1))

    h, w = fn.shape

    # Compute intensity profile along the path
    profile = []
    profile_coords = []
    for i, (y, x) in enumerate(path_coords):
        y, x = int(y), int(x)
        if y < window or y >= h - window or x < window or x >= w - window:
            profile.append(0)
            profile_coords.append((y, x))
            continue

        # Determine local direction (tangent)
        if i == 0:
            dy = path_coords[1][0] - path_coords[0][0]
            dx = path_coords[1][1] - path_coords[0][1]
        elif i == len(path_coords) - 1:
            dy = path_coords[-1][0] - path_coords[-2][0]
            dx = path_coords[-1][1] - path_coords[-2][1]
        else:
            dy = path_coords[i+1][0] - path_coords[i-1][0]
            dx = path_coords[i+1][1] - path_coords[i-1][1]

        # Normal vector (perpendicular to dendrite direction)
        norm = np.sqrt(dy**2 + dx**2)
        if norm < 1e-6:
            profile.append(0)
            profile_coords.append((y, x))
            continue

        ny, nx = -dx / norm, dy / norm

        # Sample intensity perpendicular to the dendrite
        samples = []
        for s in range(-window, window + 1):
            sy = int(y + ny * s)
            sx = int(x + nx * s)
            if 0 <= sy < h and 0 <= sx < w:
                samples.append(fn[sy, sx])

        if samples:
            # Spine detection signal: max perpendicular intensity near the dendrite edge
            # (spines protrude from the shaft, so they appear as intensity bumps
            #  slightly off the centerline)
            center_val = fn[y, x]
            max_val = max(samples)
            # Signal: how much brighter the brightest nearby point is vs center
            signal = max_val - center_val
            profile.append(max(0, signal))
        else:
            profile.append(0)
        profile_coords.append((y, x))

    profile = np.array(profile)

    # Smooth the profile to reduce noise
    from scipy.ndimage import gaussian_filter1d
    profile_smooth = gaussian_filter1d(profile.astype(float), sigma=2.0)

    # Find peaks
    from scipy.signal import find_peaks
    peaks, properties = find_peaks(profile_smooth,
                                    prominence=prominence,
                                    distance=3)  # min 3 px between spines

    spines = []
    for p in peaks:
        if p < len(profile_coords):
            spines.append({
                'y': float(profile_coords[p][0]),
                'x': float(profile_coords[p][1]),
                'signal': float(profile_smooth[p]),
            })

    return spines


def process_file(tiff_path, output_dir):
    tiff_path = Path(tiff_path)
    print(f"\n{'='*60}")
    print(f"Processing: {tiff_path.name}")
    print(f"{'='*60}")

    img = load_tiff(tiff_path)
    bg = prep_image(img)
    mask = make_mask(bg)
    skeleton = morphology.skeletonize(mask)

    # Build skeleton graph and trace segments
    print("  Building skeleton graph...")
    G, _ = get_skeleton_graph(skeleton)

    print("  Tracing dendrite segments...")
    segments = trace_dendrite_segments(G, min_length_um=5.0, max_length_um=100.0)
    print(f"  Found {len(segments)} segments (5-100 um)")

    # Detect spines on each segment
    all_spines = []
    segment_stats = []
    total_spines = 0

    # Normalize image for spine detection
    fn = img.astype(np.float64)
    p2, p98 = np.percentile(fn, (2, 98))
    fn_disp = exposure.rescale_intensity(fn, in_range=(p2, p98), out_range=(0, 1))

    for path, path_len_px in segments:
        spines = detect_spines_on_segment(fn_disp, path)
        path_len_um = path_len_px / PX_PER_UM
        n = len(spines)
        total_spines += n

        for s in spines:
            s['segment_len_um'] = path_len_um
            all_spines.append(s)

        segment_stats.append({
            'length_um': round(path_len_um, 2),
            'length_px': round(path_len_px, 1),
            'spine_count': n,
            'density_per_100um': round(n / path_len_um * 100, 1) if path_len_um > 0 else 0,
        })

    # Overall spine density: total spines / total segment length
    total_len_um = sum(s['length_um'] for s in segment_stats)
    overall_density = total_spines / total_len_um * 100 if total_len_um > 0 else 0

    # Median segment density (closer to what manual counting does)
    seg_densities = [s['density_per_100um'] for s in segment_stats if s['spine_count'] > 0]
    median_seg_density = np.median(seg_densities) if seg_densities else 0
    mean_seg_density = np.mean(seg_densities) if seg_densities else 0

    n_active = len(seg_densities)
    print(f"  Segments: {len(segments)} total, {n_active} with spines")
    print(f"  Total spines: {total_spines}")
    print(f"  Total dendrite length: {total_len_um:.1f} um")
    print(f"  Overall density: {overall_density:.1f}/100um")
    print(f"  Median segment density: {median_seg_density:.1f}/100um")

    # Save
    if all_spines:
        pd.DataFrame(all_spines).to_csv(
            output_dir / f"{tiff_path.stem}_spines.csv", index=False)
    pd.DataFrame(segment_stats).to_csv(
        output_dir / f"{tiff_path.stem}_segments.csv", index=False)

    # Visualize
    visualize(img, skeleton, segments, all_spines, segment_stats,
              total_spines, total_len_um, overall_density,
              output_dir / f"{tiff_path.stem}_final.png")

    return {
        'file': tiff_path.name,
        'n_segments': len(segments),
        'n_active_segments': n_active,
        'total_spines': total_spines,
        'total_dendrite_um': round(total_len_um, 1),
        'overall_density_per_100um': round(overall_density, 1),
        'median_seg_density_per_100um': round(median_seg_density, 1),
        'mean_seg_density_per_100um': round(mean_seg_density, 1),
    }


def visualize(img, skeleton, segments, all_spines, seg_stats,
              total_spines, total_len, overall_density, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    p2, p98 = np.percentile(img, (2, 98))
    im = exposure.rescale_intensity(img, in_range=(p2, p98), out_range=(0, 1))

    # 1. Traced segments on skeleton
    axes[0, 0].imshow(im, cmap='gray')
    colors = plt.cm.tab20(np.linspace(0, 1, min(len(segments), 20)))
    for i, (path, _) in enumerate(segments[:20]):
        ys = [p[0] for p in path]
        xs = [p[1] for p in path]
        axes[0, 0].plot(xs, ys, color=colors[i % 20], linewidth=1.5, alpha=0.8)
    axes[0, 0].set_title(f"Traced Segments: {len(segments)} (showing 20)", fontsize=10)
    axes[0, 0].axis('off')

    # 2. Spines overlaid on image
    axes[0, 1].imshow(im, cmap='gray')
    if all_spines:
        ys = [s['y'] for s in all_spines]
        xs = [s['x'] for s in all_spines]
        axes[0, 1].scatter(xs, ys, c='red', s=8, alpha=0.7,
                           edgecolors='white', linewidths=0.2)
    axes[0, 1].set_title(f"Spines: {total_spines}, Density: {overall_density:.0f}/100um",
                         fontsize=10)
    axes[0, 1].axis('off')

    # 3. Segment density distribution
    if seg_stats:
        dens = [s['density_per_100um'] for s in seg_stats if s['spine_count'] > 0]
        axes[1, 0].hist(dens, bins=30, color='steelblue', edgecolor='white', alpha=0.8)
        axes[1, 0].axvline(np.median(dens), color='red', linestyle='--',
                           label=f'Median={np.median(dens):.0f}')
        axes[1, 0].axvline(np.mean(dens), color='green', linestyle='--',
                           label=f'Mean={np.mean(dens):.0f}')
        axes[1, 0].set_xlabel('Spine density /100um')
        axes[1, 0].set_ylabel('N segments')
        axes[1, 0].legend()
        axes[1, 0].set_title(f"Segment Density Distribution (n={len(dens)})", fontsize=10)

    # 4. Summary
    axes[1, 1].axis('off')
    txt = (
        "SPINE DENSITY ANALYSIS\n"
        f"{'='*35}\n\n"
        f"Segments traced:  {len(segments):>6}\n"
        f"Active segments:  {len(seg_stats):>6}\n"
        f"Total spines:     {total_spines:>6}\n"
        f"Dendrite length:  {total_len:>6.0f} um\n"
        f"Pixel scale:      {PX_PER_UM:>6.4f} px/um\n\n"
        f"{'─'*35}\n"
        f"OVERALL DENSITY:  {overall_density:.1f}/100um\n"
    )
    if seg_stats:
        dens = [s['density_per_100um'] for s in seg_stats if s['spine_count'] > 0]
        if dens:
            txt += (
                f"MEDIAN SEG DENS:  {np.median(dens):.1f}/100um\n"
                f"MEAN SEG DENS:    {np.mean(dens):.1f}/100um\n"
            )
    txt += (
        f"{'─'*35}\n\n"
        f"Method: Skeleton graph →\n"
        f"  trace linear segments →\n"
        f"  perpendicular intensity\n"
        f"  scan → peak detection\n"
    )
    axes[1, 1].text(0.1, 0.95, txt, transform=axes[1, 1].transAxes,
                    fontsize=11, va='top', fontfamily='monospace')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", default="tiff_output")
    parser.add_argument("--output", "-o", default="spine_final_results")
    parser.add_argument("--single", "-s", default=None)
    parser.add_argument("--min-len", type=float, default=5.0,
                        help="Min dendrite segment length (um)")
    parser.add_argument("--max-len", type=float, default=100.0,
                        help="Max dendrite segment length (um)")
    args = parser.parse_args()

    if args.single:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        r = process_file(args.single, output_dir)
        print(f"\nFinal: {r['total_spines']} spines, "
              f"overall={r['overall_density_per_100um']:.1f}/100um, "
              f"median_seg={r['median_seg_density_per_100um']:.1f}/100um")
    else:
        import statistics
        input_dir = Path(args.input)
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(input_dir.glob("*.tif"))
        print(f"Processing {len(files)} files...")

        results = []
        for f in files:
            r = process_file(f, output_dir)
            results.append(r)

        with open(output_dir / "summary.json", 'w') as f:
            json.dump(results, f, indent=2)

        # Report
        print(f"\n{'='*85}")
        print(f"{'File':<38} {'Seg':>5} {'Act':>5} {'Spines':>7} {'Len_um':>8} {'Dens':>7}")
        print("-" * 85)
        for r in results:
            print(f"{r['file']:<38} {r['n_segments']:>5} {r['n_active_segments']:>5} "
                  f"{r['total_spines']:>7} {r['total_dendrite_um']:>8.0f} "
                  f"{r['overall_density_per_100um']:>7.0f}")

        for region in ['CA1', 'CA3', 'DG']:
            rd = [r for r in results if region in r['file']]
            if rd:
                n = len(rd)
                dens = [r['overall_density_per_100um'] for r in rd]
                print(f"\n{region}: n={n}, overall_dens={statistics.mean(dens):.0f} "
                      f"+/- {statistics.stdev(dens)/np.sqrt(n):.0f}/100um (SEM)")
