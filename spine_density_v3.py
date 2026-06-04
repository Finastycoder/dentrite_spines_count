"""
Spine density v3 — skeleton-guided spine detection.
Matches manual counting methodology:
1. Find dendrite skeleton
2. Detect spines as intensity peaks near the skeleton
3. Measure length of spine-bearing skeleton only
"""

import numpy as np
from pathlib import Path
from skimage import io, filters, feature, morphology, measure, exposure, segmentation
from skimage.transform import resize
from scipy import ndimage as ndi
from skan import Skeleton, summarize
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
    if img.ndim > 2:
        img = img.squeeze()
    return img


def prepare_image(img, bg_radius=50):
    """Background subtraction + normalization."""
    f = img.astype(np.float64)
    selem = morphology.disk(bg_radius)
    opened = ndi.grey_opening(f, footprint=selem)
    bg = f - opened
    bg = (bg - bg.min()) / (bg.max() - bg.min() + 1e-10)
    return bg


def make_dendrite_mask(bg):
    """Binary mask of stained structures."""
    t = filters.threshold_otsu(bg)
    m = bg > t * 0.7
    m = morphology.remove_small_objects(m, min_size=500)
    m = morphology.remove_small_holes(m, area_threshold=200)
    m = morphology.binary_closing(m, morphology.disk(2))
    return m


def skeletonize_mask(mask, prune_um=5.0):
    """Skeletonize and prune short branches."""
    sk = morphology.skeletonize(mask)

    # Prune via skan
    try:
        s = Skeleton(sk)
        lengths = s.path_lengths()
        prune_px = prune_um * PX_PER_UM  # ~24 px for 5 um
        short = [i for i, pl in enumerate(lengths) if pl < prune_px]
        if short and len(short) < len(lengths):
            pruned = s.prune_paths(short)
            s2 = Skeleton(pruned)
            ps = summarize(s2)
            skeleton_um = ps['branch-distance'].sum() / PX_PER_UM
            return pruned, skeleton_um, s2, ps
        else:
            ps = summarize(s)
            skeleton_um = ps['branch-distance'].sum() / PX_PER_UM
            return sk, skeleton_um, s, ps
    except Exception:
        skeleton_um = sk.sum() / PX_PER_UM
        return sk, skeleton_um, None, None


def detect_spines_near_skeleton(img, bg, mask, skeleton, min_signal=0.12,
                                 min_distance=3):
    """
    Detect spines as local intensity peaks that are close to the skeleton.
    This mimics manual counting: look along dendrites for bright bumps.

    Strategy:
    1. Create a narrow band around the skeleton
    2. Find local intensity maxima within that band
    3. Validate by checking they're brighter than local background
    """
    f = img.astype(np.float64)
    p2, p98 = np.percentile(f, (2, 98))
    fn = exposure.rescale_intensity(f, in_range=(p2, p98), out_range=(0, 1))

    # Narrow band around skeleton (3 px each side = ~0.6 um)
    skeleton_band = morphology.binary_dilation(skeleton, morphology.disk(3))

    # Also mask by dendrite edge proximity
    boundary = segmentation.find_boundaries(mask, mode='inner')
    boundary_band = morphology.binary_dilation(boundary, morphology.disk(5))

    # Combine: skeleton band AND boundary-adjacent
    search_zone = skeleton_band & boundary_band

    # Enhance punctate structures with DoG
    smooth = ndi.gaussian_filter(fn, sigma=1.0)
    bg_smooth = ndi.gaussian_filter(fn, sigma=4.0)
    dog = smooth - bg_smooth
    dog = np.clip(dog, 0, None)
    if dog.max() > 0:
        dog = dog / dog.max()

    # Mask dog to search zone
    dog_masked = dog * search_zone.astype(float)

    # Find local maxima in the search zone
    coords = feature.peak_local_max(
        dog_masked,
        min_distance=min_distance,
        threshold_abs=min_signal,
        exclude_border=2,
        num_peaks=10000,
    )

    if len(coords) == 0:
        return []

    # Validate: spine should be a local intensity peak in the original image too
    spines = []
    for y, x in coords:
        yi, xi = int(y), int(x)
        if yi < 2 or yi >= fn.shape[0] - 2 or xi < 2 or xi >= fn.shape[1] - 2:
            continue

        # Local contrast check
        patch = fn[yi - 2:yi + 3, xi - 2:xi + 3]
        center = fn[yi, xi]
        patch_flat = patch.flatten()
        median = np.median(patch_flat)

        if center < median * 1.02:  # must be at least 2% brighter than local median
            continue

        # Check distance to nearest skeleton point
        # (already done by the mask, but double-check)
        if not skeleton_band[yi, xi]:
            continue

        spines.append({
            'y': float(y),
            'x': float(x),
            'peak_dog': float(dog_masked[yi, xi]),
            'local_contrast': float(center / (median + 1e-10)),
        })

    return spines


def assign_spines_to_skeleton(spines, skeleton, skan_skeleton=None,
                               ps_data=None, max_dist_px=8):
    """
    Assign each spine to the nearest skeleton point.
    Then compute the length of skeleton that has spines assigned.
    """
    if not spines or skeleton.sum() == 0:
        return 0.0, 0.0, [], np.zeros_like(skeleton, dtype=bool)

    # Get skeleton point coordinates
    sk_ys, sk_xs = np.where(skeleton)
    sk_points = np.column_stack([sk_ys, sk_xs])

    spine_ys = np.array([s['y'] for s in spines])
    spine_xs = np.array([s['x'] for s in spines])

    # For each spine, find nearest skeleton point
    spine_bearing_sk = np.zeros(len(sk_points), dtype=bool)
    assigned_count = 0

    for sy, sx in zip(spine_ys, spine_xs):
        dists = np.sqrt((sk_ys - sy) ** 2 + (sk_xs - sx) ** 2)
        nearest_idx = np.argmin(dists)
        if dists[nearest_idx] <= max_dist_px:
            spine_bearing_sk[nearest_idx] = True
            assigned_count += 1

    # Mark spine-bearing skeleton pixels
    spine_sk_mask = np.zeros_like(skeleton, dtype=bool)
    for i, (sy, sx) in enumerate(sk_points):
        if spine_bearing_sk[i]:
            spine_sk_mask[sy, sx] = True

    # Dilate to create connected segments
    connected = morphology.binary_dilation(spine_sk_mask, morphology.disk(2))
    # Intersect with original skeleton
    effective_sk = connected & skeleton

    # Measure effective length
    try:
        eff_skel = Skeleton(effective_sk)
        eff_summary = summarize(eff_skel)
        effective_len_px = eff_summary['branch-distance'].sum()
    except Exception:
        effective_len_px = effective_sk.sum()

    effective_len_um = effective_len_px / PX_PER_UM

    return effective_len_um, assigned_count, spine_sk_mask, effective_sk


def process_file(tiff_path, output_dir, params=None):
    if params is None:
        params = {
            'bg_radius': 50,
            'prune_um': 5.0,
            'min_signal': 0.12,
            'min_distance': 3,
            'max_dist_px': 8,
        }

    tiff_path = Path(tiff_path)
    print(f"\n{'='*60}")
    print(f"Processing: {tiff_path.name}")
    print(f"{'='*60}")

    # Load
    img = load_tiff(tiff_path)
    bg = prepare_image(img, params['bg_radius'])
    mask = make_dendrite_mask(bg)
    mask_pct = 100 * mask.sum() / mask.size
    print(f"  Mask: {mask_pct:.1f}%")

    # Skeleton
    skeleton, sk_total_um, sk_obj, ps = skeletonize_mask(
        mask, prune_um=params['prune_um'])
    print(f"  Total skeleton: {sk_total_um:.0f} um")

    # Detect spines near skeleton
    spines = detect_spines_near_skeleton(
        img, bg, mask, skeleton,
        min_signal=params['min_signal'],
        min_distance=params['min_distance'],
    )
    n_spines = len(spines)
    print(f"  Spines detected: {n_spines}")

    # Assign spines to skeleton and compute effective length
    eff_len_um, assigned, spine_sk, eff_sk = assign_spines_to_skeleton(
        spines, skeleton, sk_obj, ps,
        max_dist_px=params['max_dist_px'],
    )
    print(f"  Assigned: {assigned}/{n_spines}")
    print(f"  Effective dendrite length: {eff_len_um:.1f} um")

    # Density
    density = (n_spines / eff_len_um * 100) if eff_len_um > 0 else 0
    print(f"  SPINE DENSITY: {density:.1f} /100um")

    # Save
    if spines:
        df = pd.DataFrame(spines)
        df.insert(0, 'id', range(1, len(df) + 1))
        df.to_csv(output_dir / f"{tiff_path.stem}_spines.csv", index=False)

    # Visualize
    visualize(img, mask, skeleton, spine_sk, eff_sk, spines,
              sk_total_um, eff_len_um, density,
              output_dir / f"{tiff_path.stem}_density.png")

    return {
        'file': tiff_path.name,
        'spine_count': n_spines,
        'total_skeleton_um': round(sk_total_um, 1),
        'effective_sk_um': round(eff_len_um, 1),
        'density_per_100um': round(density, 1),
        'mask_pct': round(mask_pct, 1),
    }


def visualize(img, mask, skeleton, spine_sk, eff_sk, spines,
              sk_total, eff_len, density, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    p2, p98 = np.percentile(img, (2, 98))
    im = exposure.rescale_intensity(img, in_range=(p2, p98), out_range=(0, 1))

    # 1. Skeleton + spine-bearing segments
    axes[0, 0].imshow(im, cmap='gray')
    # Show total skeleton in blue
    axes[0, 0].imshow(np.dstack([np.zeros_like(skeleton),
                                  np.zeros_like(skeleton),
                                  skeleton.astype(float)]), alpha=0.3)
    # Show effective skeleton in red
    axes[0, 0].imshow(np.dstack([eff_sk.astype(float),
                                  np.zeros_like(eff_sk),
                                  np.zeros_like(eff_sk)]), alpha=0.5)
    axes[0, 0].set_title(f"Blue=total skel ({sk_total:.0f}um)\nRed=spine-bearing ({eff_len:.0f}um)",
                         fontsize=10)
    axes[0, 0].axis('off')

    # 2. Spine points on image
    axes[0, 1].imshow(im, cmap='gray')
    if spines:
        ys = [s['y'] for s in spines]
        xs = [s['x'] for s in spines]
        axes[0, 1].scatter(xs, ys, c='red', s=12, alpha=0.8,
                           edgecolors='white', linewidths=0.3)
    axes[0, 1].set_title(f"Spines: {len(spines)}, Density: {density:.1f}/100um",
                         fontsize=10)
    axes[0, 1].axis('off')

    # 3. Zoom
    if spines:
        ys = [s['y'] for s in spines]
        xs = [s['x'] for s in spines]
        cy, cx = int(np.median(ys)), int(np.median(xs))
    else:
        cy, cx = 512, 512
    r = 120
    y1, y2 = max(0, cy - r), min(1024, cy + r)
    x1, x2 = max(0, cx - r), min(1024, cx + r)
    axes[1, 0].imshow(im[y1:y2, x1:x2], cmap='gray',
                       extent=[x1, x2, y2, y1])
    for s in spines:
        sy, sx = s['y'], s['x']
        if y1 <= sy <= y2 and x1 <= sx <= x2:
            axes[1, 0].plot(sx, sy, 'ro', markersize=4, alpha=0.8)
    axes[1, 0].set_title(f"Zoom ({y1}:{y2}, {x1}:{x2})", fontsize=10)
    axes[1, 0].axis('off')

    # 4. Summary
    axes[1, 1].axis('off')
    txt = (
        f"SPINE DENSITY v3\n"
        f"{'='*35}\n\n"
        f"Spines:           {len(spines):>6}\n"
        f"Total skeleton:   {sk_total:>6.0f} um\n"
        f"Effective length: {eff_len:>6.1f} um\n"
        f"Pixel scale:      {PX_PER_UM:>6.4f} px/um\n\n"
        f"{'='*35}\n"
        f"DENSITY: {density:.1f}/100um\n"
        f"{'='*35}\n\n"
        f"Method: skeleton-guided\n"
        f"  DoG + local maxima\n"
        f"  near skeleton + boundary\n"
        f"  min_signal={params.get('min_signal',0.12)}\n"
        f"  min_dist={params.get('min_distance',3)}\n"
    )
    axes[1, 1].text(0.1, 0.95, txt, transform=axes[1, 1].transAxes,
                    fontsize=11, va='top', fontfamily='monospace')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")


# Global params for visualization access
params = {}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", default="tiff_output")
    parser.add_argument("--output", "-o", default="spine_density_v3")
    parser.add_argument("--single", "-s", default=None)
    parser.add_argument("--min-signal", type=float, default=0.12)
    parser.add_argument("--min-distance", type=int, default=3)
    parser.add_argument("--max-dist", type=int, default=8)
    args = parser.parse_args()

    params = {
        'bg_radius': 50,
        'prune_um': 5.0,
        'min_signal': args.min_signal,
        'min_distance': args.min_distance,
        'max_dist_px': args.max_dist,
    }

    if args.single:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        r = process_file(args.single, output_dir, params)
        print(f"\nResult: {r['spine_count']} spines, "
              f"eff_len={r['effective_sk_um']:.1f}um, "
              f"density={r['density_per_100um']:.1f}/100um")
    else:
        import statistics
        input_dir = Path(args.input)
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(input_dir.glob("*.tif"))
        print(f"Processing {len(files)} files...\n")

        results = []
        for f in files:
            r = process_file(f, output_dir, params)
            results.append(r)

        # Summary
        with open(output_dir / "summary.json", 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\n{'='*80}")
        print(f"{'File':<40} {'Spines':>6} {'TotSk':>8} {'EffSk':>8} {'/100um':>8}")
        print("-" * 80)
        for r in results:
            print(f"{r['file']:<40} {r['spine_count']:>6} "
                  f"{r['total_skeleton_um']:>8.0f} {r['effective_sk_um']:>8.0f} "
                  f"{r['density_per_100um']:>8.1f}")

        # By region
        print(f"\nBY REGION:")
        for region in ['CA1', 'CA3', 'DG']:
            rd = [r for r in results if region in r['file']]
            if rd:
                n = len(rd)
                dens = [r['density_per_100um'] for r in rd]
                print(f"  {region}: n={n}, density={statistics.mean(dens):.1f} "
                      f"+/- {statistics.stdev(dens)/np.sqrt(n):.1f}/100um (SEM)")
