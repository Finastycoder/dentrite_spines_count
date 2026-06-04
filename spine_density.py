"""
Dendritic spine density calculator for Golgi-stained confocal images.

Measures:
1. Spine count (edge protrusion + local maxima detection)
2. Dendrite total length (skeletonized dendrite mask)
3. Spine density (spines per μm of dendrite)

Pixel size: 4.8272 px/μm (60x objective confocal)
"""

import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage import io, filters, feature, morphology, measure, exposure, segmentation
from scipy import ndimage as ndi
from skan import Skeleton, summarize  # for skeleton analysis
import pandas as pd
import json
import warnings
warnings.filterwarnings('ignore')

# ---- Physical scale ----
PX_PER_UM = 4.8272
UM_PER_PX = 1.0 / PX_PER_UM  # ≈ 0.2072 μm/px


def load_tiff(filepath):
    img = io.imread(str(filepath))
    if img.ndim > 2:
        img = img.squeeze()
    return img


def rolling_ball_bg_subtract(img, radius=50):
    img_float = img.astype(np.float64)
    selem = morphology.disk(radius)
    opened = ndi.grey_opening(img_float, footprint=selem)
    bg_subtracted = img_float - opened
    bg_subtracted = (bg_subtracted - bg_subtracted.min()) / \
                    (bg_subtracted.max() - bg_subtracted.min() + 1e-10)
    return bg_subtracted


def segment_dendrite_mask(img, bg_sub=None):
    if bg_sub is None:
        img_float = img.astype(np.float64)
        p2, p98 = np.percentile(img_float, (2, 98))
        img_norm = exposure.rescale_intensity(img_float, in_range=(p2, p98),
                                               out_range=(0, 1))
    else:
        img_norm = bg_sub
    thresh = filters.threshold_otsu(img_norm)
    mask = img_norm > thresh * 0.7
    mask = morphology.remove_small_objects(mask, min_size=500)
    mask = morphology.remove_small_holes(mask, area_threshold=200)
    mask = morphology.binary_closing(mask, morphology.disk(3))
    return mask


def measure_dendrite_length(mask, prune_um=10.0, avg_width_um=2.0):
    """
    Estimate dendrite length using two methods and return both.

    Method 1 (skeleton): Skeletonize + prune short paths + measure.
    Method 2 (areal): mask_area / avg_dendrite_width.

    Returns
    -------
    skeleton_um : float
        Length from pruned skeleton (μm)
    areal_um : float
        Length from area / width (μm)
    skeleton : np.ndarray
        Binary skeleton image
    skel_px_count : int
        Raw skeleton pixel count
    """
    # Skeletonize
    skeleton = morphology.skeletonize(mask)
    raw_px_count = skeleton.sum()

    # Method 1: Pruned skeleton via skan
    skeleton_um = 0.0
    n_paths = 0
    n_endpoints = 0
    try:
        skel = Skeleton(skeleton)
        lengths = skel.path_lengths()

        # Prune paths shorter than prune_um
        prune_px = prune_um * PX_PER_UM
        short_paths = [i for i, pl in enumerate(lengths) if pl < prune_px]

        if len(short_paths) > 0 and len(short_paths) < len(lengths):
            pruned_skel = skel.prune_paths(short_paths)
            # Re-summarize on pruned skeleton
            psummary = summarize(pruned_skel)
            skeleton_px = psummary['branch-distance'].sum()
            n_paths = pruned_skel.n_paths
            n_endpoints = len([d for d in pruned_skel.degrees if d == 1])
        else:
            # No pruning needed or all paths pruned
            summary_df = summarize(skel)
            skeleton_px = summary_df['branch-distance'].sum()
            n_paths = skel.n_paths
            n_endpoints = len([d for d in skel.degrees if d == 1])

        skeleton_um = skeleton_px / PX_PER_UM

    except Exception:
        # Fallback: use raw pixel count
        skeleton_um = raw_px_count / PX_PER_UM

    # Method 2: Area-based estimate
    # Dendrite area / average dendrite width = estimated total length
    mask_area_um2 = mask.sum() / (PX_PER_UM ** 2)
    areal_um = mask_area_um2 / avg_width_um

    return skeleton_um, areal_um, skeleton, raw_px_count, n_paths, n_endpoints


def detect_spines_from_edges(img, mask, min_protrusion=3, max_protrusion=30):
    if mask.sum() == 0:
        return []
    img_float = img.astype(np.float64)
    p2, p98 = np.percentile(img_float, (2, 98))
    img_norm = exposure.rescale_intensity(img_float, in_range=(p2, p98),
                                           out_range=(0, 1))
    dilated = morphology.binary_dilation(mask, morphology.disk(3))
    eroded = morphology.binary_erosion(mask, morphology.disk(2))
    protrusion_zone = dilated.astype(int) - eroded.astype(int)
    protrusion_zone = np.clip(protrusion_zone, 0, 1).astype(bool)
    spine_mask = protrusion_zone & (img_norm > np.percentile(img_norm[mask], 60))
    labels = measure.label(spine_mask)
    regions = measure.regionprops(labels, intensity_image=img_float)
    spines = []
    for region in regions:
        if region.area < min_protrusion or region.area > max_protrusion:
            continue
        if region.eccentricity > 0.85:
            continue
        spines.append({
            'y': region.centroid[0],
            'x': region.centroid[1],
            'area': region.area,
            'diameter': region.equivalent_diameter_area,
            'eccentricity': region.eccentricity,
        })
    return spines


def detect_spines_local_maxima(img, mask, min_distance=6, noise_level=80):
    if mask.sum() == 0:
        return []
    img_float = img.astype(np.float64)
    p2, p98 = np.percentile(img_float, (2, 98))
    img_norm = exposure.rescale_intensity(img_float, in_range=(p2, p98),
                                           out_range=(0, 1))
    boundary = segmentation.find_boundaries(mask, mode='inner')
    boundary_zone = morphology.binary_dilation(boundary, morphology.disk(4))
    selem = morphology.disk(5)
    img_smooth = ndi.gaussian_filter(img_norm, sigma=1.0)
    local_bg = ndi.grey_opening(img_smooth, footprint=selem)
    spots = img_smooth - local_bg
    spots = np.clip(spots, 0, None)
    spots = spots / (spots.max() + 1e-10)
    spots_masked = spots * boundary_zone.astype(float)
    threshold_abs = noise_level / 255.0
    coords = feature.peak_local_max(
        spots_masked, min_distance=min_distance,
        threshold_abs=threshold_abs, exclude_border=2, num_peaks=5000,
    )
    if len(coords) == 0:
        return []
    spines = []
    for y, x in coords:
        y, x = int(y), int(x)
        if not boundary_zone[y, x]:
            continue
        half = 3
        if y - half < 0 or y + half >= 1024 or x - half < 0 or x + half >= 1024:
            continue
        patch = img_norm[y - half:y + half + 1, x - half:x + half + 1]
        center_val = img_norm[y, x]
        ring_vals = patch.flatten()
        dimmer = ring_vals[ring_vals < center_val]
        if len(dimmer) == 0:
            continue
        contrast = center_val / (dimmer.mean() + 1e-10)
        if contrast < 1.08:
            continue
        spines.append({
            'y': float(y), 'x': float(x),
            'area': np.nan, 'diameter': np.nan, 'eccentricity': np.nan,
        })
    return spines


def count_spines(img, mask, params):
    edge_spines = detect_spines_from_edges(
        img, mask,
        min_protrusion=params.get('min_protrusion', 3),
        max_protrusion=params.get('max_protrusion', 30),
    )
    max_spines = detect_spines_local_maxima(
        img, mask,
        min_distance=params.get('min_distance', 6),
        noise_level=params.get('noise_level', 80),
    )
    # Merge unique spines
    combined = {}
    for s in edge_spines:
        key = (round(s['y'] / 3), round(s['x'] / 3))
        combined[key] = s
    for s in max_spines:
        key = (round(s['y'] / 3), round(s['x'] / 3))
        if key not in combined:
            combined[key] = s
    spine_list = list(combined.values())
    return spine_list, len(edge_spines), len(max_spines)


def process_single_file(tiff_path, output_dir, params=None):
    if params is None:
        params = {
            'bg_radius': 50,
            'min_protrusion': 3,
            'max_protrusion': 30,
            'min_distance': 6,
            'noise_level': 80,
        }

    tiff_path = Path(tiff_path)
    print(f"\n{'='*60}")
    print(f"Processing: {tiff_path.name}")
    print(f"{'='*60}")

    # Load
    img = load_tiff(tiff_path)

    # Background subtract
    bg_sub = rolling_ball_bg_subtract(img, radius=params['bg_radius'])

    # Dendrite mask
    mask = segment_dendrite_mask(img, bg_sub)
    print(f"  Dendrite mask: {100*mask.sum()/mask.size:.1f}% of image")

    # Measure dendrite length
    skel_um, areal_um, skeleton, skel_px, n_paths, n_endpoints = \
        measure_dendrite_length(mask, prune_um=10.0, avg_width_um=2.0)
    print(f"  Dendrite: skeleton={skel_um:.0f} μm, areal={areal_um:.0f} μm "
          f"(paths={n_paths}, ends={n_endpoints})")

    # Use the average of skeleton and areal for density calculation
    # (skeleton tends to overestimate, areal depends on width assumption)
    est_len_um = (skel_um + areal_um) / 2

    # Detect spines
    spines, n_edge, n_max = count_spines(img, mask, params)
    n_spines = len(spines)
    print(f"  Spines: {n_spines} (edge={n_edge}, maxima={n_max})")

    # Compute density using both length estimates
    density_skel = (n_spines / skel_um) if skel_um > 0 else 0
    density_areal = (n_spines / areal_um) if areal_um > 0 else 0
    density_est = (n_spines / est_len_um) if est_len_um > 0 else 0
    print(f"  Density: {density_skel:.2f} (skel) / {density_areal:.2f} (areal) "
          f"→ est {density_est*100:.1f}/100μm")

    # Save individual spine data
    if spines:
        df = pd.DataFrame(spines)
        df.insert(0, 'spine_id', range(1, len(df) + 1))
        df.to_csv(output_dir / f"{tiff_path.stem}_spines.csv", index=False)

    # Visualize
    visualize_density(img, mask, skeleton, spines, n_spines, skel_um, areal_um,
                      density_est * 100,
                      output_dir / f"{tiff_path.stem}_density.png")

    return {
        'file': tiff_path.name,
        'spine_count': n_spines,
        'dendrite_length_skel_um': round(skel_um, 1),
        'dendrite_length_areal_um': round(areal_um, 1),
        'dendrite_length_est_um': round(est_len_um, 1),
        'skeleton_px': int(skel_px),
        'skeleton_paths': n_paths,
        'skeleton_endpoints': n_endpoints,
        'spine_density_skel_per_100um': round(density_skel * 100, 2),
        'spine_density_areal_per_100um': round(density_areal * 100, 2),
        'spine_density_est_per_100um': round(density_est * 100, 2),
        'edge_spines': n_edge,
        'maxima_spines': n_max,
    }


def visualize_density(img, mask, skeleton, spines, n_spines, skel_um, areal_um,
                       density_100um, output_path):
    """Visualize dendrite skeleton + spines + density info."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))

    p2, p98 = np.percentile(img, (2, 98))
    img_disp = exposure.rescale_intensity(img, in_range=(p2, p98), out_range=(0, 1))

    # 1. Skeleton overlaid on original
    skel_rgb = np.zeros((*skeleton.shape, 3))
    skel_rgb[..., 1] = skeleton  # green skeleton
    overlay1 = np.stack([img_disp] * 3, axis=-1)
    overlay1[skeleton] = [1, 0.5, 0]  # orange skeleton

    axes[0, 0].imshow(img_disp, cmap='gray')
    axes[0, 0].imshow(np.dstack([np.zeros_like(skeleton),
                                  skeleton.astype(float) * 0.8,
                                  np.zeros_like(skeleton)]), alpha=0.6)
    axes[0, 0].set_title(f"Dendrite Skeleton ({skel_um:.0f}/{areal_um:.0f} μm)", fontsize=12)
    axes[0, 0].axis('off')

    # 2. Skeleton + spines
    axes[0, 1].imshow(img_disp, cmap='gray')
    axes[0, 1].imshow(np.dstack([np.zeros_like(skeleton),
                                  skeleton.astype(float) * 0.6,
                                  np.zeros_like(skeleton)]), alpha=0.5)
    if spines:
        ys = [s['y'] for s in spines]
        xs = [s['x'] for s in spines]
        sizes = [max(8, s.get('area', 4) * 0.3) for s in spines]
        axes[0, 1].scatter(xs, ys, c='red', s=sizes, alpha=0.7,
                           edgecolors='white', linewidths=0.2)
    axes[0, 1].set_title(f"Spines: {n_spines}, Density: {density_100um:.1f}/100μm",
                         fontsize=12)
    axes[0, 1].axis('off')

    # 3. Dendrite mask + skeleton
    axes[1, 0].imshow(mask, cmap='Blues', alpha=0.7)
    axes[1, 0].imshow(np.dstack([np.zeros_like(skeleton),
                                  skeleton.astype(float),
                                  np.zeros_like(skeleton)]), alpha=0.5)
    axes[1, 0].set_title("Dendrite Mask + Skeleton", fontsize=12)
    axes[1, 0].axis('off')

    # 4. Summary
    axes[1, 1].axis('off')
    text = (
        f"SPINE DENSITY ANALYSIS\n"
        f"{'='*35}\n\n"
        f"Spine count:      {n_spines:>8}\n"
        f"Dendrite skeleton: {skel_um:>7.0f} um\n"
        f"Dendrite areal:    {areal_um:>7.0f} um\n"
        f"Pixel scale:      {PX_PER_UM:>8.4f} px/um\n\n"
        f"{'─'*35}\n"
        f"SPINE DENSITY (estimated):\n"
        f"  {density_100um:.1f}/100um\n"
        f"{'─'*35}\n\n"
        f"Method: Edge protrusions +\n"
        f"        Local maxima near boundary\n"
        f"        Length: avg(skel, areal)\n"
    )
    axes[1, 1].text(0.1, 0.95, text, transform=axes[1, 1].transAxes,
                    fontsize=11, va='top', fontfamily='monospace')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def batch_process(input_dir, output_dir, params=None, pattern="*.tif"):
    """Use batch_density.py instead."""
    raise NotImplementedError("Use batch_density.py for batch processing")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Dendritic spine density calculator (count + length → density)")
    parser.add_argument("--input", "-i", default="tiff_output")
    parser.add_argument("--output", "-o", default="spine_density_results")
    parser.add_argument("--single", "-s", default=None)
    parser.add_argument("--noise-level", type=int, default=80)
    parser.add_argument("--min-distance", type=int, default=6)

    args = parser.parse_args()
    params = DEFAULT_PARAMS.copy()
    params['noise_level'] = args.noise_level
    params['min_distance'] = args.min_distance

    if args.single:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        result = process_single_file(args.single, output_dir, params)
        print(f"\nResult: {result['spine_count']} spines, "
              f"{result['dendrite_length_um']:.1f} μm, "
              f"density = {result['spine_density_per_100um']:.1f}/100μm")
    else:
        batch_process(args.input, args.output, params)
