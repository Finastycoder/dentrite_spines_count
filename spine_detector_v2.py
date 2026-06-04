"""
Dendritic spine detector v2 — for Golgi-stained confocal images.

Strategy (matching manual counting workflow):
1. Edge enhancement — spines appear as protrusions along dendrite boundary
2. Skeletonize the binary dendrite mask
3. Detect branch/tip points as spine locations
4. OR: use local intensity peaks after background subtraction

Golgi staining: both dendrites AND spines are darkly stained.
Spines are identified as small protrusions/bumps along dendrite edges.
"""

import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage import io, filters, feature, morphology, measure, exposure, segmentation
from scipy import ndimage as ndi
import pandas as pd
import json
import warnings
warnings.filterwarnings('ignore')


def load_tiff(filepath):
    img = io.imread(str(filepath))
    if img.ndim > 2:
        img = img.squeeze()
    print(f"  Loaded: {img.shape}, {img.dtype}, range=[{img.min()}, {img.max()}]")
    return img


def rolling_ball_bg_subtract(img, radius=50):
    """Remove large-scale background using a rolling ball (tophat) filter."""
    img_float = img.astype(np.float64)

    # Create structuring element (disk approximation)
    selem = morphology.disk(radius)

    # White tophat = image - opening → enhances bright structures smaller than radius
    opened = ndi.grey_opening(img_float, footprint=selem)
    bg_subtracted = img_float - opened

    # Normalize
    bg_subtracted = (bg_subtracted - bg_subtracted.min()) / \
                    (bg_subtracted.max() - bg_subtracted.min() + 1e-10)
    return bg_subtracted


def segment_dendrite_mask(img, bg_sub=None):
    """Create binary mask of the dendritic tree."""
    if bg_sub is None:
        img_float = img.astype(np.float64)
        p2, p98 = np.percentile(img_float, (2, 98))
        img_norm = exposure.rescale_intensity(img_float, in_range=(p2, p98),
                                               out_range=(0, 1))
    else:
        img_norm = bg_sub

    # Multi-level Otsu or simple Otsu
    thresh = filters.threshold_otsu(img_norm)

    # Use a lower threshold to capture more of the dendrite including spines
    mask = img_norm > thresh * 0.7

    # Clean up
    mask = morphology.remove_small_objects(mask, min_size=500)
    mask = morphology.remove_small_holes(mask, area_threshold=200)
    mask = morphology.binary_closing(mask, morphology.disk(3))

    return mask


def detect_spines_from_edges(img, mask, min_protrusion=3, max_protrusion=30):
    """
    Detect spines as convex protrusions from the dendrite boundary.

    Steps:
    1. Get dendrite boundary
    2. Compute local curvature along boundary
    3. Spine heads = convex regions (positive curvature) of appropriate size
    """
    if mask.sum() == 0:
        return []

    img_float = img.astype(np.float64)
    p2, p98 = np.percentile(img_float, (2, 98))
    img_norm = exposure.rescale_intensity(img_float, in_range=(p2, p98),
                                           out_range=(0, 1))

    # Dilate mask to include spines at edges
    dilated = morphology.binary_dilation(mask, morphology.disk(3))
    eroded = morphology.binary_erosion(mask, morphology.disk(2))

    # The difference = boundary + protrusions
    protrusion_zone = dilated.astype(int) - eroded.astype(int)
    protrusion_zone = np.clip(protrusion_zone, 0, 1).astype(bool)

    # Only keep protrusion zone pixels that are bright (spine heads)
    spine_mask = protrusion_zone & (img_norm > np.percentile(img_norm[mask], 60))

    # Label individual protrusions
    labels = measure.label(spine_mask)
    regions = measure.regionprops(labels, intensity_image=img_float)

    spines = []
    for region in regions:
        if region.area < min_protrusion or region.area > max_protrusion:
            continue
        # Spine heads are roughly round (low eccentricity)
        if region.eccentricity > 0.85:
            continue

        spines.append({
            'y': region.centroid[0],
            'x': region.centroid[1],
            'area': region.area,
            'diameter': region.equivalent_diameter_area,
            'eccentricity': region.eccentricity,
            'mean_intensity': region.mean_intensity,
            'max_intensity': region.max_intensity,
        })

    return spines


def detect_spines_from_local_maxima(img, mask, min_distance=5, noise_level=10):
    """
    Detect spines as local intensity maxima near the dendrite boundary.

    Uses the original image (after background subtraction) to find small bright
    spots along dendrite edges — these are spine heads.
    """
    if mask.sum() == 0:
        return []

    img_float = img.astype(np.float64)
    p2, p98 = np.percentile(img_float, (2, 98))
    img_norm = exposure.rescale_intensity(img_float, in_range=(p2, p98),
                                           out_range=(0, 1))

    # Create a tight boundary proximity mask
    boundary = segmentation.find_boundaries(mask, mode='inner')
    # Dilate boundary slightly to include spines just at the edge
    boundary_zone = morphology.binary_dilation(boundary, morphology.disk(4))

    # Apply background subtraction within the boundary zone
    # Use a small-radius tophat to find spots
    selem = morphology.disk(5)
    img_smooth = ndi.gaussian_filter(img_norm, sigma=1.0)
    local_bg = ndi.grey_opening(img_smooth, footprint=selem)
    spots = img_smooth - local_bg
    spots = np.clip(spots, 0, None)
    spots = spots / (spots.max() + 1e-10)

    # Mask to boundary zone
    spots_masked = spots * boundary_zone.astype(float)

    # Use noise_level directly as the threshold (scaled to 0-1 range)
    threshold_abs = noise_level / 255.0

    # Find local maxima
    coords = feature.peak_local_max(
        spots_masked,
        min_distance=min_distance,
        threshold_abs=threshold_abs,
        exclude_border=2,
        num_peaks=5000,
    )

    if len(coords) == 0:
        return []

    # Validate each peak
    spines = []
    for y, x in coords:
        y, x = int(y), int(x)
        if not boundary_zone[y, x]:
            continue

        # Check local intensity: spine should be brighter than immediate surroundings
        half = 3
        if y - half < 0 or y + half >= img_norm.shape[0] or x - half < 0 or x + half >= img_norm.shape[1]:
            continue

        patch = img_norm[y - half:y + half + 1, x - half:x + half + 1]
        center_val = img_norm[y, x]
        ring_vals = patch.flatten()
        ring_vals = ring_vals[ring_vals < center_val]  # only compare to dimmer neighbors
        if len(ring_vals) == 0:
            continue
        local_contrast = center_val / (np.mean(ring_vals) + 1e-10)
        if local_contrast < 1.08:
            continue

        spines.append({
            'y': float(y),
            'x': float(x),
            'area': np.nan,
            'diameter': np.nan,
            'eccentricity': np.nan,
            'mean_intensity': float(center_val),
            'max_intensity': float(center_val),
        })

    return spines


def detect_spines_multiscale(img, mask, params=None):
    """
    Multi-scale spine detection combining two approaches:
    1. Edge protrusion detection
    2. Local maxima near boundary
    """
    if params is None:
        params = {}

    # Method 1: Edge protrusions
    edge_spines = detect_spines_from_edges(
        img, mask,
        min_protrusion=params.get('min_protrusion', 3),
        max_protrusion=params.get('max_protrusion', 30),
    )

    # Method 2: Local maxima
    max_spines = detect_spines_from_local_maxima(
        img, mask,
        min_distance=params.get('min_distance', 5),
        noise_level=params.get('noise_level', 10),
    )

    # Merge (use union of both methods, removing duplicates)
    all_spines = {}
    for s in edge_spines:
        key = (round(s['y'] / 3), round(s['x'] / 3))
        all_spines[key] = s

    for s in max_spines:
        key = (round(s['y'] / 3), round(s['x'] / 3))
        if key not in all_spines:
            all_spines[key] = s

    combined = list(all_spines.values())

    print(f"  Edge protrusions: {len(edge_spines)}, "
          f"Local maxima: {len(max_spines)}, "
          f"Combined (unique): {len(combined)}")

    return combined, len(edge_spines), len(max_spines)


def count_spines_in_image(img_path, params=None):
    """Full pipeline v2."""
    if params is None:
        params = {
            'bg_radius': 50,
            'min_protrusion': 3,
            'max_protrusion': 30,
            'min_distance': 5,
            'noise_level': 80,
        }

    img = load_tiff(img_path)

    # Step 1: Background subtraction
    print("  Background subtraction...")
    bg_sub = rolling_ball_bg_subtract(img, radius=params['bg_radius'])

    # Step 2: Segment dendrite mask
    print("  Segmenting dendrite...")
    mask = segment_dendrite_mask(img, bg_sub)
    dendrite_pct = 100 * mask.sum() / mask.size
    print(f"  Dendrite mask: {dendrite_pct:.1f}% of image")

    # Step 3: Detect spines
    print("  Detecting spines...")
    spines, n_edge, n_maxima = detect_spines_multiscale(img, mask, params)

    diagnostics = {
        'dendrite_pct': dendrite_pct,
        'edge_spines': n_edge,
        'maxima_spines': n_maxima,
        'combined_spines': len(spines),
    }

    return img, bg_sub, mask, spines, diagnostics


def visualize_v2(img, bg_sub, mask, spines, output_path):
    """Comprehensive visualization for v2."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    p2, p98 = np.percentile(img, (2, 98))
    img_disp = exposure.rescale_intensity(img, in_range=(p2, p98), out_range=(0, 1))

    # Original
    axes[0, 0].imshow(img_disp, cmap='gray')
    axes[0, 0].set_title("Original (contrast enhanced)", fontsize=11)
    axes[0, 0].axis('off')

    # Background subtracted
    axes[0, 1].imshow(bg_sub, cmap='inferno')
    axes[0, 1].set_title("Rolling Ball BG Subtracted", fontsize=11)
    axes[0, 1].axis('off')

    # Dendrite mask
    axes[0, 2].imshow(mask, cmap='gray')
    axes[0, 2].set_title(f"Dendrite Mask ({100*mask.sum()/mask.size:.1f}%)", fontsize=11)
    axes[0, 2].axis('off')

    # Boundary + spines (edge method)
    boundary = segmentation.find_boundaries(mask, mode='inner')
    boundary_dilated = morphology.binary_dilation(boundary, morphology.disk(3))
    overlay1 = np.stack([img_disp] * 3, axis=-1).copy()
    overlay1[boundary_dilated] = [0, 1, 0]  # green boundary
    if spines:
        for s in spines:
            y, x = int(s['y']), int(s['x'])
            if 0 <= y < overlay1.shape[0] and 0 <= x < overlay1.shape[1]:
                overlay1[y - 1:y + 2, x - 1:x + 2] = [1, 0, 0]  # red dots
    axes[1, 0].imshow(overlay1)
    axes[1, 0].set_title(f"Spines Detected: {len(spines)}", fontsize=11)
    axes[1, 0].axis('off')

    # Zoomed view
    if spines and mask.sum() > 0:
        # Find a region with spines
        spine_coords = np.array([[s['y'], s['x']] for s in spines])
        if len(spine_coords) > 0:
            center_y = int(np.median(spine_coords[:, 0]))
            center_x = int(np.median(spine_coords[:, 1]))
        else:
            rows = np.any(mask, axis=1)
            cols = np.any(mask, axis=0)
            center_y = np.argmax(rows) if rows.any() else 512
            center_x = np.argmax(cols) if cols.any() else 512

        r = 100
        y1, y2 = max(0, center_y - r), min(1024, center_y + r)
        x1, x2 = max(0, center_x - r), min(1024, center_x + r)

        zoom = img_disp[y1:y2, x1:x2]
        axes[1, 1].imshow(zoom, cmap='gray', extent=[x1, x2, y2, y1])
        # Plot spines in zoom
        for s in spines:
            sy, sx = s['y'], s['x']
            if y1 <= sy <= y2 and x1 <= sx <= x2:
                axes[1, 1].plot(sx, sy, 'ro', markersize=3, alpha=0.8)
        axes[1, 1].set_title(f"Zoom ({y1}:{y2}, {x1}:{x2})", fontsize=11)
        axes[1, 1].axis('off')
    else:
        axes[1, 1].text(0.5, 0.5, "No spines detected", ha='center', va='center',
                        transform=axes[1, 1].transAxes)
        axes[1, 1].axis('off')

    # Method breakdown
    axes[1, 2].axis('off')
    summary_text = (
        f"SPINE DETECTION RESULTS\n"
        f"{'='*35}\n\n"
        f"Total spines: {len(spines)}\n\n"
        f"Dendrite coverage: {100*mask.sum()/mask.size:.1f}%\n\n"
        f"Method: Edge protrusion +\n"
        f"        Local maxima near boundary\n\n"
        f"----- Spine Properties -----\n"
    )
    if spines:
        areas = [s['area'] for s in spines if not np.isnan(s['area'])]
        if areas:
            summary_text += (f"Median area: {np.median(areas):.1f} px²\n"
                             f"Mean area: {np.mean(areas):.1f} px²\n")
        summary_text += f"Count: {len(spines)}\n"
    else:
        summary_text += "N/A\n"

    axes[1, 2].text(0.1, 0.95, summary_text, transform=axes[1, 2].transAxes,
                    fontsize=10, va='top', fontfamily='monospace')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved viz: {output_path}")


def process_single_file(tiff_path, output_dir, params=None):
    """Process a single TIFF file (v2)."""
    tiff_path = Path(tiff_path)
    print(f"\n{'='*60}")
    print(f"Processing: {tiff_path.name}")
    print(f"{'='*60}")

    img, bg_sub, mask, spines, diag = count_spines_in_image(tiff_path, params)

    if spines:
        df = pd.DataFrame(spines)
        df.insert(0, 'spine_id', range(1, len(df) + 1))
        df.to_csv(output_dir / f"{tiff_path.stem}_spines.csv", index=False)

    visualize_v2(img, bg_sub, mask, spines,
                 output_dir / f"{tiff_path.stem}_detection.png")

    return {
        'file': tiff_path.name,
        'spine_count': len(spines),
        'diagnostics': diag,
    }


def batch_process(input_dir, output_dir, params=None, pattern="*.tif"):
    """Process all TIFFs."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.glob(pattern))
    print(f"\n{'#'*60}")
    print(f"BATCH SPINE DETECTION v2")
    print(f"Input:  {input_dir} ({len(files)} files)")
    print(f"Output: {output_dir}")
    print(f"{'#'*60}")

    all_results = []
    for i, f in enumerate(files):
        try:
            result = process_single_file(f, output_dir, params)
            all_results.append(result)
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            all_results.append({'file': f.name, 'spine_count': -1, 'error': str(e)})

    summary = [{
        'file': r['file'],
        'spine_count': r['spine_count'],
        **r.get('diagnostics', {}),
    } for r in all_results]

    with open(output_dir / "summary.json", 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\n{'='*80}")
    print(f"{'File':<40} {'Spines':>8}")
    print("-" * 80)
    total = 0
    for s in summary:
        c = s.get('spine_count', 0)
        if c >= 0:
            total += c
        print(f"{s['file']:<40} {c:>8}")
    print("-" * 80)
    print(f"{'TOTAL':<40} {total:>8}")

    return summary


DEFAULT_PARAMS = {
    'bg_radius': 50,
    'min_protrusion': 3,
    'max_protrusion': 30,
    'min_distance': 6,
    'noise_level': 80,
}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Dendritic spine detector v2")
    parser.add_argument("--input", "-i", default="tiff_output")
    parser.add_argument("--output", "-o", default="spine_results_v2")
    parser.add_argument("--single", "-s", default=None)
    parser.add_argument("--bg-radius", type=int, default=50)
    parser.add_argument("--min-protrusion", type=int, default=3)
    parser.add_argument("--max-protrusion", type=int, default=30)
    parser.add_argument("--min-distance", type=int, default=6)
    parser.add_argument("--noise-level", type=int, default=80)

    args = parser.parse_args()
    params = DEFAULT_PARAMS.copy()
    params.update({k: v for k, v in vars(args).items()
                   if k in DEFAULT_PARAMS and v is not None})

    if args.single:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        result = process_single_file(args.single, output_dir, params)
        print(f"\nSpine count: {result['spine_count']}")
    else:
        batch_process(args.input, args.output, params)
