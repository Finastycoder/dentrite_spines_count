"""
Dendritic spine detector for Golgi-stained confocal microscopy images.

Pipeline:
1. Difference of Gaussians (DoG) to suppress large structures, highlight puncta
2. Local peak detection with adaptive threshold
3. Size/shape/intensity filtering
4. Count & measure spines per image

This mimics the manual workflow researchers use in Fiji but fully automated.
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
    """Load a 16-bit TIFF image."""
    img = io.imread(str(filepath))
    if img.ndim > 2:
        img = img.squeeze()
    print(f"  Loaded: {img.shape}, {img.dtype}, range=[{img.min()}, {img.max()}]")
    return img


def dog_filter(img, sigma_low=1.5, sigma_high=8.0):
    """
    Difference of Gaussians filter.
    Suppresses features larger than sigma_high (dendrite shafts)
    and smaller than sigma_low (noise), highlighting spine-sized puncta.
    """
    img_float = img.astype(np.float64)

    # Normalize
    img_norm = (img_float - img_float.min()) / (img_float.max() - img_float.min())

    # Apply DoG
    g1 = ndi.gaussian_filter(img_norm, sigma_low)
    g2 = ndi.gaussian_filter(img_norm, sigma_high)
    dog = g1 - g2

    # Normalize DoG output to [0, 1]
    dog = (dog - dog.min()) / (dog.max() - dog.min() + 1e-10)

    return dog


def detect_spine_candidates(dog_image, min_distance=4, threshold_rel=0.1):
    """
    Detect spine candidates using local peak detection on DoG image.

    Parameters
    ----------
    dog_image : np.ndarray
        Difference of Gaussians filtered image
    min_distance : int
        Minimum distance between peaks (px)
    threshold_rel : float
        Relative threshold for peak detection (fraction of max)

    Returns
    -------
    coordinates : np.ndarray
        (N, 2) array of [y, x] coordinates
    """
    threshold_abs = threshold_rel * dog_image.max()

    coords = feature.peak_local_max(
        dog_image,
        min_distance=min_distance,
        threshold_abs=threshold_abs,
        exclude_border=3,
        num_peaks=5000,  # cap at 5000 candidates
    )

    return coords


def filter_by_local_contrast(img, coords, patch_size=5, min_contrast=1.15):
    """
    Filter spine candidates by local contrast.
    A true spine should be brighter than its immediate surrounding.
    """
    if len(coords) == 0:
        return coords

    img_float = img.astype(np.float64)
    filtered = []

    half = patch_size // 2
    h, w = img.shape

    for y, x in coords:
        y, x = int(y), int(x)
        if y - half < 0 or y + half >= h or x - half < 0 or x + half >= w:
            continue

        center_val = img_float[y, x]
        if center_val <= 0:
            continue

        # Get surrounding ring (excluding center pixel)
        patch = img_float[y - half:y + half + 1, x - half:x + half + 1]
        # Remove center pixel
        center_idx = half * (patch_size + 1)
        ring_vals = np.delete(patch.flatten(), center_idx)

        ring_median = np.median(ring_vals)
        if ring_median <= 0:
            ring_median = 1.0

        contrast = center_val / ring_median

        if contrast >= min_contrast:
            filtered.append([y, x])

    return np.array(filtered)


def filter_by_size_intensity(dog_image, img, coords, min_size=3, max_size=200,
                              max_eccentricity=0.9):
    """
    Validate spine candidates using the DoG image directly.
    In DoG, spines appear as isolated bright spots; dendrite shaft is suppressed.

    Uses local adaptive thresholding on the DoG image to segment
    individual spine heads, then validates by size and shape.
    """
    if len(coords) == 0:
        return []

    img_float = img.astype(np.float64)

    # Threshold the DoG image - spines are the brightest spots
    # Use a lower threshold to capture all spine candidates
    dog_flat = dog_image[dog_image > 0]
    if len(dog_flat) == 0:
        return []

    dog_thresh_val = np.percentile(dog_flat, 85)  # top 15% of DoG values
    mask = dog_image > dog_thresh_val

    # Clean up mask
    mask = morphology.remove_small_objects(mask, min_size=2)
    mask = morphology.remove_small_holes(mask, area_threshold=5)

    # Label connected components on DoG mask
    labels = measure.label(mask)
    regions = measure.regionprops(labels, intensity_image=img_float)

    # Match coordinates to regions
    valid_spines = []
    seen_regions = set()

    for y, x in coords:
        y_int, x_int = int(y), int(x)
        if y_int < 0 or y_int >= labels.shape[0] or x_int < 0 or x_int >= labels.shape[1]:
            continue

        region_label = labels[y_int, x_int]
        if region_label == 0 or region_label in seen_regions:
            continue

        region = regions[region_label - 1]

        # Filter by size
        if region.area < min_size or region.area > max_size:
            continue

        # Filter by shape (spine heads are compact)
        if region.eccentricity > max_eccentricity:
            continue

        # The region should contain a local peak in the DoG
        region_dog = dog_image[labels == region_label]
        if region_dog.max() < dog_thresh_val * 1.2:
            continue

        seen_regions.add(region_label)
        valid_spines.append({
            'y': region.centroid[0],
            'x': region.centroid[1],
            'area': region.area,
            'diameter': region.equivalent_diameter_area,
            'eccentricity': region.eccentricity,
            'mean_intensity': region.mean_intensity,
            'max_intensity': region.max_intensity,
        })

    return valid_spines


def count_spines_in_image(img_path, params=None):
    """
    Full pipeline: detect and count spines in a single image.

    Returns
    -------
    spines : list of dict
        List of detected spines with properties
    diagnostics : dict
        Counts at each pipeline stage
    """
    if params is None:
        params = {
            'sigma_low': 1.5,
            'sigma_high': 8.0,
            'min_distance': 4,
            'threshold_rel': 0.08,
            'patch_size': 5,
            'min_contrast': 1.12,
            'min_size': 3,
            'max_size': 200,
            'max_eccentricity': 0.9,
        }

    img = load_tiff(img_path)

    # Step 1: DoG filtering
    dog = dog_filter(img, sigma_low=params['sigma_low'],
                     sigma_high=params['sigma_high'])

    # Step 2: Peak detection
    peaks = detect_spine_candidates(dog,
                                    min_distance=params['min_distance'],
                                    threshold_rel=params['threshold_rel'])
    n_peaks = len(peaks)

    # Step 3: Contrast filter
    if n_peaks > 0:
        contrast_peaks = filter_by_local_contrast(
            img, peaks,
            patch_size=params['patch_size'],
            min_contrast=params['min_contrast']
        )
    else:
        contrast_peaks = np.array([])
    n_contrast = len(contrast_peaks)

    # Step 4: Size/intensity validation
    if n_contrast > 0:
        spines = filter_by_size_intensity(
            dog, img, contrast_peaks,
            min_size=params['min_size'],
            max_size=params['max_size'],
            max_eccentricity=params['max_eccentricity']
        )
    else:
        spines = []
    n_final = len(spines)

    print(f"  Pipeline: {n_peaks} peaks → {n_contrast} contrast → {n_final} spines")

    diagnostics = {
        'peaks_detected': n_peaks,
        'contrast_filtered': n_contrast,
        'spines_final': n_final,
    }

    return img, dog, spines, diagnostics


def visualize_detection(img, dog, spines, output_path):
    """Create comprehensive visualization."""
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))

    # Display with percentile stretch
    p2, p98 = np.percentile(img, (2, 98))
    img_disp = exposure.rescale_intensity(img, in_range=(p2, p98),
                                           out_range=(0, 1))

    # Original
    axes[0].imshow(img_disp, cmap='gray')
    axes[0].set_title("Original", fontsize=12)
    axes[0].axis('off')

    # DoG result
    axes[1].imshow(dog, cmap='inferno')
    axes[1].set_title("Difference of Gaussians", fontsize=12)
    axes[1].axis('off')

    # DoG with detected spine centers
    axes[2].imshow(dog, cmap='inferno')
    if spines:
        ys = [s['y'] for s in spines]
        xs = [s['x'] for s in spines]
        axes[2].scatter(xs, ys, c='lime', s=20, marker='o',
                        edgecolors='white', linewidths=0.5, alpha=0.85)
    axes[2].set_title(f"Detected Spines: {len(spines)}", fontsize=12)
    axes[2].axis('off')

    # Original with overlay
    axes[3].imshow(img_disp, cmap='gray')
    if spines:
        ys = [s['y'] for s in spines]
        xs = [s['x'] for s in spines]
        sizes = [max(10, s['area'] * 0.5) for s in spines]
        axes[3].scatter(xs, ys, c='red', s=sizes, marker='o',
                        edgecolors='white', linewidths=0.3, alpha=0.75)
    axes[3].set_title(f"Spines on Original: {len(spines)}", fontsize=12)
    axes[3].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved viz: {output_path}")


def process_single_file(tiff_path, output_dir, params=None):
    """Process a single TIFF file."""
    tiff_path = Path(tiff_path)
    print(f"\n{'='*60}")
    print(f"Processing: {tiff_path.name}")
    print(f"{'='*60}")

    img, dog, spines, diag = count_spines_in_image(tiff_path, params)

    # Save individual results
    if spines:
        df = pd.DataFrame(spines)
        df.insert(0, 'spine_id', range(1, len(df) + 1))
        df.to_csv(output_dir / f"{tiff_path.stem}_spines.csv", index=False)

    # Visualize
    visualize_detection(img, dog, spines,
                        output_dir / f"{tiff_path.stem}_detection.png")

    return {
        'file': tiff_path.name,
        'spine_count': len(spines),
        'diagnostics': diag,
        'params_used': params,
    }


def batch_process(input_dir, output_dir, params=None, pattern="*.tif"):
    """Process all TIFFs in directory."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.glob(pattern))
    print(f"\n{'#'*60}")
    print(f"BATCH SPINE DETECTION")
    print(f"Input:  {input_dir} ({len(files)} files)")
    print(f"Output: {output_dir}")
    print(f"{'#'*60}")

    all_results = []
    for f in files:
        try:
            result = process_single_file(f, output_dir, params)
            all_results.append(result)
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            all_results.append({'file': f.name, 'spine_count': -1, 'error': str(e)})

    # Summary
    summary = []
    for r in all_results:
        entry = {'file': r['file'], 'spine_count': r['spine_count']}
        if 'diagnostics' in r:
            entry.update(r['diagnostics'])
        if 'error' in r:
            entry['error'] = r['error']
        summary.append(entry)

    # Save summary JSON
    with open(output_dir / "summary.json", 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    # Print table
    print(f"\n{'='*80}")
    print(f"{'File':<40} {'Spines':>8} {'Peaks':>8} {'Contrast':>8}")
    print("-" * 80)
    total = 0
    for s in summary:
        c = s.get('spine_count', 0)
        if c >= 0:
            total += c
            print(f"{s['file']:<40} {c:>8} {s.get('peaks_detected','?'):>8} "
                  f"{s.get('contrast_filtered','?'):>8}")
        else:
            print(f"{s['file']:<40} {'ERROR':>8}")
    print("-" * 80)
    print(f"{'TOTAL':<40} {total:>8}")
    print(f"\nResults: {output_dir}")

    return summary


# ============================================================
# Default parameters tuned for Golgi-stained 60x confocal images
# ============================================================
DEFAULT_PARAMS = {
    'sigma_low': 1.5,       # Small sigma: remove pixel noise
    'sigma_high': 8.0,      # Large sigma: suppress dendrite shafts
    'min_distance': 4,      # Min px between spines
    'threshold_rel': 0.08,  # Peak threshold (0.05=more, 0.15=stricter)
    'patch_size': 5,        # Local contrast neighborhood
    'min_contrast': 1.12,   # Min center/surround brightness ratio
    'min_size': 3,          # Min spine area (px²)
    'max_size': 200,        # Max spine area
    'max_eccentricity': 0.9, # Spine head roundness
}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Dendritic spine detector for Golgi-stained confocal images"
    )
    parser.add_argument("--input", "-i", default="tiff_output",
                        help="Input directory with TIFF files")
    parser.add_argument("--output", "-o", default="spine_detection_results",
                        help="Output directory")
    parser.add_argument("--single", "-s", default=None,
                        help="Process a single file")
    parser.add_argument("--sigma-low", type=float, default=1.5)
    parser.add_argument("--sigma-high", type=float, default=8.0)
    parser.add_argument("--min-distance", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.08,
                        help="Peak detection threshold (0.05-0.15)")
    parser.add_argument("--min-contrast", type=float, default=1.12)
    parser.add_argument("--min-size", type=int, default=3)
    parser.add_argument("--max-size", type=int, default=200)

    args = parser.parse_args()

    params = DEFAULT_PARAMS.copy()
    params.update({
        'sigma_low': args.sigma_low,
        'sigma_high': args.sigma_high,
        'min_distance': args.min_distance,
        'threshold_rel': args.threshold,
        'min_contrast': args.min_contrast,
        'min_size': args.min_size,
        'max_size': args.max_size,
    })

    if args.single:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        result = process_single_file(args.single, output_dir, params)
        print(f"\nSpine count: {result['spine_count']}")
    else:
        batch_process(args.input, args.output, params)
