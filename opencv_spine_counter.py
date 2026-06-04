"""
Classical computer vision approach for spine detection and counting.
Uses OpenCV blob detection + adaptive thresholding - no model download needed.
Suitable for punctate structures like dendritic spines in confocal images.
"""

import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage import exposure, filters, morphology, measure, segmentation, feature
import pandas as pd
import json
import cv2
import warnings
warnings.filterwarnings('ignore')

try:
    import bfio
    BFIO_AVAILABLE = True
except ImportError:
    BFIO_AVAILABLE = False
    print("ERROR: bfio not installed.")


def load_oir(filepath):
    """Load an .oir file via Bio-Formats."""
    with bfio.BioReader(str(filepath)) as reader:
        img = reader[:].squeeze()
        print(f"  Loaded: shape={img.shape}, dtype={img.dtype}, "
              f"range=[{img.min()}, {img.max()}]")
        return img


def preprocess_image(img):
    """Preprocess 16-bit confocal image for spine detection."""
    # Normalize to 0-1
    img_float = img.astype(np.float64)
    img_norm = (img_float - img_float.min()) / (img_float.max() - img_float.min() + 1e-10)

    # Enhance contrast (CLAHE-like approach)
    p2, p98 = np.percentile(img_norm, (2, 98))
    img_rescale = exposure.rescale_intensity(img_norm, in_range=(p2, p98), out_range=(0, 1))

    # Convert to 8-bit for OpenCV
    img_8bit = (img_rescale * 255).astype(np.uint8)

    return img_8bit, img_rescale


def detect_spines_blob(img_8bit, min_sigma=2, max_sigma=8, threshold=0.05):
    """
    Detect spine-like structures using Laplacian of Gaussian blob detection.
    Spines are small, bright puncta on darker dendrite shafts.

    Parameters
    ----------
    img_8bit : np.ndarray
        8-bit preprocessed image
    min_sigma : int
        Minimum blob radius in pixels (spine heads are small)
    max_sigma : int
        Maximum blob radius in pixels
    threshold : float
        Detection threshold (lower = more detections)

    Returns
    -------
    keypoints : list
        Detected blob keypoints
    """
    # Set up blob detector parameters
    params = cv2.SimpleBlobDetector_Params()

    # Threshold
    params.minThreshold = int(threshold * 255)
    params.maxThreshold = 255
    params.thresholdStep = 5

    # Filter by area (spine heads are typically small)
    params.filterByArea = True
    params.minArea = 3   # min pixels
    params.maxArea = 200  # max pixels

    # Filter by circularity
    params.filterByCircularity = True
    params.minCircularity = 0.3  # spines can be somewhat irregular

    # Filter by convexity
    params.filterByConvexity = True
    params.minConvexity = 0.5

    # Filter by inertia
    params.filterByInertia = True
    params.minInertiaRatio = 0.2

    # Color filtering (bright blobs)
    params.filterByColor = True
    params.blobColor = 255  # white blobs on dark background

    detector = cv2.SimpleBlobDetector_create(params)

    # Detect in both original and distance-transformed image
    keypoints = detector.detect(img_8bit)

    # Also try LoG approach with skimage
    blobs_log = feature.blob_log(img_8bit.astype(float) / 255,
                                  min_sigma=min_sigma, max_sigma=max_sigma,
                                  num_sigma=10, threshold=threshold)

    return keypoints, blobs_log


def detect_spines_watershed(img_8bit, img_norm, min_distance=8, threshold_abs=30):
    """
    Detect spines using local maxima + watershed segmentation.
    Works well for bright puncta (spine heads) against darker background.
    """
    # Distance-based approach
    # Invert if spines are bright
    thresh_img = img_8bit

    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(thresh_img, (5, 5), 0)

    # Adaptive thresholding to separate bright spots from background
    thresh = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=-2
    )

    # Distance transform
    dist = cv2.distanceTransform(thresh, cv2.DIST_L2, 5)
    dist_norm = cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX)

    # Find local maxima
    coordinates = feature.peak_local_max(dist, min_distance=min_distance,
                                          exclude_border=2)
    local_max = np.zeros(dist.shape, dtype=bool)
    for coord in coordinates:
        local_max[coord[0], coord[1]] = True

    # Watershed
    markers = measure.label(local_max)
    labels = segmentation.watershed(-dist_norm, markers, mask=thresh > 0)

    return labels, coordinates, dist_norm


def measure_spines_from_mask(labels, intensity_image):
    """Measure properties of each detected spine region."""
    if labels.max() == 0:
        return pd.DataFrame()

    props = measure.regionprops_table(
        labels,
        intensity_image=intensity_image,
        properties=[
            "label", "area", "centroid", "eccentricity",
            "mean_intensity", "max_intensity",
            "equivalent_diameter_area",
            "minor_axis_length", "major_axis_length"
        ]
    )
    df = pd.DataFrame(props)
    if len(df) == 0:
        return df

    df.columns = [
        "spine_id", "area_px", "centroid_y", "centroid_x",
        "eccentricity", "mean_intensity", "max_intensity",
        "diameter_px", "minor_axis", "major_axis"
    ]
    return df


def measure_blobs(keypoints, blobs_log, img):
    """Convert blob detections to measurements."""
    records = []

    # OpenCV simple blobs
    for i, kp in enumerate(keypoints):
        records.append({
            "spine_id": i + 1,
            "centroid_x": kp.pt[0],
            "centroid_y": kp.pt[1],
            "diameter_px": kp.size,
            "area_px": np.pi * (kp.size / 2) ** 2,
            "method": "opencv_blob"
        })

    # LoG blobs
    offset = len(records)
    for i, blob in enumerate(blobs_log):
        records.append({
            "spine_id": offset + i + 1,
            "centroid_y": blob[0],
            "centroid_x": blob[1],
            "diameter_px": blob[2] * 2 * np.sqrt(2),
            "area_px": np.pi * (blob[2] * np.sqrt(2)) ** 2,
            "method": "log_blob"
        })

    return pd.DataFrame(records)


def visualize_all(img, keypoints, blobs_log, watershed_labels, output_path):
    """Create comprehensive visualization figure."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    img_display = exposure.rescale_intensity(img, out_range=(0, 1))

    # Original
    axes[0, 0].imshow(img_display, cmap='gray')
    axes[0, 0].set_title(f"Original (1024×1024, 16-bit)", fontsize=11)
    axes[0, 0].axis('off')

    # Enhanced
    p2, p98 = np.percentile(img_display, (2, 98))
    enhanced = exposure.rescale_intensity(img_display, in_range=(p2, p98))
    axes[0, 1].imshow(enhanced, cmap='gray')
    axes[0, 1].set_title("Contrast Enhanced", fontsize=11)
    axes[0, 1].axis('off')

    # OpenCV Blob detection
    axes[0, 2].imshow(enhanced, cmap='gray')
    for kp in keypoints:
        circle = plt.Circle((kp.pt[0], kp.pt[1]), kp.size / 2,
                            fill=False, color='red', linewidth=1, alpha=0.8)
        axes[0, 2].add_patch(circle)
    axes[0, 2].set_title(f"OpenCV Blob Detection ({len(keypoints)} spines)", fontsize=11)
    axes[0, 2].axis('off')

    # LoG Blob detection
    axes[1, 0].imshow(enhanced, cmap='gray')
    for blob in blobs_log:
        y, x, r = blob
        circle = plt.Circle((x, y), r * np.sqrt(2), fill=False,
                            color='lime', linewidth=1, alpha=0.8)
        axes[1, 0].add_patch(circle)
    axes[1, 0].set_title(f"LoG Blob Detection ({len(blobs_log)} spines)", fontsize=11)
    axes[1, 0].axis('off')

    # Watershed
    axes[1, 1].imshow(watershed_labels, cmap='nipy_spectral')
    axes[1, 1].set_title(f"Watershed ({watershed_labels.max()} regions)", fontsize=11)
    axes[1, 1].axis('off')

    # Combined overlay
    axes[1, 2].imshow(enhanced, cmap='gray')
    for kp in keypoints:
        circle = plt.Circle((kp.pt[0], kp.pt[1]), kp.size / 2,
                            fill=False, color='red', linewidth=0.8, alpha=0.6)
        axes[1, 2].add_patch(circle)
    for blob in blobs_log:
        y, x, r = blob
        circle = plt.Circle((x, y), r * np.sqrt(2), fill=False,
                            color='lime', linewidth=0.5, alpha=0.6)
        axes[1, 2].add_patch(circle)
    axes[1, 2].set_title(f"Combined: Red=Blob ({len(keypoints)}), Green=LoG ({len(blobs_log)})",
                         fontsize=11)
    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def process_single_file(oir_path, output_dir,
                         min_sigma=2, max_sigma=10, threshold=0.03,
                         min_distance=8):
    """Process a single .oir file."""
    print(f"\n{'='*60}")
    print(f"Processing: {oir_path.name}")
    print(f"{'='*60}")

    # Load
    img = load_oir(oir_path)

    # Preprocess
    img_8bit, img_norm = preprocess_image(img)

    # Method 1: Blob detection
    print("\n  Running OpenCV Blob + LoG detection...")
    keypoints, blobs_log = detect_spines_blob(
        img_8bit, min_sigma=min_sigma, max_sigma=max_sigma, threshold=threshold
    )

    # Method 2: Watershed
    print("  Running watershed segmentation...")
    ws_labels, ws_coords, dist = detect_spines_watershed(
        img_8bit, img_norm, min_distance=min_distance
    )

    # Counts
    n_blob = len(keypoints)
    n_log = len(blobs_log)
    n_ws = ws_labels.max()

    print(f"\n  {'='*40}")
    print(f"  Spine Count Results:")
    print(f"    OpenCV Blob:  {n_blob}")
    print(f"    LoG Blob:     {n_log}")
    print(f"    Watershed:    {n_ws}")
    print(f"  {'='*40}")

    # Measurements
    stats = measure_blobs(keypoints, blobs_log, img)
    if len(stats) > 0:
        stats_path = output_dir / f"{oir_path.stem}_spines_cv.csv"
        stats.to_csv(stats_path, index=False)
        print(f"\n  Spine measurements saved: {stats_path}")

    # Save watershed mask
    np.save(output_dir / f"{oir_path.stem}_watershed_masks.npy", ws_labels)

    # Visualize
    viz_path = output_dir / f"{oir_path.stem}_segmentation_cv.png"
    visualize_all(img, keypoints, blobs_log, ws_labels, viz_path)

    return {
        "file": oir_path.name,
        "blob_count": n_blob,
        "log_count": n_log,
        "watershed_count": n_ws,
        "recommended_count": max(n_blob, n_log)  # intersection could be more reliable
    }


def batch_process(oir_dir, output_dir, pattern="*.oir", **kwargs):
    """Batch process all .oir files."""
    oir_dir = Path(oir_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(oir_dir.glob(pattern))
    print(f"Found {len(files)} .oir files")
    print(f"Output: {output_dir}")

    results = []
    for i, oir_path in enumerate(files):
        try:
            result = process_single_file(oir_path, output_dir, **kwargs)
            results.append(result)
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            results.append({"file": oir_path.name, "error": str(e)})

    # Summary
    summary = [{
        "file": r["file"],
        "blob_count": r.get("blob_count", -1),
        "log_count": r.get("log_count", -1),
        "watershed_count": r.get("watershed_count", -1),
        "recommended_count": r.get("recommended_count", -1),
    } for r in results]

    summary_path = output_dir / "spine_count_summary_cv.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*70}")
    print(f"{'File':<40} {'Blob':>6} {'LoG':>6} {'WS':>6} {'Rec':>6}")
    print("-" * 70)
    for r in summary:
        print(f"{r['file']:<40} {r['blob_count']:>6} {r['log_count']:>6} "
              f"{r['watershed_count']:>6} {r['recommended_count']:>6}")

    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="OpenCV-based spine detection for confocal .oir images"
    )
    parser.add_argument("--input", "-i", default=".",
                        help="Input directory with .oir files")
    parser.add_argument("--output", "-o", default="spine_results_cv",
                        help="Output directory")
    parser.add_argument("--single", "-s", default=None,
                        help="Process a single file")
    parser.add_argument("--min-sigma", type=int, default=2,
                        help="Min blob radius for LoG (default: 2)")
    parser.add_argument("--max-sigma", type=int, default=10,
                        help="Max blob radius for LoG (default: 10)")
    parser.add_argument("--threshold", type=float, default=0.03,
                        help="Blob detection threshold (default: 0.03)")
    parser.add_argument("--min-distance", type=int, default=8,
                        help="Min distance between watershed peaks (default: 8)")

    args = parser.parse_args()

    kwargs = dict(
        min_sigma=args.min_sigma,
        max_sigma=args.max_sigma,
        threshold=args.threshold,
        min_distance=args.min_distance,
    )

    if args.single:
        oir_path = Path(args.single)
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        result = process_single_file(oir_path, output_dir, **kwargs)
    else:
        batch_process(args.input, args.output, **kwargs)
