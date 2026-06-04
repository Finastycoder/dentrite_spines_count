"""
Cellpose-based dendritic spine segmentation & counting
for confocal microscopy .oir files (Olympus FluoView FV1000 format).
"""

import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.measure import regionprops_table
from skimage.segmentation import find_boundaries
from skimage import exposure
import pandas as pd
import json
import warnings
warnings.filterwarnings('ignore')

try:
    from cellpose import models
    CELLPOSE_AVAILABLE = True
except ImportError:
    CELLPOSE_AVAILABLE = False
    print("ERROR: cellpose not installed. Run: pip install cellpose")

try:
    import bfio
    BFIO_AVAILABLE = True
except ImportError:
    BFIO_AVAILABLE = False
    print("ERROR: bfio not installed. Run: pip install bfio")


def load_oir(filepath):
    """Load an .oir file using bfio (Bio-Formats)."""
    with bfio.BioReader(str(filepath)) as reader:
        # Read the full image (Y, X, Z, C, T) -> take first Z, C, T
        img = reader[:].squeeze()
        print(f"  Loaded: shape={img.shape}, dtype={img.dtype}, "
              f"range=[{img.min()}, {img.max()}]")
        return img


def segment_spines_cellpose(img, diameter=15, flow_threshold=0.4,
                            cellprob_threshold=-1.0, gpu=False):
    """
    Segment spines using Cellpose.

    Spines are small protrusions (~0.5-2 μm). With 60x objective and
    typical confocal resolution, spine heads are approximately 10-30 pixels
    in diameter. Adjust `diameter` based on your pixel size.

    Parameters
    ----------
    img : np.ndarray
        2D grayscale image
    diameter : int
        Expected spine diameter in pixels. Smaller values detect smaller objects.
        Set to 0 for auto-estimation (may not work well for small spines).
    flow_threshold : float
        Higher = fewer false positives (0.1-1.0)
    cellprob_threshold : float
        Lower = more objects detected (-6 to 6)
    gpu : bool
        Use GPU acceleration

    Returns
    -------
    masks : np.ndarray
        Label mask (0=background, 1..N=spines)
    """
    if not CELLPOSE_AVAILABLE:
        raise RuntimeError("cellpose not available")

    model = models.CellposeModel(model_type="cyto3", gpu=gpu)

    # Normalize image to 0-1 for cellpose
    img_norm = img.astype(np.float32)
    img_norm = (img_norm - img_norm.min()) / (img_norm.max() - img_norm.min() + 1e-8)

    masks, flows, styles, diams = model.eval(
        img_norm,
        diameter=diameter,
        channels=[0, 0],
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold,
        min_size=5,  # spines can be very small
        normalize=True,
    )

    print(f"  Spines detected: {masks.max()}")
    print(f"  Estimated diameter: {diams:.1f} px")

    return masks, flows, diams


def measure_spines(masks, intensity_image):
    """Extract morphological measurements for each detected spine."""
    if masks.max() == 0:
        print("  No spines detected!")
        return pd.DataFrame()

    props = regionprops_table(
        masks,
        intensity_image=intensity_image,
        properties=[
            "label", "area", "centroid", "eccentricity",
            "mean_intensity", "max_intensity", "perimeter",
            "equivalent_diameter_area", "solidity",
            "minor_axis_length", "major_axis_length"
        ]
    )
    df = pd.DataFrame(props)
    df.columns = [
        "spine_id", "area_px", "centroid_y", "centroid_x",
        "eccentricity", "mean_intensity", "max_intensity",
        "perimeter", "diameter_px", "solidity",
        "minor_axis", "major_axis"
    ]
    return df


def visualize_results(img, masks, output_path):
    """Create figure: original, masks, overlay."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Equalize for display
    img_display = exposure.rescale_intensity(img, out_range=(0, 1))

    # Original
    axes[0].imshow(img_display, cmap='gray')
    axes[0].set_title(f"Original (1024×1024, 16-bit)", fontsize=12)
    axes[0].axis('off')

    # Label mask
    if masks.max() > 0:
        axes[1].imshow(masks, cmap='nipy_spectral')
    else:
        axes[1].imshow(np.zeros_like(masks), cmap='gray')
    axes[1].set_title(f"Cellpose Masks ({masks.max()} spines)", fontsize=12)
    axes[1].axis('off')

    # Overlay outlines
    overlay = np.stack([img_display] * 3, axis=-1)
    if masks.max() > 0:
        boundaries = find_boundaries(masks, mode='inner')
        overlay[boundaries] = [1, 0, 0]  # red outlines
    axes[2].imshow(overlay)
    axes[2].set_title(f"Overlay ({masks.max()} spines outlined)", fontsize=12)
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def process_single_file(oir_path, output_dir, diameter=15, flow_threshold=0.4,
                        cellprob_threshold=-1.0):
    """Process a single .oir file through the pipeline."""
    print(f"\n{'='*60}")
    print(f"Processing: {oir_path.name}")
    print(f"{'='*60}")

    # Load
    img = load_oir(oir_path)

    # Segment
    masks, flows, diams = segment_spines_cellpose(
        img,
        diameter=diameter,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold,
    )

    # Save masks
    mask_path = output_dir / f"{oir_path.stem}_masks.npy"
    np.save(mask_path, masks)

    # Measure
    stats = measure_spines(masks, img)
    if len(stats) > 0:
        stats_path = output_dir / f"{oir_path.stem}_spines.csv"
        stats.to_csv(stats_path, index=False)

    # Visualize
    viz_path = output_dir / f"{oir_path.stem}_segmentation.png"
    visualize_results(img, masks, viz_path)

    return {
        "file": oir_path.name,
        "spine_count": masks.max(),
        "diameter_estimated": float(diams),
        "stats": stats.to_dict('records') if len(stats) > 0 else [],
    }


def batch_process(oir_dir, output_dir, pattern="*.oir", **kwargs):
    """Batch process all .oir files in a directory."""
    oir_dir = Path(oir_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(oir_dir.glob(pattern))
    print(f"Found {len(files)} .oir files to process")
    print(f"Output directory: {output_dir}")

    all_results = []
    for i, oir_path in enumerate(files):
        try:
            result = process_single_file(oir_path, output_dir, **kwargs)
            all_results.append(result)
            print(f"  → Spine count: {result['spine_count']}")
        except Exception as e:
            print(f"  ERROR processing {oir_path.name}: {e}")
            import traceback
            traceback.print_exc()
            all_results.append({
                "file": oir_path.name,
                "spine_count": -1,
                "error": str(e),
            })

    # Save summary
    summary = []
    for r in all_results:
        entry = {
            "file": r["file"],
            "spine_count": r["spine_count"],
            "diameter_estimated": r.get("diameter_estimated", 0),
        }
        if "error" in r:
            entry["error"] = r["error"]
        summary.append(entry)

    summary_path = output_dir / "spine_count_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    # Print summary table
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"{'File':<40} {'Spines':>8}")
    print("-" * 50)
    total = 0
    for r in summary:
        count = r["spine_count"]
        status = str(count) if count >= 0 else "ERROR"
        total += max(0, count)
        print(f"{r['file']:<40} {status:>8}")
    print("-" * 50)
    print(f"{'TOTAL':<40} {total:>8}")
    print(f"\nFull results saved to: {summary_path}")

    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Cellpose spine segmentation for confocal .oir images"
    )
    parser.add_argument("--input", "-i", default=".",
                        help="Input directory with .oir files")
    parser.add_argument("--output", "-o", default="spine_results",
                        help="Output directory for results")
    parser.add_argument("--diameter", "-d", type=int, default=15,
                        help="Expected spine diameter in pixels (default: 15)")
    parser.add_argument("--flow-threshold", type=float, default=0.4,
                        help="Flow threshold (0.1-1.0, default: 0.4)")
    parser.add_argument("--cellprob-threshold", type=float, default=-1.0,
                        help="Cell probability threshold (-6 to 6, default: -1.0)")
    parser.add_argument("--single", "-s", default=None,
                        help="Process a single file instead of batch")
    parser.add_argument("--gpu", action="store_true",
                        help="Use GPU acceleration")

    args = parser.parse_args()

    kwargs = dict(
        diameter=args.diameter,
        flow_threshold=args.flow_threshold,
        cellprob_threshold=args.cellprob_threshold,
    )

    if args.single:
        oir_path = Path(args.single)
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        result = process_single_file(oir_path, output_dir, **kwargs)
        print(f"\nFinal spine count for {oir_path.name}: {result['spine_count']}")
    else:
        batch_process(args.input, args.output, **kwargs)
