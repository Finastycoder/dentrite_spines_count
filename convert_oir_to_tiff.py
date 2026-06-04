"""
Batch convert .oir (Olympus) files to 16-bit TIFF for Fiji/ImageJ processing.
Uses bfio (Bio-Formats Python wrapper) for conversion.
"""

import numpy as np
from pathlib import Path
from skimage import io
import bfio


def convert_oir_to_tiff(oir_path, tiff_path):
    """Convert a single .oir file to 16-bit TIFF."""
    with bfio.BioReader(str(oir_path)) as reader:
        img = reader[:].squeeze()
        print(f"  {oir_path.name}: shape={img.shape}, dtype={img.dtype}")

    # Save as 16-bit TIFF
    if img.dtype != np.uint16:
        # Normalize to 16-bit range
        img_float = img.astype(np.float64)
        img_norm = (img_float - img_float.min()) / (img_float.max() - img_float.min())
        img = (img_norm * 65535).astype(np.uint16)

    io.imsave(tiff_path, img, check_contrast=False)
    return img


def batch_convert(input_dir, output_dir, pattern="*.oir"):
    """Convert all .oir files in directory to TIFF."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.glob(pattern))
    print(f"Converting {len(files)} .oir files to TIFF...")
    print(f"Output: {output_dir}\n")

    for oir_path in files:
        tiff_name = oir_path.stem + ".tif"
        tiff_path = output_dir / tiff_name
        try:
            convert_oir_to_tiff(oir_path, tiff_path)
        except Exception as e:
            print(f"  ERROR: {oir_path.name}: {e}")

    print(f"\nDone! {len(files)} files converted.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", default=".")
    parser.add_argument("--output", "-o", default="tiff_output")
    args = parser.parse_args()
    batch_convert(args.input, args.output)
