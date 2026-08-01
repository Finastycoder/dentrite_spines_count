from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from project_config import PROJECT_ROOT

TRAINING_DIR = PROJECT_ROOT / "prior_training_rois"
OUT = PROJECT_ROOT / "multiregion_roi_prior.json"
REGIONS = ("CA1", "CA3", "DG")
CANVAS = (900, 560)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mask_from_points(points: list[dict], original_size: dict) -> np.ndarray:
    width, height = CANVAS
    original_width = float(original_size["width"])
    original_height = float(original_size["height"])
    scaled = [
        (point["x"] / original_width * (width - 1), point["y"] / original_height * (height - 1))
        for point in points
    ]
    image = Image.new("1", CANVAS, 0)
    if len(scaled) >= 3:
        ImageDraw.Draw(image).polygon(scaled, fill=1)
    return np.asarray(image, dtype=bool)


def iou(left: np.ndarray, right: np.ndarray) -> float:
    union = np.logical_or(left, right).sum()
    return float(np.logical_and(left, right).sum() / union) if union else 0.0


def largest_polygon(mask: np.ndarray) -> list[dict[str, float]]:
    binary = mask.astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    epsilon = max(1.0, 0.003 * cv2.arcLength(contour, True))
    points = cv2.approxPolyDP(contour, epsilon, True).reshape((-1, 2))
    width, height = CANVAS
    return [
        {"x": round(float(point[0]) / (width - 1), 7), "y": round(float(point[1]) / (height - 1), 7)}
        for point in points
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the reviewed multiregion spatial prior")
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    training_dir = args.training_dir.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if not training_dir.is_dir():
        raise RuntimeError(f"Reviewed ROI training directory does not exist: {training_dir}")

    masks_by_region: dict[str, list[tuple[str, np.ndarray]]] = defaultdict(list)
    sources = []
    for path in sorted(training_dir.glob("*_latest.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        expected = payload.get("expectedRegions") or []
        if len(expected) < 2 or not payload.get("included", True):
            continue
        used = False
        for region in REGIONS:
            points = (payload.get("rois", {}).get(region) or {}).get("originalPixelPoints") or []
            if region not in expected or len(points) < 3:
                continue
            masks_by_region[region].append((payload["imageId"], mask_from_points(points, payload["originalSize"])))
            used = True
        if used:
            sources.append({"file": path.name, "sha256": sha256_file(path)})

    unique_by_region = {}
    probabilities = []
    validation = {}
    for region in REGIONS:
        unique = []
        seen = set()
        for image_id, mask in masks_by_region[region]:
            digest = hashlib.sha256(mask.tobytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            unique.append((image_id, mask))
        if not unique:
            raise RuntimeError(f"No reviewed multiregion masks for {region}")
        unique_by_region[region] = unique
        probabilities.append(np.mean(np.stack([mask for _, mask in unique]), axis=0))
        loo = []
        for index, (_, target) in enumerate(unique):
            others = [mask for other_index, (_, mask) in enumerate(unique) if other_index != index]
            if not others:
                continue
            prediction = np.mean(np.stack(others), axis=0) >= 0.5
            loo.append(iou(prediction, target))
        validation[region] = {
            "reviewedMasks": len(masks_by_region[region]),
            "independentMasks": len(unique),
            "meanLeaveOneOutIoU": float(np.mean(loo)) if loo else None,
            "minimumLeaveOneOutIoU": float(np.min(loo)) if loo else None,
        }

    probability_stack = np.stack(probabilities, axis=0)
    winner = np.argmax(probability_stack, axis=0)
    confidence = np.max(probability_stack, axis=0)
    polygons = {}
    masks = []
    for index, region in enumerate(REGIONS):
        mask = ((winner == index) & (confidence >= 0.5)).astype(np.uint8)
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=2).astype(bool)
        masks.append(mask)
        polygons[region] = largest_polygon(mask)
    overlap_pixels = sum(
        int(np.logical_and(masks[left], masks[right]).sum())
        for left in range(len(masks))
        for right in range(left + 1, len(masks))
    )

    output = {
        "schemaVersion": "v3-reviewed-multiregion-spatial-prior-1",
        "createdAt": datetime.now().astimezone().isoformat(),
        "regions": list(REGIONS),
        "canvas": {"width": CANVAS[0], "height": CANVAS[1]},
        "method": "deduplicated reviewed ROI masks; mean probability; threshold 0.5; winner-takes-pixel",
        "scope": "low-confidence initial proposal for similarly oriented coronal CA1/CA3/DG stitched images",
        "humanReviewRequired": True,
        "overlapPixels": overlap_pixels,
        "validation": validation,
        "normalizedPolygons": polygons,
        "trainingSources": sources,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output_path), "validation": validation, "overlapPixels": overlap_pixels}, ensure_ascii=False))


if __name__ == "__main__":
    main()
