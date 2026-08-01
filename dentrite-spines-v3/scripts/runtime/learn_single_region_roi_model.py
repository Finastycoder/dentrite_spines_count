#!/usr/bin/env python3
"""Learn an image-content tissue ROI model from confirmed Module 1 reviews.

The model intentionally excludes folder, mouse, condition, region label, and
pixel coordinates.  It only sees grayscale intensity/texture features.  Its
outputs are pending proposals and can never overwrite confirmed review states.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "roi_manifest.json"
STATE_DIR = ROOT / "saved_rois"
OUTPUT_PATH = ROOT / "pending_proposals_v2.json"
CHECKPOINT_PATH = ROOT / "single_region_tissue_model_v2.pt"
QC_PATH = ROOT / "pending_proposals_v2_qc.png"
SCHEMA = "v3-pending-roi-proposals-2"
MODEL_ID = "single-region-tissue-mlp-v2"
SEED = 20260717
MAX_DIM = 384
MIN_VALIDATION_IOU = 0.45


@dataclass
class Example:
    image_id: str
    folder_name: str
    region: str
    image: np.ndarray
    mask: np.ndarray
    original_width: int
    original_height: int


class PixelMLP(nn.Module):
    def __init__(self, feature_count: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_count, 24),
            nn.ReLU(),
            nn.Linear(24, 12),
            nn.ReLU(),
            nn.Linear(12, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def latest_state_files() -> list[Path]:
    return sorted(STATE_DIR.glob("*_latest.json"))


def state_hashes() -> dict[str, str]:
    return {path.name: sha256(path) for path in latest_state_files()}


def load_inputs() -> tuple[dict, dict[str, dict], dict[str, str]]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    states: dict[str, dict] = {}
    for path in latest_state_files():
        payload = json.loads(path.read_text(encoding="utf-8"))
        states[payload["imageId"]] = payload
    return manifest, states, state_hashes()


def resize_shape(width: int, height: int, max_dim: int = MAX_DIM) -> tuple[int, int]:
    scale = min(1.0, max_dim / max(width, height))
    return max(32, int(round(width * scale))), max(32, int(round(height * scale)))


def load_gray(item: dict) -> np.ndarray:
    path = ROOT / item["baseImage"]
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Cannot read base image: {path}")
    width, height = resize_shape(image.shape[1], image.shape[0])
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def polygon_mask(points: list[dict], original_width: int, original_height: int,
                 target_width: int, target_height: int) -> np.ndarray:
    if len(points) < 3:
        raise ValueError("ROI polygon has fewer than three points")
    xy = np.array(
        [[p["x"] * target_width / original_width,
          p["y"] * target_height / original_height] for p in points],
        dtype=np.float32,
    )
    xy[:, 0] = np.clip(xy[:, 0], 0, target_width - 1)
    xy[:, 1] = np.clip(xy[:, 1], 0, target_height - 1)
    mask = np.zeros((target_height, target_width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(xy).astype(np.int32)], 1)
    return mask


def confirmed_examples(manifest: dict, states: dict[str, dict]) -> list[Example]:
    item_map = {item["id"]: item for item in manifest["items"]}
    examples: list[Example] = []
    for image_id, state in sorted(states.items()):
        if not state.get("confirmed") or not state.get("included"):
            continue
        item = item_map.get(image_id)
        if not item or len(item.get("expectedRegions", [])) != 1:
            continue
        region = item["expectedRegions"][0]
        points = state.get("rois", {}).get(region, {}).get("originalPixelPoints", [])
        image = load_gray(item)
        original = item["originalSize"]
        mask = polygon_mask(points, original["width"], original["height"], image.shape[1], image.shape[0])
        examples.append(
            Example(
                image_id=image_id,
                folder_name=item["folderName"],
                region=region,
                image=image,
                mask=mask,
                original_width=original["width"],
                original_height=original["height"],
            )
        )
    return examples


def robust_unit(array: np.ndarray) -> np.ndarray:
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return np.zeros_like(array, dtype=np.float32)
    low, high = np.percentile(finite, [1, 99])
    if high <= low + 1e-7:
        return np.zeros_like(array, dtype=np.float32)
    return np.clip((array - low) / (high - low), 0, 1).astype(np.float32)


def features_from_gray(gray_u8: np.ndarray) -> np.ndarray:
    gray = robust_unit(gray_u8.astype(np.float32))
    means = [cv2.GaussianBlur(gray, (0, 0), sigma) for sigma in (1.5, 4.0, 10.0)]
    stds = []
    for sigma, mean in zip((1.5, 4.0, 10.0), means):
        square_mean = cv2.GaussianBlur(gray * gray, (0, 0), sigma)
        stds.append(np.sqrt(np.maximum(square_mean - mean * mean, 0)))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = robust_unit(cv2.magnitude(gx, gy))
    laplacian = robust_unit(np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3)))
    dark_detail_1 = robust_unit(np.maximum(means[1] - gray, 0))
    dark_detail_2 = robust_unit(np.maximum(means[2] - gray, 0))
    channels = [gray, *means, *[robust_unit(x) for x in stds], gradient, laplacian,
                dark_detail_1, dark_detail_2]
    return np.stack(channels, axis=-1).astype(np.float32)


def sample_training(examples: list[Example], per_class_per_image: int = 3000) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    for example in examples:
        feature = features_from_gray(example.image).reshape(-1, 11)
        labels = example.mask.reshape(-1)
        for value in (0, 1):
            indices = np.flatnonzero(labels == value)
            count = min(per_class_per_image, len(indices))
            if count == 0:
                continue
            chosen = rng.choice(indices, size=count, replace=False)
            all_x.append(feature[chosen])
            all_y.append(labels[chosen].astype(np.float32))
    if not all_x:
        raise RuntimeError("No labeled training pixels")
    x = np.concatenate(all_x, axis=0)
    y = np.concatenate(all_y, axis=0)
    order = rng.permutation(len(x))
    return x[order], y[order]


def train_model(examples: list[Example], label: str) -> tuple[PixelMLP, np.ndarray, np.ndarray]:
    x, y = sample_training(examples)
    mean = x.mean(axis=0).astype(np.float32)
    std = np.maximum(x.std(axis=0), 1e-4).astype(np.float32)
    x = (x - mean) / std
    generator = torch.Generator().manual_seed(SEED)
    model = PixelMLP(x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    x_tensor = torch.from_numpy(x)
    y_tensor = torch.from_numpy(y)
    batch_size = 4096
    print(f"[{label}] {len(examples)} images, {len(x)} labeled pixels", flush=True)
    model.train()
    for epoch in range(45):
        permutation = torch.randperm(len(x_tensor), generator=generator)
        running = 0.0
        for start in range(0, len(x_tensor), batch_size):
            idx = permutation[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_tensor[idx]), y_tensor[idx])
            loss.backward()
            optimizer.step()
            running += float(loss.detach()) * len(idx)
        if epoch in (0, 14, 29, 44):
            print(f"[{label}] epoch {epoch + 1}/45 loss={running / len(x_tensor):.4f}", flush=True)
    model.eval()
    return model, mean, std


def predict_probability(model: PixelMLP, mean: np.ndarray, std: np.ndarray,
                        gray: np.ndarray) -> np.ndarray:
    feature = features_from_gray(gray)
    flat = ((feature.reshape(-1, feature.shape[-1]) - mean) / std).astype(np.float32)
    probabilities: list[np.ndarray] = []
    with torch.no_grad():
        tensor = torch.from_numpy(flat)
        for start in range(0, len(tensor), 65536):
            probabilities.append(torch.sigmoid(model(tensor[start:start + 65536])).numpy())
    return np.concatenate(probabilities).reshape(gray.shape)


def canonical_mask(probability: np.ndarray, threshold: float) -> np.ndarray:
    mask = (probability >= threshold).astype(np.uint8)
    scale = max(3, int(round(min(mask.shape) * 0.018)))
    if scale % 2 == 0:
        scale += 1
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (scale, scale))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    open_size = max(3, scale // 3)
    if open_size % 2 == 0:
        open_size += 1
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return np.zeros_like(mask)
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(np.argmax(areas)) + 1
    result = (labels == largest).astype(np.uint8)
    smooth_sigma = max(1.0, min(result.shape) * 0.008)
    softened = cv2.GaussianBlur(result.astype(np.float32), (0, 0), smooth_sigma)
    result = (softened >= 0.5).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(result, 8)
    if count <= 1:
        return np.zeros_like(result)
    largest = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    return (labels == largest).astype(np.uint8)


def iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    intersection = np.count_nonzero((mask_a > 0) & (mask_b > 0))
    union = np.count_nonzero((mask_a > 0) | (mask_b > 0))
    return intersection / union if union else 0.0


def grouped_validation(examples: list[Example]) -> tuple[dict, float]:
    groups = sorted({example.folder_name for example in examples})
    if len(groups) < 2:
        raise RuntimeError("Grouped validation needs at least two reviewed folders")
    out_of_fold: list[tuple[Example, np.ndarray]] = []
    fold_details = []
    for fold_index, group in enumerate(groups, 1):
        train = [example for example in examples if example.folder_name != group]
        valid = [example for example in examples if example.folder_name == group]
        model, mean, std = train_model(train, f"fold {fold_index}/{len(groups)}")
        fold_05 = []
        for example in valid:
            probability = predict_probability(model, mean, std, example.image)
            out_of_fold.append((example, probability))
            fold_05.append(iou(canonical_mask(probability, 0.5), example.mask))
        fold_details.append({
            "heldOutFolder": group,
            "imageIds": [example.image_id for example in valid],
            "meanIouAt0_5": float(np.mean(fold_05)),
        })
    thresholds = np.linspace(0.25, 0.75, 21)
    threshold_scores = []
    for threshold in thresholds:
        scores = [iou(canonical_mask(probability, float(threshold)), example.mask)
                  for example, probability in out_of_fold]
        threshold_scores.append((float(np.mean(scores)), float(threshold), scores))
    mean_iou, threshold, scores = max(threshold_scores, key=lambda item: item[0])
    validation = {
        "strategy": "leave-one-folder-out",
        "groups": len(groups),
        "images": len(examples),
        "selectedThreshold": threshold,
        "meanIou": mean_iou,
        "medianIou": float(np.median(scores)),
        "minimumIou": float(np.min(scores)),
        "perImage": [
            {"imageId": example.image_id, "region": example.region, "iou": float(score)}
            for (example, _), score in zip(out_of_fold, scores)
        ],
        "folds": fold_details,
        "gate": MIN_VALIDATION_IOU,
        "passed": mean_iou >= MIN_VALIDATION_IOU,
    }
    return validation, threshold


def contour_points(mask: np.ndarray, original_width: int, original_height: int) -> list[dict]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    epsilon = max(1.0, 0.0035 * cv2.arcLength(contour, True))
    contour = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(contour) < 3:
        return []
    points = []
    for x, y in contour:
        original_x = int(round(float(x) * original_width / mask.shape[1]))
        original_y = int(round(float(y) * original_height / mask.shape[0]))
        points.append({
            "x": int(np.clip(original_x, 0, original_width - 1)),
            "y": int(np.clip(original_y, 0, original_height - 1)),
        })
    return points


def make_qc(rows: list[tuple[dict, np.ndarray, np.ndarray]]) -> None:
    if not rows:
        return
    thumb_width, thumb_height = 520, 230
    canvas = np.full((len(rows) * (thumb_height + 34), thumb_width, 3), 242, dtype=np.uint8)
    for row_index, (item, gray, mask) in enumerate(rows):
        scale = min(thumb_width / gray.shape[1], thumb_height / gray.shape[0])
        width = max(1, int(round(gray.shape[1] * scale)))
        height = max(1, int(round(gray.shape[0] * scale)))
        image = cv2.cvtColor(cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        mask_small = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        overlay = image.copy()
        overlay[mask_small > 0] = (70, 125, 225)
        image = cv2.addWeighted(image, 0.68, overlay, 0.32, 0)
        contours, _ = cv2.findContours(mask_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, (255, 255, 0), 1)
        y = row_index * (thumb_height + 34)
        canvas[y:y + height, :width] = image
        label = f"{item['expectedRegions'][0]} | {item['sourceName']} | pending learned proposal"
        cv2.putText(canvas, label, (6, y + thumb_height + 23), cv2.FONT_HERSHEY_SIMPLEX,
                    0.47, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.imwrite(str(QC_PATH), canvas)


def train_and_apply() -> dict:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    manifest, states, hashes_before = load_inputs()
    examples = confirmed_examples(manifest, states)
    if len(examples) < 6:
        raise RuntimeError(f"Need at least six included reviewed ROIs; found {len(examples)}")
    print(f"Loaded {len(examples)} reviewed ROIs; locked states={len(states)}", flush=True)
    validation, threshold = grouped_validation(examples)
    print(json.dumps(validation, ensure_ascii=False, indent=2), flush=True)
    if not validation["passed"]:
        raise RuntimeError(
            f"Grouped mean IoU {validation['meanIou']:.3f} did not meet {MIN_VALIDATION_IOU:.3f}; "
            "no pending proposals were written"
        )
    model, mean, std = train_model(examples, "final")
    checkpoint = {
        "modelId": MODEL_ID,
        "seed": SEED,
        "featureCount": 11,
        "featureDefinition": "grayscale intensity, Gaussian means/stds, gradient, Laplacian, dark detail",
        "forbiddenMetadataInputs": ["mouse", "condition", "region", "folder", "pixel coordinates"],
        "mean": mean,
        "std": std,
        "stateDict": model.state_dict(),
        "threshold": threshold,
        "validation": validation,
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    checkpoint_hash = sha256(CHECKPOINT_PATH)
    proposals = {}
    qc_rows = []
    for item in manifest["items"]:
        if item["id"] in states:
            continue
        gray = load_gray(item)
        probability = predict_probability(model, mean, std, gray)
        mask = canonical_mask(probability, threshold)
        area_fraction = float(mask.mean())
        original = item["originalSize"]
        points = contour_points(mask, original["width"], original["height"])
        qc_flags = ["mandatory_human_review", "single_region_image_content_model"]
        if item["expectedRegions"][0] in ("Ect", "PRh"):
            qc_flags.append("no_reviewed_ect_prh_training_roi")
        if area_fraction < 0.08 or area_fraction > 0.92 or len(points) < 3:
            qc_flags.append("implausible_geometry")
        inside = probability[mask > 0]
        outside = probability[mask == 0]
        margin = float(inside.mean() - outside.mean()) if inside.size and outside.size else 0.0
        region = item["expectedRegions"][0]
        proposals[item["id"]] = {
            "candidateRois": {
                region: {
                    "originalPixelPoints": points,
                    "source": "reviewed_roi_image_content_learning_v2",
                }
            },
            "confidence": "low",
            "modelId": MODEL_ID,
            "areaFraction": area_fraction,
            "probabilityMargin": margin,
            "qcFlags": qc_flags,
        }
        if len(qc_rows) < 12 or region in ("Ect", "PRh"):
            qc_rows.append((item, gray, mask))
    hashes_after = state_hashes()
    if hashes_after != hashes_before:
        raise RuntimeError("Confirmed latest review state changed during learning; refusing to write proposals")
    payload = {
        "schemaVersion": SCHEMA,
        "createdAtLocalTime": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "modelId": MODEL_ID,
        "productionReady": False,
        "humanReviewRequired": True,
        "modelInputs": "grayscale image-content features only",
        "forbiddenMetadataInputs": ["mouse", "condition", "region", "folder", "pixel coordinates"],
        "training": {
            "reviewedIncludedRois": len(examples),
            "reviewedExcludedStates": sum(1 for state in states.values() if not state.get("included")),
            "lockedStateCount": len(states),
            "regionsInTrainingAuditOnly": sorted({example.region for example in examples}),
        },
        "validation": validation,
        "checkpoint": CHECKPOINT_PATH.name,
        "checkpointSha256": checkpoint_hash,
        "lockedLatestStateSha256": hashes_before,
        "proposals": proposals,
    }
    temporary = OUTPUT_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(OUTPUT_PATH)
    make_qc(qc_rows)
    print(f"Wrote {len(proposals)} pending proposals to {OUTPUT_PATH}", flush=True)
    print(f"QC: {QC_PATH}", flush=True)
    return payload


def dry_run() -> None:
    manifest, states, hashes = load_inputs()
    examples = confirmed_examples(manifest, states)
    unlocked = [item for item in manifest["items"] if item["id"] not in states]
    groups = sorted({example.folder_name for example in examples})
    print(json.dumps({
        "manifestItems": len(manifest["items"]),
        "lockedStates": len(states),
        "lockedStateHashes": hashes,
        "trainingIncludedRois": len(examples),
        "trainingGroups": len(groups),
        "trainingRegionsAuditOnly": sorted({example.region for example in examples}),
        "pendingItems": len(unlocked),
        "pendingRegions": {
            region: sum(item["expectedRegions"][0] == region for item in unlocked)
            for region in manifest["regions"]
        },
    }, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--train-and-apply", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        dry_run()
    else:
        train_and_apply()


if __name__ == "__main__":
    main()
