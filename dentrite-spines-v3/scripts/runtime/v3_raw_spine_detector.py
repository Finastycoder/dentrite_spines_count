#!/usr/bin/env python3
"""Raw-first dendritic spine detector development harness.

This module uses annotated TIFF files only to build point-level training truth.
Production inference consumes unmarked OIR/TIFF grayscale images and a narrow
dendrite corridor. No condition, region, or calibration factor is used by the
detector.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import tifffile
import torch
from bfio import BioReader
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree
from torch import nn
from torch.utils.data import DataLoader, Dataset

from project_config import PROJECT_ROOT, dataset_root

ROOT = dataset_root()
DATA_DIR = PROJECT_ROOT / "model_training" / "raw_detector"
PATCH_SIZE = 33
POINT_MATCH_TOLERANCE_PX = 6.0
NMS_RADIUS_PX = 6.5
DEFAULT_SCORE_THRESHOLD = 0.5333333333333333
DENSITY_CORRECTION_FACTOR = 1.0
PHYSICAL_PX_PER_UM = 4.8272

# ImageJ Cell Counter type-1 marker templates. The 3x4 dot is the point truth;
# the adjacent 9x3 glyph is intentionally ignored.
MARKER_DOT_TEMPLATE = np.array(
    [
        [0, 1, 1, 1],
        [1, 1, 1, 1],
        [0, 1, 1, 1],
    ],
    dtype=np.uint8,
)


@dataclass(frozen=True)
class SourceSample:
    sample_id: int
    mouse: str
    condition: str
    region: str
    folder: str
    annotated_tif: str
    raw_image: str
    crop_y: int
    crop_x: int
    crop_height: int
    crop_width: int
    marker_points: list[list[float]]
    candidate_count: int
    matched_marker_count: int


@dataclass(frozen=True)
class DetectorConfig:
    patch_size: int = PATCH_SIZE
    crop_margin_px: int = 48
    corridor_link_px: float = 32.0
    corridor_half_width_px: int = 18
    fine_sigma: float = 0.7
    coarse_sigma: float = 2.5
    peak_window_px: int = 3
    peak_threshold_mad: float = 0.0
    match_tolerance_px: float = POINT_MATCH_TOLERANCE_PX
    negative_exclusion_px: float = 7.0


def natural_key(text: str) -> list[object]:
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", text)]


def parse_mouse_condition(folder: str) -> tuple[str, str]:
    mouse_match = re.match(r"(\d+)#", folder)
    mouse = mouse_match.group(1) if mouse_match else "unknown"
    if "unshocked" in folder.lower():
        condition = "Unshocked"
    elif "shocked" in folder.lower():
        condition = "Shocked"
    else:
        condition = "Unknown"
    return mouse, condition


def parse_region(tif_path: Path) -> str | None:
    matches = re.findall(r"CA1|CA3|DG", tif_path.stem, flags=re.IGNORECASE)
    if matches:
        return matches[-1].upper()
    matches = re.findall(r"CA1|CA3|DG", tif_path.parent.name, flags=re.IGNORECASE)
    return matches[-1].upper() if matches else None


def color_annotation_mask(rgb: np.ndarray) -> np.ndarray:
    rgb8 = rgb[..., :3].astype(np.uint8, copy=False)
    hsv = cv2.cvtColor(rgb8, cv2.COLOR_RGB2HSV)
    spread = rgb8.max(axis=2).astype(np.int16) - rgb8.min(axis=2).astype(np.int16)
    return (hsv[..., 1] > 45) & (hsv[..., 2] > 45) & (spread > 25)


def _template_hits_sparse(mask: np.ndarray, template: np.ndarray) -> list[tuple[float, float]]:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return []
    colored = set(zip(ys.tolist(), xs.tolist()))
    on_pixels = list(zip(*np.where(template)))
    first_dy, first_dx = on_pixels[0]
    anchors: set[tuple[int, int]] = set()
    for py, px in colored:
        anchor = (py - int(first_dy), px - int(first_dx))
        if anchor in anchors:
            continue
        y0, x0 = anchor
        if all((y0 + int(dy), x0 + int(dx)) in colored for dy, dx in on_pixels):
            anchors.add(anchor)
    cy = (template.shape[0] - 1) / 2.0
    cx = (template.shape[1] - 1) / 2.0
    return sorted((y + cy, x + cx) for y, x in anchors)


def spatial_nms(points: Iterable[tuple[float, float]], radius: float) -> np.ndarray:
    kept: list[tuple[float, float]] = []
    radius_sq = radius * radius
    for point in sorted(points):
        if all((point[0] - q[0]) ** 2 + (point[1] - q[1]) ** 2 > radius_sq for q in kept):
            kept.append(point)
    return np.asarray(kept, dtype=np.float32).reshape((-1, 2))


def extract_marker_points(tif_path: Path) -> np.ndarray:
    image = tifffile.imread(tif_path)
    if image.ndim != 3 or image.shape[-1] < 3:
        return np.empty((0, 2), dtype=np.float32)
    mask = color_annotation_mask(image)
    hits = _template_hits_sparse(mask, MARKER_DOT_TEMPLATE)
    return spatial_nms(hits, radius=3.0)


def raw_image_for_tif(tif_path: Path) -> Path | None:
    same_stem = tif_path.with_suffix(".oir")
    if same_stem.exists():
        return same_stem
    stitch = tif_path.parent / "Stitch_A01_G001.oir"
    if stitch.exists():
        return stitch
    oirs = sorted(tif_path.parent.glob("*.oir"), key=lambda p: natural_key(p.name))
    return oirs[0] if oirs else None


def inventory_annotated_samples(root: Path = ROOT) -> list[tuple[Path, Path, str, str, str]]:
    rows: list[tuple[Path, Path, str, str, str]] = []
    for folder in sorted(root.iterdir(), key=lambda p: natural_key(p.name)):
        if not folder.is_dir() or not re.search(r"60x", folder.name, flags=re.IGNORECASE):
            continue
        mouse, condition = parse_mouse_condition(folder.name)
        for tif_path in sorted(folder.glob("*.tif*"), key=lambda p: natural_key(p.name)):
            lower = tif_path.name.lower()
            if any(token in lower for token in ("analysis", "detected", "overlay", "mask", "qc")):
                continue
            region = parse_region(tif_path)
            raw_path = raw_image_for_tif(tif_path)
            if region is None or raw_path is None:
                continue
            rows.append((tif_path, raw_path, mouse, condition, region))
    return rows


def read_raw_crop(raw_path: Path, bounds: tuple[int, int, int, int]) -> np.ndarray:
    y0, y1, x0, x1 = bounds
    if raw_path.suffix.lower() == ".oir":
        with BioReader(str(raw_path)) as reader:
            y1 = min(y1, int(reader.Y))
            x1 = min(x1, int(reader.X))
            image = np.asarray(reader[y0:y1, x0:x1]).squeeze()
    else:
        image = tifffile.imread(raw_path)
        image = np.squeeze(image)[y0:y1, x0:x1]
    if image.ndim != 2:
        image = image.reshape((-1,) + image.shape[-2:]).max(axis=0)
    return image.astype(np.float32, copy=False)


def normalize_dark_foreground(raw: np.ndarray) -> np.ndarray:
    finite = np.isfinite(raw)
    valid = raw[finite] if finite.any() else raw.ravel()
    p1, p99 = np.percentile(valid, (1, 99))
    if p99 <= p1:
        p1, p99 = float(valid.min()), float(valid.max())
    return np.clip((p99 - raw) / (p99 - p1 + 1e-6), 0, 1).astype(np.float32)


def build_corridor_mask(
    points: np.ndarray,
    shape: tuple[int, int],
    link_distance: float,
    half_width: int,
) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    if len(points) == 0:
        return mask.astype(bool)
    tree = cKDTree(points)
    for a, b in tree.query_pairs(link_distance):
        p, q = points[a], points[b]
        cv2.line(
            mask,
            (int(round(p[1])), int(round(p[0]))),
            (int(round(q[1])), int(round(q[0]))),
            color=1,
            thickness=2,
        )
    for y, x in points:
        cv2.circle(mask, (int(round(x)), int(round(y))), 2, color=1, thickness=-1)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * half_width + 1, 2 * half_width + 1),
    )
    return cv2.dilate(mask, kernel).astype(bool)


def candidate_response(
    inverted: np.ndarray,
    fine_sigma: float,
    coarse_sigma: float,
) -> tuple[np.ndarray, float, float]:
    response = gaussian_filter(inverted, fine_sigma) - gaussian_filter(inverted, coarse_sigma)
    median = float(np.median(response))
    mad = float(1.4826 * np.median(np.abs(response - median)) + 1e-6)
    return response.astype(np.float32), median, mad


def generate_candidates(
    inverted: np.ndarray,
    corridor: np.ndarray,
    config: DetectorConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    response, median, mad = candidate_response(inverted, config.fine_sigma, config.coarse_sigma)
    local_max = maximum_filter(response, size=config.peak_window_px, mode="nearest")
    threshold = median + config.peak_threshold_mad * mad
    candidate_mask = (response == local_max) & (response > threshold) & corridor
    coords = np.column_stack(np.where(candidate_mask)).astype(np.float32)
    scores = response[candidate_mask].astype(np.float32)
    response_z = np.clip((response - median) / (5.0 * mad), -1.0, 1.0).astype(np.float32)
    return coords, scores, response_z


def match_truth_to_candidates(
    truth: np.ndarray,
    candidates: np.ndarray,
    tolerance: float,
) -> tuple[set[int], np.ndarray]:
    if len(truth) == 0 or len(candidates) == 0:
        return set(), np.full(len(candidates), np.inf, dtype=np.float32)
    candidate_tree = cKDTree(candidates)
    k = min(12, len(candidates))
    distances, indices = candidate_tree.query(truth, k=k)
    distances = np.atleast_2d(distances)
    indices = np.atleast_2d(indices)
    if len(truth) == 1:
        distances = distances.reshape((1, -1))
        indices = indices.reshape((1, -1))
    proposals: list[tuple[float, int, int]] = []
    for truth_idx in range(len(truth)):
        for distance, candidate_idx in zip(distances[truth_idx], indices[truth_idx]):
            if distance <= tolerance:
                proposals.append((float(distance), truth_idx, int(candidate_idx)))
    assigned_truth: set[int] = set()
    assigned_candidates: set[int] = set()
    for _, truth_idx, candidate_idx in sorted(proposals):
        if truth_idx in assigned_truth or candidate_idx in assigned_candidates:
            continue
        assigned_truth.add(truth_idx)
        assigned_candidates.add(candidate_idx)
    truth_tree = cKDTree(truth)
    nearest_truth_distance = truth_tree.query(candidates, k=1)[0].astype(np.float32)
    return assigned_candidates, nearest_truth_distance


def extract_patches(
    inverted: np.ndarray,
    response_z: np.ndarray,
    candidates: np.ndarray,
    patch_size: int,
) -> np.ndarray:
    radius = patch_size // 2
    inv_pad = np.pad(inverted, radius, mode="reflect")
    response_pad = np.pad(response_z, radius, mode="reflect")
    patches = np.empty((len(candidates), 2, patch_size, patch_size), dtype=np.uint8)
    for index, (y_float, x_float) in enumerate(candidates):
        y = int(round(float(y_float))) + radius
        x = int(round(float(x_float))) + radius
        inv_patch = inv_pad[y - radius : y + radius + 1, x - radius : x + radius + 1]
        response_patch = response_pad[y - radius : y + radius + 1, x - radius : x + radius + 1]
        patches[index, 0] = np.clip(inv_patch * 255.0, 0, 255).astype(np.uint8)
        patches[index, 1] = np.clip((response_patch + 1.0) * 127.5, 0, 255).astype(np.uint8)
    return patches


def build_point_dataset(
    root: Path,
    output_npz: Path,
    output_json: Path,
    config: DetectorConfig,
) -> None:
    all_patches: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_sample_indices: list[np.ndarray] = []
    all_candidate_coords: list[np.ndarray] = []
    all_candidate_response: list[np.ndarray] = []
    samples: list[SourceSample] = []

    inventory = inventory_annotated_samples(root)
    print(f"Annotated source files: {len(inventory)}", flush=True)
    for tif_path, raw_path, mouse, condition, region in inventory:
        marker_points = extract_marker_points(tif_path)
        if len(marker_points) < 3:
            continue
        y0 = max(0, int(math.floor(marker_points[:, 0].min())) - config.crop_margin_px)
        y1 = int(math.ceil(marker_points[:, 0].max())) + config.crop_margin_px + 1
        x0 = max(0, int(math.floor(marker_points[:, 1].min())) - config.crop_margin_px)
        x1 = int(math.ceil(marker_points[:, 1].max())) + config.crop_margin_px + 1
        raw = read_raw_crop(raw_path, (y0, y1, x0, x1))
        crop_points = marker_points - np.array([y0, x0], dtype=np.float32)
        inverted = normalize_dark_foreground(raw)
        corridor = build_corridor_mask(
            crop_points,
            inverted.shape,
            config.corridor_link_px,
            config.corridor_half_width_px,
        )
        candidates, response_scores, response_z = generate_candidates(inverted, corridor, config)
        positives, nearest_truth = match_truth_to_candidates(
            crop_points,
            candidates,
            config.match_tolerance_px,
        )
        labels = np.full(len(candidates), -1, dtype=np.int8)
        if positives:
            labels[np.fromiter(sorted(positives), dtype=np.int64)] = 1
        labels[nearest_truth > config.negative_exclusion_px] = 0
        patches = extract_patches(inverted, response_z, candidates, config.patch_size)
        sample_id = len(samples)
        samples.append(
            SourceSample(
                sample_id=sample_id,
                mouse=mouse,
                condition=condition,
                region=region,
                folder=tif_path.parent.name,
                annotated_tif=str(tif_path),
                raw_image=str(raw_path),
                crop_y=y0,
                crop_x=x0,
                crop_height=int(raw.shape[0]),
                crop_width=int(raw.shape[1]),
                marker_points=crop_points.astype(float).tolist(),
                candidate_count=len(candidates),
                matched_marker_count=len(positives),
            )
        )
        all_patches.append(patches)
        all_labels.append(labels)
        all_sample_indices.append(np.full(len(candidates), sample_id, dtype=np.int16))
        all_candidate_coords.append(candidates.astype(np.float32))
        all_candidate_response.append(response_scores.astype(np.float32))
        print(
            f"{sample_id:03d} {mouse} {region} {tif_path.name}: "
            f"truth={len(marker_points)} matched={len(positives)} candidates={len(candidates)}",
            flush=True,
        )
        del raw, inverted, corridor, candidates, response_z, patches
        gc.collect()

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        patches=np.concatenate(all_patches, axis=0),
        labels=np.concatenate(all_labels, axis=0),
        sample_indices=np.concatenate(all_sample_indices, axis=0),
        candidate_coords=np.concatenate(all_candidate_coords, axis=0),
        candidate_response=np.concatenate(all_candidate_response, axis=0),
    )
    output_json.write_text(
        json.dumps(
            {
                "config": asdict(config),
                "samples": [asdict(sample) for sample in samples],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {output_npz}", flush=True)
    print(f"Wrote {output_json}", flush=True)


class PatchDataset(Dataset):
    def __init__(self, patches: np.ndarray, labels: np.ndarray, indices: np.ndarray, augment: bool):
        self.patches = patches
        self.labels = labels
        self.indices = indices.astype(np.int64)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        patch = self.patches[self.indices[item]].astype(np.float32) / 255.0
        patch[1] = patch[1] * 2.0 - 1.0
        # Normalize each local field independently so that acquisition-level
        # brightness and contrast cannot act as mouse or condition proxies.
        for channel in range(patch.shape[0]):
            median = float(np.median(patch[channel]))
            mad = float(1.4826 * np.median(np.abs(patch[channel] - median)) + 0.03)
            patch[channel] = np.clip((patch[channel] - median) / (3.0 * mad), -1.0, 1.0)
        if self.augment:
            k = random.randrange(4)
            patch = np.rot90(patch, k=k, axes=(1, 2)).copy()
            if random.random() < 0.5:
                patch = patch[:, :, ::-1].copy()
            if random.random() < 0.7:
                gain = random.uniform(0.75, 1.25)
                offset = random.uniform(-0.12, 0.12)
                patch[0] = np.clip(patch[0] * gain + offset, -1, 1)
            if random.random() < 0.35:
                noise = np.random.normal(0.0, random.uniform(0.01, 0.05), patch.shape).astype(np.float32)
                patch = np.clip(patch + noise, -1, 1)
        label = np.float32(self.labels[self.indices[item]])
        return torch.from_numpy(patch), torch.tensor(label)


class TinySpineCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.full_resolution = nn.Sequential(
            nn.Conv2d(2, 24, 3, padding=1),
            nn.GroupNorm(6, 24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.context = nn.Sequential(
            nn.Conv2d(24, 40, 3, stride=2, padding=1),
            nn.GroupNorm(8, 40),
            nn.ReLU(inplace=True),
            nn.Conv2d(40, 48, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(24 + 64, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.10),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        full = self.full_resolution(x)
        center = full[:, :, full.shape[2] // 2, full.shape[3] // 2]
        context = self.context(full).mean(dim=(2, 3))
        return self.classifier(torch.cat([center, context], dim=1)).squeeze(1)


def balanced_training_indices(
    labels: np.ndarray,
    sample_indices: np.ndarray,
    train_samples: set[int],
    negative_ratio: float,
    seed: int,
) -> np.ndarray:
    eligible = np.isin(sample_indices, list(train_samples))
    positive = np.where(eligible & (labels == 1))[0]
    negative = np.where(eligible & (labels == 0))[0]
    rng = np.random.default_rng(seed)
    wanted_negative = min(len(negative), int(round(len(positive) * negative_ratio)))
    selected_negative = rng.choice(negative, size=wanted_negative, replace=False)
    return np.concatenate([positive, selected_negative])


def train_model(
    patches: np.ndarray,
    labels: np.ndarray,
    sample_indices: np.ndarray,
    train_samples: set[int],
    epochs: int,
    seed: int,
    negative_ratio: float = 3.0,
) -> TinySpineCNN:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    model = TinySpineCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.5))
    eligible = np.isin(sample_indices, list(train_samples))
    positive_pool = np.where(eligible & (labels == 1))[0]
    negative_pool = np.where(eligible & (labels == 0))[0]
    hard_negative_pool: np.ndarray | None = None
    for epoch in range(epochs):
        rng = np.random.default_rng(seed + epoch)
        if epoch >= 2 and hard_negative_pool is None:
            negative_scores = score_indices(model, patches, negative_pool)
            hard_count = min(len(negative_pool), len(positive_pool) * 5)
            hard_negative_pool = negative_pool[np.argsort(negative_scores)[-hard_count:]]
            print(f"hard_negative_pool={len(hard_negative_pool)}", flush=True)
        if hard_negative_pool is None:
            wanted_negative = min(len(negative_pool), int(round(len(positive_pool) * negative_ratio)))
            selected_negative = rng.choice(negative_pool, size=wanted_negative, replace=False)
        else:
            random_count = min(len(negative_pool), len(positive_pool))
            random_negative = rng.choice(negative_pool, size=random_count, replace=False)
            selected_negative = np.unique(np.concatenate([hard_negative_pool, random_negative]))
        indices = np.concatenate([positive_pool, selected_negative])
        rng.shuffle(indices)
        loader = DataLoader(
            PatchDataset(patches, labels, indices, augment=True),
            batch_size=256,
            shuffle=False,
            num_workers=0,
        )
        model.train()
        running_loss = 0.0
        seen = 0
        for batch, target in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = loss_fn(logits, target)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(batch)
            seen += len(batch)
        print(f"epoch={epoch + 1} loss={running_loss / max(seen, 1):.5f} n={seen}", flush=True)
    return model


def score_indices(model: TinySpineCNN, patches: np.ndarray, indices: np.ndarray) -> np.ndarray:
    dataset = PatchDataset(patches, np.zeros(len(patches), dtype=np.int8), indices, augment=False)
    loader = DataLoader(dataset, batch_size=512, shuffle=False, num_workers=0)
    model.eval()
    output: list[np.ndarray] = []
    with torch.no_grad():
        for batch, _ in loader:
            output.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(output) if output else np.empty(0, dtype=np.float32)


def score_nms(coords: np.ndarray, scores: np.ndarray, threshold: float, radius: float) -> np.ndarray:
    eligible = np.where(scores >= threshold)[0]
    order = eligible[np.argsort(scores[eligible])[::-1]]
    kept: list[int] = []
    radius_sq = radius * radius
    cell_size = max(radius, 1.0)
    grid: dict[tuple[int, int], list[int]] = {}
    for index in order:
        point = coords[index]
        cell_y = int(math.floor(float(point[0]) / cell_size))
        cell_x = int(math.floor(float(point[1]) / cell_size))
        neighbors: list[int] = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                neighbors.extend(grid.get((cell_y + dy, cell_x + dx), ()))
        if any(float(np.sum((point - coords[other]) ** 2)) <= radius_sq for other in neighbors):
            continue
        kept.append(int(index))
        grid.setdefault((cell_y, cell_x), []).append(int(index))
    return np.asarray(kept, dtype=np.int64)


def match_prediction_counts(truth: np.ndarray, predicted: np.ndarray, tolerance: float) -> tuple[int, int, int]:
    if len(truth) == 0:
        return 0, len(predicted), 0
    if len(predicted) == 0:
        return 0, 0, len(truth)
    tree = cKDTree(predicted)
    k = min(12, len(predicted))
    distances, indices = tree.query(truth, k=k)
    distances = np.asarray(distances).reshape((len(truth), -1))
    indices = np.asarray(indices).reshape((len(truth), -1))
    proposals: list[tuple[float, int, int]] = []
    for truth_idx in range(len(truth)):
        for distance, prediction_idx in zip(distances[truth_idx], indices[truth_idx]):
            if distance <= tolerance:
                proposals.append((float(distance), truth_idx, int(prediction_idx)))
    used_truth: set[int] = set()
    used_predictions: set[int] = set()
    for _, truth_idx, prediction_idx in sorted(proposals):
        if truth_idx in used_truth or prediction_idx in used_predictions:
            continue
        used_truth.add(truth_idx)
        used_predictions.add(prediction_idx)
    tp = len(used_truth)
    return tp, len(predicted) - tp, len(truth) - tp


def cross_validate(
    dataset_npz: Path,
    dataset_json: Path,
    output_dir: Path,
    epochs: int,
    resume_models: bool = False,
) -> None:
    arrays = np.load(dataset_npz)
    patches = arrays["patches"]
    labels = arrays["labels"]
    sample_indices = arrays["sample_indices"]
    candidate_coords = arrays["candidate_coords"]
    metadata = json.loads(dataset_json.read_text(encoding="utf-8"))
    samples = metadata["samples"]
    mice = sorted({sample["mouse"] for sample in samples}, key=natural_key)
    preferred_pairs = [("626", "634"), ("628", "635"), ("629", "637")]
    folds = [pair for pair in preferred_pairs if all(mouse in mice for mouse in pair)]
    covered_mice = {mouse for fold in folds for mouse in fold}
    folds.extend((mouse,) for mouse in mice if mouse not in covered_mice)
    if not folds:
        raise RuntimeError("No mouse-level folds could be constructed")
    output_dir.mkdir(parents=True, exist_ok=True)
    oof_scores = np.full(len(labels), np.nan, dtype=np.float32)
    fold_rows: list[dict] = []
    for fold_index, held_out_mice in enumerate(folds):
        test_samples = {
            int(sample["sample_id"])
            for sample in samples
            if sample["mouse"] in held_out_mice
        }
        train_samples = {int(sample["sample_id"]) for sample in samples} - test_samples
        print(f"fold={fold_index + 1} held_out={','.join(held_out_mice)}", flush=True)
        model_path = output_dir / f"fold_{fold_index + 1}_{'_'.join(held_out_mice)}.pt"
        trained_new = not (resume_models and model_path.exists())
        if not trained_new:
            model = TinySpineCNN()
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
            state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
            model.load_state_dict(state_dict)
            print(f"loaded={model_path}", flush=True)
        else:
            model = train_model(
                patches,
                labels,
                sample_indices,
                train_samples,
                epochs=epochs,
                seed=20260710 + fold_index,
            )
        test_indices = np.where(np.isin(sample_indices, list(test_samples)))[0]
        oof_scores[test_indices] = score_indices(model, patches, test_indices)
        if trained_new:
            torch.save(model.state_dict(), model_path)
        fold_rows.append(
            {
                "fold": fold_index + 1,
                "held_out_mice": list(held_out_mice),
                "train_samples": len(train_samples),
                "test_samples": len(test_samples),
                "model": str(model_path),
            }
        )
        del model
        gc.collect()

    thresholds = np.unique(
        np.concatenate([np.linspace(0.05, 0.95, 37), np.asarray([DEFAULT_SCORE_THRESHOLD])])
    )
    threshold_rows: list[dict] = []
    for threshold in thresholds:
        tp = fp = fn = 0
        count_abs_error = 0.0
        count_error = 0.0
        sample_count = 0
        for sample in samples:
            sample_id = int(sample["sample_id"])
            indices = np.where(sample_indices == sample_id)[0]
            scores = oof_scores[indices]
            if not np.isfinite(scores).all():
                continue
            kept_local = score_nms(
                candidate_coords[indices],
                scores,
                threshold=float(threshold),
                radius=NMS_RADIUS_PX,
            )
            predicted = candidate_coords[indices][kept_local]
            truth = np.asarray(sample["marker_points"], dtype=np.float32)
            sample_tp, sample_fp, sample_fn = match_prediction_counts(
                truth,
                predicted,
                tolerance=POINT_MATCH_TOLERANCE_PX,
            )
            tp += sample_tp
            fp += sample_fp
            fn += sample_fn
            error = len(predicted) - len(truth)
            count_error += error
            count_abs_error += abs(error)
            sample_count += 1
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        threshold_rows.append(
            {
                "threshold": float(threshold),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "mean_count_bias": count_error / max(sample_count, 1),
                "mean_count_mae": count_abs_error / max(sample_count, 1),
            }
        )
    best = max(threshold_rows, key=lambda row: row["f1"])
    print("best", json.dumps(best, indent=2), flush=True)

    sample_rows: list[dict] = []
    threshold = float(best["threshold"])
    for sample in samples:
        sample_id = int(sample["sample_id"])
        indices = np.where(sample_indices == sample_id)[0]
        scores = oof_scores[indices]
        if not np.isfinite(scores).all():
            continue
        kept_local = score_nms(
            candidate_coords[indices],
            scores,
            threshold=threshold,
            radius=NMS_RADIUS_PX,
        )
        predicted = candidate_coords[indices][kept_local]
        truth = np.asarray(sample["marker_points"], dtype=np.float32)
        tp, fp, fn = match_prediction_counts(truth, predicted, POINT_MATCH_TOLERANCE_PX)
        sample_rows.append(
            {
                "sample_id": sample_id,
                "mouse": sample["mouse"],
                "condition": sample["condition"],
                "region": sample["region"],
                "folder": sample["folder"],
                "annotated_tif": sample["annotated_tif"],
                "truth_count": len(truth),
                "predicted_count": len(predicted),
                "count_error": len(predicted) - len(truth),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )
    report = {
        "dataset": str(dataset_npz),
        "operating_point_selection": "exploratory_oof_not_independent_test",
        "nms_radius_px": NMS_RADIUS_PX,
        "default_score_threshold": DEFAULT_SCORE_THRESHOLD,
        "density_correction_factor": DENSITY_CORRECTION_FACTOR,
        "physical_px_per_um": PHYSICAL_PX_PER_UM,
        "folds": fold_rows,
        "best_threshold": best,
        "threshold_sweep": threshold_rows,
        "samples": sample_rows,
    }
    (output_dir / "cross_validation_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    np.save(output_dir / "oof_scores.npy", oof_scores)


def train_final_model(
    dataset_npz: Path,
    dataset_json: Path,
    output_path: Path,
    epochs: int,
) -> None:
    arrays = np.load(dataset_npz)
    metadata = json.loads(dataset_json.read_text(encoding="utf-8"))
    all_samples = {int(sample["sample_id"]) for sample in metadata["samples"]}
    model = train_model(
        arrays["patches"],
        arrays["labels"],
        arrays["sample_indices"],
        all_samples,
        epochs=epochs,
        seed=20260710,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_class": "TinySpineCNN",
            "patch_size": PATCH_SIZE,
            "score_threshold": DEFAULT_SCORE_THRESHOLD,
            "nms_radius_px": NMS_RADIUS_PX,
            "point_match_tolerance_px": POINT_MATCH_TOLERANCE_PX,
            "density_correction_factor": DENSITY_CORRECTION_FACTOR,
            "physical_px_per_um": PHYSICAL_PX_PER_UM,
            "training_metadata": str(dataset_json),
            "production_ready": False,
            "validation_scope": "marker_guided_corridor_only",
        },
        output_path,
    )
    print(f"Wrote {output_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Develop raw-first v3 spine detector")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build-dataset")
    build_parser.add_argument("--root", type=Path, default=ROOT)
    build_parser.add_argument("--output", type=Path, default=DATA_DIR / "point_candidates.npz")
    build_parser.add_argument("--metadata", type=Path, default=DATA_DIR / "point_candidates.json")
    build_parser.add_argument("--corridor-half-width", type=int, default=18)

    cv_parser = subparsers.add_parser("cross-validate")
    cv_parser.add_argument("--dataset", type=Path, default=DATA_DIR / "point_candidates.npz")
    cv_parser.add_argument("--metadata", type=Path, default=DATA_DIR / "point_candidates.json")
    cv_parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "cross_validation")
    cv_parser.add_argument("--epochs", type=int, default=8)
    cv_parser.add_argument("--resume-models", action="store_true")

    train_parser = subparsers.add_parser("train-final")
    train_parser.add_argument("--dataset", type=Path, default=DATA_DIR / "point_candidates.npz")
    train_parser.add_argument("--metadata", type=Path, default=DATA_DIR / "point_candidates.json")
    train_parser.add_argument("--output", type=Path, default=DATA_DIR / "raw_spine_cnn.pt")
    train_parser.add_argument("--epochs", type=int, default=10)

    args = parser.parse_args()
    if args.command == "build-dataset":
        build_point_dataset(
            args.root,
            args.output,
            args.metadata,
            DetectorConfig(corridor_half_width_px=args.corridor_half_width),
        )
    elif args.command == "cross-validate":
        cross_validate(
            args.dataset,
            args.metadata,
            args.output_dir,
            args.epochs,
            resume_models=args.resume_models,
        )
    elif args.command == "train-final":
        train_final_model(args.dataset, args.metadata, args.output, args.epochs)


if __name__ == "__main__":
    main()
