#!/usr/bin/env python3
"""Train a shaft-aware spine patch CNN from reviewed points.

The network is initialized from scratch.  Every candidate is represented by a
65 x 65 patch in a local shaft frame with four channels:

1. source-normalized inverted intensity;
2. positive multi-scale difference-of-Gaussians response;
3. a rasterized shaft mask;
4. signed distance to the shaft mask.

Coordinates are consistently expressed as ``(y, x)``.  In an oriented patch,
the local tangent points to the right and the candidate-facing normal points
down.  Consequently, the nearest shaft appears above an off-shaft candidate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parent
REVIEW_DIR = ROOT / "spine_review"
TRUTH_DIR = REVIEW_DIR
DEFAULT_MANIFEST_PATH = TRUTH_DIR / "spine_review_manifest.json"
DEFAULT_STATE_PATH = TRUTH_DIR / "spine_review_state.json"
DEFAULT_ASSET_ROOT = REVIEW_DIR
DEFAULT_CANDIDATE_CACHE_DIR = REVIEW_DIR / "reviewed_model_training" / "candidate_cache"
DEFAULT_CHECKPOINT_PATH = REVIEW_DIR / "reviewed_model_training" / "shaft_aware_patch_net.pt"

PATCH_SIZE = 65
INPUT_CHANNELS = 4
DEFAULT_SEED = 20260716
POSITIVE_RADIUS_PX = 5.0
NEGATIVE_EXCLUSION_PX = 7.0
CHECKPOINT_SCHEMA = "v3-shaft-aware-spine-net-1"
CHANNEL_NAMES = (
    "source_normalized_inverted_intensity",
    "multiscale_dog",
    "shaft_mask",
    "shaft_signed_distance",
)


@dataclass(frozen=True)
class ShaftFrame:
    """Candidate-centered local frame in ``(y, x)`` coordinates."""

    anchor_yx: np.ndarray
    tangent_yx: np.ndarray
    normal_yx: np.ndarray
    segment_index: int
    shaft_distance_px: float


@dataclass(frozen=True)
class ShaftSource:
    source_id: str
    image: np.ndarray
    path_yx: np.ndarray


@dataclass(frozen=True)
class PatchExample:
    source_index: int
    candidate_yx: tuple[float, float]
    label: float
    offset_tn: tuple[float, float]


@dataclass(frozen=True)
class ModelConfig:
    in_channels: int = INPUT_CHANNELS
    base_channels: int = 16
    dropout: float = 0.10


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-4
    focal_gamma: float = 2.0
    offset_weight: float = 1.0
    smooth_l1_beta: float = 1.0
    positive_weight: float | None = None
    gradient_clip_norm: float = 5.0
    seed: int = DEFAULT_SEED
    cpu_threads: int = 4
    progress_every: int = 20


@dataclass(frozen=True)
class LossBreakdown:
    total: torch.Tensor
    classification: torch.Tensor
    localization: torch.Tensor
    valid_count: int
    positive_count: int


def set_deterministic(seed: int = DEFAULT_SEED, cpu_threads: int | None = None) -> None:
    """Seed all local RNGs and request deterministic PyTorch operations."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cpu_threads is not None:
        torch.set_num_threads(max(1, int(cpu_threads)))
    torch.use_deterministic_algorithms(True)


def _as_image(image: np.ndarray) -> np.ndarray:
    values = np.asarray(image)
    if values.ndim == 3:
        if values.shape[2] == 1:
            values = values[..., 0]
        elif values.shape[2] in (3, 4):
            values = cv2.cvtColor(values, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError(f"Unsupported image shape: {values.shape}")
    if values.ndim != 2 or min(values.shape) < 2:
        raise ValueError(f"Expected a two-dimensional source image, got {values.shape}")
    values = values.astype(np.float32, copy=False)
    if not np.isfinite(values).all():
        finite = values[np.isfinite(values)]
        replacement = float(np.median(finite)) if finite.size else 0.0
        values = np.nan_to_num(values, nan=replacement, posinf=replacement, neginf=replacement)
    return values


def source_normalized_inverted(
    image: np.ndarray,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
) -> np.ndarray:
    """Robustly normalize one complete source and invert dark foreground."""

    values = _as_image(image)
    low, high = np.percentile(values, [lower_percentile, upper_percentile])
    if not math.isfinite(float(low)) or not math.isfinite(float(high)) or high <= low + 1.0e-6:
        low = float(values.min())
        high = float(values.max())
    if high <= low + 1.0e-6:
        return np.zeros(values.shape, dtype=np.float32)
    normalized = np.clip((values - low) / (high - low), 0.0, 1.0)
    return np.ascontiguousarray(1.0 - normalized, dtype=np.float32)


def multiscale_dog(
    inverted: np.ndarray,
    scales: Sequence[tuple[float, float]] = ((0.7, 2.0), (1.2, 3.5), (2.0, 6.0)),
) -> np.ndarray:
    """Return one source-normalized channel containing positive DoG responses."""

    values = _as_image(inverted)
    responses = []
    for inner_sigma, outer_sigma in scales:
        if inner_sigma <= 0.0 or outer_sigma <= inner_sigma:
            raise ValueError(f"Invalid DoG scale pair: {(inner_sigma, outer_sigma)}")
        response = gaussian_filter(values, inner_sigma, mode="reflect") - gaussian_filter(
            values, outer_sigma, mode="reflect"
        )
        responses.append(np.maximum(response, 0.0))
    combined = np.max(np.stack(responses, axis=0), axis=0)
    scale = float(np.percentile(combined, 99.5))
    if scale <= 1.0e-8:
        return np.zeros(values.shape, dtype=np.float32)
    return np.ascontiguousarray(np.clip(combined / scale, 0.0, 1.0), dtype=np.float32)


def _validated_path(path_yx: np.ndarray) -> np.ndarray:
    path = np.asarray(path_yx, dtype=np.float64)
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2:
        raise ValueError("A shaft path must contain at least two (y, x) points")
    if not np.isfinite(path).all():
        raise ValueError("Shaft path contains non-finite coordinates")
    if not np.any(np.linalg.norm(np.diff(path, axis=0), axis=1) > 1.0e-8):
        raise ValueError("Shaft path has no measurable extent")
    return path


def rasterize_shaft_mask(
    shape: tuple[int, int],
    path_yx: np.ndarray,
    shaft_radius_px: float = 2.5,
) -> np.ndarray:
    """Rasterize a continuous path and dilate it to an approximate shaft width."""

    if len(shape) != 2 or min(shape) < 2:
        raise ValueError(f"Invalid shaft-mask shape: {shape}")
    if shaft_radius_px < 0.0:
        raise ValueError("shaft_radius_px must be non-negative")
    path = _validated_path(path_yx)
    centerline = np.zeros(shape, dtype=np.uint8)
    points_xy = np.rint(path[:, ::-1]).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(centerline, [points_xy], False, 1, thickness=1, lineType=cv2.LINE_8)
    distance = distance_transform_edt(centerline == 0)
    return np.ascontiguousarray(distance <= shaft_radius_px, dtype=np.float32)


def signed_distance_from_mask(mask: np.ndarray, clip_px: float = 16.0) -> np.ndarray:
    """Use negative values inside the shaft and positive values outside it."""

    if clip_px <= 0.0:
        raise ValueError("clip_px must be positive")
    inside = np.asarray(mask) > 0.5
    outside_distance = distance_transform_edt(~inside)
    inside_distance = distance_transform_edt(inside)
    signed = (outside_distance - inside_distance) / float(clip_px)
    return np.ascontiguousarray(np.clip(signed, -1.0, 1.0), dtype=np.float32)


def build_feature_maps(
    source_image: np.ndarray,
    path_yx: np.ndarray,
    shaft_radius_px: float = 2.5,
    signed_distance_clip_px: float = 16.0,
) -> np.ndarray:
    """Build the four source-level feature maps in ``(C, H, W)`` order."""

    inverted = source_normalized_inverted(source_image)
    shaft_mask = rasterize_shaft_mask(inverted.shape, path_yx, shaft_radius_px)
    channels = np.stack(
        [
            inverted,
            multiscale_dog(inverted),
            shaft_mask,
            signed_distance_from_mask(shaft_mask, signed_distance_clip_px),
        ],
        axis=0,
    )
    return np.ascontiguousarray(channels, dtype=np.float32)


def nearest_path_frame(
    path_yx: np.ndarray,
    candidate_yx: Sequence[float],
    tangent_window: int = 2,
) -> ShaftFrame:
    """Find the closest path segment and orient its normal toward the candidate."""

    path = _validated_path(path_yx)
    candidate = np.asarray(candidate_yx, dtype=np.float64)
    if candidate.shape != (2,) or not np.isfinite(candidate).all():
        raise ValueError("candidate_yx must be one finite (y, x) coordinate")

    starts = path[:-1]
    segments = path[1:] - starts
    length_squared = np.sum(segments * segments, axis=1)
    valid = length_squared > 1.0e-12
    fractions = np.zeros(len(segments), dtype=np.float64)
    fractions[valid] = np.clip(
        np.sum((candidate - starts[valid]) * segments[valid], axis=1)
        / length_squared[valid],
        0.0,
        1.0,
    )
    anchors = starts + fractions[:, None] * segments
    distance_squared = np.sum((anchors - candidate) ** 2, axis=1)
    distance_squared[~valid] = np.inf
    segment_index = int(np.argmin(distance_squared))
    anchor = anchors[segment_index]

    window = max(0, int(tangent_window))
    left = max(0, segment_index - window)
    right = min(len(path) - 1, segment_index + 1 + window)
    tangent = path[right] - path[left]
    tangent_norm = float(np.linalg.norm(tangent))
    if tangent_norm <= 1.0e-8:
        tangent = segments[segment_index]
        tangent_norm = float(np.linalg.norm(tangent))
    tangent /= tangent_norm
    normal = np.asarray([-tangent[1], tangent[0]], dtype=np.float64)
    radial = candidate - anchor
    projection = float(np.dot(radial, normal))
    if projection < 0.0:
        normal *= -1.0
    elif abs(projection) <= 1.0e-10:
        if normal[0] < 0.0 or (abs(normal[0]) <= 1.0e-10 and normal[1] < 0.0):
            normal *= -1.0

    return ShaftFrame(
        anchor_yx=anchor.astype(np.float32),
        tangent_yx=tangent.astype(np.float32),
        normal_yx=normal.astype(np.float32),
        segment_index=segment_index,
        shaft_distance_px=float(math.sqrt(distance_squared[segment_index])),
    )


def extract_oriented_patch(
    feature_maps: np.ndarray,
    candidate_yx: Sequence[float],
    path_yx: np.ndarray,
    patch_size: int = PATCH_SIZE,
) -> tuple[np.ndarray, ShaftFrame]:
    """Rotate and sample a candidate patch in its nearest shaft frame."""

    features = np.asarray(feature_maps, dtype=np.float32)
    if features.ndim != 3:
        raise ValueError(f"Expected feature maps in (C, H, W) order, got {features.shape}")
    if patch_size <= 1 or patch_size % 2 == 0:
        raise ValueError("patch_size must be an odd integer greater than one")
    candidate = np.asarray(candidate_yx, dtype=np.float32)
    frame = nearest_path_frame(path_yx, candidate)
    local = np.arange(patch_size, dtype=np.float32) - patch_size // 2
    local_tangent, local_normal = np.meshgrid(local, local)
    map_y = (
        candidate[0]
        + local_tangent * frame.tangent_yx[0]
        + local_normal * frame.normal_yx[0]
    ).astype(np.float32)
    map_x = (
        candidate[1]
        + local_tangent * frame.tangent_yx[1]
        + local_normal * frame.normal_yx[1]
    ).astype(np.float32)
    patch = np.empty((features.shape[0], patch_size, patch_size), dtype=np.float32)
    for channel_index, channel in enumerate(features):
        patch[channel_index] = cv2.remap(
            channel,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
    return np.ascontiguousarray(patch), frame


def offsets_in_frame(
    candidate_yx: Sequence[float],
    target_yx: Sequence[float],
    frame: ShaftFrame,
) -> np.ndarray:
    """Project a global ``(y, x)`` displacement into tangent/normal pixels."""

    delta = np.asarray(target_yx, dtype=np.float32) - np.asarray(candidate_yx, dtype=np.float32)
    if delta.shape != (2,) or not np.isfinite(delta).all():
        raise ValueError("candidate and target coordinates must be finite (y, x) pairs")
    return np.asarray(
        [np.dot(delta, frame.tangent_yx), np.dot(delta, frame.normal_yx)],
        dtype=np.float32,
    )


def match_candidate_targets(
    candidates_yx: np.ndarray,
    truth_yx: np.ndarray,
    path_yx: np.ndarray,
    positive_radius_px: float = POSITIVE_RADIUS_PX,
    negative_exclusion_px: float = NEGATIVE_EXCLUSION_PX,
) -> tuple[np.ndarray, np.ndarray]:
    """Create one-to-one labels and local offsets with an ignored distance band."""

    candidates = np.asarray(candidates_yx, dtype=np.float32).reshape((-1, 2))
    truth = np.asarray(truth_yx, dtype=np.float32).reshape((-1, 2))
    _validated_path(path_yx)
    if negative_exclusion_px <= positive_radius_px:
        raise ValueError("negative_exclusion_px must exceed positive_radius_px")
    labels = np.full(len(candidates), -1.0, dtype=np.float32)
    offsets = np.full((len(candidates), 2), np.nan, dtype=np.float32)
    if not len(candidates):
        return labels, offsets
    if not len(truth):
        labels.fill(0.0)
        return labels, offsets

    distances = np.linalg.norm(truth[:, None, :] - candidates[None, :, :], axis=2)
    truth_indexes, candidate_indexes = linear_sum_assignment(distances)
    accepted = distances[truth_indexes, candidate_indexes] <= positive_radius_px
    for truth_index, candidate_index in zip(
        truth_indexes[accepted], candidate_indexes[accepted]
    ):
        frame = nearest_path_frame(path_yx, candidates[candidate_index])
        labels[candidate_index] = 1.0
        offsets[candidate_index] = offsets_in_frame(
            candidates[candidate_index], truth[truth_index], frame
        )
    labels[distances.min(axis=0) > negative_exclusion_px] = 0.0
    return labels, offsets


class ShaftPatchDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """In-memory source maps with candidate patches extracted on demand."""

    def __init__(
        self,
        sources: Sequence[ShaftSource],
        examples: Sequence[PatchExample],
        patch_size: int = PATCH_SIZE,
        shaft_radius_px: float = 2.5,
        precomputed_feature_maps: Sequence[np.ndarray] | None = None,
        precomputed_patches: np.ndarray | None = None,
    ) -> None:
        if patch_size <= 1 or patch_size % 2 == 0:
            raise ValueError("patch_size must be an odd integer greater than one")
        self.sources = list(sources)
        self.examples = list(examples)
        self.patch_size = int(patch_size)
        self.precomputed_patches = None
        if precomputed_patches is not None:
            values = np.asarray(precomputed_patches)
            expected = (len(self.examples), INPUT_CHANNELS, self.patch_size, self.patch_size)
            if values.shape != expected or values.dtype not in (np.float16, np.float32):
                raise ValueError(
                    f"Invalid precomputed patches: expected float16/float32 {expected}, "
                    f"got {values.dtype} {values.shape}"
                )
            self.precomputed_patches = values
            self.feature_maps = []
        elif precomputed_feature_maps is None:
            self.feature_maps = [
                build_feature_maps(source.image, source.path_yx, shaft_radius_px)
                for source in self.sources
            ]
        else:
            if len(precomputed_feature_maps) != len(self.sources):
                raise ValueError("precomputed_feature_maps must align with sources")
            self.feature_maps = []
            for source, feature_maps in zip(self.sources, precomputed_feature_maps):
                values = np.asarray(feature_maps)
                expected = (INPUT_CHANNELS, *source.image.shape)
                if values.shape != expected or values.dtype != np.float32:
                    raise ValueError(
                        f"Invalid precomputed feature map for {source.source_id}: "
                        f"expected float32 {expected}, got {values.dtype} {values.shape}"
                    )
                self.feature_maps.append(values)
        for example in self.examples:
            if not 0 <= example.source_index < len(self.sources):
                raise IndexError(f"Invalid source index: {example.source_index}")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        example = self.examples[index]
        if self.precomputed_patches is None:
            source = self.sources[example.source_index]
            patch, _ = extract_oriented_patch(
                self.feature_maps[example.source_index],
                example.candidate_yx,
                source.path_yx,
                self.patch_size,
            )
        else:
            patch = self.precomputed_patches[index]
        return (
            torch.from_numpy(patch),
            torch.tensor(example.label, dtype=torch.float32),
            torch.tensor(example.offset_tn, dtype=torch.float32),
        )

    def label_counts(self) -> dict[str, int]:
        labels = np.asarray([example.label for example in self.examples])
        return {
            "positive": int(np.sum(labels == 1.0)),
            "negative": int(np.sum(labels == 0.0)),
            "ignored": int(np.sum(labels < 0.0)),
        }


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        groups = 4 if out_channels % 4 == 0 else 1
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )


class ShaftAwarePatchNet(nn.Module):
    """Small randomly initialized CNN with classification and offset heads."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        width = self.config.base_channels
        self.features = nn.Sequential(
            ConvBlock(self.config.in_channels, width),
            nn.MaxPool2d(2),
            ConvBlock(width, width * 2),
            nn.MaxPool2d(2),
            ConvBlock(width * 2, width * 4),
            nn.MaxPool2d(2),
            ConvBlock(width * 4, width * 4),
            nn.AdaptiveAvgPool2d(1),
        )
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(width * 4, width * 4),
            nn.SiLU(inplace=True),
            nn.Dropout(self.config.dropout),
        )
        self.classifier = nn.Linear(width * 4, 1)
        self.localizer = nn.Linear(width * 4, 2)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5.0))
                if module.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(module.weight)
                    bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
                    nn.init.uniform_(module.bias, -bound, bound)
            elif isinstance(module, nn.GroupNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if patches.ndim != 4 or patches.shape[1] != self.config.in_channels:
            raise ValueError(
                f"Expected (N, {self.config.in_channels}, H, W), got {tuple(patches.shape)}"
            )
        shared = self.shared(self.features(patches))
        return self.classifier(shared).squeeze(1), self.localizer(shared)


def multitask_loss(
    logits: torch.Tensor,
    predicted_offsets: torch.Tensor,
    labels: torch.Tensor,
    target_offsets: torch.Tensor,
    *,
    focal_gamma: float = 0.0,
    positive_weight: float | None = None,
    offset_weight: float = 1.0,
    smooth_l1_beta: float = 1.0,
) -> LossBreakdown:
    """Combine BCE/focal classification with positive-only SmoothL1 offsets."""

    logits = logits.reshape(-1)
    labels = labels.reshape(-1).to(device=logits.device, dtype=logits.dtype)
    predicted_offsets = predicted_offsets.reshape((-1, 2))
    target_offsets = target_offsets.reshape((-1, 2)).to(
        device=predicted_offsets.device, dtype=predicted_offsets.dtype
    )
    if len(logits) != len(labels) or len(logits) != len(predicted_offsets):
        raise ValueError("Logits, labels, and offsets must have the same batch length")
    if focal_gamma < 0.0:
        raise ValueError("focal_gamma must be non-negative")

    valid = labels >= 0.0
    positives = valid & (labels > 0.5)
    if bool(valid.any()):
        valid_logits = logits[valid]
        valid_labels = labels[valid]
        pos_weight_tensor = None
        if positive_weight is not None:
            pos_weight_tensor = torch.as_tensor(
                float(positive_weight), device=logits.device, dtype=logits.dtype
            )
        per_example_bce = F.binary_cross_entropy_with_logits(
            valid_logits,
            valid_labels,
            reduction="none",
            pos_weight=pos_weight_tensor,
        )
        if focal_gamma > 0.0:
            probabilities = torch.sigmoid(valid_logits)
            probability_of_target = torch.where(
                valid_labels > 0.5, probabilities, 1.0 - probabilities
            )
            per_example_bce = per_example_bce * (1.0 - probability_of_target).pow(
                focal_gamma
            )
        classification = per_example_bce.mean()
    else:
        classification = logits.sum() * 0.0

    finite_positive = positives & torch.isfinite(target_offsets).all(dim=1)
    if bool(finite_positive.any()):
        localization = F.smooth_l1_loss(
            predicted_offsets[finite_positive],
            target_offsets[finite_positive],
            reduction="mean",
            beta=smooth_l1_beta,
        )
    else:
        localization = predicted_offsets.sum() * 0.0
    total = classification + float(offset_weight) * localization
    return LossBreakdown(
        total=total,
        classification=classification,
        localization=localization,
        valid_count=int(valid.sum().item()),
        positive_count=int(finite_positive.sum().item()),
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _final_reviewed_points(item: dict[str, Any], review: dict[str, Any]) -> np.ndarray:
    removed = set(review.get("removedPointIds") or [])
    moved = review.get("movedPoints") or {}
    points = []
    for point in item.get("rawSpines") or []:
        if point["pointId"] not in removed:
            points.append(moved.get(point["pointId"], [point["y"], point["x"]]))
    points.extend([[point["y"], point["x"]] for point in review.get("addedPoints") or []])
    return np.asarray(points, dtype=np.float32).reshape((-1, 2))


def load_reviewed_dataset(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    state_path: Path = DEFAULT_STATE_PATH,
    asset_root: Path = DEFAULT_ASSET_ROOT,
    candidate_cache_dir: Path = DEFAULT_CANDIDATE_CACHE_DIR,
    *,
    patch_size: int = PATCH_SIZE,
    max_items: int | None = None,
) -> ShaftPatchDataset:
    """Load frozen reviewed items and candidate coordinates without model weights."""

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    state = json.loads(Path(state_path).read_text(encoding="utf-8"))
    if state.get("manifestSha256") != manifest.get("manifestSha256"):
        raise RuntimeError("Review state and manifest signatures disagree")
    reviews = state.get("reviews") or {}
    items = list(manifest.get("items") or [])
    if max_items is not None:
        items = items[: max(0, int(max_items))]

    sources: list[ShaftSource] = []
    examples: list[PatchExample] = []
    for item_index, item in enumerate(items):
        blind_id = str(item["blindId"])
        review = reviews.get(blind_id)
        if review is None or review.get("status") == "pending":
            raise RuntimeError(f"Reviewed truth is missing or pending for {blind_id}")
        image_path = Path(asset_root) / item["asset"]
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"Cannot read review image: {image_path}")
        path = np.asarray(item["path"], dtype=np.float32)
        cache_path = Path(candidate_cache_dir) / f"{blind_id}.npz"
        with np.load(cache_path, allow_pickle=False) as cache:
            if "candidate_coords" not in cache.files:
                raise RuntimeError(f"Candidate cache has no coordinates: {cache_path}")
            candidates = cache["candidate_coords"].astype(np.float32)
        truth = _final_reviewed_points(item, review)
        labels, offsets = match_candidate_targets(candidates, truth, path)
        sources.append(ShaftSource(blind_id, image, path))
        for candidate, label, offset in zip(candidates, labels, offsets):
            examples.append(
                PatchExample(
                    source_index=item_index,
                    candidate_yx=(float(candidate[0]), float(candidate[1])),
                    label=float(label),
                    offset_tn=(float(offset[0]), float(offset[1])),
                )
            )
        print(
            f"dataset {item_index + 1}/{len(items)} {blind_id} "
            f"candidates={len(candidates)} positives={int(np.sum(labels == 1.0))}",
            flush=True,
        )
    return ShaftPatchDataset(sources, examples, patch_size=patch_size)


def _automatic_positive_weight(dataset: ShaftPatchDataset) -> float:
    counts = dataset.label_counts()
    if counts["positive"] == 0:
        raise RuntimeError("Training dataset contains no positive candidates")
    return max(1.0, counts["negative"] / counts["positive"])


def save_checkpoint(
    path: Path,
    model: ShaftAwarePatchNet,
    optimizer: torch.optim.Optimizer | None,
    train_config: TrainConfig,
    epoch: int,
    history: Sequence[dict[str, float]],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Atomically serialize a CPU-loadable, self-describing checkpoint."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA,
        "model_config": asdict(model.config),
        "train_config": asdict(train_config),
        "epoch": int(epoch),
        "history": list(history),
        "input_spec": {
            "channels": list(CHANNEL_NAMES),
            "shape": [INPUT_CHANNELS, PATCH_SIZE, PATCH_SIZE],
            "coordinate_order": "yx",
            "offset_order": "tangent_normal",
        },
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "metadata": dict(metadata or {}),
    }
    temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)
    return destination


def load_checkpoint(
    path: Path,
    map_location: str | torch.device = "cpu",
) -> tuple[ShaftAwarePatchNet, dict[str, Any]]:
    """Reconstruct this architecture and load a serialized state dictionary."""

    payload = torch.load(path, map_location=map_location, weights_only=True)
    if payload.get("schema_version") != CHECKPOINT_SCHEMA:
        raise RuntimeError(f"Unsupported checkpoint schema: {payload.get('schema_version')}")
    model = ShaftAwarePatchNet(ModelConfig(**payload["model_config"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(map_location)
    return model, payload


def train_model(
    dataset: ShaftPatchDataset,
    *,
    model_config: ModelConfig | None = None,
    train_config: TrainConfig | None = None,
    checkpoint_path: Path | None = None,
    progress: bool = True,
) -> tuple[ShaftAwarePatchNet, list[dict[str, float]]]:
    """Train from random initialization on CPU and optionally checkpoint each epoch."""

    config = train_config or TrainConfig()
    if config.epochs < 1 or config.batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if len(dataset) == 0:
        raise ValueError("Cannot train on an empty dataset")
    set_deterministic(config.seed, config.cpu_threads)
    model = ShaftAwarePatchNet(model_config).cpu()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    positive_weight = (
        config.positive_weight
        if config.positive_weight is not None
        else _automatic_positive_weight(dataset)
    )
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
        drop_last=False,
    )
    history: list[dict[str, float]] = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        totals = {"total": 0.0, "classification": 0.0, "localization": 0.0}
        seen_batches = 0
        for step, (patches, labels, target_offsets) in enumerate(loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            logits, predicted_offsets = model(patches.float())
            losses = multitask_loss(
                logits,
                predicted_offsets,
                labels,
                target_offsets,
                focal_gamma=config.focal_gamma,
                positive_weight=positive_weight,
                offset_weight=config.offset_weight,
                smooth_l1_beta=config.smooth_l1_beta,
            )
            losses.total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            optimizer.step()
            seen_batches += 1
            totals["total"] += float(losses.total.detach())
            totals["classification"] += float(losses.classification.detach())
            totals["localization"] += float(losses.localization.detach())
            should_report = (
                step == 1
                or step == len(loader)
                or step % max(1, config.progress_every) == 0
            )
            if progress and should_report:
                print(
                    f"epoch {epoch}/{config.epochs} batch {step}/{len(loader)} "
                    f"loss={float(losses.total.detach()):.5f} "
                    f"cls={float(losses.classification.detach()):.5f} "
                    f"offset={float(losses.localization.detach()):.5f}",
                    flush=True,
                )
        row = {
            "epoch": float(epoch),
            "loss": totals["total"] / seen_batches,
            "classification_loss": totals["classification"] / seen_batches,
            "localization_loss": totals["localization"] / seen_batches,
        }
        history.append(row)
        if checkpoint_path is not None:
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                config,
                epoch,
                history,
                metadata={
                    "dataset_size": len(dataset),
                    "label_counts": dataset.label_counts(),
                    "manifest_sha256": _sha256_file(DEFAULT_MANIFEST_PATH)
                    if DEFAULT_MANIFEST_PATH.exists()
                    else None,
                },
            )
    return model, history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE_PATH)
    parser.add_argument("--asset-root", type=Path, default=DEFAULT_ASSET_ROOT)
    parser.add_argument(
        "--candidate-cache-dir", type=Path, default=DEFAULT_CANDIDATE_CACHE_DIR
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--loss", choices=("bce", "focal"), default="focal")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--offset-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--max-items", type=int)
    args = parser.parse_args()

    dataset = load_reviewed_dataset(
        args.manifest,
        args.state,
        args.asset_root,
        args.candidate_cache_dir,
        max_items=args.max_items,
    )
    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        focal_gamma=args.focal_gamma if args.loss == "focal" else 0.0,
        offset_weight=args.offset_weight,
        seed=args.seed,
        cpu_threads=args.cpu_threads,
    )
    _, history = train_model(
        dataset,
        train_config=config,
        checkpoint_path=args.checkpoint,
        progress=True,
    )
    print(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint),
                "datasetSize": len(dataset),
                "labelCounts": dataset.label_counts(),
                "epochs": len(history),
                "finalLoss": history[-1]["loss"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
