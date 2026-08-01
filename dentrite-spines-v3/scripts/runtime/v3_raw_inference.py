#!/usr/bin/env python3
"""Marker-free raw-image inference for the dendrite-spines v3 workflow."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, maximum_filter

from v3_raw_backbone import (
    AutomaticBackboneCandidate,
    BackboneConfig,
    automatic_backbone_candidates,
    path_corridor_mask,
)
from v3_raw_spine_detector import (
    DEFAULT_SCORE_THRESHOLD,
    NMS_RADIUS_PX,
    DetectorConfig,
    TinySpineCNN,
    candidate_response,
    extract_patches,
    generate_candidates,
    score_indices,
    score_nms,
)


PRODUCTION_SCORE_THRESHOLD = 0.450
MODEL_METADATA_SIDECAR = "raw_spine_cnn.metadata.json"


@dataclass
class BackboneProposal:
    path: np.ndarray
    corridor: np.ndarray
    length_um: float
    quality_score: float
    source_indices: tuple[int, ...]


@dataclass
class RawDendriteResult:
    backbone: BackboneProposal
    spine_points: np.ndarray
    spine_scores: np.ndarray
    all_candidate_points: np.ndarray
    all_candidate_scores: np.ndarray
    generated_candidate_count: int
    base_score_threshold: float
    base_nms_radius_px: float

    @property
    def spine_count(self) -> int:
        return int(len(self.spine_points))

    @property
    def density_per_1000um(self) -> float:
        return self.spine_count / max(self.backbone.length_um, 1e-6) * 1000.0

    def points_at_threshold(self, threshold: float, nms_radius_px: float) -> np.ndarray:
        if (
            threshold >= self.base_score_threshold
            and math.isclose(nms_radius_px, self.base_nms_radius_px)
        ):
            return self.spine_points[self.spine_scores >= threshold]
        kept = score_nms(
            self.all_candidate_points,
            self.all_candidate_scores,
            threshold=threshold,
            radius=nms_radius_px,
        )
        return self.all_candidate_points[kept]


def normalize_prepared_inverted(inverted: np.ndarray) -> np.ndarray:
    """Normalize an already inverted image without changing its polarity."""
    image = np.asarray(inverted, dtype=np.float32)
    finite = image[np.isfinite(image)]
    scale = float(np.percentile(finite, 99.5)) if finite.size else 0.0
    return np.clip(image / max(scale, 1e-6), 0.0, 1.0).astype(np.float32)


def smoothed_path_length_um(path: np.ndarray, px_per_um: float) -> float:
    """Measure the shaft centerline after suppressing spine-scale zigzags."""
    coords = np.asarray(path, dtype=np.float64)
    if len(coords) < 2:
        return 0.0
    sigma = min(4.0 * px_per_um, max(1.0, len(coords) / 10.0))
    smooth = np.column_stack(
        [gaussian_filter1d(coords[:, axis], sigma=sigma) for axis in range(2)]
    )
    smooth[0] = coords[0]
    smooth[-1] = coords[-1]
    return float(np.linalg.norm(np.diff(smooth, axis=0), axis=1).sum() / px_per_um)


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-6 else np.zeros_like(vector)


def _merge_pair(
    left: np.ndarray,
    right: np.ndarray,
    config: BackboneConfig,
) -> tuple[float, np.ndarray] | None:
    endpoint_pairs = [
        (float(np.linalg.norm(left[i] - right[j])), i, j)
        for i in (0, -1)
        for j in (0, -1)
    ]
    gap_px, left_near, right_near = min(endpoint_pairs)
    if gap_px > 10.0 * config.px_per_um:
        return None
    a = left[::-1].copy() if left_near == 0 else left.copy()
    b = right[::-1].copy() if right_near == -1 else right.copy()
    tangent_window_a = min(len(a) - 1, max(3, int(round(4.0 * config.px_per_um))))
    tangent_window_b = min(len(b) - 1, max(3, int(round(4.0 * config.px_per_um))))
    if tangent_window_a < 1 or tangent_window_b < 1:
        return None
    direction_cosine = float(
        np.dot(
            _unit(a[-1] - a[-1 - tangent_window_a]),
            _unit(b[tangent_window_b] - b[0]),
        )
    )
    if direction_cosine < 0.45:
        return None
    overall_chord = float(np.linalg.norm(b[-1] - a[0]))
    piecewise_chord = float(
        np.linalg.norm(a[-1] - a[0]) + gap_px + np.linalg.norm(b[-1] - b[0])
    )
    merge_straightness = overall_chord / max(piecewise_chord, 1e-6)
    if merge_straightness < 0.70:
        return None
    bridge_count = max(2, int(round(gap_px)) + 1)
    bridge = np.linspace(a[-1], b[0], bridge_count, dtype=np.float64)[1:-1]
    merged = np.vstack([a, bridge, b])
    length_um = smoothed_path_length_um(merged, config.px_per_um)
    if not (config.min_length_um <= length_um <= config.max_length_um):
        return None
    score = merge_straightness + 0.15 * direction_cosine - gap_px / (
        100.0 * config.px_per_um
    )
    return score, merged


def build_backbone_proposals(
    inverted: np.ndarray,
    config: BackboneConfig = BackboneConfig(),
) -> list[BackboneProposal]:
    candidates = automatic_backbone_candidates(inverted, config)
    paths = [np.asarray(candidate.path, dtype=np.float64) for candidate in candidates]
    feasible: list[tuple[float, int, int, np.ndarray]] = []
    for left_index in range(len(paths)):
        for right_index in range(left_index + 1, len(paths)):
            merged = _merge_pair(paths[left_index], paths[right_index], config)
            if merged is not None:
                score, path = merged
                feasible.append((score, left_index, right_index, path))
    used: set[int] = set()
    proposals: list[BackboneProposal] = []
    for _, left_index, right_index, path in sorted(feasible, reverse=True):
        if left_index in used or right_index in used:
            continue
        used.update((left_index, right_index))
        quality = float(
            np.mean(
                [candidates[left_index].quality_score, candidates[right_index].quality_score]
            )
        )
        proposals.append(
            BackboneProposal(
                path=path,
                corridor=path_corridor_mask(
                    inverted.shape,
                    [(int(round(y)), int(round(x))) for y, x in path],
                    int(round(config.corridor_half_width_um * config.px_per_um)),
                ),
                length_um=smoothed_path_length_um(path, config.px_per_um),
                quality_score=quality,
                source_indices=(left_index, right_index),
            )
        )
    for index, candidate in enumerate(candidates):
        if index in used:
            continue
        path = paths[index]
        length_um = smoothed_path_length_um(path, config.px_per_um)
        if config.min_length_um <= length_um <= config.max_length_um:
            proposals.append(
                BackboneProposal(
                    path=path,
                    corridor=candidate.corridor,
                    length_um=length_um,
                    quality_score=candidate.quality_score,
                    source_indices=(index,),
                )
            )
    proposals.sort(key=lambda item: (-item.quality_score, -item.length_um))
    return proposals


def _load_model_sidecar(model_path: Path) -> dict:
    sidecar_path = model_path.parent / MODEL_METADATA_SIDECAR
    if not sidecar_path.exists():
        return {}
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid model metadata sidecar {sidecar_path}: {exc}") from exc
    if not isinstance(sidecar, dict):
        raise ValueError(
            f"Invalid model metadata sidecar {sidecar_path}: expected a JSON object"
        )
    return sidecar


def _model_sha256(model_path: Path) -> str:
    digest = hashlib.sha256()
    with model_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_model_metadata(
    model_path: Path,
    checkpoint_metadata: Mapping[str, object],
    sidecar_metadata: Mapping[str, object],
    allow_unvalidated: bool,
) -> None:
    errors: list[str] = []
    sources = (
        ("checkpoint", checkpoint_metadata),
        ("sidecar", sidecar_metadata),
    )

    declared_hashes: dict[str, str] = {}
    for source, metadata in sources:
        if "model_sha256" not in metadata:
            continue
        raw_hash = metadata["model_sha256"]
        if not isinstance(raw_hash, str) or len(raw_hash) != 64 or any(
            character not in "0123456789abcdefABCDEF" for character in raw_hash
        ):
            errors.append(f"{source} model_sha256={raw_hash!r} is not a valid SHA-256")
            continue
        declared_hashes[source] = raw_hash.lower()
    if len(set(declared_hashes.values())) > 1:
        errors.append(
            "model_sha256 mismatch between metadata sources: "
            + ", ".join(f"{source}={value}" for source, value in declared_hashes.items())
        )
    if declared_hashes:
        actual_hash = _model_sha256(model_path)
        for source, declared_hash in declared_hashes.items():
            if declared_hash != actual_hash:
                errors.append(
                    f"{source} model_sha256={declared_hash} does not match "
                    f"actual model SHA-256 {actual_hash}"
                )

    numeric_contracts = (
        ("patch_size", ("patch_size",), float(DetectorConfig().patch_size)),
        ("nms_radius_px", ("nms_radius_px", "nms_radius"), float(NMS_RADIUS_PX)),
        (
            "density_correction_factor",
            ("density_correction_factor", "count_density_correction_factor"),
            1.0,
        ),
    )
    for label, aliases, expected in numeric_contracts:
        source_values: dict[str, float] = {}
        for source, metadata in sources:
            present = [(key, metadata[key]) for key in aliases if key in metadata]
            parsed: list[tuple[str, float]] = []
            for key, raw_value in present:
                if isinstance(raw_value, bool) or not isinstance(raw_value, Real):
                    errors.append(f"{source} {key}={raw_value!r} must be numeric")
                    continue
                value = float(raw_value)
                if not math.isfinite(value):
                    errors.append(f"{source} {key}={raw_value!r} must be finite")
                    continue
                if label == "patch_size" and not value.is_integer():
                    errors.append(f"{source} patch_size={raw_value!r} must be an integer")
                    continue
                parsed.append((key, value))
            if len({value for _, value in parsed}) > 1:
                errors.append(
                    f"{source} has conflicting {label} aliases: "
                    + ", ".join(f"{key}={value:g}" for key, value in parsed)
                )
            if parsed:
                value = parsed[0][1]
                source_values[source] = value
                if not math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-9):
                    requirement = (
                        "raw inference requires density correction 1.0"
                        if label == "density_correction_factor"
                        else f"runtime {label}={expected:g}"
                    )
                    errors.append(
                        f"{source} {parsed[0][0]}={value:g} does not match {requirement}"
                    )
        if len(set(source_values.values())) > 1:
            errors.append(
                f"{label} mismatch between metadata sources: "
                + ", ".join(f"{source}={value:g}" for source, value in source_values.items())
            )

    readiness: dict[str, bool] = {}
    for source, metadata in sources:
        if "production_ready" not in metadata:
            continue
        value = metadata["production_ready"]
        if type(value) is not bool:
            errors.append(f"{source} production_ready={value!r} must be a boolean")
            continue
        readiness[source] = value
    if readiness.get("checkpoint") is False and readiness.get("sidecar") is True:
        errors.append(
            "sidecar production_ready=True cannot override checkpoint production_ready=False"
        )
    elif len(set(readiness.values())) > 1:
        errors.append(
            "production_ready mismatch between metadata sources: "
            + ", ".join(f"{source}={value}" for source, value in readiness.items())
        )
    if not allow_unvalidated:
        if not readiness:
            errors.append(
                "production_ready is missing; pass allow_unvalidated=True only for QC "
                "or manual-review data generation"
            )
        for source, value in readiness.items():
            if not value:
                errors.append(
                    f"{source} production_ready=False; pass allow_unvalidated=True only "
                    "for QC or manual-review data generation"
                )

    if errors:
        raise ValueError(
            f"Spine model integrity check failed for {model_path}: " + "; ".join(errors)
        )


def load_spine_model(
    model_path: Path,
    *,
    allow_unvalidated: bool = False,
) -> tuple[TinySpineCNN, dict]:
    """Load a model that satisfies the production metadata contract.

    ``allow_unvalidated=True`` is reserved for QC and manual-review data generation.
    It does not bypass metadata contradictions or inference-parameter mismatches.
    """
    model_path = Path(model_path)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    checkpoint_metadata = dict(checkpoint) if isinstance(checkpoint, Mapping) else {}
    state_dict = checkpoint_metadata.get("state_dict", checkpoint)
    sidecar_metadata = _load_model_sidecar(model_path)
    _validate_model_metadata(
        model_path,
        checkpoint_metadata,
        sidecar_metadata,
        allow_unvalidated,
    )
    model = TinySpineCNN()
    model.load_state_dict(state_dict)
    model.eval()
    metadata = dict(checkpoint_metadata)
    for key, value in sidecar_metadata.items():
        metadata.setdefault(key, value)
    return model, metadata


def scale_backbone_proposals(
    proposals: list[BackboneProposal],
    scale: float,
    full_shape: tuple[int, int],
    config: BackboneConfig = BackboneConfig(),
    analysis_mask: np.ndarray | None = None,
) -> list[BackboneProposal]:
    output: list[BackboneProposal] = []
    corridor_half_width_px = int(round(config.corridor_half_width_um * config.px_per_um))
    for proposal in proposals:
        path = proposal.path.astype(np.float64) * scale
        corridor = path_corridor_mask(
            full_shape,
            [(int(round(y)), int(round(x))) for y, x in path],
            corridor_half_width_px,
        )
        if analysis_mask is not None:
            corridor &= analysis_mask
        output.append(
            BackboneProposal(
                path=path,
                corridor=corridor,
                length_um=smoothed_path_length_um(path, config.px_per_um),
                quality_score=proposal.quality_score,
                source_indices=proposal.source_indices,
            )
        )
    return output


def score_backbone_proposals(
    inverted: np.ndarray,
    model: TinySpineCNN,
    proposals: list[BackboneProposal],
    detector_config: DetectorConfig,
    score_threshold: float,
    nms_radius_px: float,
) -> list[RawDendriteResult]:
    if not proposals:
        return []
    union_corridor = np.logical_or.reduce([proposal.corridor for proposal in proposals])
    response, median, mad = candidate_response(
        inverted,
        detector_config.fine_sigma,
        detector_config.coarse_sigma,
    )
    local_max = maximum_filter(response, size=detector_config.peak_window_px, mode="nearest")
    base_mask = (
        (response == local_max)
        & (response > median + detector_config.peak_threshold_mad * mad)
        & union_corridor
    )
    all_coords = np.column_stack(np.where(base_mask)).astype(np.float32)
    response_z = np.clip((response - median) / (5.0 * mad), -1.0, 1.0).astype(np.float32)
    patches = extract_patches(inverted, response_z, all_coords, detector_config.patch_size)
    all_scores = score_indices(model, patches, np.arange(len(patches), dtype=np.int64))
    output: list[RawDendriteResult] = []
    rounded = np.rint(all_coords).astype(np.int32)
    for proposal in proposals:
        belongs = proposal.corridor[rounded[:, 0], rounded[:, 1]] if len(rounded) else np.zeros(0, bool)
        coords = all_coords[belongs]
        scores = all_scores[belongs]
        kept = score_nms(coords, scores, threshold=score_threshold, radius=nms_radius_px)
        output.append(
            RawDendriteResult(
                backbone=proposal,
                spine_points=coords[kept],
                spine_scores=scores[kept],
                all_candidate_points=coords,
                all_candidate_scores=scores,
                generated_candidate_count=len(coords),
                base_score_threshold=score_threshold,
                base_nms_radius_px=nms_radius_px,
            )
        )
    output.sort(
        key=lambda item: (
            -item.spine_count,
            -item.backbone.quality_score,
            -item.backbone.length_um,
        )
    )
    return output


def score_backbone_proposals_local(
    inverted: np.ndarray,
    model: TinySpineCNN,
    proposals: list[BackboneProposal],
    detector_config: DetectorConfig,
    score_threshold: float,
    nms_radius_px: float,
    margin_px: int = 48,
    max_scored_proposals: int = 30,
    max_candidates_per_proposal: int = 1000,
) -> list[RawDendriteResult]:
    """Score sparse large-image proposals in bounded local crops."""
    height, width = inverted.shape
    records: list[
        tuple[BackboneProposal, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]
    ] = []
    for proposal in proposals:
        path = proposal.path
        y0 = max(0, int(np.floor(path[:, 0].min())) - margin_px)
        y1 = min(height, int(np.ceil(path[:, 0].max())) + margin_px + 1)
        x0 = max(0, int(np.floor(path[:, 1].min())) - margin_px)
        x1 = min(width, int(np.ceil(path[:, 1].max())) + margin_px + 1)
        local_image = inverted[y0:y1, x0:x1]
        local_corridor = proposal.corridor[y0:y1, x0:x1]
        coords, response_scores, response_z = generate_candidates(
            local_image,
            local_corridor,
            detector_config,
        )
        raw_candidate_count = len(coords)
        if max_candidates_per_proposal > 0 and len(coords) > max_candidates_per_proposal:
            keep = np.argsort(response_scores)[-max_candidates_per_proposal:]
            coords = coords[keep]
        offset = np.asarray([y0, x0], dtype=np.float32)
        records.append(
            (proposal, local_image, response_z, coords, coords + offset, raw_candidate_count)
        )
    if max_scored_proposals > 0 and len(records) > max_scored_proposals:
        selected_indices = sorted(
            range(len(records)),
            key=lambda index: (
                records[index][5]
                / math.sqrt(max(records[index][0].length_um, 1e-6))
                * records[index][0].quality_score
            ),
            reverse=True,
        )[:max_scored_proposals]
        records = [records[index] for index in selected_indices]
    patch_batches = [
        extract_patches(local_image, response_z, local_coords, detector_config.patch_size)
        for _, local_image, response_z, local_coords, _, _ in records
    ]
    combined_patches = (
        np.concatenate(patch_batches, axis=0)
        if patch_batches
        else np.empty(
            (0, 2, detector_config.patch_size, detector_config.patch_size),
            dtype=np.uint8,
        )
    )
    combined_scores = score_indices(
        model,
        combined_patches,
        np.arange(len(combined_patches), dtype=np.int64),
    )
    output: list[RawDendriteResult] = []
    score_offset = 0
    for proposal, _, _, local_coords, global_coords, _ in records:
        next_offset = score_offset + len(local_coords)
        scores = combined_scores[score_offset:next_offset]
        score_offset = next_offset
        kept = score_nms(local_coords, scores, threshold=score_threshold, radius=nms_radius_px)
        output.append(
            RawDendriteResult(
                backbone=proposal,
                spine_points=global_coords[kept],
                spine_scores=scores[kept],
                all_candidate_points=global_coords,
                all_candidate_scores=scores,
                generated_candidate_count=len(local_coords),
                base_score_threshold=score_threshold,
                base_nms_radius_px=nms_radius_px,
            )
        )
    output.sort(
        key=lambda item: (
            -item.spine_count,
            -item.backbone.quality_score,
            -item.backbone.length_um,
        )
    )
    return output


def analyze_raw_image(
    prepared_inverted: np.ndarray,
    model: TinySpineCNN,
    backbone_config: BackboneConfig = BackboneConfig(),
    detector_config: DetectorConfig = DetectorConfig(corridor_half_width_px=6),
    score_threshold: float = PRODUCTION_SCORE_THRESHOLD,
    nms_radius_px: float = NMS_RADIUS_PX,
) -> list[RawDendriteResult]:
    inverted = normalize_prepared_inverted(prepared_inverted)
    proposals = build_backbone_proposals(inverted, backbone_config)
    return score_backbone_proposals(
        inverted,
        model,
        proposals,
        detector_config,
        score_threshold,
        nms_radius_px,
    )
