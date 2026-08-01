#!/usr/bin/env python3
"""Refine human freehand dendrite guides onto nearby dark neurite ridges."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from skimage.filters import frangi

GUIDED_ALGORITHM_VERSION = "v3-guided-ridge-dp-2"
SUPPORTED_GUIDED_ALGORITHM_VERSIONS = frozenset(
    {"v3-guided-ridge-dp-1", GUIDED_ALGORITHM_VERSION}
)
ROOT = Path(__file__).resolve().parent
NEURON_REVIEW_ROOT = ROOT / "neuron_review"
GUIDED_IMAGE_DIR = NEURON_REVIEW_ROOT / "guided_candidate_images"
SEARCH_HALF_WIDTH_UM = 5.0
GUIDE_SAMPLE_STEP_UM = 0.75
GUIDE_REGULARIZATION_UM = 1.5
CENTERLINE_SMOOTH_UM = 1.0
MIN_GUIDE_LENGTH_UM = 8.0
MAX_GUIDE_POINTS = 4000
PATH_COLOR_BGR = np.asarray([230, 160, 30], dtype=np.float32)
PATH_ALPHA = 0.58
PATH_OFFSET_DISPLAY_PX = 3.0


def crop_bounds(shape: tuple[int, int], path: np.ndarray, margin: int) -> tuple[int, int, int, int]:
    y0 = max(0, int(np.floor(path[:, 0].min())) - margin)
    y1 = min(shape[0], int(np.ceil(path[:, 0].max())) + margin + 1)
    x0 = max(0, int(np.floor(path[:, 1].min())) - margin)
    x1 = min(shape[1], int(np.ceil(path[:, 1].max())) + margin + 1)
    return y0, y1, x0, x1


def offset_path(points_yx: np.ndarray, distance: float) -> np.ndarray:
    points = np.asarray(points_yx, dtype=np.float64)
    if len(points) < 2:
        return points.copy()
    tangent = np.gradient(points, axis=0)
    norm = np.linalg.norm(tangent, axis=1)
    norm[norm < 1e-6] = 1.0
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0])) / norm[:, None]
    return points + normal * float(distance)


def blend_polyline(base: np.ndarray, path_yx: np.ndarray, alpha: float = PATH_ALPHA) -> np.ndarray:
    output = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    shifted = offset_path(path_yx, PATH_OFFSET_DISPLAY_PX)
    xy = np.rint(shifted[:, [1, 0]]).astype(np.int32).reshape((-1, 1, 2))
    mask = np.zeros(base.shape, dtype=np.uint8)
    cv2.polylines(mask, [xy], False, 255, 2, cv2.LINE_AA)
    pixels = mask.astype(np.float32) / 255.0 * float(alpha)
    mixed = output.astype(np.float32) * (1.0 - pixels[..., None]) + PATH_COLOR_BGR * pixels[..., None]
    return np.clip(mixed, 0, 255).astype(np.uint8)


def path_shape_metrics(path_yx: np.ndarray, px_per_um: float) -> dict[str, float | bool]:
    coords = np.asarray(path_yx, dtype=np.float64)
    if len(coords) < 3:
        return {"straightness": 0.0, "maxBendDegrees": 180.0, "curvatureFlag": True}
    steps = np.linalg.norm(np.diff(coords, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(steps)]
    total = float(cumulative[-1])
    if total <= 1e-6:
        return {"straightness": 0.0, "maxBendDegrees": 180.0, "curvatureFlag": True}
    spacing = max(1.0, 2.0 * float(px_per_um))
    targets = np.arange(0.0, total, spacing)
    if not len(targets) or targets[-1] < total:
        targets = np.append(targets, total)
    sampled = np.column_stack(
        [np.interp(targets, cumulative, coords[:, axis]) for axis in range(2)]
    )
    if len(sampled) >= 5:
        sampled = gaussian_filter1d(sampled, sigma=1.0, axis=0, mode="nearest")
    arc = float(np.linalg.norm(np.diff(sampled, axis=0), axis=1).sum())
    chord = float(np.linalg.norm(sampled[-1] - sampled[0]))
    straightness = float(np.clip(chord / max(arc, 1e-6), 0.0, 1.0))
    bends = []
    for index in range(2, len(sampled) - 2):
        before = sampled[index] - sampled[index - 2]
        after = sampled[index + 2] - sampled[index]
        denominator = float(np.linalg.norm(before) * np.linalg.norm(after))
        if denominator > 1e-6:
            cosine = float(np.clip(np.dot(before, after) / denominator, -1.0, 1.0))
            bends.append(float(np.degrees(np.arccos(cosine))))
    maximum_bend = max(bends) if bends else 0.0
    return {
        "straightness": straightness,
        "maxBendDegrees": float(maximum_bend),
        "curvatureFlag": bool(straightness < 0.65 or maximum_bend > 55.0),
    }


def polyline_length(points_yx: np.ndarray) -> float:
    points = np.asarray(points_yx, dtype=np.float64)
    if len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def resample_polyline(points_yx: np.ndarray, step_px: float) -> np.ndarray:
    points = np.asarray(points_yx, dtype=np.float64)
    if len(points) < 2:
        raise ValueError("A guide needs at least two points")
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]
    points = points[keep]
    if len(points) < 2:
        raise ValueError("A guide has no measurable length")
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(segment)]
    total = float(cumulative[-1])
    count = max(2, int(np.ceil(total / max(float(step_px), 0.5))) + 1)
    targets = np.linspace(0.0, total, count)
    y = np.interp(targets, cumulative, points[:, 0])
    x = np.interp(targets, cumulative, points[:, 1])
    return np.column_stack((y, x))


def robust_darkness(gray: np.ndarray) -> np.ndarray:
    image = np.asarray(gray, dtype=np.float32)
    low, high = np.percentile(image, (2.0, 98.0))
    if high <= low:
        return np.zeros_like(image, dtype=np.float32)
    normalized = np.clip((image - low) / (high - low), 0.0, 1.0)
    return (1.0 - normalized).astype(np.float32)


def smooth_polyline(
    points_yx: np.ndarray, sigma_samples: float, preserve_endpoints: bool = True
) -> np.ndarray:
    """Remove freehand tremor without replacing the image-driven ridge search."""
    points = np.asarray(points_yx, dtype=np.float64)
    if len(points) < 3 or sigma_samples <= 0:
        return points.copy()
    smoothed = np.column_stack(
        (
            gaussian_filter1d(points[:, 0], sigma=sigma_samples, mode="nearest"),
            gaussian_filter1d(points[:, 1], sigma=sigma_samples, mode="nearest"),
        )
    )
    if preserve_endpoints:
        smoothed[0] = points[0]
        smoothed[-1] = points[-1]
    return smoothed


def snap_guide_to_ridge(
    gray: np.ndarray,
    guide_yx: np.ndarray,
    effective_px_per_um: float,
    search_half_width_um: float = SEARCH_HALF_WIDTH_UM,
) -> tuple[np.ndarray, dict[str, float]]:
    """Use a normal-offset dynamic program to follow the dark ridge near a guide."""
    image = np.asarray(gray)
    if image.ndim != 2:
        raise ValueError("Guided refinement requires a grayscale overview")
    step_px = max(1.0, GUIDE_SAMPLE_STEP_UM * float(effective_px_per_um))
    raw_samples = resample_polyline(guide_yx, step_px)
    if len(raw_samples) > MAX_GUIDE_POINTS:
        raw_samples = resample_polyline(
            raw_samples, polyline_length(raw_samples) / MAX_GUIDE_POINTS
        )
    guide_sigma = max(
        0.8,
        GUIDE_REGULARIZATION_UM * float(effective_px_per_um) / max(step_px, 1e-6),
    )
    samples = smooth_polyline(raw_samples, guide_sigma, preserve_endpoints=True)
    search_px = max(3, int(round(search_half_width_um * float(effective_px_per_um))))

    margin = search_px + 12
    y0, y1, x0, x1 = crop_bounds(image.shape, samples, margin)
    local_gray = image[y0:y1, x0:x1]
    local_samples = samples - np.asarray([y0, x0], dtype=np.float64)
    darkness = robust_darkness(local_gray)
    vessel = frangi(1.0 - darkness, sigmas=(1, 2, 3), black_ridges=True)
    vessel = np.nan_to_num(vessel, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if float(vessel.max()) > 0:
        vessel /= float(vessel.max())

    tangent = np.gradient(local_samples, axis=0)
    tangent_norm = np.linalg.norm(tangent, axis=1)
    tangent_norm[tangent_norm < 1e-6] = 1.0
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0])) / tangent_norm[:, None]
    offsets = np.arange(-search_px, search_px + 1, dtype=np.float64)
    ys = local_samples[:, 0, None] + normal[:, 0, None] * offsets[None, :]
    xs = local_samples[:, 1, None] + normal[:, 1, None] * offsets[None, :]
    ys = np.clip(ys, 0, local_gray.shape[0] - 1)
    xs = np.clip(xs, 0, local_gray.shape[1] - 1)
    dark_score = map_coordinates(darkness, [ys, xs], order=1, mode="nearest")
    vessel_score = map_coordinates(vessel, [ys, xs], order=1, mode="nearest")
    offset_penalty = 0.12 * (offsets / max(search_px, 1)) ** 2
    emission = 0.72 * dark_score + 0.28 * vessel_score - offset_penalty[None, :]

    count, width = emission.shape
    back = np.zeros((count, width), dtype=np.int16)
    previous = emission[0]
    delta = offsets[:, None] - offsets[None, :]
    # Permit gradual correction of a shaky/kinked guide while still making a
    # one-step jump to a neighboring neurite prohibitively expensive.
    transition = 0.025 * delta * delta
    for index in range(1, count):
        scores = previous[:, None] - transition
        best_previous = np.argmax(scores, axis=0)
        back[index] = best_previous.astype(np.int16)
        previous = emission[index] + scores[best_previous, np.arange(width)]
    chosen = np.zeros(count, dtype=np.int32)
    chosen[-1] = int(np.argmax(previous))
    for index in range(count - 1, 0, -1):
        chosen[index - 1] = int(back[index, chosen[index]])
    selected_offsets = offsets[chosen]
    snapped = local_samples + normal * selected_offsets[:, None]
    centerline_sigma = max(0.8, CENTERLINE_SMOOTH_UM / GUIDE_SAMPLE_STEP_UM)
    snapped = smooth_polyline(snapped, centerline_sigma, preserve_endpoints=True)
    snapped += np.asarray([y0, x0], dtype=np.float64)

    path_darkness = map_coordinates(
        robust_darkness(image), [snapped[:, 0], snapped[:, 1]], order=1, mode="nearest"
    )
    total_guide_shift = np.linalg.norm(
        snapped - raw_samples,
        axis=1,
    )
    regularization_shift = np.linalg.norm(samples - raw_samples, axis=1)
    metrics = {
        "meanGuideOffsetDisplayPx": float(np.mean(total_guide_shift)),
        "maxGuideOffsetDisplayPx": float(np.max(total_guide_shift)),
        "meanNormalSnapDisplayPx": float(np.mean(np.abs(selected_offsets))),
        "maxNormalSnapDisplayPx": float(np.max(np.abs(selected_offsets))),
        "meanGuideRegularizationDisplayPx": float(np.mean(regularization_shift)),
        "maxGuideRegularizationDisplayPx": float(np.max(regularization_shift)),
        "centerlineSmoothingUm": float(CENTERLINE_SMOOTH_UM),
        "meanPathDarkness": float(np.mean(path_darkness)),
        "pathSignalFraction": float(np.mean(path_darkness > 0.15)),
    }
    return snapped, metrics


def original_to_display(points_yx: np.ndarray, overview: dict) -> np.ndarray:
    y0, _, x0, _ = (float(value) for value in overview["analysisBoundsOriginalPixels"])
    scale = float(overview["scale"])
    points = np.asarray(points_yx, dtype=np.float64)
    return np.column_stack(((points[:, 0] - y0) * scale, (points[:, 1] - x0) * scale))


def display_to_original(points_yx: np.ndarray, overview: dict) -> np.ndarray:
    y0, _, x0, _ = (float(value) for value in overview["analysisBoundsOriginalPixels"])
    scale = float(overview["scale"])
    points = np.asarray(points_yx, dtype=np.float64)
    return np.column_stack((points[:, 0] / scale + y0, points[:, 1] / scale + x0))


def candidate_id(
    key_id: str,
    guide_id: str,
    source_file: str,
    path_yx: np.ndarray,
    algorithm_version: str = GUIDED_ALGORITHM_VERSION,
) -> str:
    payload = {
        "algorithm": algorithm_version,
        "keyId": key_id,
        "guideId": guide_id,
        "sourceFile": source_file,
        "path": np.rint(path_yx).astype(int).tolist(),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def render_guided_images(candidate: dict, base_gray: np.ndarray, path_display_yx: np.ndarray) -> None:
    for kind, margin in (("detail", 90), ("context", 260)):
        y0, y1, x0, x1 = crop_bounds(base_gray.shape, path_display_yx, margin)
        local_path = path_display_yx - np.asarray([y0, x0], dtype=np.float64)
        output = blend_polyline(base_gray[y0:y1, x0:x1], local_path)
        target = NEURON_REVIEW_ROOT / candidate["images"][kind]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(target), output):
            raise RuntimeError(f"Failed to write guided review image: {target}")


def refine_guide(key: dict, overview_index: int, guide: dict, rank: int) -> dict:
    overviews = key.get("overviews") or []
    if overview_index < 0 or overview_index >= len(overviews):
        raise ValueError("Guide overview index is invalid")
    overview = overviews[overview_index]
    source_file = str(overview["sourceFile"])
    if str(guide.get("sourceFile") or "") != source_file:
        raise ValueError("Guide source file does not match the overview")
    guide_original = np.asarray(guide.get("pointsOriginalPixels") or [], dtype=np.float64)
    if guide_original.ndim != 2 or guide_original.shape[1:] != (2,) or len(guide_original) < 2:
        raise ValueError("Guide points are invalid")
    if len(guide_original) > MAX_GUIDE_POINTS:
        raise ValueError("Guide has too many points")
    px_per_um = float(overview.get("pixelsPerUm") or key.get("pixelsPerUm") or 0.0)
    if not np.isfinite(px_per_um) or px_per_um <= 0:
        raise ValueError("Overview calibration is invalid")
    if polyline_length(guide_original) / px_per_um < MIN_GUIDE_LENGTH_UM:
        raise ValueError(f"Guide is shorter than {MIN_GUIDE_LENGTH_UM:g} um")
    bounds = [int(value) for value in overview["analysisBoundsOriginalPixels"]]
    y0, y1, x0, x1 = bounds
    if (
        np.any(guide_original[:, 0] < y0)
        or np.any(guide_original[:, 0] >= y1)
        or np.any(guide_original[:, 1] < x0)
        or np.any(guide_original[:, 1] >= x1)
    ):
        raise ValueError("Guide leaves the analysis bounds")

    base_path = NEURON_REVIEW_ROOT / str(overview["image"])
    base_gray = cv2.imread(str(base_path), cv2.IMREAD_GRAYSCALE)
    if base_gray is None:
        raise RuntimeError(f"Cannot read overview image: {base_path}")
    guide_display = original_to_display(guide_original, overview)
    effective_px_per_um = px_per_um * float(overview["scale"])
    snapped_display, refinement_metrics = snap_guide_to_ridge(
        base_gray, guide_display, effective_px_per_um
    )
    path_original = display_to_original(snapped_display, overview)
    cid = candidate_id(key["keyId"], str(guide["guideId"]), source_file, path_original)
    path_length_um = polyline_length(path_original) / px_per_um
    shape = path_shape_metrics(path_original, px_per_um)
    mode = str(overview.get("mode") or "cycle_reviewed_roi")
    image_paths = {
        "detail": f"guided_candidate_images/{cid}_detail.png",
        "context": f"guided_candidate_images/{cid}_context.png",
    }
    darkness = float(refinement_metrics["meanPathDarkness"])
    candidate = {
        "candidateId": cid,
        "guideId": str(guide["guideId"]),
        "keyId": str(key["keyId"]),
        "folder": str(key["folder"]),
        "region": str(key["region"]),
        "sourceFile": source_file,
        "overviewIndex": int(overview_index),
        "rankWithinKey": int(rank),
        "mode": mode,
        "analysisBoundsOriginalPixels": bounds,
        "pixelsPerUm": px_per_um,
        "pathOriginalPixels": np.rint(path_original).astype(int).tolist(),
        "provisionalLengthUm": float(path_length_um),
        "qualityScore": darkness,
        "selectionScore": darkness,
        "pathSignalFraction": float(refinement_metrics["pathSignalFraction"]),
        "pathContrast": darkness,
        "backboneAlgorithmVersion": GUIDED_ALGORITHM_VERSION,
        "reviewSchemaVersion": "v3-neuron-guided-review-state-3",
        "images": image_paths,
        **shape,
        **refinement_metrics,
    }
    render_guided_images(candidate, base_gray, snapped_display)
    return candidate
