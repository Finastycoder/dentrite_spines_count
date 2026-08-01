#!/usr/bin/env python3
"""Audit duplicate reviewed dendrites across repeated focus panels.

This script never edits the human review state. It writes a signed sidecar that
Module 2 can use to include one representative from each high-confidence
cross-panel duplicate cluster.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from project_config import load_project_config

ROOT = Path(__file__).resolve().parent
REVIEW_ROOT = ROOT / "neuron_review"
MANIFEST_PATH = REVIEW_ROOT / "candidate_manifest.json"
STATE_PATH = REVIEW_ROOT / "review_state.json"
OUTPUT_PATH = REVIEW_ROOT / "unique_neuron_selection.json"
REPORT_PATH = REVIEW_ROOT / "duplicate_neuron_report.md"
QC_PATH = REVIEW_ROOT / "duplicate_neuron_qc.png"
AMBIGUOUS_QC_PATH = REVIEW_ROOT / "duplicate_neuron_ambiguous_qc.png"
SCHEMA = "v3-neuron-dedup-1"
ALGORITHM = "cross-focus-sift-path-overlap-v2"

REGISTER_MAX_DIM = 1500
MATCH_DISTANCE_UM = 2.0
HIGH_SHORTER_COVERAGE = 0.75
HIGH_MEDIAN_DISTANCE_UM = 1.25
HIGH_P90_DISTANCE_UM = 2.75
HIGH_ORIENTATION_COSINE = 0.85
FOCUS_JITTER_COVERAGE = 0.82
FOCUS_JITTER_MEDIAN_UM = 1.50
FOCUS_JITTER_P90_UM = 2.25
ENDPOINT_VARIATION_COVERAGE = 0.78
ENDPOINT_VARIATION_MEDIAN_UM = 1.10
ENDPOINT_VARIATION_P90_UM = 3.75
ENDPOINT_VARIATION_LENGTH_RATIO = 0.90
CONTAINED_SEGMENT_COVERAGE = 0.95
CONTAINED_SEGMENT_MEDIAN_UM = 1.60
CONTAINED_SEGMENT_P90_UM = 2.00
IDENTITY_ORIENTATION_COSINE = 0.98
AMBIGUOUS_SHORTER_COVERAGE = 0.50
AMBIGUOUS_MEDIAN_DISTANCE_UM = 2.75
AMBIGUOUS_P90_DISTANCE_UM = 4.5
AMBIGUOUS_ORIENTATION_COSINE = 0.72


def duplicate_families(key_map: dict[str, dict]) -> dict[str, dict]:
    """Build within-folder families and apply optional cross-folder config families."""

    buckets: defaultdict[tuple[str, str], list[str]] = defaultdict(list)
    for key_id, key in key_map.items():
        buckets[(str(key["region"]), str(key["folder"]))].append(key_id)
    families: dict[str, dict] = {}
    for index, ((region, folder), key_ids) in enumerate(sorted(buckets.items()), start=1):
        if len(key_ids) > 1:
            families[f"within-folder-{index:03d}"] = {
                "region": region,
                "folders": {folder},
                "expectedPanels": len(key_ids),
            }

    configured = load_project_config().get("duplicateFamilies") or []
    configured_members: set[tuple[str, str]] = set()
    for index, item in enumerate(configured, start=1):
        if not isinstance(item, dict):
            raise RuntimeError("duplicateFamilies entries must be objects")
        region = str(item.get("region") or "").strip()
        folders = {str(value) for value in item.get("folders") or [] if str(value).strip()}
        family_id = str(item.get("id") or f"configured-{index:03d}")
        if not region or not folders:
            raise RuntimeError(f"Invalid duplicate family: {family_id}")
        expected = sum(
            1
            for key in key_map.values()
            if str(key.get("region")) == region and str(key.get("folder")) in folders
        )
        if expected < 2:
            raise RuntimeError(f"Configured duplicate family has fewer than two panels: {family_id}")
        families[family_id] = {
            "region": region,
            "folders": folders,
            "expectedPanels": expected,
        }
        configured_members.update((region, folder) for folder in folders)
    for family_id, definition in list(families.items()):
        if family_id.startswith("within-folder-") and any(
            (definition["region"], folder) in configured_members
            for folder in definition["folders"]
        ):
            del families[family_id]
    return families


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_sha(payload: object) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def load_inputs() -> tuple[dict, dict, str, str]:
    manifest_sha = sha256_file(MANIFEST_PATH)
    state_sha = sha256_file(STATE_PATH)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    if state.get("baseManifestSha256") != manifest.get("guidedBaseManifestSha256"):
        raise RuntimeError("Neuron review state does not match the candidate manifest")
    keys = {key["keyId"]: key for key in manifest.get("keys", [])}
    reviews = state.get("keyReviews", {})
    issues = []
    for key_id, key in keys.items():
        review = reviews.get(key_id)
        if not review or not review.get("confirmed"):
            issues.append(f"unconfirmed: {key_id}")
            continue
        guide_ids = {guide["guideId"] for guide in review.get("guideStrokes", [])}
        candidate_guide_ids = {
            candidate["guideId"] for candidate in review.get("refinedCandidates", [])
        }
        if guide_ids != candidate_guide_ids:
            issues.append(f"unrefined guides: {key_id}")
        if len(review.get("selectedCandidateIds", [])) < int(key.get("minimumRetained", 3)):
            issues.append(f"too few retained: {key_id}")
    if set(reviews) != set(keys):
        issues.append("review key set differs from manifest")
    if issues:
        raise RuntimeError("Neuron review gate failed:\n" + "\n".join(issues))
    return manifest, state, manifest_sha, state_sha


def overview_gray(key: dict) -> np.ndarray:
    path = REVIEW_ROOT / key["overviews"][0]["image"]
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Cannot read overview: {path}")
    return image


def registration_view(gray: np.ndarray) -> tuple[np.ndarray, float]:
    scale = min(1.0, REGISTER_MAX_DIM / max(gray.shape))
    width = max(1, int(round(gray.shape[1] * scale)))
    height = max(1, int(round(gray.shape[0] * scale)))
    small = gray if scale == 1.0 else cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
    low, high = np.percentile(small, (1, 99))
    normalized = np.clip((small.astype(np.float32) - low) / max(high - low, 1), 0, 1)
    normalized = (normalized * 255).astype(np.uint8)
    normalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(normalized)
    return normalized, scale


def register_moving_to_reference(moving: np.ndarray, reference: np.ndarray) -> dict:
    moving_small, moving_scale = registration_view(moving)
    reference_small, reference_scale = registration_view(reference)
    sift = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.012, edgeThreshold=14)
    moving_points, moving_desc = sift.detectAndCompute(moving_small, None)
    reference_points, reference_desc = sift.detectAndCompute(reference_small, None)
    if moving_desc is None or reference_desc is None:
        raise RuntimeError("SIFT found no registration descriptors")
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(moving_desc, reference_desc, k=2)
    good = [left for left, right in matches if left.distance < 0.74 * right.distance]
    if len(good) < 12:
        raise RuntimeError(f"Too few focus-series registration matches: {len(good)}")
    source = np.float32([moving_points[item.queryIdx].pt for item in good])
    target = np.float32([reference_points[item.trainIdx].pt for item in good])
    homography, inlier_mask = cv2.findHomography(source, target, cv2.RANSAC, 4.0)
    if homography is None or inlier_mask is None:
        raise RuntimeError("Focus-series homography failed")
    inliers = inlier_mask.ravel().astype(bool)
    inlier_count = int(inliers.sum())
    if inlier_count < 10:
        raise RuntimeError(f"Too few registration inliers: {inlier_count}")
    source_scale = np.diag([moving_scale, moving_scale, 1.0])
    reference_inverse = np.diag([1.0 / reference_scale, 1.0 / reference_scale, 1.0])
    matrix = reference_inverse @ homography @ source_scale
    matrix /= matrix[2, 2]

    projected = cv2.perspectiveTransform(source[inliers, None, :], homography)[:, 0, :]
    residual_small = np.linalg.norm(projected - target[inliers], axis=1)
    residual_reference = residual_small / reference_scale

    evaluation_scale = min(1.0, 900 / max(reference.shape))
    eval_width = max(1, int(round(reference.shape[1] * evaluation_scale)))
    eval_height = max(1, int(round(reference.shape[0] * evaluation_scale)))
    reference_eval = cv2.resize(reference, (eval_width, eval_height), interpolation=cv2.INTER_AREA)
    eval_matrix = np.diag([evaluation_scale, evaluation_scale, 1.0]) @ matrix
    warped = cv2.warpPerspective(moving, eval_matrix, (eval_width, eval_height), flags=cv2.INTER_LINEAR)
    valid_source = np.full(moving.shape, 255, dtype=np.uint8)
    valid = cv2.warpPerspective(valid_source, eval_matrix, (eval_width, eval_height), flags=cv2.INTER_NEAREST) > 0
    valid &= (reference_eval < 250) & (warped < 250)
    correlation = 0.0
    if int(valid.sum()) > 1000:
        left = reference_eval[valid].astype(np.float32)
        right = warped[valid].astype(np.float32)
        if left.std() > 1e-5 and right.std() > 1e-5:
            correlation = float(np.corrcoef(left, right)[0, 1])
    return {
        "matrix": matrix,
        "matches": len(good),
        "inliers": inlier_count,
        "inlierRatio": inlier_count / len(good),
        "medianResidualReferencePx": float(np.median(residual_reference)),
        "p90ResidualReferencePx": float(np.percentile(residual_reference, 90)),
        "intensityCorrelation": correlation,
        "overlapPixels": int(valid.sum()),
    }


def original_path_to_overview(candidate: dict, key: dict) -> np.ndarray:
    overview = key["overviews"][int(candidate.get("overviewIndex", 0))]
    y0, _, x0, _ = [float(value) for value in overview["analysisBoundsOriginalPixels"]]
    scale = float(overview["scale"])
    path = np.asarray(candidate["pathOriginalPixels"], dtype=np.float64)
    return np.column_stack(((path[:, 1] - x0) * scale, (path[:, 0] - y0) * scale))


def transform_xy(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float32)[None, :, :], matrix)[0].astype(np.float64)


def orientation_cosine(left: np.ndarray, right: np.ndarray) -> float:
    def principal(points: np.ndarray) -> np.ndarray:
        centered = points - points.mean(axis=0)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        vector = vh[0]
        return vector / max(float(np.linalg.norm(vector)), 1e-9)

    return float(abs(np.dot(principal(left), principal(right))))


def compare_paths(reference_record: dict, moving_record: dict, registration: dict) -> dict:
    reference_path = reference_record["pathOverviewXY"]
    moving_path = transform_xy(moving_record["pathOverviewXY"], registration["matrix"])
    reference_key = reference_record["key"]
    overview = reference_key["overviews"][0]
    effective_px_per_um = float(reference_key["pixelsPerUm"]) * float(overview["scale"])
    reference_tree = cKDTree(reference_path)
    moving_tree = cKDTree(moving_path)
    moving_to_reference = reference_tree.query(moving_path, k=1)[0] / effective_px_per_um
    reference_to_moving = moving_tree.query(reference_path, k=1)[0] / effective_px_per_um
    moving_is_shorter = float(moving_record["candidate"]["provisionalLengthUm"]) <= float(
        reference_record["candidate"]["provisionalLengthUm"]
    )
    shorter_distances = moving_to_reference if moving_is_shorter else reference_to_moving
    metrics = {
        "shorterCoverageWithin2Um": float(np.mean(shorter_distances <= MATCH_DISTANCE_UM)),
        "medianShorterDistanceUm": float(np.median(shorter_distances)),
        "p90ShorterDistanceUm": float(np.percentile(shorter_distances, 90)),
        "referenceCoverageWithin2Um": float(np.mean(reference_to_moving <= MATCH_DISTANCE_UM)),
        "movingCoverageWithin2Um": float(np.mean(moving_to_reference <= MATCH_DISTANCE_UM)),
        "orientationCosine": orientation_cosine(reference_path, moving_path),
        "lengthRatio": min(
            float(reference_record["candidate"]["provisionalLengthUm"]),
            float(moving_record["candidate"]["provisionalLengthUm"]),
        )
        / max(
            float(reference_record["candidate"]["provisionalLengthUm"]),
            float(moving_record["candidate"]["provisionalLengthUm"]),
            1e-6,
        ),
    }
    registration_ok = (
        registration["inliers"] >= 10
        and registration["inlierRatio"] >= 0.20
        and registration["medianResidualReferencePx"] / effective_px_per_um <= 2.0
        and (registration["intensityCorrelation"] >= 0.25 or registration["inliers"] >= 35)
    )
    strict_overlap = (
        registration_ok
        and metrics["shorterCoverageWithin2Um"] >= HIGH_SHORTER_COVERAGE
        and metrics["medianShorterDistanceUm"] <= HIGH_MEDIAN_DISTANCE_UM
        and metrics["p90ShorterDistanceUm"] <= HIGH_P90_DISTANCE_UM
        and metrics["orientationCosine"] >= HIGH_ORIENTATION_COSINE
    )
    focus_jitter = (
        registration_ok
        and metrics["shorterCoverageWithin2Um"] >= FOCUS_JITTER_COVERAGE
        and metrics["medianShorterDistanceUm"] <= FOCUS_JITTER_MEDIAN_UM
        and metrics["p90ShorterDistanceUm"] <= FOCUS_JITTER_P90_UM
        and metrics["orientationCosine"] >= IDENTITY_ORIENTATION_COSINE
    )
    endpoint_variation = (
        registration_ok
        and metrics["shorterCoverageWithin2Um"] >= ENDPOINT_VARIATION_COVERAGE
        and metrics["medianShorterDistanceUm"] <= ENDPOINT_VARIATION_MEDIAN_UM
        and metrics["p90ShorterDistanceUm"] <= ENDPOINT_VARIATION_P90_UM
        and metrics["lengthRatio"] >= ENDPOINT_VARIATION_LENGTH_RATIO
        and metrics["orientationCosine"] >= IDENTITY_ORIENTATION_COSINE
    )
    contained_segment = (
        registration_ok
        and metrics["shorterCoverageWithin2Um"] >= CONTAINED_SEGMENT_COVERAGE
        and metrics["medianShorterDistanceUm"] <= CONTAINED_SEGMENT_MEDIAN_UM
        and metrics["p90ShorterDistanceUm"] <= CONTAINED_SEGMENT_P90_UM
        and metrics["orientationCosine"] >= IDENTITY_ORIENTATION_COSINE
    )
    high = strict_overlap or focus_jitter or endpoint_variation or contained_segment
    ambiguous = (
        registration_ok
        and not high
        and metrics["shorterCoverageWithin2Um"] >= AMBIGUOUS_SHORTER_COVERAGE
        and metrics["medianShorterDistanceUm"] <= AMBIGUOUS_MEDIAN_DISTANCE_UM
        and metrics["p90ShorterDistanceUm"] <= AMBIGUOUS_P90_DISTANCE_UM
        and metrics["orientationCosine"] >= AMBIGUOUS_ORIENTATION_COSINE
    )
    metrics["registrationPassed"] = registration_ok
    metrics["identityMatchMode"] = (
        "strict_overlap"
        if strict_overlap
        else "focus_jitter"
        if focus_jitter
        else "endpoint_variation"
        if endpoint_variation
        else "contained_segment"
        if contained_segment
        else None
    )
    metrics["classification"] = "high_confidence_duplicate" if high else "ambiguous" if ambiguous else "distinct"
    return metrics


def path_quality(record: dict, image: np.ndarray) -> dict:
    path = record["pathOverviewXY"]
    gray = image.astype(np.float32)
    low, high = np.percentile(gray, (2, 98))
    normalized = np.clip((gray - low) / max(high - low, 1), 0, 1).astype(np.float32)
    darkness = 1.0 - normalized
    gx = cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)
    xs = np.clip(np.rint(path[:, 0]).astype(int), 0, image.shape[1] - 1)
    ys = np.clip(np.rint(path[:, 1]).astype(int), 0, image.shape[0] - 1)
    path_gradient = float(np.median(gradient[ys, xs]))
    tissue = normalized < 0.96
    global_gradient = float(np.median(gradient[tissue])) if tissue.any() else float(np.median(gradient))
    focus_ratio = path_gradient / max(global_gradient, 1e-6)
    path_darkness = float(np.mean(darkness[ys, xs]))
    candidate = record["candidate"]
    signal_fraction = float(candidate.get("pathSignalFraction", 0.0))
    mean_path_darkness = float(candidate.get("meanPathDarkness", path_darkness))
    straightness = float(candidate.get("straightness", 0.0))
    score = (
        math.log1p(max(focus_ratio, 0.0))
        + 1.5 * signal_fraction
        + mean_path_darkness
        + 0.2 * straightness
        - (0.2 if candidate.get("curvatureFlag") else 0.0)
    )
    return {
        "qualityScore": score,
        "focusRatio": focus_ratio,
        "sampledPathDarkness": path_darkness,
        "pathSignalFraction": signal_fraction,
        "meanPathDarkness": mean_path_darkness,
        "straightness": straightness,
    }


class UnionFind:
    def __init__(self, values: list[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def build_records(manifest: dict, state: dict) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    key_map = {key["keyId"]: key for key in manifest["keys"]}
    all_records = {}
    by_key = defaultdict(list)
    for key_id, review in state["keyReviews"].items():
        key = key_map[key_id]
        selected = set(review["selectedCandidateIds"])
        for candidate in review["refinedCandidates"]:
            if candidate["candidateId"] not in selected:
                continue
            record = {
                "candidateId": candidate["candidateId"],
                "keyId": key_id,
                "folder": key["folder"],
                "region": key["region"],
                "sourceFile": candidate["sourceFile"],
                "key": key,
                "candidate": candidate,
                "pathOverviewXY": original_path_to_overview(candidate, key),
            }
            all_records[record["candidateId"]] = record
            by_key[key_id].append(record)
    return all_records, by_key


def registration_key(moving_key_id: str, reference_key_id: str) -> str:
    return f"{moving_key_id}=>{reference_key_id}"


def render_qc(
    clusters: list[dict],
    records: dict[str, dict],
    registrations: dict[str, dict],
    images: dict[str, np.ndarray],
    output_path: Path = QC_PATH,
) -> None:
    if not clusters:
        canvas = np.full((180, 1000, 3), 245, dtype=np.uint8)
        cv2.putText(canvas, "No high-confidence duplicate neuron clusters", (25, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2, cv2.LINE_AA)
        cv2.imwrite(str(output_path), canvas)
        return
    colors = [(0, 220, 255), (255, 80, 80), (90, 220, 90), (220, 80, 220), (255, 170, 40)]
    rows = []
    for cluster in clusters:
        representative_id = cluster["representativeCandidateId"]
        representative = records[representative_id]
        reference_key_id = representative["keyId"]
        base = images[reference_key_id]
        paths = []
        for member_index, candidate_id in enumerate(cluster["memberCandidateIds"]):
            member = records[candidate_id]
            path = member["pathOverviewXY"]
            if member["keyId"] != reference_key_id:
                registration = registrations[registration_key(member["keyId"], reference_key_id)]
                path = transform_xy(path, registration["matrix"])
            paths.append((path, colors[member_index % len(colors)], candidate_id == representative_id))
        all_points = np.vstack([path for path, _, _ in paths])
        margin = 160
        x0 = max(0, int(np.floor(all_points[:, 0].min())) - margin)
        x1 = min(base.shape[1], int(np.ceil(all_points[:, 0].max())) + margin + 1)
        y0 = max(0, int(np.floor(all_points[:, 1].min())) - margin)
        y1 = min(base.shape[0], int(np.ceil(all_points[:, 1].max())) + margin + 1)
        crop = cv2.cvtColor(base[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
        for path, color, representative_flag in paths:
            local = path - np.asarray([x0, y0])
            xy = np.rint(local).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(crop, [xy], False, color, 4 if representative_flag else 2, cv2.LINE_AA)
        max_width = 1200
        scale = min(1.0, max_width / crop.shape[1])
        if scale < 1.0:
            crop = cv2.resize(crop, (int(round(crop.shape[1] * scale)), int(round(crop.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        header = np.full((58, max(crop.shape[1], 700), 3), 245, dtype=np.uint8)
        text = f"{cluster['clusterId']} | {cluster['region']} | members={len(paths)} | representative={representative_id[:8]}"
        cv2.putText(header, text, (8, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (25, 25, 25), 1, cv2.LINE_AA)
        if crop.shape[1] < header.shape[1]:
            padded = np.full((crop.shape[0], header.shape[1], 3), 245, dtype=np.uint8)
            padded[:, : crop.shape[1]] = crop
            crop = padded
        rows.append(np.vstack((header, crop)))
    width = max(row.shape[1] for row in rows)
    padded_rows = []
    for row in rows:
        if row.shape[1] < width:
            padded = np.full((row.shape[0], width, 3), 245, dtype=np.uint8)
            padded[:, : row.shape[1]] = row
            row = padded
        padded_rows.append(row)
    cv2.imwrite(str(output_path), np.vstack(padded_rows))


def audit(write_outputs: bool) -> dict:
    manifest, state, manifest_sha, state_sha = load_inputs()
    records, by_key = build_records(manifest, state)
    key_map = {key["keyId"]: key for key in manifest["keys"]}
    images: dict[str, np.ndarray] = {}
    registrations: dict[str, dict] = {}
    pair_metrics = []
    high_edges = []
    ambiguous_edges = []
    family_key_ids = {}

    for family_id, definition in duplicate_families(key_map).items():
        key_ids = sorted(
            key_id
            for key_id, key in key_map.items()
            if key["region"] == definition["region"] and key["folder"] in definition["folders"]
        )
        if len(key_ids) != definition["expectedPanels"]:
            raise RuntimeError(
                f"{family_id} expected {definition['expectedPanels']} panels, found {len(key_ids)}"
            )
        family_key_ids[family_id] = key_ids
        for key_id in key_ids:
            images.setdefault(key_id, overview_gray(key_map[key_id]))
            for record in by_key[key_id]:
                record["quality"] = path_quality(record, images[key_id])
        for reference_index in range(len(key_ids)):
            reference_key_id = key_ids[reference_index]
            for moving_key_id in key_ids[reference_index + 1 :]:
                registration = register_moving_to_reference(images[moving_key_id], images[reference_key_id])
                registration["movingKeyId"] = moving_key_id
                registration["referenceKeyId"] = reference_key_id
                registrations[registration_key(moving_key_id, reference_key_id)] = registration
                registrations[registration_key(reference_key_id, moving_key_id)] = {
                    **registration,
                    "matrix": np.linalg.inv(registration["matrix"]),
                    "movingKeyId": reference_key_id,
                    "referenceKeyId": moving_key_id,
                }
                for reference_record in by_key[reference_key_id]:
                    for moving_record in by_key[moving_key_id]:
                        metrics = compare_paths(reference_record, moving_record, registration)
                        row = {
                            "familyId": family_id,
                            "referenceCandidateId": reference_record["candidateId"],
                            "movingCandidateId": moving_record["candidateId"],
                            "referenceKeyId": reference_key_id,
                            "movingKeyId": moving_key_id,
                            **metrics,
                        }
                        pair_metrics.append(row)
                        if metrics["classification"] == "high_confidence_duplicate":
                            high_edges.append(row)
                        elif metrics["classification"] == "ambiguous":
                            ambiguous_edges.append(row)

    selected_ids = sorted(records)
    union = UnionFind(selected_ids)
    for edge in high_edges:
        union.union(edge["referenceCandidateId"], edge["movingCandidateId"])
    grouped = defaultdict(list)
    for candidate_id in selected_ids:
        grouped[union.find(candidate_id)].append(candidate_id)
    clusters = []
    excluded = set()
    for members in grouped.values():
        member_keys = {records[candidate_id]["keyId"] for candidate_id in members}
        if len(members) < 2 or len(member_keys) < 2:
            continue
        ranked = sorted(
            members,
            key=lambda candidate_id: (
                records[candidate_id]["quality"]["qualityScore"],
                float(records[candidate_id]["candidate"]["provisionalLengthUm"]),
            ),
            reverse=True,
        )
        representative = ranked[0]
        excluded.update(ranked[1:])
        family_id = next(
            edge["familyId"]
            for edge in high_edges
            if edge["referenceCandidateId"] in members and edge["movingCandidateId"] in members
        )
        cluster = {
            "clusterId": f"dup-{len(clusters) + 1:03d}",
            "familyId": family_id,
            "region": records[representative]["region"],
            "memberCandidateIds": ranked,
            "representativeCandidateId": representative,
            "excludedDuplicateCandidateIds": ranked[1:],
            "members": [
                {
                    "candidateId": candidate_id,
                    "keyId": records[candidate_id]["keyId"],
                    "sourceFile": records[candidate_id]["sourceFile"],
                    "provisionalLengthUm": float(records[candidate_id]["candidate"]["provisionalLengthUm"]),
                    **records[candidate_id]["quality"],
                }
                for candidate_id in ranked
            ],
        }
        clusters.append(cluster)

    included = sorted(set(selected_ids) - excluded)
    serializable_registrations = []
    seen_pairs = set()
    for family_id, key_ids in family_key_ids.items():
        for reference_index in range(len(key_ids)):
            reference_key_id = key_ids[reference_index]
            for moving_key_id in key_ids[reference_index + 1 :]:
                key = registration_key(moving_key_id, reference_key_id)
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                registration = registrations[key]
                serializable_registrations.append(
                    {
                        "familyId": family_id,
                        "movingKeyId": moving_key_id,
                        "referenceKeyId": reference_key_id,
                        "matrix": registration["matrix"].tolist(),
                        **{name: value for name, value in registration.items() if name not in {"matrix", "movingKeyId", "referenceKeyId"}},
                    }
                )
    output = {
        "schemaVersion": SCHEMA,
        "algorithm": ALGORITHM,
        "createdAtLocalTime": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "candidateManifestSha256": manifest_sha,
        "guidedBaseManifestSha256": manifest["guidedBaseManifestSha256"],
        "neuronReviewStateSha256": state_sha,
        "reviewedSelectedCandidateCount": len(selected_ids),
        "uniqueIncludedCandidateCount": len(included),
        "excludedDuplicateCandidateCount": len(excluded),
        "highConfidenceClusterCount": len(clusters),
        "ambiguousPairCount": len(ambiguous_edges),
        "policy": {
            "automaticExclusion": "high-confidence cross-panel duplicates only",
            "ambiguousPairs": "retained pending manual interpretation",
            "samePanelPairs": "not deduplicated by this audit",
            "identityMatchModes": [
                "strict_overlap",
                "focus_jitter",
                "endpoint_variation",
                "contained_segment",
            ],
            "matchDistanceUm": MATCH_DISTANCE_UM,
            "highShorterCoverage": HIGH_SHORTER_COVERAGE,
            "highMedianDistanceUm": HIGH_MEDIAN_DISTANCE_UM,
            "highP90DistanceUm": HIGH_P90_DISTANCE_UM,
            "highOrientationCosine": HIGH_ORIENTATION_COSINE,
        },
        "families": family_key_ids,
        "registrations": serializable_registrations,
        "clusters": clusters,
        "highConfidenceEdges": high_edges,
        "ambiguousEdges": ambiguous_edges,
        "includedCandidateIds": included,
        "excludedDuplicateCandidateIds": sorted(excluded),
    }
    output["selectionSha256"] = stable_sha(
        {
            "manifest": manifest_sha,
            "state": state_sha,
            "algorithm": ALGORITHM,
            "includedCandidateIds": included,
            "excludedDuplicateCandidateIds": sorted(excluded),
        }
    )
    if write_outputs:
        if sha256_file(MANIFEST_PATH) != manifest_sha or sha256_file(STATE_PATH) != state_sha:
            raise RuntimeError("Neuron review inputs changed during duplicate audit")
        atomic_json(OUTPUT_PATH, output)
        render_qc(clusters, records, registrations, images)
        ambiguous_clusters = [
            {
                "clusterId": f"ambiguous-{index:03d}",
                "region": records[edge["referenceCandidateId"]]["region"],
                "representativeCandidateId": edge["referenceCandidateId"],
                "memberCandidateIds": [edge["referenceCandidateId"], edge["movingCandidateId"]],
            }
            for index, edge in enumerate(ambiguous_edges, start=1)
        ]
        render_qc(ambiguous_clusters, records, registrations, images, AMBIGUOUS_QC_PATH)
        lines = [
            "# Duplicate Neuron Audit",
            "",
            f"- Review state SHA256: `{state_sha}`",
            f"- Reviewed selected paths: {len(selected_ids)}",
            f"- High-confidence duplicate clusters: {len(clusters)}",
            f"- Excluded duplicate paths: {len(excluded)}",
            f"- Unique paths entering Module 2: {len(included)}",
            f"- Ambiguous cross-panel pairs retained: {len(ambiguous_edges)}",
            "",
            "Only high-confidence cross-focus matches are excluded. Ambiguous pairs remain included.",
            "",
            "## Clusters",
            "",
        ]
        if not clusters:
            lines.append("No high-confidence duplicate clusters were found.")
        for cluster in clusters:
            lines.extend(
                [
                    f"### {cluster['clusterId']} ({cluster['region']})",
                    "",
                    f"- Representative: `{cluster['representativeCandidateId']}`",
                    f"- Excluded duplicates: {', '.join(f'`{value}`' for value in cluster['excludedDuplicateCandidateIds'])}",
                    "",
                ]
            )
        REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()
    output = audit(write_outputs=args.run)
    print(
        json.dumps(
            {
                "reviewedSelected": output["reviewedSelectedCandidateCount"],
                "uniqueIncluded": output["uniqueIncludedCandidateCount"],
                "excludedDuplicates": output["excludedDuplicateCandidateCount"],
                "clusters": output["highConfidenceClusterCount"],
                "ambiguousPairs": output["ambiguousPairCount"],
                "selectionSha256": output["selectionSha256"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
