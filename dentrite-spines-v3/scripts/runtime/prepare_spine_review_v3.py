#!/usr/bin/env python3
"""Generate blinded Module-2 spine review assets from unique reviewed dendrites."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parent

from v3_raw_backbone import BackboneConfig, path_corridor_mask  # noqa: E402
from v3_raw_inference import (  # noqa: E402
    BackboneProposal,
    load_spine_model,
    score_backbone_proposals_local,
    smoothed_path_length_um,
)
from v3_raw_spine_detector import (  # noqa: E402
    DetectorConfig,
    NMS_RADIUS_PX,
    normalize_dark_foreground,
    read_raw_crop,
)


MANIFEST_PATH = ROOT / "neuron_review" / "candidate_manifest.json"
STATE_PATH = ROOT / "neuron_review" / "review_state.json"
UNIQUE_SELECTION_PATH = ROOT / "neuron_review" / "unique_neuron_selection.json"
MODEL_PATH = ROOT / "models" / "raw_spine_cnn.pt"
DEFAULT_OUTPUT_DIR = ROOT / "spine_review"
SCHEMA_VERSION = "v3-spine-review-manifest-1"
PRIVATE_SCHEMA_VERSION = "v3-spine-review-private-map-1"
BATCH_VERSION = "v3.1-portable-review-batch-1"
SHARD_SCHEMA_VERSION = "v3-spine-review-shard-1"
SUPPORTED_BACKBONES = {"v3-guided-ridge-dp-2"}
CYCLE_THRESHOLD = 0.450
CROP_MARGIN_PX = 96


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
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def blind_id(candidate_id: str) -> str:
    token = hashlib.sha256(f"{BATCH_VERSION}:{candidate_id}".encode("utf-8")).hexdigest()[:12]
    return f"DR-{token.upper()}"


def load_inputs() -> tuple[dict[str, dict], dict[str, str], dict]:
    manifest_sha = sha256_file(MANIFEST_PATH)
    state_sha = sha256_file(STATE_PATH)
    selection_file_sha = sha256_file(UNIQUE_SELECTION_PATH)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    selection = json.loads(UNIQUE_SELECTION_PATH.read_text(encoding="utf-8"))
    if selection.get("candidateManifestSha256") != manifest_sha:
        raise RuntimeError("Unique-neuron selection does not match the candidate manifest")
    if selection.get("neuronReviewStateSha256") != state_sha:
        raise RuntimeError("Unique-neuron selection does not match the completed neuron review")
    key_map = {key["keyId"]: key for key in manifest.get("keys", [])}
    candidates: dict[str, dict] = {}
    selected_ids = set()
    for key_id, review in (state.get("keyReviews") or {}).items():
        if key_id not in key_map or not review.get("confirmed"):
            raise RuntimeError(f"Unconfirmed or foreign neuron-review key: {key_id}")
        selected = set(review.get("selectedCandidateIds") or [])
        selected_ids.update(selected)
        for item in review.get("refinedCandidates") or []:
            candidate_id = str(item.get("candidateId") or "")
            if candidate_id not in selected:
                continue
            if candidate_id in candidates:
                raise RuntimeError(f"Duplicate reviewed candidate ID: {candidate_id}")
            if item.get("backboneAlgorithmVersion") not in SUPPORTED_BACKBONES:
                raise RuntimeError(f"Unsupported refined centerline: {candidate_id}")
            if str(item.get("keyId")) != key_id:
                raise RuntimeError(f"Candidate key mismatch: {candidate_id}")
            copy = dict(item)
            copy["sourceSha256"] = key_map[key_id]["sourceSha256"]
            candidates[candidate_id] = copy
    included = set(selection.get("includedCandidateIds") or [])
    excluded = set(selection.get("excludedDuplicateCandidateIds") or [])
    if included & excluded or included | excluded != selected_ids:
        raise RuntimeError("Unique-neuron sidecar does not partition the reviewed candidates")
    if len(included) != int(selection.get("uniqueIncludedCandidateCount", -1)):
        raise RuntimeError("Unique-neuron count does not match its sidecar")
    candidates = {candidate_id: candidates[candidate_id] for candidate_id in sorted(included)}
    signatures = {
        "candidateManifestSha256": manifest_sha,
        "neuronReviewStateSha256": state_sha,
        "uniqueSelectionFileSha256": selection_file_sha,
        "uniqueSelectionSha256": str(selection["selectionSha256"]),
        "modelSha256": sha256_file(MODEL_PATH),
    }
    return candidates, signatures, selection


def group_candidates(candidates: dict[str, dict]) -> list[tuple[tuple[str, tuple[int, ...], str], list[dict]]]:
    grouped: dict[tuple[str, tuple[int, ...], str], list[dict]] = defaultdict(list)
    for item in candidates.values():
        source = Path(item["sourceFile"])
        if not source.is_file():
            raise RuntimeError(f"Raw source is missing: {source}")
        key = (
            str(source),
            tuple(int(value) for value in item["analysisBoundsOriginalPixels"]),
            str(item["mode"]),
        )
        grouped[key].append(item)
    output = []
    for key in sorted(grouped, key=lambda value: (value[0].lower(), value[1], value[2])):
        records = sorted(grouped[key], key=lambda item: str(item["candidateId"]))
        output.append((key, records))
    return output


def display_uint8(inverted: np.ndarray) -> np.ndarray:
    return np.clip(255.0 * (1.0 - inverted), 0, 255).astype(np.uint8)


def path_crop_bounds(item: dict) -> tuple[int, int, int, int]:
    path = np.asarray(item["pathOriginalPixels"], dtype=np.float64)
    ay0, ay1, ax0, ax1 = (int(value) for value in item["analysisBoundsOriginalPixels"])
    y0 = max(ay0, int(math.floor(path[:, 0].min())) - CROP_MARGIN_PX)
    y1 = min(ay1, int(math.ceil(path[:, 0].max())) + CROP_MARGIN_PX + 1)
    x0 = max(ax0, int(math.floor(path[:, 1].min())) - CROP_MARGIN_PX)
    x1 = min(ax1, int(math.ceil(path[:, 1].max())) + CROP_MARGIN_PX + 1)
    return y0, y1, x0, x1


def nearest_path_distance(points: np.ndarray, path: np.ndarray) -> np.ndarray:
    if not len(points) or not len(path):
        return np.full(len(points), np.inf, dtype=np.float32)
    return cKDTree(path).query(points, k=1)[0].astype(np.float32)


def point_records(
    result,
    threshold: float,
    path: np.ndarray,
    other_paths: list[np.ndarray],
    crop_offset: np.ndarray,
    analysis_origin: np.ndarray,
    candidate_id: str,
    model_sha: str,
) -> list[dict]:
    selected_points = result.spine_points
    selected_scores = result.spine_scores
    shaft_distance = nearest_path_distance(selected_points, path)
    endpoint_distance = (
        np.minimum(
            np.linalg.norm(selected_points - path[0], axis=1),
            np.linalg.norm(selected_points - path[-1], axis=1),
        )
        if len(selected_points)
        else np.empty(0)
    )
    other_distance = (
        cKDTree(np.vstack(other_paths)).query(selected_points, k=1)[0]
        if other_paths
        else np.full(len(selected_points), np.inf)
    )
    all_points = result.all_candidate_points
    output = []
    for index, (point, score) in enumerate(zip(selected_points, selected_scores)):
        distances = np.linalg.norm(all_points - point, axis=1) if len(all_points) else np.empty(0)
        competition = bool(np.sum((distances > 0.01) & (distances <= NMS_RADIUS_PX * 1.35)) > 0)
        tags = []
        if float(score) - threshold < 0.08:
            tags.append("near_threshold")
        if float(shaft_distance[index]) < 2.0:
            tags.append("shaft_center")
        if float(shaft_distance[index]) > 15.0:
            tags.append("corridor_edge")
        if float(endpoint_distance[index]) < 10.0:
            tags.append("path_endpoint")
        if float(other_distance[index]) < 20.0:
            tags.append("near_other_centerline")
        if competition:
            tags.append("nms_competition")
        display_point = point - crop_offset
        original_point = point + analysis_origin
        token = hashlib.sha256(
            (
                f"{candidate_id}|{original_point[0]:.3f}|{original_point[1]:.3f}|"
                f"{model_sha}|{threshold:.3f}|{NMS_RADIUS_PX:.3f}"
            ).encode("utf-8")
        ).hexdigest()[:12]
        output.append(
            {
                "pointId": f"P-{token.upper()}",
                "y": round(float(display_point[0]), 3),
                "x": round(float(display_point[1]), 3),
                "analysisY": round(float(point[0]), 3),
                "analysisX": round(float(point[1]), 3),
                "originalY": round(float(original_point[0]), 3),
                "originalX": round(float(original_point[1]), 3),
                "score": round(float(score), 6),
                "distanceToCenterlinePx": round(float(shaft_distance[index]), 3),
                "riskTags": tags,
                "risk": "high" if tags else "low",
            }
        )
    return output


def process_group(
    group_key: tuple[str, tuple[int, ...], str],
    records: list[dict],
    model,
    model_sha: str,
    asset_dir: Path,
) -> tuple[list[dict], list[dict]]:
    source_file, analysis_bounds, mode = group_key
    if mode != "cycle_reviewed_roi":
        raise RuntimeError(f"Unsupported new-batch acquisition mode: {mode}")
    inverted = normalize_dark_foreground(read_raw_crop(Path(source_file), analysis_bounds))
    ay0, _, ax0, _ = analysis_bounds
    analysis_origin = np.asarray([ay0, ax0], dtype=np.float64)
    proposals = []
    indexed_records = {}
    paths = {}
    for proposal_index, item in enumerate(records):
        candidate_id = str(item["candidateId"])
        px_per_um = float(item["pixelsPerUm"])
        path = np.asarray(item["pathOriginalPixels"], dtype=np.float64) - analysis_origin
        corridor = path_corridor_mask(
            inverted.shape,
            [(int(round(y)), int(round(x))) for y, x in path],
            int(round(BackboneConfig().corridor_half_width_um * px_per_um)),
        )
        proposals.append(
            BackboneProposal(
                path=path,
                corridor=corridor,
                length_um=smoothed_path_length_um(path, px_per_um),
                quality_score=float(item["qualityScore"]),
                source_indices=(proposal_index,),
            )
        )
        indexed_records[proposal_index] = item
        paths[candidate_id] = path
    results = score_backbone_proposals_local(
        inverted,
        model,
        proposals,
        DetectorConfig(corridor_half_width_px=6),
        score_threshold=CYCLE_THRESHOLD,
        nms_radius_px=NMS_RADIUS_PX,
        max_scored_proposals=0,
    )
    if len(results) != len(records):
        raise RuntimeError(f"Spine inference returned {len(results)} of {len(records)} centerlines for {source_file}")
    result_map = {int(result.backbone.source_indices[0]): result for result in results}
    public_items = []
    private_items = []
    for proposal_index in range(len(records)):
        item = indexed_records[proposal_index]
        candidate_id = str(item["candidateId"])
        result = result_map[proposal_index]
        crop_global = path_crop_bounds(item)
        cy0, cy1, cx0, cx1 = crop_global
        ly0, ly1, lx0, lx1 = cy0 - ay0, cy1 - ay0, cx0 - ax0, cx1 - ax0
        crop_image = display_uint8(inverted[ly0:ly1, lx0:lx1])
        blind = blind_id(candidate_id)
        asset_name = f"{safe_name(blind)}.png"
        asset_path = asset_dir / asset_name
        if not cv2.imwrite(str(asset_path), crop_image):
            raise RuntimeError(f"Could not write review asset: {asset_path}")
        path = paths[candidate_id]
        other_paths = [other for other_id, other in paths.items() if other_id != candidate_id]
        points = point_records(
            result,
            CYCLE_THRESHOLD,
            path,
            other_paths,
            np.asarray([ly0, lx0], dtype=np.float64),
            analysis_origin,
            candidate_id,
            model_sha,
        )
        path_crop = path - np.asarray([ly0, lx0], dtype=np.float64)
        length_um = float(result.backbone.length_um)
        raw_density = len(points) / max(length_um, 1e-6) * 1000.0
        public_items.append(
            {
                "blindId": blind,
                "asset": f"assets/{asset_name}",
                "assetSha256": sha256_file(asset_path),
                "width": int(crop_image.shape[1]),
                "height": int(crop_image.shape[0]),
                "path": [[round(float(y), 3), round(float(x), 3)] for y, x in path_crop],
                "rawSpines": [
                    {"pointId": point["pointId"], "y": point["y"], "x": point["x"]}
                    for point in points
                ],
                "rawSpineCount": len(points),
                "lengthUm": round(length_um, 6),
                "rawDensity": round(raw_density, 6),
            }
        )
        high_risk = sum(point["risk"] == "high" for point in points)
        private_items.append(
            {
                "blindId": blind,
                "candidateId": candidate_id,
                "keyId": item["keyId"],
                "folder": item["folder"],
                "region": item["region"],
                "mode": mode,
                "sourceFile": source_file,
                "sourceSha256": item["sourceSha256"],
                "analysisBoundsOriginalPixels": list(analysis_bounds),
                "cropBoundsOriginalPixels": list(crop_global),
                "threshold": CYCLE_THRESHOLD,
                "nmsRadiusPx": NMS_RADIUS_PX,
                "modelSpines": points,
                "rawMeasurement": {
                    "spines": len(points),
                    "lengthUm": round(length_um, 6),
                    "density": round(raw_density, 6),
                },
                "riskSummary": {
                    "highRiskPoints": high_risk,
                    "fraction": round(high_risk / max(len(points), 1), 4),
                    "priority": "high" if high_risk >= max(3, math.ceil(len(points) * 0.25)) else "routine",
                },
            }
        )
    return public_items, private_items


def shard_path(output_dir: Path, shard_index: int, shard_count: int) -> Path:
    return output_dir / "shards" / f"shard_{shard_index:02d}_of_{shard_count:02d}.json"


def run_shard(output_dir: Path, shard_index: int, shard_count: int, max_groups: int | None) -> dict:
    if shard_count < 1 or shard_index < 0 or shard_index >= shard_count:
        raise ValueError("Invalid shard index/count")
    candidates, signatures, _ = load_inputs()
    groups = [group for index, group in enumerate(group_candidates(candidates)) if index % shard_count == shard_index]
    if max_groups is not None:
        groups = groups[:max_groups]
    asset_dir = output_dir / "assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    model, metadata = load_spine_model(MODEL_PATH, allow_unvalidated=True)
    if bool(metadata.get("production_ready", False)):
        raise RuntimeError("Unexpected model readiness change; re-audit the Module-2 contract")
    public_items = []
    private_items = []
    for index, (group_key, records) in enumerate(groups, start=1):
        print(
            f"shard {shard_index + 1}/{shard_count} group {index}/{len(groups)}: "
            f"{Path(group_key[0]).name} ({len(records)} dendrites)",
            flush=True,
        )
        public, private = process_group(group_key, records, model, signatures["modelSha256"], asset_dir)
        public_items.extend(public)
        private_items.extend(private)
    payload = {
        "schemaVersion": SHARD_SCHEMA_VERSION,
        "batchVersion": BATCH_VERSION,
        "shardIndex": shard_index,
        "shardCount": shard_count,
        "completeShard": max_groups is None,
        **signatures,
        "candidateIds": sorted(item["candidateId"] for item in private_items),
        "publicItems": public_items,
        "privateItems": private_items,
    }
    payload["shardSignature"] = stable_sha(
        {
            "batchVersion": BATCH_VERSION,
            "shardIndex": shard_index,
            "shardCount": shard_count,
            "signatures": signatures,
            "candidateIds": payload["candidateIds"],
        }
    )
    path = shard_path(output_dir, shard_index, shard_count)
    atomic_json(path, payload)
    return payload


def assemble(output_dir: Path, shard_count: int) -> dict:
    candidates, signatures, selection = load_inputs()
    public_items = []
    private_items = []
    for shard_index in range(shard_count):
        path = shard_path(output_dir, shard_index, shard_count)
        if not path.is_file():
            raise RuntimeError(f"Missing Module-2 shard: {path}")
        shard = json.loads(path.read_text(encoding="utf-8"))
        if not shard.get("completeShard") or shard.get("shardIndex") != shard_index:
            raise RuntimeError(f"Incomplete or mismatched Module-2 shard: {path}")
        for name, value in signatures.items():
            if shard.get(name) != value:
                raise RuntimeError(f"Stale Module-2 shard signature {name}: {path}")
        public_items.extend(shard.get("publicItems") or [])
        private_items.extend(shard.get("privateItems") or [])
    candidate_ids = [item["candidateId"] for item in private_items]
    blind_ids = [item["blindId"] for item in public_items]
    if len(candidate_ids) != len(set(candidate_ids)) or set(candidate_ids) != set(candidates):
        raise RuntimeError("Assembled Module-2 shards do not equal the unique-neuron selection")
    if len(blind_ids) != len(set(blind_ids)) or len(public_items) != len(private_items):
        raise RuntimeError("Assembled public/private Module-2 items are inconsistent")
    public_items.sort(
        key=lambda item: hashlib.sha256(
            f"{BATCH_VERSION}|display-order|{item['blindId']}".encode("utf-8")
        ).hexdigest()
    )
    private_items.sort(key=lambda item: item["blindId"])
    manifest = {
        "schemaVersion": SCHEMA_VERSION,
        "pilotVersion": BATCH_VERSION,
        "blinded": True,
        "itemCount": len(public_items),
        "modelSha256": signatures["modelSha256"],
        "modelProductionReady": False,
        "modelUse": "qc_human_review_only",
        "frozenNeuronReviewSha256": signatures["neuronReviewStateSha256"],
        "uniqueSelectionSha256": signatures["uniqueSelectionSha256"],
        "uniqueSelectionFileSha256": signatures["uniqueSelectionFileSha256"],
        "densityDefinition": "reviewed_spine_count / length_um * 1000",
        "items": public_items,
    }
    manifest["manifestSha256"] = stable_sha(manifest)
    private_payload = {
        "schemaVersion": PRIVATE_SCHEMA_VERSION,
        "pilotVersion": BATCH_VERSION,
        "manifestSha256": manifest["manifestSha256"],
        "candidateManifestSha256": signatures["candidateManifestSha256"],
        "neuronReviewStateSha256": signatures["neuronReviewStateSha256"],
        "uniqueSelectionSha256": signatures["uniqueSelectionSha256"],
        "selectionPolicy": selection.get("policy"),
        "samplingContract": {"allUniqueReviewedDendrites": len(private_items)},
        "items": private_items,
    }
    atomic_json(output_dir / "spine_review_manifest.json", manifest)
    atomic_json(output_dir / "pilot_private_map.json", private_payload)
    return {"manifest": manifest, "private": private_payload}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--shard-count", type=int, default=4)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--max-groups", type=int)
    parser.add_argument("--assemble", action="store_true")
    args = parser.parse_args()
    if args.assemble == (args.shard_index is not None):
        parser.error("Choose exactly one of --shard-index or --assemble")
    if args.assemble:
        payload = assemble(args.output_dir, args.shard_count)
        summary = {
            "items": payload["manifest"]["itemCount"],
            "manifestSha256": payload["manifest"]["manifestSha256"],
            "uniqueSelectionSha256": payload["manifest"]["uniqueSelectionSha256"],
            "modelProductionReady": payload["manifest"]["modelProductionReady"],
        }
    else:
        payload = run_shard(args.output_dir, args.shard_index, args.shard_count, args.max_groups)
        summary = {
            "shardIndex": args.shard_index,
            "items": len(payload["privateItems"]),
            "completeShard": payload["completeShard"],
            "shardSignature": payload["shardSignature"],
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
