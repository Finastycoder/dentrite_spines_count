#!/usr/bin/env python3
"""Build a manual-first dendrite review workspace from confirmed ROI states."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from build_roi_manifest import read_oir


ROOT = Path(__file__).resolve().parent
ROI_MANIFEST_PATH = ROOT / "roi_manifest.json"
ROI_STATE_DIR = ROOT / "saved_rois"
REVIEW_ROOT = ROOT / "neuron_review"
OVERVIEW_DIR = REVIEW_ROOT / "key_overviews"
KEY_DIR = REVIEW_ROOT / "overview_keys"
MANIFEST_PATH = REVIEW_ROOT / "candidate_manifest.json"
LOCK_PATH = REVIEW_ROOT / "roi_state_lock.json"
AUTO_SUGGESTIONS_PATH = REVIEW_ROOT / "auto_neuron_suggestions.json"
SCHEMA_VERSION = "v3-neuron-review-1"
GUIDED_ALGORITHM_VERSION = "v3-guided-ridge-dp-2"
MAX_OVERVIEW_DIM = 6000
ROI_CONTEXT_MARGIN_UM = 12.0
MINIMUM_RETAINED = 3


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def stable_json_sha(payload: object) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_roi_inputs() -> tuple[dict, dict[str, dict], dict[str, str]]:
    manifest = json.loads(ROI_MANIFEST_PATH.read_text(encoding="utf-8"))
    states: dict[str, dict] = {}
    hashes: dict[str, str] = {}
    for path in sorted(ROI_STATE_DIR.glob("*_latest.json")):
        state = json.loads(path.read_text(encoding="utf-8"))
        image_id = str(state["imageId"])
        if image_id in states:
            raise RuntimeError(f"Duplicate latest ROI state: {image_id}")
        states[image_id] = state
        hashes[path.name] = sha256_file(path)
    return manifest, states, hashes


def state_set_sha(hashes: dict[str, str]) -> str:
    return stable_json_sha(hashes)


def key_specs(manifest: dict, states: dict[str, dict], state_hashes: dict[str, str]) -> list[dict]:
    state_file_by_id = {}
    for path in ROI_STATE_DIR.glob("*_latest.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        state_file_by_id[str(payload["imageId"])] = path.name
    specs = []
    issues = []
    for item in manifest.get("items", []):
        image_id = str(item["id"])
        state = states.get(image_id)
        if not state:
            issues.append(f"missing state: {image_id}")
            continue
        if not state.get("confirmed"):
            issues.append(f"unconfirmed state: {image_id}")
            continue
        if not state.get("included"):
            if not str(state.get("exclusionReason") or "").strip():
                issues.append(f"excluded without reason: {image_id}")
            continue
        state_file = state_file_by_id[image_id]
        for region in item.get("expectedRegions", []):
            points = state.get("rois", {}).get(region, {}).get("originalPixelPoints", [])
            if len(points) < 3:
                issues.append(f"invalid ROI: {image_id} / {region}")
                continue
            key_id = safe_name(f"{image_id}__{region}")
            specs.append(
                {
                    "keyId": key_id,
                    "imageId": image_id,
                    "folder": str(item["folderName"]),
                    "region": str(region),
                    "sourceFile": str(item["sourceOir"]),
                    "sourceName": str(item["sourceName"]),
                    "sourceSha256": str(item["sourceSha256"]),
                    "stateFile": state_file,
                    "roiStateSha256": state_hashes[state_file],
                    "points": points,
                    "item": item,
                }
            )
    if issues:
        raise RuntimeError("ROI gate failed:\n" + "\n".join(issues))
    if len(states) != len(manifest.get("items", [])):
        raise RuntimeError(
            f"ROI state count {len(states)} does not match manifest item count {len(manifest.get('items', []))}"
        )
    return sorted(specs, key=lambda item: item["keyId"].lower())


def crop_bounds(points_xy: np.ndarray, width: int, height: int, margin: int) -> tuple[int, int, int, int]:
    x0 = max(0, int(np.floor(points_xy[:, 0].min())) - margin)
    x1 = min(width, int(np.ceil(points_xy[:, 0].max())) + margin + 1)
    y0 = max(0, int(np.floor(points_xy[:, 1].min())) - margin)
    y1 = min(height, int(np.ceil(points_xy[:, 1].max())) + margin + 1)
    if x1 - x0 < 32 or y1 - y0 < 32:
        raise RuntimeError("ROI crop collapses")
    return y0, y1, x0, x1


def build_one(spec: dict) -> dict:
    item = spec["item"]
    source = Path(spec["sourceFile"])
    if not source.exists():
        raise RuntimeError(f"Missing raw microscopy image: {source}")
    image, metadata = read_oir(source)
    expected_width = int(item["originalSize"]["width"])
    expected_height = int(item["originalSize"]["height"])
    if image.shape != (expected_height, expected_width):
        raise RuntimeError(
            f"Image dimensions changed for {spec['keyId']}: {image.shape} != {(expected_height, expected_width)}"
        )
    px_per_um = float(item["imageMetadata"]["pixelsPerUmX"])
    read_px_per_um = metadata.get("pixelsPerUmX")
    calibration_source = item["imageMetadata"].get("physicalSizeSourceUnitX")
    if (
        calibration_source != "project_config_explicit"
        and read_px_per_um is not None
        and abs(px_per_um - float(read_px_per_um)) > 1e-6
    ):
        raise RuntimeError(f"Image calibration changed for {spec['keyId']}")

    points = np.asarray([[float(p["x"]), float(p["y"])] for p in spec["points"]], dtype=np.float64)
    margin = max(32, int(round(ROI_CONTEXT_MARGIN_UM * px_per_um)))
    y0, y1, x0, x1 = crop_bounds(points, expected_width, expected_height, margin)
    crop = image[y0:y1, x0:x1].copy()
    local_points = points - np.asarray([x0, y0], dtype=np.float64)
    roi_mask = np.zeros(crop.shape, dtype=np.uint8)
    cv2.fillPoly(roi_mask, [np.rint(local_points).astype(np.int32)], 1)
    outside = roi_mask == 0
    crop[outside] = np.clip(crop[outside].astype(np.float32) * 0.35 + 245.0 * 0.65, 0, 255).astype(np.uint8)

    scale = min(1.0, MAX_OVERVIEW_DIM / max(crop.shape))
    display_width = max(1, int(round(crop.shape[1] * scale)))
    display_height = max(1, int(round(crop.shape[0] * scale)))
    display = crop
    if scale < 1.0:
        display = cv2.resize(crop, (display_width, display_height), interpolation=cv2.INTER_AREA)
    image_name = f"{spec['keyId']}_base.jpg"
    image_path = OVERVIEW_DIR / image_name
    image_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(image_path), display, [cv2.IMWRITE_JPEG_QUALITY, 93]):
        raise RuntimeError(f"Failed to write overview: {image_path}")

    roi_display = [[float(x * scale), float(y * scale)] for x, y in local_points]
    key = {
        "keyId": spec["keyId"],
        "imageId": spec["imageId"],
        "folder": spec["folder"],
        "region": spec["region"],
        "labelCount": MINIMUM_RETAINED,
        "minimumRetained": MINIMUM_RETAINED,
        "candidateCount": 0,
        "roiStateSha256": spec["roiStateSha256"],
        "sourceSha256": spec["sourceSha256"],
        "pixelsPerUm": px_per_um,
        "umPerPixel": 1.0 / px_per_um,
        "roiOriginalPoints": [[float(p["x"]), float(p["y"])] for p in spec["points"]],
        "overviews": [
            {
                "sourceFile": spec["sourceFile"],
                "sourceName": spec["sourceName"],
                "sourceSha256": spec["sourceSha256"],
                "image": f"key_overviews/{image_name}",
                "mode": item.get("acquisitionMode", "reviewed_roi"),
                "analysisBoundsOriginalPixels": [y0, y1, x0, x1],
                "displayWidth": display_width,
                "displayHeight": display_height,
                "scale": scale,
                "pixelsPerUm": px_per_um,
                "candidateIds": [],
                "roiDisplayPoints": roi_display,
                "overviewSha256": sha256_file(image_path),
            }
        ],
    }
    atomic_json(KEY_DIR / f"{spec['keyId']}.json", key)
    return key


def assemble(manifest: dict, specs: list[dict], hashes: dict[str, str]) -> dict:
    keys = []
    missing = []
    for spec in specs:
        path = KEY_DIR / f"{spec['keyId']}.json"
        if not path.exists():
            missing.append(spec["keyId"])
            continue
        key = json.loads(path.read_text(encoding="utf-8"))
        if key.get("roiStateSha256") != spec["roiStateSha256"]:
            raise RuntimeError(f"Stale overview ROI state: {spec['keyId']}")
        if key.get("sourceSha256") != spec["sourceSha256"]:
            raise RuntimeError(f"Stale overview source: {spec['keyId']}")
        overview_path = REVIEW_ROOT / key["overviews"][0]["image"]
        if not overview_path.exists() or sha256_file(overview_path) != key["overviews"][0]["overviewSha256"]:
            raise RuntimeError(f"Overview image hash mismatch: {spec['keyId']}")
        keys.append(key)
    if missing:
        raise RuntimeError(f"Missing {len(missing)} overview keys; first: {missing[:3]}")

    current_manifest_sha = sha256_file(ROI_MANIFEST_PATH)
    current_state_set_sha = state_set_sha(hashes)
    signature_input = {
        "schemaVersion": SCHEMA_VERSION,
        "guidedAlgorithmVersion": GUIDED_ALGORITHM_VERSION,
        "roiManifestSha256": current_manifest_sha,
        "roiStateSetSha256": current_state_set_sha,
        "keys": [
            {
                "keyId": key["keyId"],
                "imageId": key["imageId"],
                "region": key["region"],
                "sourceSha256": key["sourceSha256"],
                "roiStateSha256": key["roiStateSha256"],
                "overviewSha256": key["overviews"][0]["overviewSha256"],
                "analysisBoundsOriginalPixels": key["overviews"][0]["analysisBoundsOriginalPixels"],
                "pixelsPerUm": key["pixelsPerUm"],
            }
            for key in keys
        ],
    }
    signature = stable_json_sha(signature_input)
    output = {
        "schemaVersion": SCHEMA_VERSION,
        "backboneAlgorithmVersion": GUIDED_ALGORITHM_VERSION,
        "candidateSetSha256": signature,
        "guidedBaseManifestSha256": signature,
        "roiManifestSha256": current_manifest_sha,
        "roiStateSetSha256": current_state_set_sha,
        "keyCount": len(keys),
        "candidateCount": 0,
        "missingKeys": [],
        "keys": keys,
        "candidates": [],
        "parameters": {
            "workflow": "manual-first-guided-ridge-refinement",
            "automaticSelectorEnabled": False,
            "minimumRetainedPerIncludedPanel": MINIMUM_RETAINED,
            "maxRetainedPerPanel": None,
            "maximumOverviewDimension": MAX_OVERVIEW_DIM,
            "roiContextMarginUm": ROI_CONTEXT_MARGIN_UM,
        },
        "overviewBuild": {
            "complete": True,
            "builtKeyCount": len(keys),
            "missingKeyIds": [],
            "builtAtLocalTime": datetime.now().strftime("%Y%m%d_%H%M%S"),
        },
    }
    atomic_json(MANIFEST_PATH, output)
    atomic_json(
        LOCK_PATH,
        {
            "schemaVersion": "v3-neuron-roi-lock-1",
            "roiManifestSha256": current_manifest_sha,
            "roiStateSetSha256": current_state_set_sha,
            "latestStateSha256": hashes,
            "guidedBaseManifestSha256": signature,
            "lockedAtLocalTime": datetime.now().strftime("%Y%m%d_%H%M%S"),
        },
    )
    atomic_json(
        AUTO_SUGGESTIONS_PATH,
        {
            "schemaVersion": "v3-neuron-auto-suggestions-1",
            "enabled": False,
            "reason": "no_validated_unknown_batch_image_selector",
            "baseManifestSha256": signature,
            "selectorModelSha256": "",
            "keys": {},
        },
    )
    return output


def dry_run(manifest: dict, states: dict[str, dict], hashes: dict[str, str], specs: list[dict]) -> None:
    regions = sorted({spec["region"] for spec in specs})
    print(
        json.dumps(
            {
                "roiManifestItems": len(manifest.get("items", [])),
                "roiStates": len(states),
                "includedNeuronReviewKeys": len(specs),
                "excludedPanels": sum(not state.get("included") for state in states.values()),
                "regions": {region: sum(spec["region"] == region for spec in specs) for region in regions},
                "roiStateSetSha256": state_set_sha(hashes),
                "minimumRetained": MINIMUM_RETAINED,
                "automaticSelectorEnabled": False,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int)
    parser.add_argument("--assemble-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    manifest, states, hashes_before = load_roi_inputs()
    specs = key_specs(manifest, states, hashes_before)
    if args.dry_run:
        dry_run(manifest, states, hashes_before, specs)
        return
    if not args.assemble_only:
        stop = len(specs) if args.count is None else min(len(specs), args.start + args.count)
        selected = specs[args.start:stop]
        for index, spec in enumerate(selected, args.start + 1):
            key_path = KEY_DIR / f"{spec['keyId']}.json"
            if args.skip_existing and key_path.exists():
                existing = json.loads(key_path.read_text(encoding="utf-8"))
                overview = existing.get("overviews", [{}])[0]
                overview_path = REVIEW_ROOT / str(overview.get("image") or "")
                if (
                    existing.get("roiStateSha256") == spec["roiStateSha256"]
                    and existing.get("sourceSha256") == spec["sourceSha256"]
                    and overview_path.is_file()
                    and sha256_file(overview_path) == overview.get("overviewSha256")
                ):
                    print(f"[{index}/{len(specs)}] skip {spec['keyId']}", flush=True)
                    continue
            print(f"[{index}/{len(specs)}] {spec['keyId']}", flush=True)
            build_one(spec)
    _, _, hashes_after = load_roi_inputs()
    if hashes_after != hashes_before:
        raise RuntimeError("ROI latest-state hashes changed during overview generation")
    if args.assemble_only or args.count is None or args.start + args.count >= len(specs):
        output = assemble(manifest, specs, hashes_after)
        print(
            f"Assembled {output['keyCount']} manual-first neuron review keys: {MANIFEST_PATH}",
            flush=True,
        )


if __name__ == "__main__":
    main()
