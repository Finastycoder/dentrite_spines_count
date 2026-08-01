from __future__ import annotations

import argparse
import json
import math
import os
import re
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import cv2


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from guided_neuron_refinement_v3 import (  # noqa: E402
    GUIDED_ALGORITHM_VERSION,
    SUPPORTED_GUIDED_ALGORITHM_VERSIONS,
    candidate_id,
    refine_guide,
)


STATE_PATH = ROOT / "review_state.json"
MANIFEST_PATH = ROOT / "candidate_manifest.json"
AUTO_SUGGESTIONS_PATH = ROOT / "auto_neuron_suggestions.json"
BACKUP_DIR = ROOT / "review_state_history"
BACKUP_DIR.mkdir(exist_ok=True)
STATE_SCHEMA_VERSION = "v3-neuron-guided-review-state-3"
AUTO_SUGGESTIONS_SCHEMA_VERSION = "v3-neuron-auto-suggestions-1"
SERVER_API_VERSION = "v3.1-neuron-review-server-1"
MAX_GUIDES_PER_KEY = 200
WRITE_LOCK = threading.Lock()
SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")


def atomic_write(path: Path, payload: dict) -> None:
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def base_manifest_sha(manifest: dict) -> str:
    value = str(manifest.get("guidedBaseManifestSha256") or manifest.get("candidateSetSha256") or "")
    if not value:
        raise RuntimeError("Candidate manifest has no stable image signature")
    return value


def key_definitions(manifest: dict) -> dict[str, dict]:
    return {str(item["keyId"]): item for item in manifest.get("keys", [])}


def load_auto_suggestions(manifest: dict) -> dict:
    empty = {
        "schemaVersion": AUTO_SUGGESTIONS_SCHEMA_VERSION,
        "enabled": False,
        "selectorModelSha256": "",
        "byKey": {},
    }
    if not AUTO_SUGGESTIONS_PATH.exists():
        return empty
    try:
        payload = json.loads(AUTO_SUGGESTIONS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Auto-suggestion file is invalid: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Auto-suggestion file must contain an object")
    if payload.get("schemaVersion") != AUTO_SUGGESTIONS_SCHEMA_VERSION:
        raise ValueError("Auto-suggestion schema mismatch")
    enabled = payload.get("enabled")
    if not isinstance(enabled, bool):
        raise ValueError("Auto-suggestion enabled flag must be boolean")
    if not enabled:
        return empty
    if payload.get("baseManifestSha256") != base_manifest_sha(manifest):
        raise ValueError("Auto suggestions do not match the current image manifest")
    selector_sha = str(payload.get("selectorModelSha256") or "")
    if not SHA256_PATTERN.fullmatch(selector_sha):
        raise ValueError("Auto-suggestion selector model SHA256 is invalid")
    raw_keys = payload.get("keys")
    if not isinstance(raw_keys, dict):
        raise ValueError("Auto-suggestion keys must be an object")

    manifest_keys = key_definitions(manifest)
    foreign_keys = set(raw_keys) - set(manifest_keys)
    if foreign_keys:
        raise ValueError(f"Auto suggestions contain foreign keys: {sorted(foreign_keys)[:3]}")
    by_key: dict[str, dict[str, dict]] = {}
    all_ids: set[str] = set()
    for key_id, raw_items in raw_keys.items():
        if not isinstance(raw_items, list):
            raise ValueError(f"Auto suggestions for {key_id} must be a list")
        key = manifest_keys[key_id]
        normalized_items: dict[str, dict] = {}
        for raw_item in raw_items:
            if not isinstance(raw_item, dict):
                raise ValueError(f"Auto suggestion for {key_id} must be an object")
            suggestion_id = str(raw_item.get("suggestionId") or "").strip()
            if not suggestion_id or len(suggestion_id) > 90:
                raise ValueError(f"Auto suggestion ID is invalid: {key_id}")
            if suggestion_id in all_ids:
                raise ValueError(f"Duplicate auto suggestion ID: {suggestion_id}")
            if str(raw_item.get("keyId") or "") != key_id:
                raise ValueError(f"Auto suggestion {suggestion_id} has the wrong key")
            if str(raw_item.get("folder") or "") != str(key["folder"]):
                raise ValueError(f"Auto suggestion {suggestion_id} has the wrong folder")
            if str(raw_item.get("region") or "") != str(key["region"]):
                raise ValueError(f"Auto suggestion {suggestion_id} has the wrong region")
            overview_index = int(raw_item.get("overviewIndex", -1))
            overviews = key.get("overviews") or []
            if overview_index < 0 or overview_index >= len(overviews):
                raise ValueError(f"Auto suggestion {suggestion_id} has an invalid overview")
            overview = overviews[overview_index]
            source_file = str(raw_item.get("sourceFile") or "")
            if source_file != str(overview["sourceFile"]):
                raise ValueError(f"Auto suggestion {suggestion_id} has the wrong source file")
            path = finite_points(
                raw_item.get("pathOriginalPixels"),
                f"Auto suggestion {suggestion_id} path",
            )
            y0, y1, x0, x1 = (
                float(value) for value in overview["analysisBoundsOriginalPixels"]
            )
            if any(y < y0 or y >= y1 or x < x0 or x >= x1 for y, x in path):
                raise ValueError(f"Auto suggestion {suggestion_id} leaves the analysis bounds")
            try:
                score = float(raw_item.get("score"))
                uncertainty = float(raw_item.get("uncertainty"))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Auto suggestion {suggestion_id} has invalid model scores"
                ) from exc
            if not math.isfinite(score) or not math.isfinite(uncertainty):
                raise ValueError(f"Auto suggestion {suggestion_id} has non-finite model scores")
            images = raw_item.get("images")
            if not isinstance(images, dict):
                raise ValueError(f"Auto suggestion {suggestion_id} has invalid images")
            detail = str(images.get("detail") or "").strip()
            context = str(images.get("context") or "").strip()
            if not detail or not context or len(detail) > 1000 or len(context) > 1000:
                raise ValueError(f"Auto suggestion {suggestion_id} has invalid images")
            item = dict(raw_item)
            item.update(
                {
                    "suggestionId": suggestion_id,
                    "keyId": key_id,
                    "folder": str(key["folder"]),
                    "region": str(key["region"]),
                    "sourceFile": source_file,
                    "overviewIndex": overview_index,
                    "pathOriginalPixels": path,
                    "score": score,
                    "uncertainty": uncertainty,
                    "images": {"detail": detail, "context": context},
                }
            )
            normalized_items[suggestion_id] = item
            all_ids.add(suggestion_id)
        by_key[key_id] = normalized_items
    return {
        "schemaVersion": AUTO_SUGGESTIONS_SCHEMA_VERSION,
        "enabled": True,
        "selectorModelSha256": selector_sha.lower(),
        "byKey": by_key,
    }


def finite_points(value, label: str, minimum: int = 2) -> list[list[float]]:
    if not isinstance(value, list) or len(value) < minimum or len(value) > 4000:
        raise ValueError(f"{label} has an invalid point count")
    points = []
    for point in value:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError(f"{label} contains an invalid point")
        y, x = float(point[0]), float(point[1])
        if not math.isfinite(y) or not math.isfinite(x):
            raise ValueError(f"{label} contains a non-finite point")
        points.append([y, x])
    return points


def roi_inside_fraction(points_yx: list[list[float]], key: dict) -> float:
    polygon = np.asarray(key.get("roiOriginalPoints") or [], dtype=np.float32)
    if polygon.ndim != 2 or polygon.shape[1:] != (2,) or len(polygon) < 3:
        raise ValueError(f"Key {key.get('keyId')} has no valid frozen ROI polygon")
    inside = [
        cv2.pointPolygonTest(polygon, (float(x), float(y)), False) >= 0
        for y, x in points_yx
    ]
    return float(np.mean(inside)) if inside else 0.0


def normalize_guide(guide: dict, key: dict) -> dict:
    if not isinstance(guide, dict):
        raise ValueError("Guide must be an object")
    guide_id = str(guide.get("guideId") or "").strip()
    if not guide_id or len(guide_id) > 100:
        raise ValueError("Guide ID is invalid")
    overview_index = int(guide.get("overviewIndex", -1))
    overviews = key.get("overviews") or []
    if overview_index < 0 or overview_index >= len(overviews):
        raise ValueError(f"Guide {guide_id} has an invalid overview")
    overview = overviews[overview_index]
    source_file = str(guide.get("sourceFile") or "")
    if source_file != str(overview["sourceFile"]):
        raise ValueError(f"Guide {guide_id} has an invalid source file")
    points = finite_points(guide.get("pointsOriginalPixels"), f"Guide {guide_id}")
    y0, y1, x0, x1 = (float(value) for value in overview["analysisBoundsOriginalPixels"])
    if any(y < y0 or y >= y1 or x < x0 or x >= x1 for y, x in points):
        raise ValueError(f"Guide {guide_id} leaves the analysis bounds")
    if roi_inside_fraction(points, key) < 0.98:
        raise ValueError(f"Guide {guide_id} leaves the confirmed brain-region ROI")
    return {
        "guideId": guide_id,
        "overviewIndex": overview_index,
        "sourceFile": source_file,
        "pointsOriginalPixels": points,
    }


def normalize_candidate(candidate: dict, key: dict, guides: dict[str, dict]) -> dict:
    if not isinstance(candidate, dict):
        raise ValueError("Refined candidate must be an object")
    item = dict(candidate)
    candidate_value = str(item.get("candidateId") or "")
    guide_id = str(item.get("guideId") or "")
    if guide_id not in guides:
        raise ValueError(f"Candidate {candidate_value} has no matching guide")
    if str(item.get("keyId") or "") != str(key["keyId"]):
        raise ValueError(f"Candidate {candidate_value} has the wrong key")
    if str(item.get("folder") or "") != str(key["folder"]) or str(item.get("region") or "") != str(key["region"]):
        raise ValueError(f"Candidate {candidate_value} has the wrong ownership")
    guide = guides[guide_id]
    source_file = str(item.get("sourceFile") or "")
    if source_file != guide["sourceFile"]:
        raise ValueError(f"Candidate {candidate_value} has the wrong source file")
    if int(item.get("overviewIndex", -1)) != int(guide["overviewIndex"]):
        raise ValueError(f"Candidate {candidate_value} has the wrong overview")
    algorithm_version = str(item.get("backboneAlgorithmVersion") or "")
    if algorithm_version not in SUPPORTED_GUIDED_ALGORITHM_VERSIONS:
        raise ValueError(f"Candidate {candidate_value} has the wrong refinement algorithm")
    path = finite_points(item.get("pathOriginalPixels"), f"Candidate {candidate_value} path")
    if roi_inside_fraction(path, key) < 0.98:
        raise ValueError(f"Candidate {candidate_value} leaves the confirmed brain-region ROI")
    expected = candidate_id(
        key["keyId"],
        guide_id,
        source_file,
        np.asarray(path, dtype=float),
        algorithm_version=algorithm_version,
    )
    if candidate_value != expected:
        raise ValueError(f"Candidate {candidate_value} signature is invalid")
    item["candidateId"] = candidate_value
    item["guideId"] = guide_id
    item["pathOriginalPixels"] = path
    item["rankWithinKey"] = int(item.get("rankWithinKey", 0))
    return item


def normalize_review_state(payload: dict, manifest: dict) -> dict:
    if payload.get("schemaVersion") != STATE_SCHEMA_VERSION:
        raise ValueError("Review state schema mismatch")
    expected_sha = base_manifest_sha(manifest)
    if payload.get("baseManifestSha256") != expected_sha:
        raise ValueError("Review state does not match the current image manifest")
    key_reviews = payload.get("keyReviews")
    if not isinstance(key_reviews, dict):
        raise ValueError("keyReviews must be an object")
    keys = key_definitions(manifest)
    auto_suggestions = load_auto_suggestions(manifest)
    foreign_keys = set(key_reviews) - set(keys)
    if foreign_keys:
        raise ValueError(f"Review contains foreign keys: {sorted(foreign_keys)[:3]}")

    normalized = {}
    for key_id, review in key_reviews.items():
        if not isinstance(review, dict):
            raise ValueError(f"Invalid key review: {key_id}")
        key = keys[key_id]
        raw_guides = review.get("guideStrokes") or []
        raw_candidates = review.get("refinedCandidates") or []
        if not isinstance(raw_guides, list) or len(raw_guides) > MAX_GUIDES_PER_KEY:
            raise ValueError(f"Invalid guide list: {key_id}")
        if not isinstance(raw_candidates, list) or len(raw_candidates) > MAX_GUIDES_PER_KEY:
            raise ValueError(f"Invalid refined candidate list: {key_id}")
        guides = [normalize_guide(item, key) for item in raw_guides]
        guide_ids = [item["guideId"] for item in guides]
        if len(guide_ids) != len(set(guide_ids)):
            raise ValueError(f"Duplicate guide IDs: {key_id}")
        guide_map = {item["guideId"]: item for item in guides}
        candidates = [normalize_candidate(item, key, guide_map) for item in raw_candidates]
        candidate_ids = [item["candidateId"] for item in candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError(f"Duplicate candidate IDs: {key_id}")
        candidate_guide_ids = [item["guideId"] for item in candidates]
        if len(candidate_guide_ids) != len(set(candidate_guide_ids)):
            raise ValueError(f"A guide produced multiple active candidates: {key_id}")
        selected = review.get("selectedCandidateIds") or []
        if not isinstance(selected, list) or len(selected) != len(set(selected)):
            raise ValueError(f"Invalid selected candidates: {key_id}")
        if not set(selected).issubset(set(candidate_ids)):
            raise ValueError(f"Selected candidate is not refined: {key_id}")
        confirmed = bool(review.get("confirmed", False))
        minimum = int(key.get("minimumRetained", 3))
        if minimum < 0:
            raise ValueError(f"Invalid minimum retained count: {key_id}")
        if confirmed:
            if set(candidate_guide_ids) != set(guide_ids):
                raise ValueError(f"Unrefined guide remains in confirmed region: {key_id}")
            if len(selected) < minimum:
                raise ValueError(f"Too few retained neurons: {key_id}")
        normalized_review = {
            "confirmed": confirmed,
            "guideStrokes": guides,
            "refinedCandidates": candidates,
            "selectedCandidateIds": list(selected),
        }
        if "autoSuggestionDecisions" in review:
            raw_decisions = review["autoSuggestionDecisions"]
            if not isinstance(raw_decisions, dict):
                raise ValueError(f"Invalid auto-suggestion decisions: {key_id}")
            valid_suggestion_ids = set(auto_suggestions["byKey"].get(key_id, {}))
            decisions = {}
            for suggestion_id, decision in raw_decisions.items():
                suggestion_id = str(suggestion_id)
                if suggestion_id not in valid_suggestion_ids:
                    raise ValueError(
                        f"Auto-suggestion decision has a foreign ID: {key_id} / {suggestion_id}"
                    )
                if decision not in {"accepted", "rejected"}:
                    raise ValueError(
                        f"Auto-suggestion decision is invalid: {key_id} / {suggestion_id}"
                    )
                decisions[suggestion_id] = decision
            normalized_review["autoSuggestionDecisions"] = decisions
        normalized[key_id] = normalized_review
    return {
        "schemaVersion": STATE_SCHEMA_VERSION,
        "workflow": "human-guided-two-stage",
        "baseManifestSha256": expected_sha,
        "keyReviews": normalized,
    }


class ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self) -> None:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class NeuronReviewHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def log_message(self, format, *args):
        return

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _json_response(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        route = urlparse(self.path).path
        normalized_route = route.replace("\\", "/").lower()
        if (
            normalized_route == "/review_state.json"
            or normalized_route == "/roi_state_lock.json"
            or normalized_route.startswith("/review_state_history/")
        ):
            self.send_error(403, "Review state is available only through the API")
            return
        if route == "/server-info":
            self._json_response(
                {
                    "ok": True,
                    "apiVersion": SERVER_API_VERSION,
                    "stateSchemaVersion": STATE_SCHEMA_VERSION,
                    "guidedAlgorithmVersion": GUIDED_ALGORITHM_VERSION,
                    "supportedGuidedAlgorithmVersions": sorted(
                        SUPPORTED_GUIDED_ALGORITHM_VERSIONS
                    ),
                    "maxGuidesPerKeySafetyGuard": MAX_GUIDES_PER_KEY,
                    "maxSelectedCandidates": None,
                    "processId": os.getpid(),
                    "serverFile": str(Path(__file__).resolve()),
                }
            )
            return
        if route == "/review-state":
            if STATE_PATH.exists():
                try:
                    payload = json.loads(STATE_PATH.read_text(encoding="utf-8"))
                except Exception as exc:
                    self._json_response({"ok": False, "error": str(exc)}, 500)
                    return
            else:
                payload = {"schemaVersion": STATE_SCHEMA_VERSION, "keyReviews": {}}
            self._json_response({"ok": True, "state": payload})
            return
        super().do_GET()

    def do_POST(self):
        route = urlparse(self.path).path
        if route not in {"/save-review", "/refine-guides", "/validate-review"}:
            self.send_error(404, "Unknown endpoint")
            return
        try:
            payload = self._read_json()
            manifest = load_manifest()
            if payload.get("schemaVersion") != STATE_SCHEMA_VERSION:
                raise ValueError("Review state schema mismatch")
            if payload.get("baseManifestSha256") != base_manifest_sha(manifest):
                raise ValueError("Image manifest signature mismatch")
            if route == "/refine-guides":
                self._refine_guides(payload, manifest)
            elif route == "/validate-review":
                normalized = normalize_review_state(payload, manifest)
                self._json_response(
                    {
                        "ok": True,
                        "apiVersion": SERVER_API_VERSION,
                        "confirmedKeys": sum(
                            bool(item["confirmed"])
                            for item in normalized["keyReviews"].values()
                        ),
                        "selectedCandidates": sum(
                            len(item["selectedCandidateIds"])
                            for item in normalized["keyReviews"].values()
                        ),
                    }
                )
            else:
                self._save_review(payload, manifest)
        except ValueError as exc:
            self._json_response({"ok": False, "error": str(exc)}, 400)
        except Exception as exc:
            self._json_response({"ok": False, "error": str(exc)}, 500)

    def _refine_guides(self, payload: dict, manifest: dict) -> None:
        keys = key_definitions(manifest)
        key_id = str(payload.get("keyId") or "")
        if key_id not in keys:
            raise ValueError("Refinement key is invalid")
        key = keys[key_id]
        raw_guides = payload.get("guideStrokes") or []
        if not isinstance(raw_guides, list) or not raw_guides or len(raw_guides) > MAX_GUIDES_PER_KEY:
            raise ValueError("No valid guide strokes were supplied")
        guides = [normalize_guide(item, key) for item in raw_guides]
        ids = [item["guideId"] for item in guides]
        if len(ids) != len(set(ids)):
            raise ValueError("Guide IDs are duplicated")
        candidates = [
            refine_guide(key, int(guide["overviewIndex"]), guide, rank)
            for rank, guide in enumerate(guides, 1)
        ]
        for candidate in candidates:
            if roi_inside_fraction(candidate["pathOriginalPixels"], key) < 0.98:
                raise ValueError(
                    f"Refined path for {candidate['guideId']} leaves the confirmed brain-region ROI; redraw farther from the boundary"
                )
        self._json_response(
            {
                "ok": True,
                "apiVersion": SERVER_API_VERSION,
                "algorithmVersion": GUIDED_ALGORITHM_VERSION,
                "candidates": candidates,
            }
        )

    def _save_review(self, payload: dict, manifest: dict) -> None:
        normalized = normalize_review_state(payload, manifest)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        normalized["savedAtLocalTime"] = stamp
        with WRITE_LOCK:
            if STATE_PATH.exists():
                history_stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1_000_000_000:09d}"
                backup = BACKUP_DIR / f"review_state_{history_stamp}.json"
                backup.write_bytes(STATE_PATH.read_bytes())
            atomic_write(STATE_PATH, normalized)
        self._json_response(
            {
                "ok": True,
                "apiVersion": SERVER_API_VERSION,
                "path": str(STATE_PATH),
                "savedAtLocalTime": stamp,
            }
        )


def existing_server_matches(host: str, port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/server-info", timeout=1.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload.get("ok") is True and payload.get("apiVersion") == SERVER_API_VERSION
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=8772, help="Use 0 to select a free port")
    args = parser.parse_args()
    host = "127.0.0.1"
    port = args.port
    url = f"http://{host}:{port}/neuron_review.html"
    if port and existing_server_matches(host, port):
        print(f"Neuron review server is already running: {url}", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        return
    server = ExclusiveThreadingHTTPServer((host, port), NeuronReviewHandler)
    port = int(server.server_address[1])
    url = f"http://{host}:{port}/neuron_review.html"
    print(f"Neuron review server: {url}", flush=True)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
