from __future__ import annotations

import argparse
import json
import math
import os
import re
import threading
import time
import uuid
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import urlopen

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "roi_manifest.json"
PENDING_PROPOSALS_PATH = ROOT / "pending_proposals_v2.json"
SAVE_DIR = ROOT / "saved_rois"
HISTORY_DIR = ROOT / "roi_state_history"
SAVE_DIR.mkdir(exist_ok=True)
HISTORY_DIR.mkdir(exist_ok=True)
SAVE_LOCK = threading.Lock()


def safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return value.strip("_") or "item"


def load_manifest() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("schemaVersion") != "v3-unknown-dataset-roi-manifest-1":
        raise RuntimeError("Unsupported ROI manifest schema")
    return manifest


def load_pending_proposals() -> dict:
    if not PENDING_PROPOSALS_PATH.exists():
        return {"schemaVersion": "v3-pending-roi-proposals-2", "proposals": {}}
    payload = json.loads(PENDING_PROPOSALS_PATH.read_text(encoding="utf-8"))
    if payload.get("schemaVersion") != "v3-pending-roi-proposals-2":
        raise RuntimeError("Unsupported pending ROI proposal schema")
    if not isinstance(payload.get("proposals"), dict):
        raise RuntimeError("Invalid pending ROI proposal map")
    return payload


def atomic_json(path: Path, payload: dict) -> None:
    temp = path.with_name(path.name + f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def segments_intersect(a, b, c, d) -> bool:
    def cross(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    ab_c = cross(a, b, c)
    ab_d = cross(a, b, d)
    cd_a = cross(c, d, a)
    cd_b = cross(c, d, b)
    return (ab_c > 0) != (ab_d > 0) and (cd_a > 0) != (cd_b > 0)


def clean_polygon(points, width: int, height: int, region: str) -> tuple[list[dict[str, int]], dict]:
    if not isinstance(points, list) or len(points) < 3 or len(points) > 50_000:
        raise ValueError(f"Included panel requires a valid polygon for {region}")
    cleaned = []
    for point in points:
        try:
            x = float(point["x"])
            y = float(point["y"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"ROI contains an invalid point for {region}") from None
        if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < width and 0 <= y < height):
            raise ValueError(f"ROI point is outside the original image for {region}")
        xy = (int(round(x)), int(round(y)))
        if not cleaned or xy != cleaned[-1]:
            cleaned.append(xy)
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    if len(set(cleaned)) < 3:
        raise ValueError(f"ROI has fewer than three unique points for {region}")

    contour = np.asarray(cleaned, dtype=np.float32).reshape((-1, 1, 2))
    perimeter = float(cv2.arcLength(contour, True))
    epsilon = max(0.75, perimeter * 0.0005)
    simplified = cv2.approxPolyDP(contour, epsilon, True).reshape((-1, 2))
    if len(simplified) < 3:
        raise ValueError(f"ROI collapses after smoothing for {region}")
    vertices = [(float(point[0]), float(point[1])) for point in simplified]
    edge_count = len(vertices)
    self_intersects = False
    for left in range(edge_count):
        a, b = vertices[left], vertices[(left + 1) % edge_count]
        for right in range(left + 1, edge_count):
            if right in {left, (left + 1) % edge_count} or (right + 1) % edge_count == left:
                continue
            c, d = vertices[right], vertices[(right + 1) % edge_count]
            if segments_intersect(a, b, c, d):
                self_intersects = True

    raster_scale = min(1.0, 2048.0 / max(width, height))
    raster_width = max(8, int(round(width * raster_scale)))
    raster_height = max(8, int(round(height * raster_scale)))
    raster_points = np.asarray(
        [
            [
                min(raster_width - 1, max(0, int(round(point[0] * raster_scale)))),
                min(raster_height - 1, max(0, int(round(point[1] * raster_scale)))),
            ]
            for point in simplified
        ],
        dtype=np.int32,
    )
    mask = np.zeros((raster_height, raster_width), dtype=np.uint8)
    cv2.fillPoly(mask, [raster_points], 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError(f"ROI cannot be converted to a closed boundary for {region}")
    canonical = max(contours, key=cv2.contourArea)
    raster_area = float(cv2.contourArea(canonical))
    original_area = raster_area / max(raster_scale * raster_scale, 1e-12)
    if original_area < max(25.0, width * height * 1e-6):
        raise ValueError(f"ROI area is too small for {region}")
    canonical_epsilon = max(0.75, 0.0015 * cv2.arcLength(canonical, True))
    canonical = cv2.approxPolyDP(canonical, canonical_epsilon, True).reshape((-1, 2))
    output = [
        {
            "x": min(width - 1, max(0, int(round(point[0] / raster_scale)))),
            "y": min(height - 1, max(0, int(round(point[1] / raster_scale)))),
        }
        for point in canonical
    ]
    if len(output) < 3:
        raise ValueError(f"ROI collapses after boundary repair for {region}")
    return output, {
        "method": "raster_lasso_canonicalization_v1",
        "inputPointCount": len(points),
        "outputPointCount": len(output),
        "selfIntersectionRepaired": self_intersects,
        "discardedSmallComponents": max(0, len(contours) - 1),
    }


def load_states() -> dict[str, dict]:
    states = {}
    for path in SAVE_DIR.glob("*_latest.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        item_id = str(payload.get("imageId") or "")
        if item_id:
            states[item_id] = payload
    return states


def validate_payload(payload: dict, manifest: dict) -> tuple[str, dict]:
    item_id = safe_name(str(payload.get("imageId") or ""))
    items = {str(item["id"]): item for item in manifest["items"]}
    if item_id not in items:
        raise ValueError("Unknown imageId")
    item = items[item_id]
    included = bool(payload.get("included", True))
    confirmed = bool(payload.get("confirmed", False))
    if not confirmed:
        raise ValueError("The panel must be explicitly confirmed")
    rois = payload.get("rois") or {}
    if not isinstance(rois, dict):
        raise ValueError("rois must be an object")
    cleaned_rois = {}
    geometry_repairs = {}
    if included:
        for region in item["expectedRegions"]:
            points = (rois.get(region) or {}).get("originalPixelPoints") or []
            width = int(item["originalSize"]["width"])
            height = int(item["originalSize"]["height"])
            cleaned_points, repair = clean_polygon(points, width, height, region)
            cleaned_rois[region] = {"originalPixelPoints": cleaned_points}
            geometry_repairs[region] = repair
    cleaned = {
        "schemaVersion": "v3-unknown-dataset-roi-review-state-1",
        "imageId": item_id,
        "folderName": item["folderName"],
        "folderPath": item["folderPath"],
        "sourceOir": item["sourceOir"],
        "sourceSha256": item["sourceSha256"],
        "originalSize": item["originalSize"],
        "displaySize": item["displaySize"],
        "expectedRegions": item["expectedRegions"],
        "included": included,
        "confirmed": confirmed,
        "exclusionReason": str(payload.get("exclusionReason") or "") if not included else "",
        "rois": cleaned_rois if included else {},
        "roiGeometryRepairs": geometry_repairs if included else {},
        "proposalAcceptedWithoutEdit": bool(payload.get("proposalAcceptedWithoutEdit", False)),
        "reviewNote": str(payload.get("reviewNote") or ""),
        "reviewProvenance": {
            "candidateSource": item["candidateSource"],
            "atlasPath": manifest["atlas"]["path"],
            "atlasSha256": manifest["atlas"]["sha256"],
            "markerTifsUsedForProposal": False,
            "reviewUi": "v3-unknown-dataset-roi-review-1",
        },
    }
    return item_id, cleaned


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = unquote(urlparse(self.path).path)
        if path == "/api/manifest":
            self.send_json(load_manifest())
            return
        if path == "/api/state":
            self.send_json({"states": load_states()})
            return
        if path == "/api/pending-proposals":
            self.send_json(load_pending_proposals())
            return
        normalized = path.replace("\\", "/").lower()
        if (
            normalized.startswith("/saved_rois/")
            or normalized.startswith("/roi_state_history/")
            or normalized.endswith("/pending_proposals_v2.json")
            or normalized.endswith(".pt")
            or normalized.endswith(".pth")
        ):
            self.send_error(403, "Review state is available only through the API")
            return
        super().do_GET()

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/save-roi":
            self.send_error(404, "Unknown endpoint")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 4_000_000:
                raise ValueError("Invalid request size")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            manifest = load_manifest()
            item_id, cleaned = validate_payload(payload, manifest)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            cleaned["savedAtLocalTime"] = stamp
            latest = SAVE_DIR / f"{item_id}_latest.json"
            history = HISTORY_DIR / f"{item_id}_{stamp}_{time.time_ns() % 1_000_000_000:09d}.json"
            with SAVE_LOCK:
                atomic_json(history, cleaned)
                atomic_json(latest, cleaned)
            self.send_json(
                {
                    "ok": True,
                    "imageId": item_id,
                    "savedAtLocalTime": stamp,
                    "state": cleaned,
                }
            )
        except ValueError as error:
            self.send_json({"ok": False, "error": str(error)}, status=400)
        except Exception as error:
            self.send_json({"ok": False, "error": f"Save failed: {error}"}, status=500)


class ReviewHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False


def existing_server_matches(host: str, port: int) -> bool:
    try:
        with urlopen(f"http://{host}:{port}/api/manifest", timeout=2) as response:
            running_manifest = json.loads(response.read().decode("utf-8"))
        return running_manifest.get("schemaVersion") == "v3-unknown-dataset-roi-manifest-1"
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=8771, help="Use 0 to select a free port")
    args = parser.parse_args()
    host = "127.0.0.1"
    port = args.port
    url = f"http://{host}:{port}/roi_review.html"
    if port and existing_server_matches(host, port):
        print(f"ROI review server is already running: {url}", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        return
    try:
        server = ReviewHTTPServer((host, port), Handler)
    except OSError:
        raise RuntimeError(f"Cannot start ROI review server on port {port}") from None
    port = int(server.server_address[1])
    url = f"http://{host}:{port}/roi_review.html"
    print(f"ROI review server: {url}", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    server.serve_forever()


if __name__ == "__main__":
    main()
