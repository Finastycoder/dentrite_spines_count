from __future__ import annotations

import argparse
import json
import hashlib
import math
import os
import socket
import threading
import time
import uuid
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "spine_review_manifest.json"
STATE_PATH = ROOT / "spine_review_state.json"
PRIVATE_PATH = ROOT / "pilot_private_map.json"
TRIAGE_PATH = ROOT / "spine_review_triage.json"
HISTORY_DIR = ROOT / "spine_review_state_history"
STATE_SCHEMA_VERSION = "v3-spine-review-state-1"
MANIFEST_SCHEMA_VERSION = "v3-spine-review-manifest-1"
PRIVATE_SCHEMA_VERSION = "v3-spine-review-private-map-1"
TRIAGE_SCHEMA_VERSION = "v3-spine-review-triage-1"
SERVER_API_VERSION = "v3.1-spine-review-server-1"
WRITE_LOCK = threading.Lock()
SENSITIVE_MANIFEST_KEY_PARTS = ("mouse", "condition", "region", "source", "score")
PRIVATE_STATIC_NAMES = {
    PRIVATE_PATH.name.lower(),
    STATE_PATH.name.lower(),
    TRIAGE_PATH.name.lower(),
}


def atomic_write(path: Path, payload: dict) -> None:
    atomic_write_bytes(path, json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"))


def atomic_write_bytes(path: Path, content: bytes) -> None:
    temp = path.with_name(path.name + f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def load_manifest() -> dict:
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if payload.get("schemaVersion") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("Spine review manifest schema mismatch")
    if payload.get("blinded") is not True:
        raise ValueError("Spine review manifest must be explicitly blinded")
    declared_hash = str(payload.get("manifestSha256") or "")
    unsigned = dict(payload)
    unsigned.pop("manifestSha256", None)
    if declared_hash != canonical_sha256(unsigned):
        raise ValueError("Spine review manifest signature mismatch")
    sensitive_paths: list[str] = []

    def inspect_keys(value, path: str = "manifest") -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                key_text = str(key)
                key_path = f"{path}.{key_text}"
                if any(part in key_text.lower() for part in SENSITIVE_MANIFEST_KEY_PARTS):
                    sensitive_paths.append(key_path)
                inspect_keys(child, key_path)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                inspect_keys(child, f"{path}[{index}]")

    inspect_keys(payload)
    if sensitive_paths:
        raise ValueError(f"Public manifest exposes blinded metadata: {sensitive_paths[0]}")
    items = payload.get("items")
    if not isinstance(items, list) or payload.get("itemCount") != len(items):
        raise ValueError("Spine review manifest item count mismatch")
    blind_ids: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Spine review manifest item must be an object")
        blind_id = str(item.get("blindId") or "")
        if not blind_id or blind_id in blind_ids:
            raise ValueError("Spine review manifest contains a missing or duplicate blindId")
        blind_ids.add(blind_id)
        width, height = int(item.get("width") or 0), int(item.get("height") or 0)
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions for {blind_id}")
        asset = str(item.get("asset") or "").replace("\\", "/")
        asset_parts = Path(asset).parts
        if not asset or asset.startswith("/") or ":" in asset or ".." in asset_parts:
            raise ValueError(f"Invalid asset path for {blind_id}")
        raw_spines = item.get("rawSpines")
        if not isinstance(raw_spines, list) or item.get("rawSpineCount") != len(raw_spines):
            raise ValueError(f"Raw spine count mismatch for {blind_id}")
        point_ids: set[str] = set()
        for point in raw_spines:
            point_id = str(point.get("pointId") or "") if isinstance(point, dict) else ""
            if not point_id or point_id in point_ids:
                raise ValueError(f"Invalid raw point ID for {blind_id}")
            point_ids.add(point_id)
            y, x = finite_point([point.get("y"), point.get("x")], f"Raw point {point_id}")
            if not (0 <= y < height and 0 <= x < width):
                raise ValueError(f"Raw point leaves the image for {blind_id}: {point_id}")
        path = item.get("path")
        if not isinstance(path, list) or not path:
            raise ValueError(f"Dendrite path is missing for {blind_id}")
        for index, point in enumerate(path):
            y, x = finite_point(point, f"Path point {index}")
            if not (0 <= y < height and 0 <= x < width):
                raise ValueError(f"Dendrite path leaves the image for {blind_id}")
        length_um = float(item.get("lengthUm") or 0)
        if not math.isfinite(length_um) or length_um <= 0:
            raise ValueError(f"Invalid dendrite length for {blind_id}")
    return payload


def load_private_map(manifest: dict) -> dict:
    payload = json.loads(PRIVATE_PATH.read_text(encoding="utf-8"))
    if payload.get("schemaVersion") != PRIVATE_SCHEMA_VERSION:
        raise ValueError("Spine review private map schema mismatch")
    if payload.get("manifestSha256") != manifest.get("manifestSha256"):
        raise ValueError("Spine review private map does not match the public manifest")
    private_items = payload.get("items")
    if not isinstance(private_items, list):
        raise ValueError("Spine review private map items must be a list")
    private_ids = [str(item.get("blindId") or "") for item in private_items if isinstance(item, dict)]
    manifest_ids = [str(item["blindId"]) for item in manifest.get("items") or []]
    if len(private_ids) != len(private_items) or len(private_ids) != len(set(private_ids)):
        raise ValueError("Spine review private map contains missing or duplicate blindId values")
    if set(private_ids) != set(manifest_ids):
        raise ValueError("Spine review private map does not cover the public manifest exactly")
    return payload


def load_review_inputs() -> dict:
    manifest = load_manifest()
    load_private_map(manifest)
    return manifest


def canonical_sha256(payload: dict) -> str:
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def load_triage(manifest: dict) -> dict:
    if not TRIAGE_PATH.exists():
        items = [
            {
                "blindId": item["blindId"],
                "reviewMode": "full",
                "uncertainPointIds": [point["pointId"] for point in item.get("rawSpines") or []],
                "additionCues": [],
            }
            for item in manifest.get("items") or []
        ]
        return {
            "schemaVersion": TRIAGE_SCHEMA_VERSION,
            "algorithmVersion": "fallback-full-review",
            "manifestSha256": manifest["manifestSha256"],
            "modelProductionReady": False,
            "automaticActionsEnabled": False,
            "humanActionRequiredForEveryDendrite": True,
            "pointScoresExposed": False,
            "quickTierEnabled": False,
            "learnedRiskRoutingEnabled": False,
            "additionCuesEnabled": False,
            "focusedModeRequiresWholeImageScan": True,
            "randomAuditFraction": 1.0,
            "reviewModeLabels": {
                "quick": "快速整条确认",
                "focused": "全图扫描并优先复核争议点",
                "full": "完整逐点复核",
            },
            "items": items,
            "fallback": True,
        }
    payload = json.loads(TRIAGE_PATH.read_text(encoding="utf-8"))
    if payload.get("schemaVersion") != TRIAGE_SCHEMA_VERSION:
        raise ValueError("Spine review triage schema mismatch")
    if payload.get("manifestSha256") != manifest.get("manifestSha256"):
        raise ValueError("Spine review triage does not match the pilot manifest")
    declared_hash = str(payload.get("triageSha256") or "")
    unsigned = dict(payload)
    unsigned.pop("triageSha256", None)
    if declared_hash != canonical_sha256(unsigned):
        raise ValueError("Spine review triage signature mismatch")
    if payload.get("automaticActionsEnabled") is not False:
        raise ValueError("Spine review triage may not enable automatic actions")
    if payload.get("humanActionRequiredForEveryDendrite") is not True:
        raise ValueError("Spine review triage must require a human action for every dendrite")
    manifest_items = {item["blindId"]: item for item in manifest.get("items") or []}
    triage_items = payload.get("items") or []
    if len(triage_items) != len(manifest_items):
        raise ValueError("Spine review triage item count mismatch")
    seen = set()
    for row in triage_items:
        blind_id = str(row.get("blindId") or "")
        if blind_id in seen or blind_id not in manifest_items:
            raise ValueError("Spine review triage contains duplicate or foreign IDs")
        seen.add(blind_id)
        if row.get("reviewMode") not in {"quick", "focused", "full"}:
            raise ValueError(f"Invalid review mode for {blind_id}")
        item = manifest_items[blind_id]
        raw_ids = {point["pointId"] for point in item.get("rawSpines") or []}
        uncertain = [str(point_id) for point_id in row.get("uncertainPointIds") or []]
        if len(uncertain) != len(set(uncertain)) or not set(uncertain).issubset(raw_ids):
            raise ValueError(f"Invalid uncertain point IDs for {blind_id}")
        cue_ids = set()
        for cue in row.get("additionCues") or []:
            cue_id = str(cue.get("cueId") or "")
            y, x = finite_point([cue.get("y"), cue.get("x")], f"Triage cue {cue_id}")
            if not cue_id or cue_id in cue_ids or not (0 <= y < item["height"] and 0 <= x < item["width"]):
                raise ValueError(f"Invalid addition cue for {blind_id}")
            cue_ids.add(cue_id)
    if seen != set(manifest_items):
        raise ValueError("Spine review triage does not cover every manifest item")
    return payload


def finite_point(value, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{label} must contain y and x")
    y, x = float(value[0]), float(value[1])
    if not math.isfinite(y) or not math.isfinite(x):
        raise ValueError(f"{label} is not finite")
    return [round(y, 3), round(x, 3)]


def normalize_item_review(value: dict, item: dict) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"Review for {item['blindId']} must be an object")
    status = str(value.get("status") or "pending")
    if status not in {"pending", "accepted", "edited", "route_to_module1"}:
        raise ValueError(f"Invalid review status for {item['blindId']}")
    raw_ids = {point["pointId"] for point in item.get("rawSpines") or []}
    removed = [str(point_id) for point_id in (value.get("removedPointIds") or [])]
    if len(removed) != len(set(removed)) or not set(removed).issubset(raw_ids):
        raise ValueError(f"Invalid removed points for {item['blindId']}")
    raw_moves = value.get("movedPoints") or {}
    if not isinstance(raw_moves, dict) or not set(raw_moves).issubset(raw_ids):
        raise ValueError(f"Invalid moved points for {item['blindId']}")
    if set(raw_moves) & set(removed):
        raise ValueError(f"Removed points cannot also be moved for {item['blindId']}")
    moved = {point_id: finite_point(point, f"Moved point {point_id}") for point_id, point in raw_moves.items()}
    added = []
    added_ids: set[str] = set()
    for index, raw in enumerate(value.get("addedPoints") or []):
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid added point for {item['blindId']}")
        point_id = str(raw.get("pointId") or "")
        if not point_id or len(point_id) > 100 or point_id in added_ids or point_id in raw_ids:
            raise ValueError(f"Invalid added point ID for {item['blindId']}")
        y, x = finite_point([raw.get("y"), raw.get("x")], f"Added point {index}")
        if not (0 <= y < float(item["height"]) and 0 <= x < float(item["width"])):
            raise ValueError(f"Added point leaves the image for {item['blindId']}")
        added_ids.add(point_id)
        added.append({"pointId": point_id, "y": y, "x": x})
    for point_id, (y, x) in moved.items():
        if not (0 <= y < float(item["height"]) and 0 <= x < float(item["width"])):
            raise ValueError(f"Moved point leaves the image for {item['blindId']}: {point_id}")
    note = str(value.get("note") or "").strip()
    if len(note) > 1000:
        raise ValueError(f"Review note is too long for {item['blindId']}")
    if status == "accepted" and (removed or moved or added):
        status = "edited"
    return {
        "status": status,
        "removedPointIds": removed,
        "movedPoints": moved,
        "addedPoints": added,
        "note": note,
        "updatedAt": str(value.get("updatedAt") or ""),
    }


def normalize_state(payload: dict, manifest: dict) -> dict:
    if payload.get("schemaVersion") != STATE_SCHEMA_VERSION:
        raise ValueError("Spine review state schema mismatch")
    if payload.get("manifestSha256") != manifest.get("manifestSha256"):
        raise ValueError("Spine review state does not match the pilot manifest")
    items = {item["blindId"]: item for item in manifest.get("items") or []}
    raw_reviews = payload.get("reviews") or {}
    if not isinstance(raw_reviews, dict):
        raise ValueError("reviews must be an object")
    foreign = set(raw_reviews) - set(items)
    if foreign:
        raise ValueError(f"Review contains unknown blinded IDs: {sorted(foreign)[:3]}")
    normalized = {
        blind_id: normalize_item_review(raw_reviews.get(blind_id) or {}, item)
        for blind_id, item in items.items()
    }
    return {
        "schemaVersion": STATE_SCHEMA_VERSION,
        "manifestSha256": manifest["manifestSha256"],
        "workflow": "blinded-risk-stratified-point-review",
        "reviews": normalized,
    }


def review_summary(state: dict, manifest: dict) -> dict:
    counts = {"pending": 0, "accepted": 0, "edited": 0, "route_to_module1": 0}
    raw_points = 0
    reviewed_points = 0
    items = {item["blindId"]: item for item in manifest.get("items") or []}
    for blind_id, review in (state.get("reviews") or {}).items():
        counts[review["status"]] += 1
        raw_count = int(items[blind_id]["rawSpineCount"])
        raw_points += raw_count
        reviewed_points += raw_count - len(review["removedPointIds"]) + len(review["addedPoints"])
    return {
        "itemCount": len(items),
        "statusCounts": counts,
        "completed": counts["accepted"] + counts["edited"] + counts["route_to_module1"],
        "rawPoints": raw_points,
        "reviewedPoints": reviewed_points,
    }


class ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self) -> None:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class SpineReviewHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def log_message(self, format, *args):
        return

    def list_directory(self, path):
        self.send_error(403, "Directory listing is disabled")
        return None

    def end_headers(self):
        route = urlparse(self.path).path
        if route.startswith("/assets/"):
            self.send_header("Cache-Control", "private, max-age=86400")
        else:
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
        if length <= 0 or length > 8_000_000:
            raise ValueError("Invalid request size")
        return json.loads(self.rfile.read(length).decode("utf-8"))

    @staticmethod
    def _normalized_route(raw_path: str) -> str:
        return unquote(urlparse(raw_path).path).replace("\\", "/")

    @classmethod
    def _is_private_static_path(cls, raw_path: str) -> bool:
        parts = [part.lower() for part in cls._normalized_route(raw_path).split("/") if part]
        if HISTORY_DIR.name.lower() in parts:
            return True
        return any(
            part in PRIVATE_STATIC_NAMES
            or any(part.startswith(name + ".") for name in PRIVATE_STATIC_NAMES)
            for part in parts
        )

    def do_GET(self):
        route = self._normalized_route(self.path)
        if self._is_private_static_path(self.path):
            self.send_error(403, "Private review data is not a static asset")
            return
        if route == "/spine_review_manifest.json":
            self._json_response(load_review_inputs())
            return
        if route == "/server-info":
            manifest = load_review_inputs()
            self._json_response(
                {
                    "ok": True,
                    "apiVersion": SERVER_API_VERSION,
                    "stateSchemaVersion": STATE_SCHEMA_VERSION,
                    "manifestSha256": manifest["manifestSha256"],
                    "processId": os.getpid(),
                }
            )
            return
        if route == "/review-state":
            manifest = load_review_inputs()
            if STATE_PATH.exists():
                payload = normalize_state(json.loads(STATE_PATH.read_text(encoding="utf-8")), manifest)
            else:
                payload = normalize_state(
                    {
                        "schemaVersion": STATE_SCHEMA_VERSION,
                        "manifestSha256": manifest["manifestSha256"],
                        "reviews": {},
                    },
                    manifest,
                )
            self._json_response({"ok": True, "state": payload, "summary": review_summary(payload, manifest)})
            return
        if route == "/review-triage":
            manifest = load_review_inputs()
            self._json_response({"ok": True, "triage": load_triage(manifest)})
            return
        super().do_GET()

    def do_POST(self):
        route = urlparse(self.path).path
        if route not in {"/save-review", "/validate-review"}:
            self.send_error(404, "Unknown endpoint")
            return
        try:
            manifest = load_review_inputs()
            state = normalize_state(self._read_json(), manifest)
            summary = review_summary(state, manifest)
            if route == "/validate-review":
                self._json_response({"ok": True, "summary": summary})
                return
            stamp = time.strftime("%Y%m%d_%H%M%S")
            state["savedAtLocalTime"] = stamp
            with WRITE_LOCK:
                if STATE_PATH.exists():
                    history_stamp = stamp + f"_{time.time_ns() % 1_000_000_000:09d}"
                    HISTORY_DIR.mkdir(exist_ok=True)
                    atomic_write_bytes(
                        HISTORY_DIR / f"spine_review_state_{history_stamp}.json",
                        STATE_PATH.read_bytes(),
                    )
                atomic_write(STATE_PATH, state)
            self._json_response({"ok": True, "savedAtLocalTime": stamp, "summary": summary})
        except ValueError as exc:
            self._json_response({"ok": False, "error": str(exc)}, 400)
        except Exception as exc:
            self._json_response({"ok": False, "error": str(exc)}, 500)


def existing_server_matches(host: str, port: int, manifest_sha256: str) -> bool:
    try:
        with urlopen(f"http://{host}:{port}/server-info", timeout=1.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return (
            payload.get("ok") is True
            and payload.get("apiVersion") == SERVER_API_VERSION
            and payload.get("manifestSha256") == manifest_sha256
        )
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=8773, help="Use 0 to select a free port")
    args = parser.parse_args()
    host = "127.0.0.1"
    port = args.port
    manifest = load_review_inputs()
    url = f"http://{host}:{port}/spine_review.html?v=dendrite-spines-v3-1"
    if port and existing_server_matches(host, port, manifest["manifestSha256"]):
        print(f"Spine review server is already running: {url}", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        return
    try:
        server = ExclusiveThreadingHTTPServer((host, port), SpineReviewHandler)
    except OSError:
        raise RuntimeError(f"Cannot start spine review server on port {port}") from None
    port = int(server.server_address[1])
    url = f"http://{host}:{port}/spine_review.html?v=dendrite-spines-v3-1"
    print(f"Spine review server: {url}", flush=True)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
