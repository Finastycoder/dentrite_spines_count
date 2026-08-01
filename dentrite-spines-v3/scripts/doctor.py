from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import sys
from pathlib import Path


SKILL_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_ROOT = Path(__file__).resolve().parent / "runtime"
REQUIRED_IMPORTS = {
    "bfio": "bfio",
    "cv2": "opencv-python-headless",
    "networkx": "networkx",
    "numpy": "numpy",
    "openpyxl": "openpyxl",
    "PIL": "Pillow",
    "scipy": "scipy",
    "skimage": "scikit-image",
    "torch": "torch",
    "tifffile": "tifffile",
}
MODEL_HASHES = {
    "raw_spine_cnn.pt": "c2462adc3825169aae83c128d1093d7f1ffce0760bf9f671d36c4169c9f50086",
    "shaft_aware_reviewed_spine_model.pt": "2d6a5ab8b3fc283d1d8d78b42741f77c73e4f7a9b240a64ce5e4f951663a9f04",
}
ROI_PRIOR_CANONICAL_SHA256 = "4ab9ea21e0ee67b751b62534549d5c0dc882e5265924473d3fc0aa3fe740bd3f"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def run(project: Path | None = None) -> dict:
    checks = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Python", sys.version_info >= (3, 10), platform.python_version())
    for module, package in REQUIRED_IMPORTS.items():
        try:
            imported = importlib.import_module(module)
            version = getattr(imported, "__version__", "installed")
            add(package, True, str(version))
        except Exception as exc:
            add(package, False, f"{type(exc).__name__}: {exc}")
    for name, expected in MODEL_HASHES.items():
        model = RUNTIME_ROOT / "models" / name
        actual = sha256(model) if model.is_file() else "missing"
        add(f"Model {name}", actual == expected, actual)
    roi_prior = RUNTIME_ROOT / "multiregion_roi_prior.json"
    roi_prior_hash = canonical_json_sha256(roi_prior) if roi_prior.is_file() else "missing"
    add(
        "CA1/CA3/DG ROI prior",
        roi_prior_hash == ROI_PRIOR_CANONICAL_SHA256,
        roi_prior_hash,
    )
    for relative in (
        "roi_review.html",
        "roi_review_server.py",
        "neuron_review/neuron_review.html",
        "neuron_review/neuron_review_server.py",
        "spine_review/spine_review.html",
        "spine_review/spine_review_server.py",
    ):
        target = RUNTIME_ROOT / relative
        add(f"Runtime {relative}", target.is_file(), str(target))
    if project is not None:
        config = project.expanduser().resolve() / "project_config.json"
        add("Project configuration", config.is_file(), str(config))
    return {
        "schemaVersion": "dentrite-spines-v3.1-doctor-1",
        "skillVersion": (SKILL_ROOT / "VERSION").read_text(encoding="ascii").strip(),
        "passed": all(row["ok"] for row in checks),
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check dendrite-spines v3.1 installation")
    parser.add_argument("--project", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = run(args.project)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for row in report["checks"]:
            print(f"[{'OK' if row['ok'] else 'FAIL'}] {row['name']}: {row['detail']}")
        print(f"Overall: {'PASS' if report['passed'] else 'FAIL'}")
    raise SystemExit(0 if report["passed"] else 2)


if __name__ == "__main__":
    main()
