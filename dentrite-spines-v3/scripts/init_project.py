from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


SKILL_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_ROOT = Path(__file__).resolve().parent / "runtime"
VERSION = (SKILL_ROOT / "VERSION").read_text(encoding="ascii").strip()


def copy_runtime(project_root: Path) -> None:
    for source in RUNTIME_ROOT.rglob("*"):
        relative = source.relative_to(RUNTIME_ROOT)
        if "__pycache__" in relative.parts:
            continue
        target = project_root / relative
        if source.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)


def initialize(
    dataset_root: Path,
    project_root: Path,
    atlas: Path | None,
    pixels_per_um: float | None = None,
) -> dict:
    dataset_root = dataset_root.expanduser().resolve()
    project_root = project_root.expanduser().resolve()
    if not dataset_root.is_dir():
        raise RuntimeError(f"Dataset root does not exist: {dataset_root}")
    if atlas is not None:
        atlas = atlas.expanduser().resolve()
        if not atlas.is_file():
            raise RuntimeError(f"Atlas does not exist: {atlas}")
    if pixels_per_um is not None and pixels_per_um <= 0:
        raise RuntimeError("pixels-per-um must be positive")
    project_root.mkdir(parents=True, exist_ok=True)
    if project_root == dataset_root:
        raise RuntimeError("Project root must be a dedicated subdirectory, not the dataset root")
    copy_runtime(project_root)
    config = {
        "schemaVersion": "dentrite-spines-project-config-1",
        "skillVersion": VERSION,
        "datasetRoot": str(dataset_root),
        "projectRoot": str(project_root),
        "atlasPath": str(atlas) if atlas else None,
        "imagePolicy": {
            "magnification": "60x",
            "preferRawOir": True,
            "fallbackTiff": True,
            "regions": ["CA1", "CA3", "DG", "Ect", "PRh"],
            "explicitPixelsPerUm": pixels_per_um,
            "calibrationPolicy": "OIR metadata first; explicit value overrides TIFF placeholder metadata and fills missing metadata",
        },
        "density": {"formula": "count / length_um * 1000", "correctionFactor": 1.0},
        "duplicateFamilies": [],
        "safety": {
            "humanRoiReviewRequired": True,
            "humanDendriteReviewRequired": True,
            "humanSpineReviewRequired": True,
            "automaticActionsEnabled": False,
            "productionReady": False,
        },
    }
    config_path = project_root / "project_config.json"
    temporary = config_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(config_path)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or update a dendrite-spines v3.1 project")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--atlas", type=Path)
    parser.add_argument(
        "--pixels-per-um",
        type=float,
        help="Explicit calibration used only when image metadata has no physical pixel size",
    )
    args = parser.parse_args()
    project_root = args.project_root or args.dataset_root / "roi_review_v3"
    print(
        json.dumps(
            initialize(args.dataset_root, project_root, args.atlas, args.pixels_per_um),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
