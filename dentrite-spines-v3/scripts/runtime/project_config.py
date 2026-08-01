from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_ENV = "DENDRITE_SPINES_CONFIG"
CONFIG_FILENAME = "project_config.json"


def config_path() -> Path:
    override = os.environ.get(CONFIG_ENV)
    return Path(override).expanduser().resolve() if override else PROJECT_ROOT / CONFIG_FILENAME


def load_project_config(*, required: bool = True) -> dict[str, Any]:
    path = config_path()
    if not path.is_file():
        if required:
            raise RuntimeError(
                f"Missing {path}. Initialize a project with scripts/init_project.py first."
            )
        return {}
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if payload.get("schemaVersion") != "dentrite-spines-project-config-1":
        raise RuntimeError(f"Unsupported project configuration schema in {path}")
    dataset_root = Path(str(payload.get("datasetRoot", ""))).expanduser().resolve()
    project_root = Path(str(payload.get("projectRoot", ""))).expanduser().resolve()
    if not dataset_root.is_dir():
        raise RuntimeError(f"Dataset root does not exist: {dataset_root}")
    if project_root != PROJECT_ROOT:
        raise RuntimeError(
            f"Configuration projectRoot {project_root} does not match runtime {PROJECT_ROOT}"
        )
    payload["datasetRoot"] = str(dataset_root)
    payload["projectRoot"] = str(project_root)
    return payload


def dataset_root() -> Path:
    return Path(load_project_config()["datasetRoot"])


def atlas_path() -> Path | None:
    value = load_project_config().get("atlasPath")
    if not value:
        return None
    path = Path(str(value)).expanduser().resolve()
    return path if path.is_file() else None


def model_path(name: str) -> Path:
    return PROJECT_ROOT / "models" / name
