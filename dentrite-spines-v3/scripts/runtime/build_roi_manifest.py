from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from datetime import datetime
from pathlib import Path

import bfio
import cv2
import numpy as np
from PIL import Image

from project_config import PROJECT_ROOT, atlas_path, dataset_root, load_project_config

ROOT = dataset_root()
OUT = PROJECT_ROOT
BASES = OUT / "bases"
CACHE = OUT / "item_cache"
MANIFEST = OUT / "roi_manifest.json"
MULTIREGION_PRIOR = OUT / "multiregion_roi_prior.json"
ATLAS = atlas_path()
REGIONS = ("CA1", "CA3", "DG", "Ect", "PRh")
MAX_DIM = 2800

ATLAS_PRIORS = {
    "CA1": {
        "pages": [91, 94, 98, 100, 104, 108, 112],
        "note": "Hippocampal CA1 pyramidal layer and its radiatum/oriental dendritic field.",
    },
    "CA3": {
        "pages": [91, 94, 98, 100, 104, 108],
        "note": "Hippocampal CA3 pyramidal field, medial to the CA1/subicular arc.",
    },
    "DG": {
        "pages": [91, 94, 98, 100, 104, 108, 112],
        "note": "Dentate gyrus granule-cell blades and polymorphic layer.",
    },
    "Ect": {
        "pages": [92, 94, 98, 100, 104, 108, 112, 116, 120, 124],
        "note": "Lateral cortical belt; generally dorsal to PRh and lateral to temporal/entorhinal fields.",
    },
    "PRh": {
        "pages": [92, 94, 98, 100, 104, 108, 112, 116, 120],
        "note": "Perirhinal cortical belt; generally ventral to Ect and dorsal/lateral to LEnt.",
    },
}


def safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return value.strip("_") or "item"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_regions(folder_name: str) -> list[str]:
    tests = (
        (r"(?i)(?<![A-Za-z0-9])[dv]?CA1(?![A-Za-z0-9])", "CA1"),
        (r"(?i)(?<![A-Za-z0-9])CA3(?![A-Za-z0-9])", "CA3"),
        (r"(?i)(?<![A-Za-z0-9])DG(?![A-Za-z0-9])", "DG"),
        (r"(?i)(?<![A-Za-z0-9])Ect(?![A-Za-z0-9])", "Ect"),
        (r"(?i)(?<![A-Za-z0-9])Prh(?![A-Za-z0-9])", "PRh"),
    )
    found = [region for pattern, region in tests if re.search(pattern, folder_name)]
    if not found:
        raise RuntimeError(f"Expected at least one canonical region in folder name: {folder_name}")
    return found


def parse_condition(folder_name: str) -> str:
    match = re.search(r"#-(.*?)-60x(?:\b|[-_ ])", folder_name, flags=re.IGNORECASE)
    return match.group(1).strip(" -_") if match else "Unspecified"


def inventory() -> list[dict]:
    rows: list[dict] = []
    for folder in sorted(ROOT.iterdir(), key=lambda path: path.name.lower()):
        if not folder.is_dir() or "60x" not in folder.name.lower():
            continue
        regions = parse_regions(folder.name)
        tiffs = sorted(
            (path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}),
            key=lambda path: path.name.lower(),
        )
        oirs = sorted(folder.glob("*.oir"), key=lambda path: path.name.lower())
        sources = oirs or tiffs
        if not sources:
            raise RuntimeError(f"No OIR/TIFF source in 60x folder: {folder}")
        for panel_index, source in enumerate(sources, start=1):
            item_id = safe_name(f"{folder.name}__{source.stem}")
            rows.append(
                {
                    "id": item_id,
                    "folderName": folder.name,
                    "folderPath": str(folder),
                    "sourceOir": str(source),
                    "sourceName": source.name,
                    "sourceFormat": source.suffix.lower().lstrip("."),
                    "sourceSha256": sha256_file(source),
                    "sourceBytes": source.stat().st_size,
                    "panelIndex": panel_index,
                    "panelCount": len(sources),
                    "expectedRegions": regions,
                    "markerTifsAuditOnly": [str(path) for path in tiffs] if oirs else [],
                    "mouse": (re.match(r"^(\d+)#", folder.name) or [None, ""])[1],
                    "condition": parse_condition(folder.name),
                    "acquisitionMode": "cycle" if "cycle" in folder.name.lower() else "single_field",
                }
            )
    return rows


def normalize_uint8(array: np.ndarray) -> tuple[np.ndarray, float, float]:
    array = np.asarray(array, dtype=np.float32)
    finite = np.isfinite(array)
    if not finite.any():
        raise RuntimeError("Microscopy image contains no finite pixels")
    lo, hi = np.percentile(array[finite], (0.5, 99.5))
    if hi <= lo:
        lo, hi = float(array[finite].min()), float(array[finite].max())
    image = np.clip((array - lo) / max(hi - lo, 1e-6), 0, 1)
    return (image * 255).astype(np.uint8), float(lo), float(hi)


def spatial_size_um(value) -> tuple[float | None, str | None]:
    if not value:
        return None, None
    magnitude = float(value[0])
    unit = getattr(value[1], "value", value[1])
    unit_text = str(unit)
    normalized = unit_text.strip().lower().replace("μ", "u").replace("µ", "u")
    factors = {
        "nm": 0.001,
        "nanometer": 0.001,
        "nanometre": 0.001,
        "um": 1.0,
        "micrometer": 1.0,
        "micrometre": 1.0,
        "mm": 1000.0,
        "millimeter": 1000.0,
        "millimetre": 1000.0,
    }
    if normalized not in factors:
        raise RuntimeError(f"Unsupported physical pixel-size unit: {unit_text}")
    return magnitude * factors[normalized], unit_text


def read_oir(path: Path) -> tuple[np.ndarray, dict]:
    with bfio.BioReader(str(path)) as reader:
        array = np.squeeze(np.asarray(reader[:]))
        ps_x = reader.ps_x
        ps_y = reader.ps_y
        um_per_px_x, source_unit_x = spatial_size_um(ps_x)
        um_per_px_y, source_unit_y = spatial_size_um(ps_y)
        metadata = {
            "readerShape": [int(value) for value in reader.shape],
            "dtype": str(reader.dtype),
            "physicalSizeXUm": um_per_px_x,
            "physicalSizeYUm": um_per_px_y,
            "pixelsPerUmX": 1.0 / um_per_px_x if um_per_px_x else None,
            "pixelsPerUmY": 1.0 / um_per_px_y if um_per_px_y else None,
            "physicalSizeSourceUnitX": source_unit_x,
            "physicalSizeSourceUnitY": source_unit_y,
            "physicalSizeNormalizedToUm": True,
            "channelNames": list(reader.channel_names),
        }
    if array.ndim == 3:
        axis = int(np.argmin(array.shape))
        array = np.max(array, axis=axis)
    if array.ndim != 2:
        raise RuntimeError(f"Unsupported microscopy image shape after squeeze: {array.shape}")
    image, lo, hi = normalize_uint8(array)
    metadata.update(
        {
            "originalHeight": int(image.shape[0]),
            "originalWidth": int(image.shape[1]),
            "normalizationPercentiles": [lo, hi],
        }
    )
    return image, metadata


def downsample(image: np.ndarray) -> tuple[np.ndarray, float, float]:
    height, width = image.shape
    scale = min(1.0, MAX_DIM / max(height, width))
    display_width = max(1, int(round(width * scale)))
    display_height = max(1, int(round(height * scale)))
    display = cv2.resize(
        image,
        (display_width, display_height),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST,
    )
    return display, width / display_width, height / display_height


def quality_metrics(image: np.ndarray) -> dict:
    sample = cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA)
    laplacian = cv2.Laplacian(sample, cv2.CV_32F)
    gx = cv2.Sobel(sample, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sample, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.sqrt(gx * gx + gy * gy)
    return {
        "focusLaplacianVariance": float(np.var(laplacian)),
        "gradientP90": float(np.percentile(gradient, 90)),
        "contrastP99P01": float(np.percentile(sample, 99) - np.percentile(sample, 1)),
        "darkSignalFraction": float(np.mean(sample < np.percentile(sample, 20))),
        "lowSaturationFraction": float(np.mean(sample <= 2)),
        "highSaturationFraction": float(np.mean(sample >= 253)),
    }


def irregular_inset(width: int, height: int) -> list[dict[str, int]]:
    normalized = (
        (0.035, 0.070), (0.220, 0.035), (0.480, 0.045), (0.760, 0.030),
        (0.965, 0.075), (0.980, 0.280), (0.965, 0.530), (0.975, 0.790),
        (0.925, 0.955), (0.670, 0.975), (0.410, 0.960), (0.160, 0.975),
        (0.035, 0.910), (0.020, 0.670), (0.030, 0.410), (0.020, 0.180),
    )
    return [
        {"x": int(round(x * (width - 1))), "y": int(round(y * (height - 1)))}
        for x, y in normalized
    ]


def usable_roi(display: np.ndarray, x_scale: float, y_scale: float) -> tuple[list[dict], dict]:
    height, width = display.shape
    target_width = min(900, width)
    target_height = max(1, int(round(height * target_width / width)))
    work = cv2.resize(display, (target_width, target_height), interpolation=cv2.INTER_AREA)
    block = max(16, int(round(min(work.shape) / 24)))
    rows = math.ceil(work.shape[0] / block)
    cols = math.ceil(work.shape[1] / block)
    grid = np.zeros((rows, cols), dtype=np.uint8)
    for row in range(rows):
        for col in range(cols):
            patch = work[
                row * block : min((row + 1) * block, work.shape[0]),
                col * block : min((col + 1) * block, work.shape[1]),
            ]
            if patch.size < 64:
                continue
            nonblack = float(np.mean(patch > 3))
            contrast = float(np.percentile(patch, 95) - np.percentile(patch, 5))
            if nonblack > 0.10 or (nonblack > 0.03 and contrast > 8):
                grid[row, col] = 1
    grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    grid = cv2.dilate(grid, np.ones((3, 3), np.uint8), iterations=1)
    grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)
    mask = cv2.resize(grid, (width, height), interpolation=cv2.INTER_NEAREST)

    def original_polygon(points: list[dict[str, int]]) -> list[dict[str, int]]:
        return [
            {"x": int(round(point["x"] * x_scale)), "y": int(round(point["y"] * y_scale))}
            for point in points
        ]

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        polygon = original_polygon(irregular_inset(width, height))
        return polygon, {"source": "single_region_inset_fallback", "areaFraction": 0.86}
    contour = max(contours, key=cv2.contourArea)
    area_fraction = cv2.contourArea(contour) / max(width * height, 1)
    if area_fraction < 0.08:
        polygon = original_polygon(irregular_inset(width, height))
        return polygon, {"source": "single_region_low_footprint_fallback", "areaFraction": area_fraction}
    epsilon = max(2.0, 0.006 * cv2.arcLength(contour, True))
    approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(approx) < 4:
        polygon = original_polygon(irregular_inset(width, height))
        return polygon, {"source": "single_region_simple_footprint_fallback", "areaFraction": area_fraction}
    polygon = [
        {"x": int(round(point[0] * x_scale)), "y": int(round(point[1] * y_scale))}
        for point in approx
    ]
    return polygon, {"source": "single_region_acquisition_footprint", "areaFraction": float(area_fraction)}


def fingerprint(display: np.ndarray) -> list[float]:
    small = cv2.resize(display, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    small -= float(small.mean())
    norm = float(np.linalg.norm(small))
    if norm > 0:
        small /= norm
    return [round(float(value), 7) for value in small.ravel()]


def candidate_rois_for_item(
    expected_regions: list[str],
    footprint: list[dict[str, int]],
    original_width: int,
    original_height: int,
) -> tuple[dict[str, dict], str]:
    output = {
        region: {"originalPixelPoints": [], "source": "empty"}
        for region in REGIONS
    }
    if len(expected_regions) == 1:
        region = expected_regions[0]
        output[region] = {
            "originalPixelPoints": footprint,
            "source": "single_region_acquisition_footprint",
        }
        return output, "single_region_acquisition_footprint"

    if not MULTIREGION_PRIOR.exists() or not set(expected_regions).issubset({"CA1", "CA3", "DG"}):
        for region in expected_regions:
            output[region]["source"] = "manual_required_no_reviewed_multiregion_prior"
        return output, "manual_required_no_reviewed_multiregion_prior"

    prior = json.loads(MULTIREGION_PRIOR.read_text(encoding="utf-8"))
    if prior.get("schemaVersion") != "v3-reviewed-multiregion-spatial-prior-1":
        raise RuntimeError("Unsupported multiregion ROI prior schema")
    canvas_width = int(prior["canvas"]["width"])
    canvas_height = int(prior["canvas"]["height"])
    footprint_mask = np.zeros((canvas_height, canvas_width), dtype=np.uint8)
    footprint_points = np.asarray(
        [
            [
                int(round(point["x"] / original_width * (canvas_width - 1))),
                int(round(point["y"] / original_height * (canvas_height - 1))),
            ]
            for point in footprint
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(footprint_mask, [footprint_points], 1)
    for region in expected_regions:
        normalized = prior["normalizedPolygons"].get(region) or []
        if len(normalized) < 3:
            output[region]["source"] = "manual_required_missing_region_prior"
            continue
        prior_points = np.asarray(
            [
                [
                    int(round(point["x"] * (canvas_width - 1))),
                    int(round(point["y"] * (canvas_height - 1))),
                ]
                for point in normalized
            ],
            dtype=np.int32,
        )
        region_mask = np.zeros_like(footprint_mask)
        cv2.fillPoly(region_mask, [prior_points], 1)
        region_mask &= footprint_mask
        contours, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            output[region]["source"] = "manual_required_prior_outside_acquisition_footprint"
            continue
        contour = max(contours, key=cv2.contourArea)
        epsilon = max(1.0, 0.003 * cv2.arcLength(contour, True))
        points = cv2.approxPolyDP(contour, epsilon, True).reshape((-1, 2))
        output[region] = {
            "originalPixelPoints": [
                {
                    "x": int(round(point[0] / (canvas_width - 1) * (original_width - 1))),
                    "y": int(round(point[1] / (canvas_height - 1) * (original_height - 1))),
                }
                for point in points
            ],
            "source": "reviewed_multiregion_spatial_prior_intersected_with_footprint",
        }
    return output, "reviewed_multiregion_spatial_prior_intersected_with_footprint"


def process_item(item: dict, force: bool = False) -> dict:
    BASES.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE / f"{item['id']}.json"
    preview_path = BASES / f"{item['id']}.jpg"
    if cache_path.exists() and preview_path.exists() and not force:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    image, metadata = read_oir(Path(item["sourceOir"]))
    explicit = (load_project_config().get("imagePolicy") or {}).get("explicitPixelsPerUm")
    use_explicit = explicit is not None and (
        item.get("sourceFormat") in {"tif", "tiff"} or not metadata.get("pixelsPerUmX")
    )
    if use_explicit:
        px_per_um = float(explicit)
        metadata.update(
            {
                "physicalSizeXUm": 1.0 / px_per_um,
                "physicalSizeYUm": 1.0 / px_per_um,
                "pixelsPerUmX": px_per_um,
                "pixelsPerUmY": px_per_um,
                "physicalSizeSourceUnitX": "project_config_explicit",
                "physicalSizeSourceUnitY": "project_config_explicit",
                "physicalSizeNormalizedToUm": True,
            }
        )
    display, x_scale, y_scale = downsample(image)
    Image.fromarray(display, mode="L").save(preview_path, quality=91, optimize=True)
    polygon, proposal_meta = usable_roi(display, x_scale, y_scale)
    expected_regions = item["expectedRegions"]
    candidate_rois, candidate_source = candidate_rois_for_item(
        expected_regions,
        polygon,
        metadata["originalWidth"],
        metadata["originalHeight"],
    )
    processed = dict(item)
    processed.update(
        {
            "originalSize": {
                "width": metadata["originalWidth"],
                "height": metadata["originalHeight"],
            },
            "displaySize": {"width": int(display.shape[1]), "height": int(display.shape[0])},
            "displayToOriginalScale": {"x": x_scale, "y": y_scale},
            "baseImage": f"bases/{preview_path.name}",
            "imageMetadata": metadata,
            "qualityMetrics": quality_metrics(display),
            "candidateRois": candidate_rois,
            "candidateSource": candidate_source,
            "candidateAreaFraction": proposal_meta["areaFraction"],
            "atlasPrior": ATLAS_PRIORS[expected_regions[0]],
            "atlasPriors": {region: ATLAS_PRIORS[region] for region in expected_regions},
            "fingerprint": fingerprint(display),
        }
    )
    temp = cache_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(processed, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, cache_path)
    return processed


def correlation(left: dict, right: dict) -> float:
    a = np.asarray(left["fingerprint"], dtype=np.float32)
    b = np.asarray(right["fingerprint"], dtype=np.float32)
    return float(np.dot(a, b))


def refresh_cached_rois(items: list[dict]) -> int:
    refreshed = 0
    for item in items:
        cache_path = CACHE / f"{item['id']}.json"
        if not cache_path.exists():
            continue
        processed = json.loads(cache_path.read_text(encoding="utf-8"))
        preview_path = OUT / processed["baseImage"]
        display = cv2.imread(str(preview_path), cv2.IMREAD_GRAYSCALE)
        if display is None:
            raise RuntimeError(f"Cannot read cached preview: {preview_path}")
        scales = processed["displayToOriginalScale"]
        polygon, proposal_meta = usable_roi(display, scales["x"], scales["y"])
        candidate_rois, candidate_source = candidate_rois_for_item(
            processed["expectedRegions"],
            polygon,
            processed["originalSize"]["width"],
            processed["originalSize"]["height"],
        )
        processed["candidateRois"] = candidate_rois
        processed["candidateSource"] = candidate_source
        processed["candidateAreaFraction"] = proposal_meta["areaFraction"]
        temp = cache_path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(processed, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp, cache_path)
        refreshed += 1
    return refreshed


def finalize(items: list[dict]) -> dict:
    processed = []
    missing = []
    for item in items:
        path = CACHE / f"{item['id']}.json"
        if not path.exists():
            missing.append(item["id"])
            continue
        processed.append(json.loads(path.read_text(encoding="utf-8")))
    if missing:
        raise RuntimeError(f"Missing {len(missing)} item caches; process all items first")

    focus_values = np.array(
        [item["qualityMetrics"]["focusLaplacianVariance"] for item in processed],
        dtype=np.float64,
    )
    low_focus = float(np.percentile(focus_values, 20))
    high_focus = float(np.percentile(focus_values, 80))
    for item in processed:
        metadata = item["imageMetadata"]
        um_per_px_x = metadata.get("physicalSizeXUm")
        um_per_px_y = metadata.get("physicalSizeYUm")
        metadata["pixelsPerUmX"] = 1.0 / um_per_px_x if um_per_px_x else None
        metadata["pixelsPerUmY"] = 1.0 / um_per_px_y if um_per_px_y else None
        metadata.setdefault("physicalSizeSourceUnitX", "µm")
        metadata.setdefault("physicalSizeSourceUnitY", "µm")
        metadata["physicalSizeNormalizedToUm"] = True
        focus = item["qualityMetrics"]["focusLaplacianVariance"]
        if focus <= low_focus:
            quality = "low"
        elif focus >= high_focus:
            quality = "high"
        else:
            quality = "medium"
        item["qualityClass"] = quality
        item["qualityBasis"] = "relative_focus_within_this_60x_batch"
        item["recommendedInclude"] = True
        item["duplicateOf"] = None
        item["duplicateCorrelation"] = None
        expected_regions = item["expectedRegions"]
        item.setdefault("atlasPriors", {region: ATLAS_PRIORS[region] for region in expected_regions})
        multiregion = len(expected_regions) > 1
        has_ect_prh = bool(set(expected_regions) & {"Ect", "PRh"})
        item["roiConfidence"] = {
            "level": "low" if multiregion or has_ect_prh else "review",
            "score": 0.35 if multiregion else (0.42 if has_ect_prh else 0.55),
            "reason": (
                "reviewed normalized spatial prior plus atlas labels; mandatory per-region review"
                if multiregion
                else "atlas-informed region label plus local acquisition footprint; local 60x field needs human boundary review"
            ),
        }

    by_folder: dict[str, list[dict]] = {}
    for item in processed:
        by_folder.setdefault(item["folderName"], []).append(item)
    duplicates = []
    for folder_items in by_folder.values():
        if len(folder_items) < 2:
            continue
        folder_items.sort(key=lambda row: row["panelIndex"])
        for index, item in enumerate(folder_items):
            best = None
            for prior in folder_items[:index]:
                corr = correlation(item, prior)
                if best is None or corr > best[0]:
                    best = (corr, prior)
            if best is None or best[0] < 0.998:
                continue
            corr, prior = best
            item["duplicateOf"] = prior["id"]
            item["duplicateCorrelation"] = corr
            current_focus = item["qualityMetrics"]["focusLaplacianVariance"]
            prior_focus = prior["qualityMetrics"]["focusLaplacianVariance"]
            if current_focus > prior_focus:
                prior["recommendedInclude"] = False
                prior["duplicateOf"] = item["id"]
                prior["duplicateCorrelation"] = corr
                item["recommendedInclude"] = True
                item["duplicateOf"] = None
                item["duplicateCorrelation"] = None
            else:
                item["recommendedInclude"] = False
            duplicates.append(
                {
                    "folderName": item["folderName"],
                    "left": prior["id"],
                    "right": item["id"],
                    "correlation": corr,
                    "recommendedId": item["id"] if current_focus > prior_focus else prior["id"],
                    "excludedId": prior["id"] if current_focus > prior_focus else item["id"],
                }
            )

    for item in processed:
        item.pop("fingerprint", None)
    calibrations = [
        item["imageMetadata"]["physicalSizeXUm"]
        for item in processed
        if item["imageMetadata"].get("physicalSizeXUm")
    ]
    manifest = {
        "schemaVersion": "v3-unknown-dataset-roi-manifest-1",
        "createdAt": datetime.now().astimezone().isoformat(),
        "root": str(ROOT),
        "regions": list(REGIONS),
        "atlas": {
            "path": str(ATLAS) if ATLAS else None,
            "sha256": sha256_file(ATLAS) if ATLAS else None,
            "provided": ATLAS is not None,
            "coronalOnly": True,
            "ectPrhPageRange": [92, 124],
            "priors": ATLAS_PRIORS,
        },
        "policy": {
            "magnification": "60x_only",
            "physicalCalibration": {
                "perItemField": "items[].imageMetadata.physicalSizeXUm",
                "umPerPixelRange": [min(calibrations), max(calibrations)] if calibrations else None,
                "uniformAcrossItems": bool(calibrations) and max(calibrations) - min(calibrations) < 1e-9,
                "lengthFormula": "length_um = length_px * umPerPixel = length_px / pixelsPerUm",
            },
            "ignoreGroupingFields": ["dorsal_ventral", "hemisphere"],
            "rawInputPriority": "OIR, then TIFF when OIR is absent",
            "markerTifsUsedForProposal": False,
            "everyOirIsAReviewPanel": True,
            "multiregionPrior": {
                "path": str(MULTIREGION_PRIOR),
                "sha256": sha256_file(MULTIREGION_PRIOR) if MULTIREGION_PRIOR.exists() else None,
                "humanReviewRequired": True,
            },
            "module2BlockedUntilAllIncludedPanelsConfirmed": True,
        },
        "itemCount": len(processed),
        "folderCount": len({item["folderName"] for item in processed}),
        "duplicatePairs": duplicates,
        "qualityThresholds": {"lowFocusP20": low_focus, "highFocusP80": high_focus},
        "qualityPolicy": "relative triage only; never an automatic exclusion criterion",
        "items": processed,
    }
    payload = json.dumps(manifest, ensure_ascii=False, indent=2)
    temp = MANIFEST.with_suffix(".json.tmp")
    temp.write_text(payload, encoding="utf-8")
    os.replace(temp, MANIFEST)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--refresh-rois", action="store_true")
    args = parser.parse_args()
    items = inventory()
    if args.refresh_rois:
        print(json.dumps({"refreshedRois": refresh_cached_rois(items)}, ensure_ascii=False))
        if not args.finalize:
            return
    if args.finalize:
        manifest = finalize(items)
        print(
            json.dumps(
                {
                    "manifest": str(MANIFEST),
                    "items": manifest["itemCount"],
                    "folders": manifest["folderCount"],
                    "duplicatePairs": len(manifest["duplicatePairs"]),
                },
                ensure_ascii=False,
            )
        )
        return
    selected = items[args.start :]
    if args.max_items is not None:
        selected = selected[: args.max_items]
    for offset, item in enumerate(selected, start=args.start + 1):
        result = process_item(item, force=args.force)
        print(
            f"[{offset}/{len(items)}] {result['folderName']} | {result['sourceName']} | "
            f"{result['expectedRegions'][0]} | {result['displaySize']['width']}x{result['displaySize']['height']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
