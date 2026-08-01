from __future__ import annotations

import argparse
import json
from pathlib import Path

from project_config import PROJECT_ROOT, load_project_config


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate() -> dict:
    config = load_project_config()
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    manifest_path = PROJECT_ROOT / "roi_manifest.json"
    add("ROI manifest", manifest_path.is_file(), str(manifest_path))
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        items = manifest.get("items") or []
        add("ROI manifest items", bool(items), f"{len(items)} items")
        saved = list((PROJECT_ROOT / "saved_rois").glob("*_latest.json"))
        states = {str(payload.get("imageId")): payload for payload in map(read_json, saved)}
        expected_ids = {str(item.get("id")) for item in items}
        confirmed_ids = {key for key, value in states.items() if value.get("confirmed") is True}
        add(
            "ROI review states",
            expected_ids <= confirmed_ids,
            f"{len(expected_ids & confirmed_ids)}/{len(expected_ids)} confirmed",
        )

    neuron_manifest = PROJECT_ROOT / "neuron_review" / "candidate_manifest.json"
    neuron_state = PROJECT_ROOT / "neuron_review" / "review_state.json"
    unique_selection = PROJECT_ROOT / "neuron_review" / "unique_neuron_selection.json"
    add("Neuron manifest", neuron_manifest.is_file(), str(neuron_manifest))
    add("Neuron review state", neuron_state.is_file(), str(neuron_state))
    add("Unique-neuron selection", unique_selection.is_file(), str(unique_selection))
    if neuron_manifest.is_file() and neuron_state.is_file():
        neuron_manifest_payload = read_json(neuron_manifest)
        neuron_state_payload = read_json(neuron_state)
        key_ids = {str(item.get("keyId")) for item in neuron_manifest_payload.get("keys") or []}
        key_reviews = neuron_state_payload.get("keyReviews") or {}
        confirmed_keys = {
            str(key) for key, review in key_reviews.items() if review.get("confirmed") is True
        }
        add(
            "Confirmed neuron keys",
            key_ids <= confirmed_keys,
            f"{len(key_ids & confirmed_keys)}/{len(key_ids)} confirmed",
        )
    if unique_selection.is_file() and neuron_state.is_file():
        selection = read_json(unique_selection)
        selected = {
            str(candidate_id)
            for review in (read_json(neuron_state).get("keyReviews") or {}).values()
            for candidate_id in review.get("selectedCandidateIds") or []
        }
        included = {str(value) for value in selection.get("includedCandidateIds") or []}
        excluded = {str(value) for value in selection.get("excludedDuplicateCandidateIds") or []}
        add(
            "Unique-neuron partition",
            not (included & excluded) and included | excluded == selected,
            f"{len(included)} included, {len(excluded)} duplicates, {len(selected)} selected",
        )

    spine_manifest = PROJECT_ROOT / "spine_review" / "spine_review_manifest.json"
    spine_state = PROJECT_ROOT / "spine_review" / "spine_review_state.json"
    private_map = PROJECT_ROOT / "spine_review" / "pilot_private_map.json"
    add("Spine manifest", spine_manifest.is_file(), str(spine_manifest))
    add("Spine review state", spine_state.is_file(), str(spine_state))
    add("Spine private map", private_map.is_file(), str(private_map))
    if spine_manifest.is_file() and spine_state.is_file() and private_map.is_file():
        spine_manifest_payload = read_json(spine_manifest)
        spine_state_payload = read_json(spine_state)
        private_payload = read_json(private_map)
        blind_ids = {str(item.get("blindId")) for item in spine_manifest_payload.get("items") or []}
        private_ids = {str(item.get("blindId")) for item in private_payload.get("items") or []}
        reviews = spine_state_payload.get("reviews") or {}
        complete_ids = {
            str(key)
            for key, review in reviews.items()
            if str(review.get("status") or "") in {"accepted", "edited"}
        }
        routed_ids = {
            str(key)
            for key, review in reviews.items()
            if str(review.get("status") or "") == "route_to_module1"
        }
        add(
            "Spine private-map coverage",
            private_ids == blind_ids,
            f"{len(private_ids & blind_ids)}/{len(blind_ids)} mapped",
        )
        add(
            "Completed spine reviews",
            blind_ids <= complete_ids and not routed_ids,
            f"{len(blind_ids & complete_ids)}/{len(blind_ids)} complete; {len(routed_ids)} routed",
        )

    passed = all(row["ok"] for row in checks)
    return {
        "schemaVersion": "dentrite-spines-v3.1-project-validation-1",
        "projectRoot": str(PROJECT_ROOT),
        "datasetRoot": config["datasetRoot"],
        "passed": passed,
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a dendrite-spines v3.1 project")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = validate()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for row in report["checks"]:
            print(f"[{'OK' if row['ok'] else 'MISSING'}] {row['name']}: {row['detail']}")
        print(f"Overall: {'PASS' if report['passed'] else 'INCOMPLETE'}")
    raise SystemExit(0 if report["passed"] else 2)


if __name__ == "__main__":
    main()
