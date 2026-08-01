from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from project_config import PROJECT_ROOT


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def final_count(item: dict, review: dict) -> int:
    removed = set(review.get("removedPointIds") or [])
    retained = sum(1 for point in item.get("rawSpines") or [] if point.get("pointId") not in removed)
    return retained + len(review.get("addedPoints") or [])


def export(output_path: Path, review_dir: Path, manual_workbook: Path | None = None) -> dict:
    manifest = load_json(review_dir / "spine_review_manifest.json")
    private_map = load_json(review_dir / "pilot_private_map.json")
    state = load_json(review_dir / "spine_review_state.json")
    private_by_id = {str(item["blindId"]): item for item in private_map.get("items") or []}
    reviews = state.get("reviews") or state.get("itemReviews") or {}
    rows = []
    ordinals: defaultdict[str, int] = defaultdict(int)
    for item in manifest.get("items") or []:
        blind_id = str(item["blindId"])
        review = reviews.get(blind_id) or {}
        if str(review.get("status", "")).lower() not in {"accepted", "edited"}:
            continue
        private = private_by_id.get(blind_id)
        if private is None:
            raise RuntimeError(f"Missing private map row for {blind_id}")
        raw_measurement = private.get("rawMeasurement") or {}
        length_um = float(raw_measurement.get("lengthUm") or private.get("lengthUm") or 0.0)
        if length_um <= 0:
            raise RuntimeError(f"Invalid dendrite length for {blind_id}")
        count = final_count(item, review)
        folder = str(private.get("folder") or "")
        region = str(private.get("region") or "")
        ordinals[f"{folder}|{region}"] += 1
        rows.append({
            "id": f"{folder} {region}-{ordinals[f'{folder}|{region}']}",
            "count": count,
            "ordinal": ordinals[f"{folder}|{region}"],
            "lengthUm": length_um,
            "blindId": blind_id,
            "folder": folder,
            "region": region,
            "sourceFile": str(private.get("sourceFile") or ""),
        })

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Reviewed_Density"
    headers = [
        "ID", "Count", "No.", "Area", "Mean", "IntDen", "RawIntDen", "Length(um)",
        "Density(count/mm)",
    ]
    sheet.append(headers)
    for index, row in enumerate(rows, start=2):
        sheet.append([
            row["id"], row["count"], row["ordinal"], None, None, None, None, row["lengthUm"], None,
        ])
        sheet[f"I{index}"] = f'=IFERROR(B{index}/H{index}*1000,"")'
    for cell in sheet[1]:
        cell.fill = PatternFill("solid", fgColor="17324D")
        cell.font = Font(color="FFFFFF", bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    widths = {"A": 48, "B": 10, "C": 8, "D": 9, "E": 9, "F": 10, "G": 12, "H": 13,
              "I": 20}
    for column, width in widths.items():
        sheet.column_dimensions[column].width = width
    sheet.freeze_panes = "D2"
    sheet.auto_filter.ref = f"A1:I{max(1, len(rows) + 1)}"
    for row in range(2, len(rows) + 2):
        sheet[f"H{row}"].number_format = "0.000"
        sheet[f"I{row}"].number_format = "0.00"

    provenance = workbook.create_sheet("Provenance")
    provenance.append(["DR ID", "Folder", "Region", "Source file", "Count", "Length(um)"])
    for row in rows:
        provenance.append([
            row["blindId"], row["folder"], row["region"], row["sourceFile"],
            row["count"], row["lengthUm"],
        ])
    for cell in provenance[1]:
        cell.fill = PatternFill("solid", fgColor="17324D")
        cell.font = Font(color="FFFFFF", bold=True)
    for column, width in {"A": 20, "B": 45, "C": 10, "D": 70, "E": 10, "F": 13}.items():
        provenance.column_dimensions[column].width = width

    audit = workbook.create_sheet("Audit")
    audit.append(["Field", "Value"])
    audit.append(["Schema", "dentrite-spines-v3.1-reviewed-export-1"])
    audit.append(["Reviewed dendrites", len(rows)])
    audit.append(["Density definition", "Count / Length(um) * 1000"])
    audit.append(["Correction factor", 1.0])
    audit.append(["Automatic actions", "Disabled; exported from completed human review"])
    for cell in audit[1]:
        cell.fill = PatternFill("solid", fgColor="17324D")
        cell.font = Font(color="FFFFFF", bold=True)
    audit.column_dimensions["A"].width = 28
    audit.column_dimensions["B"].width = 76

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if manual_workbook is not None and output_path.resolve() == manual_workbook.resolve():
        raise RuntimeError("Refusing to overwrite a manual workbook")
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    workbook.save(temporary)
    temporary.replace(output_path)
    return {"output": str(output_path), "reviewedDendrites": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export completed human-reviewed spine density")
    parser.add_argument("--review-dir", type=Path, default=PROJECT_ROOT / "spine_review")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reviewed_spine_density.xlsx")
    parser.add_argument("--manual-workbook", type=Path)
    args = parser.parse_args()
    manual = args.manual_workbook.resolve() if args.manual_workbook else None
    print(json.dumps(export(args.output.resolve(), args.review_dir.resolve(), manual), indent=2))


if __name__ == "__main__":
    main()
