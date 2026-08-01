from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


SCRIPTS_ROOT = Path(__file__).resolve().parent


def run_python(script: Path, arguments: list[str]) -> int:
    completed = subprocess.run([sys.executable, str(script), *arguments], check=False)
    return int(completed.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dendrite Spines v3.1 workflow launcher")
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor")
    doctor.add_argument("--project", type=Path)
    doctor.add_argument("--json", action="store_true")

    init = subparsers.add_parser("init")
    init.add_argument("--dataset-root", type=Path, required=True)
    init.add_argument("--project-root", type=Path)
    init.add_argument("--atlas", type=Path)
    init.add_argument("--pixels-per-um", type=float)

    for name in (
        "roi-prepare", "roi-serve", "neuron-prepare", "neuron-serve", "deduplicate",
        "spine-prepare", "spine-serve", "validate", "export-reviewed",
    ):
        command = subparsers.add_parser(name)
        command.add_argument("--project", type=Path, required=True)
        command.add_argument("args", nargs=argparse.REMAINDER)

    args = parser.parse_args()
    if args.command == "doctor":
        command = ["--project", str(args.project)] if args.project else []
        if args.json:
            command.append("--json")
        raise SystemExit(run_python(SCRIPTS_ROOT / "doctor.py", command))
    if args.command == "init":
        command = ["--dataset-root", str(args.dataset_root)]
        if args.project_root:
            command += ["--project-root", str(args.project_root)]
        if args.atlas:
            command += ["--atlas", str(args.atlas)]
        if args.pixels_per_um:
            command += ["--pixels-per-um", str(args.pixels_per_um)]
        raise SystemExit(run_python(SCRIPTS_ROOT / "init_project.py", command))

    project = args.project.expanduser().resolve()
    routes = {
        "roi-prepare": project / "build_roi_manifest.py",
        "roi-serve": project / "roi_review_server.py",
        "neuron-prepare": project / "build_neuron_review_v3.py",
        "neuron-serve": project / "neuron_review" / "neuron_review_server.py",
        "deduplicate": project / "audit_duplicate_neurons_v3.py",
        "spine-prepare": project / "prepare_spine_review_v3.py",
        "spine-serve": project / "spine_review" / "spine_review_server.py",
        "validate": project / "validate_project.py",
        "export-reviewed": project / "export_reviewed_results.py",
    }
    script = routes[args.command]
    if not script.is_file():
        raise SystemExit(f"Missing project runtime: {script}. Run the init command first.")
    forwarded = list(args.args)
    if forwarded[:1] == ["--"]:
        forwarded.pop(0)
    raise SystemExit(run_python(script, forwarded))


if __name__ == "__main__":
    main()
