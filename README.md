# Dendrite Spines v3.1

Human-reviewed Golgi dendritic-spine density workflow for 60x OIR/TIFF microscopy.

Version 3.1 replaces the former `dentrite_spines` and `dentrite_spines_scale` skills with one two-module workflow:

1. Brain-region ROI review and image-guided dendrite selection.
2. Blinded spine-point review, refined centerline length measurement, density calculation, QC, and Excel export.

The repository keeps the historical misspelling `dentrite` in its URL and skill ID for backward compatibility. The scientific term and UI name are written as **dendrite**.

## Safety Status

This is a research/QC workflow. The bundled checkpoints are proposal models with `production_ready=false`.

- Automatic spine deletion, addition, movement, unattended neuron acceptance, and model-only final export are disabled.
- Final counts are derived only from completed human spine reviews.
- Density is always `spine_count / length_um * 1000` with correction factor `1.0`.
- Biological group, mouse, brain region, manual count, and manual density are forbidden detector inputs.
- A new microscope, stain, acquisition mode, or brain region still requires review and independent validation.

No original microscopy images, animal-level review records, manual workbooks, brain-atlas PDF, or private training cache are included. The distributed model weights and aggregate CA1/CA3/DG ROI prior are documented in [the model card](dentrite-spines-v3/references/model-card.md).

## Supported Workflow

### Module 1

- Inventories 60x Cycle mosaics and single-field folders.
- Prefers raw OIR and falls back to unmarked TIFF.
- Proposes irregular CA1, CA3, DG, Ect, and PRh ROIs.
- Requires interactive ROI confirmation or correction.
- Preserves the established review UI: fit/1x/1.5x/2x/3x overview zoom, mouse-centered magnifier, left-draw/right-pan, autosave, history, and next-item navigation.
- Lets the reviewer draw approximate freehand neuron guides, then snaps each guide to the local image ridge and requires retain/exclude review.
- Detects repeated fields/focus panels and requires a unique-neuron sidecar before counting.

### Module 2

- Builds a blinded review batch from unique, reviewed dendrite centerlines.
- Proposes spine points with the bundled raw checkpoint.
- Supports point deletion, restoration, addition, movement, undo, notes, and routing an invalid centerline back to Module 1.
- Measures the refined centerline in micrometers.
- Exports only completed human-reviewed points.
- Writes a standalone workbook plus an audit sheet without modifying a manual workbook.

## Installation

Requirements: Python 3.10 or newer, Java for BFIO/Bio-Formats, and enough memory for the source OIR mosaics.

Install the skill from the tagged release with the Codex skill installer:

```powershell
python "$env:USERPROFILE\.codex\skills\.system\skill-installer\scripts\install-skill-from-github.py" `
  --repo Finastycoder/dentrite_spines_count `
  --path dentrite-spines-v3 `
  --ref v3.1.0
```

Install Python dependencies:

```powershell
python -m pip install -r "$env:USERPROFILE\.codex\skills\dentrite-spines-v3\scripts\requirements.txt"
```

Verify the installation and bundled model hashes:

```powershell
$skill = "$env:USERPROFILE\.codex\skills\dentrite-spines-v3"
python "$skill\scripts\dentrite_spines.py" doctor
```

## Initialize A Dataset

Use a dedicated project directory inside or next to the raw-data directory. The initializer copies the versioned runtime and writes `project_config.json`.

```powershell
$skill = "$env:USERPROFILE\.codex\skills\dentrite-spines-v3"
python "$skill\scripts\dentrite_spines.py" init `
  --dataset-root "D:\data\golgi-study" `
  --project-root "D:\data\golgi-study\dendrite_spines_v3_1" `
  --atlas "D:\references\mouse-brain-atlas.pdf"
```

The atlas is optional. If TIFF metadata lacks trustworthy physical calibration, provide a measured explicit TIFF override/fallback:

```powershell
python "$skill\scripts\dentrite_spines.py" init `
  --dataset-root "D:\data\golgi-study" `
  --project-root "D:\data\golgi-study\dendrite_spines_v3_1" `
  --pixels-per-um 4.8272
```

`4.8272` means **pixels per micrometer** (`0.20716 um/px`). It is not a universal 60x value. When supplied, it overrides TIFF placeholder metadata and fills missing calibration; valid OIR physical metadata remain authoritative.

Repeated focus panels inside one folder are audited automatically. To join repeated fields stored under different folder names, add a family to `project_config.json` before running `deduplicate`:

```json
"duplicateFamilies": [
  {
    "id": "same-field-focus-series-1",
    "region": "CA3",
    "folders": ["sample-CA3-60x_Cycle", "sample-CA3-60x-2_Cycle"]
  }
]
```

## Run The Workflow

```powershell
$project = "D:\data\golgi-study\dendrite_spines_v3_1"

python "$skill\scripts\dentrite_spines.py" roi-prepare --project $project
python "$skill\scripts\dentrite_spines.py" roi-serve --project $project -- --port 0

python "$skill\scripts\dentrite_spines.py" neuron-prepare --project $project
python "$skill\scripts\dentrite_spines.py" neuron-serve --project $project -- --port 0
python "$skill\scripts\dentrite_spines.py" deduplicate --project $project

python "$skill\scripts\dentrite_spines.py" spine-prepare --project $project
python "$skill\scripts\dentrite_spines.py" spine-serve --project $project -- --port 0

python "$skill\scripts\dentrite_spines.py" validate --project $project
python "$skill\scripts\dentrite_spines.py" export-reviewed --project $project
```

`--port 0` selects a free localhost port and prints the URL. Review servers are local processes, so they must be restarted after reboot; saved ROI/neuron/spine states remain on disk.

## Data Layout

The default inventory expects sample folders whose names contain `60x` and at least one supported region token: `CA1`, `CA3`, `DG`, `Ect`, or `PRh`.

```text
golgi-study/
  sample-60x-CA1/
    field-1.oir
  sample-60x-CA1_CA3_DG_Cycle/
    mosaic.oir
  sample-60x-PRh/
    field-1.tif
```

When both OIR and TIFF exist in one folder, OIR is the raw analysis source and TIFF is treated as audit-only. TIFF-only folders are supported, but physical calibration must exist in metadata or be supplied explicitly.

## Output Contract

The standalone reviewed workbook uses manual-style measurement groups:

- `A/J/...`: dendrite label
- `B/K/...`: reviewed raw spine count
- `H/Q/...`: refined dendrite length in micrometers
- `I/R/...`: Excel formula `count / length * 1000`
- Intermediate columns remain blank.

All additional reviewed dendrites are retained in the workbook rather than capped at five or ten. See [v3 output contract](dentrite-spines-v3/references/v3-output-contract.md) for provenance and fail-closed checks.

## Model Promotion

The current reviewed checkpoint improved grouped historical point/count/density metrics, but it did not meet the prespecified precision and localization gates for autonomous edits. Promotion requires a frozen independent unknown-acquisition batch and every applicable rule in [`action_gate_spec.json`](dentrite-spines-v3/scripts/runtime/action_gate_spec.json).

Passing aggregate F1 alone is insufficient. Deletion, addition, movement, neuron selection, and unattended export are authorized separately.

## Repository Layout

```text
dentrite-spines-v3/
  SKILL.md
  VERSION
  agents/openai.yaml
  references/
  scripts/
    dentrite_spines.py
    doctor.py
    init_project.py
    requirements.txt
    runtime/
      roi_review.html
      neuron_review/
      spine_review/
      models/
```

## Development Verification

```powershell
python -m compileall dentrite-spines-v3
python C:\Users\<user>\.codex\skills\.system\skill-creator\scripts\quick_validate.py dentrite-spines-v3
python dentrite-spines-v3\scripts\doctor.py --json
```

Run the synthetic portability tests from the repository root after installing dependencies:

```powershell
python -m unittest discover -s tests -v
```

## Version History

- `3.1.0`: unified portable skill, two-stage interactive review, generic project initialization, OIR/TIFF and Cycle/single-field inventory, reviewed-only Excel export, model cards and action gates.
- `2.0.0`: legacy split raw/scaled skills, retained only in Git history and old tags.

See [CHANGELOG.md](CHANGELOG.md) for details.
