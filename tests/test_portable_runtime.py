from __future__ import annotations

import json
import hashlib
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.request import urlopen
from pathlib import Path

import numpy as np
import tifffile
from openpyxl import load_workbook


REPO_ROOT = Path(__file__).resolve().parents[1]
SKILL_ROOT = REPO_ROOT / "dentrite-spines-v3"
LAUNCHER = SKILL_ROOT / "scripts" / "dentrite_spines.py"


class PortableRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "dataset"
        self.project = self.root / "project"
        self.dataset.mkdir()
        subprocess.run(
            [
                sys.executable,
                str(LAUNCHER),
                "init",
                "--dataset-root",
                str(self.dataset),
                "--project-root",
                str(self.project),
                "--pixels-per-um",
                "4.8272",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_initializer_creates_portable_project(self) -> None:
        config = json.loads((self.project / "project_config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["skillVersion"], "3.1.0")
        self.assertEqual(config["imagePolicy"]["explicitPixelsPerUm"], 4.8272)
        self.assertEqual(config["density"]["correctionFactor"], 1.0)
        self.assertFalse(config["safety"]["automaticActionsEnabled"])
        self.assertTrue((self.project / "roi_review.html").is_file())
        self.assertTrue((self.project / "neuron_review" / "neuron_review.html").is_file())
        self.assertTrue((self.project / "spine_review" / "spine_review.html").is_file())

    def test_tiff_single_field_inventory_uses_explicit_scale_only_when_needed(self) -> None:
        source_dir = self.dataset / "sample-60x-CA1"
        source_dir.mkdir()
        yy, xx = np.mgrid[:256, :256]
        image = np.full((256, 256), 50000, dtype=np.uint16)
        image[np.abs(yy - (0.45 * xx + 55)) < 4] = 5000
        image[np.abs(yy - (-0.35 * xx + 185)) < 3] = 9000
        tifffile.imwrite(source_dir / "field-1.tif", image)
        builder = self.project / "build_roi_manifest.py"
        subprocess.run(
            [sys.executable, str(builder), "--max-items", "1"],
            cwd=self.project,
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [sys.executable, str(builder), "--finalize"],
            cwd=self.project,
            check=True,
            capture_output=True,
            text=True,
        )
        manifest = json.loads((self.project / "roi_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["itemCount"], 1)
        item = manifest["items"][0]
        self.assertEqual(item["sourceFormat"], "tif")
        self.assertEqual(item["acquisitionMode"], "single_field")
        self.assertAlmostEqual(item["imageMetadata"]["pixelsPerUmX"], 4.8272)
        self.assertEqual(
            item["imageMetadata"]["physicalSizeSourceUnitX"], "project_config_explicit"
        )

    def test_reviewed_export_uses_columns_b_h_i_without_scaling(self) -> None:
        review_dir = self.project / "spine_review"
        review_dir.mkdir(exist_ok=True)
        manifest = {
            "items": [
                {
                    "blindId": "DR-ONE",
                    "rawSpines": [
                        {"pointId": "p1"},
                        {"pointId": "p2"},
                        {"pointId": "p3"},
                    ],
                },
                {
                    "blindId": "DR-TWO",
                    "rawSpines": [{"pointId": "p4"}],
                },
            ]
        }
        private_map = {
            "items": [
                {
                    "blindId": "DR-ONE",
                    "folder": "sample-60x-CA1",
                    "region": "CA1",
                    "sourceFile": "field.oir",
                    "rawMeasurement": {"lengthUm": 20.0},
                },
                {
                    "blindId": "DR-TWO",
                    "folder": "sample-60x-CA1",
                    "region": "CA1",
                    "sourceFile": "field.oir",
                    "rawMeasurement": {"lengthUm": 10.0},
                },
            ]
        }
        state = {
            "reviews": {
                "DR-ONE": {
                    "status": "edited",
                    "removedPointIds": ["p2"],
                    "addedPoints": [{"y": 2, "x": 3}],
                },
                "DR-TWO": {"status": "accepted"},
            }
        }
        for name, payload in (
            ("spine_review_manifest.json", manifest),
            ("pilot_private_map.json", private_map),
            ("spine_review_state.json", state),
        ):
            (review_dir / name).write_text(json.dumps(payload), encoding="utf-8")

        output = self.project / "reviewed.xlsx"
        subprocess.run(
            [sys.executable, str(self.project / "export_reviewed_results.py"), "--output", str(output)],
            check=True,
            capture_output=True,
            text=True,
        )
        workbook = load_workbook(output, data_only=False)
        sheet = workbook["Reviewed_Density"]
        self.assertEqual(sheet["B2"].value, 3)
        self.assertEqual(sheet["H2"].value, 20.0)
        self.assertEqual(sheet["I2"].value, '=IFERROR(B2/H2*1000,"")')
        self.assertIsNone(sheet["D2"].value)
        self.assertEqual(workbook["Audit"]["B5"].value, 1.0)

    def test_bundled_checkpoints_load_with_safe_torch_mode(self) -> None:
        code = """
from pathlib import Path
from v3_raw_inference import load_spine_model
from v3_spine_reviewed_net import load_checkpoint

root = Path.cwd()
raw_model, raw_metadata = load_spine_model(
    root / 'models' / 'raw_spine_cnn.pt',
    allow_unvalidated=True,
)
reviewed_model, reviewed_metadata = load_checkpoint(
    root / 'models' / 'shaft_aware_reviewed_spine_model.pt'
)
assert raw_metadata.get('production_ready') is False
assert reviewed_metadata.get('metadata', {}).get('production_ready') is False
assert raw_model is not None and reviewed_model is not None
"""
        subprocess.run(
            [sys.executable, "-c", code],
            cwd=self.project,
            check=True,
            capture_output=True,
            text=True,
        )

    def test_all_review_servers_bind_and_answer_on_configurable_ports(self) -> None:
        (self.project / "roi_manifest.json").write_text(
            json.dumps({"schemaVersion": "v3-unknown-dataset-roi-manifest-1", "items": []}),
            encoding="utf-8",
        )
        spine_dir = self.project / "spine_review"
        unsigned_manifest = {
            "schemaVersion": "v3-spine-review-manifest-1",
            "blinded": True,
            "itemCount": 0,
            "items": [],
        }
        canonical = json.dumps(
            unsigned_manifest,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        manifest = dict(unsigned_manifest)
        manifest["manifestSha256"] = hashlib.sha256(canonical).hexdigest()
        (spine_dir / "spine_review_manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        (spine_dir / "pilot_private_map.json").write_text(
            json.dumps(
                {
                    "schemaVersion": "v3-spine-review-private-map-1",
                    "manifestSha256": manifest["manifestSha256"],
                    "items": [],
                }
            ),
            encoding="utf-8",
        )

        servers = (
            (self.project / "roi_review_server.py", "/api/manifest"),
            (self.project / "neuron_review" / "neuron_review_server.py", "/server-info"),
            (self.project / "spine_review" / "spine_review_server.py", "/server-info"),
        )
        for script, route in servers:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = int(probe.getsockname()[1])
            process = subprocess.Popen(
                [sys.executable, str(script), "--no-browser", "--port", str(port)],
                cwd=script.parent,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                deadline = time.time() + 10
                while True:
                    try:
                        with urlopen(f"http://127.0.0.1:{port}{route}", timeout=1) as response:
                            payload = json.loads(response.read().decode("utf-8"))
                        self.assertIsInstance(payload, dict)
                        break
                    except Exception:
                        if process.poll() is not None:
                            stdout, stderr = process.communicate()
                            self.fail(f"Server exited: {script}\n{stdout}\n{stderr}")
                        if time.time() >= deadline:
                            self.fail(f"Server did not answer: {script}")
                        time.sleep(0.1)
            finally:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                if process.stdout is not None:
                    process.stdout.close()
                if process.stderr is not None:
                    process.stderr.close()


if __name__ == "__main__":
    unittest.main()
