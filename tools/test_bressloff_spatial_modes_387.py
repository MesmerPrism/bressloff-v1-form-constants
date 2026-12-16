import json
import importlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bressloff_spatial_modes_387 as modes


class SpatialModes387Tests(unittest.TestCase):
    def test_constants_and_schedule_use_n387_m96_and_five_n_field_provenance(self):
        self.assertEqual((modes.N, modes.M, modes.P), (387, 96, 1161))
        self.assertEqual(modes.ORDER, modes.schedule_nodes())
        self.assertEqual(modes.ORDER, 3654)
        self.assertEqual(modes.RESPONSE_GRID, "3N")
        self.assertEqual(modes.FIELD_PROVENANCE_GRID, "5N")

    def test_warm_hashes_are_read_from_verified_n351_report(self):
        report = json.loads((modes.REPO_ROOT / "reports/bressloff-spatial-modes-351.json").read_bytes())
        self.assertEqual(modes.expected_warm_hash("first"), report["first"]["eigenpair"]["vector_sha256"])
        self.assertEqual(modes.expected_warm_hash("neighbor"), report["neighbor"]["eigenpair"]["vector_sha256"])

    def test_field_validation_requires_matching_result_hash_and_5n_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            field = root / "m96-387.npy"
            np.save(field, np.zeros((modes.N, modes.N, modes.M), dtype=np.float64))
            (root / "result.json").write_text(json.dumps({
                "stationary_solve_performed": True, "output_sha256": modes.sha256(field),
                "n": modes.N, "m": modes.M, "p": modes.P,
                "fine_diagnostic_p": 5 * modes.N, "aperture_nodes": modes.ORDER,
                "schedule": {"nodes": modes.ORDER},
                "fresh_map_validation": {"max": 1e-13},
                "fine_residual_diagnostic": {"max": 1e-13},
            }), encoding="utf-8")
            modes.validate_field(field)
            document = json.loads((root / "result.json").read_bytes())
            document["output_sha256"] = "0" * 64
            (root / "result.json").write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(ValueError):
                modes.validate_field(field)

    def test_field_validation_rejects_stale_fresh_or_fine_metric(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            field = root / "m96-387.npy"
            np.save(field, np.zeros((modes.N, modes.N, modes.M), dtype=np.float64))
            result = {
                "stationary_solve_performed": True, "output_sha256": modes.sha256(field),
                "n": modes.N, "m": modes.M, "p": modes.P,
                "fine_diagnostic_p": 5 * modes.N, "aperture_nodes": modes.ORDER,
                "schedule": {"nodes": modes.ORDER}, "fresh_map_validation": {"max": 2e-12},
                "fine_residual_diagnostic": {"max": 1e-13},
            }
            (root / "result.json").write_text(json.dumps(result), encoding="utf-8")
            with self.assertRaises(ValueError):
                modes.validate_field(field)
            result["fresh_map_validation"]["max"] = 1e-13
            result["fine_residual_diagnostic"]["max"] = 2e-12
            (root / "result.json").write_text(json.dumps(result), encoding="utf-8")
            with self.assertRaises(ValueError):
                modes.validate_field(field)

    def test_solver_configuration_isolated_from_n351_module(self):
        parent = importlib.import_module("bressloff_spatial_modes_351")
        self.assertIsNot(modes.solver, parent)
        self.assertEqual(parent.N, 351)
        self.assertEqual(modes.solver.N, 351)
        with modes._solver_configuration():
            self.assertEqual(modes.solver.N, modes.N)
            self.assertEqual(modes.solver.ORDER, modes.ORDER)
        self.assertEqual(modes.solver.N, 351)

    def test_neighbor_rejects_absent_or_stale_first_report_without_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            saved = root / "first-387.npy"
            np.save(saved, np.zeros((modes.N, modes.N, modes.M), dtype=np.float64))
            original_field, original_warm = modes.validate_field, modes.validate_warm
            modes.validate_field = lambda path: None
            modes.validate_warm = lambda path, kind: None
            try:
                with self.assertRaises(ValueError):
                    modes.run_neighbor(root / "field.npy", saved, root / "warm.npy", root / "neighbor.npy", root / "neighbor.json", 0)
                self.assertFalse((root / "first-351.json").exists())
                (root / "first-387.json").write_text(json.dumps({"status": "converged", "eigenpair": {"vector_sha256": "0" * 64}}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    modes.run_neighbor(root / "field.npy", saved, root / "warm.npy", root / "neighbor.npy", root / "neighbor.json", 0)
                self.assertFalse((root / "first-351.json").exists())
            finally:
                modes.validate_field, modes.validate_warm = original_field, original_warm

    def test_warm_validation_is_n351_and_hash_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "warm.npy"
            np.save(path, np.zeros((modes.WARM_N, modes.WARM_N, modes.M), dtype=np.float64))
            with self.assertRaises(ValueError):
                modes.validate_warm(path, "first")

    def test_assemble_rejects_invalid_pair(self):
        source = modes.REPO_ROOT / "reports/bressloff-spatial-modes-387.json"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "first-387.npy"
            np.save(path, np.ones(2))
            for key, value in [("bias", modes.BIAS + 1), ("metric_residual", float("nan")),
                               ("physical_residual", -1.), ("eigen_residual", -1.)]:
                with self.subTest(key=key):
                    doc = json.loads(source.read_bytes())["first"]
                    pair = doc["eigenpair"]
                    pair["vector_sha256"] = modes.sha256(path)
                    target = doc if key in doc else pair if key in pair else pair["independent_check"]
                    target[key] = value
                    path.with_suffix(".json").write_text(json.dumps(doc), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        modes._verified_pair(root, "first")

    def test_assemble_requires_both_verified_mode_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                modes.assemble(Path(directory), Path(directory) / "report.json")


if __name__ == "__main__":
    unittest.main()
