import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import bressloff_spatial_modes_423 as adapter


class SpatialModes423PreparationTests(unittest.TestCase):
    def test_contract_uses_exact_423_schedule_and_weak_shift(self):
        contract = adapter.preparation_contract()
        self.assertEqual(contract["n"], 423)
        self.assertEqual(contract["m"], 96)
        self.assertEqual(contract["p"], 1269)
        self.assertEqual(contract["warm_n"], 387)
        self.assertEqual(contract["q"], 1.0036017573926368)
        self.assertEqual(contract["shift"], [0.009003755154396532, 0.004017676080134898])
        self.assertEqual(contract["aperture_nodes"], adapter.schedule_nodes())
        self.assertEqual(contract["aperture_nodes"], 4002)

    def test_parameter_guard_rejects_changed_weak_shift(self):
        with self.assertRaises(ValueError):
            adapter.validate_parameters(shift=(0.0, adapter.SHIFT[1]))

    def test_mode_contract_preserves_cross_budget_fields_without_solving(self):
        document = adapter.mode_contract("first", "field.npy", "warm.npy")
        self.assertEqual(document["format"], "bressloff-spatial-modes-423-v1")
        self.assertFalse(document["calibration_claim_allowed"])
        self.assertFalse(document["stability_claim_allowed"])
        self.assertEqual(document["input"]["sha256"], None)
        self.assertEqual(document["warm_start"]["source_n"], 387)
        self.assertIn("cross_budget", document)
        self.assertEqual(document["status"], "interface_ready_no_run")
        self.assertEqual(document["shift"], list(adapter.SHIFT))

    def test_sidecar_validation_requires_independent_3n_5n_field_checks(self):
        document = {
            "state": "complete",
            "stationary_solve_performed": True,
            "n": 423,
            "m": 96,
            "p": 1269,
            "fine_diagnostic_p": 2115,
            "aperture_nodes": adapter.schedule_nodes(),
            "schedule": {"nodes": adapter.schedule_nodes()},
            "output_sha256": "not-a-real-hash",
            "fresh_map_validation": {"max": 1e-12},
            "fine_residual_diagnostic": {"max": 1e-12},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(ValueError):
                adapter.validate_field_sidecar(path, "not-a-real-field.npy")

    def test_field_sidecar_accepts_absent_or_zero_shift_and_boundary_residuals(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            field = root / "m96-423.npy"
            np.save(field, np.zeros((1, 1, 1), dtype=np.float64), allow_pickle=False)
            base = {
                "stationary_solve_performed": True,
                "n": 423, "m": 96, "p": 1269,
                "q": adapter.Q, "mu": adapter.MU, "bias": adapter.BIAS,
                "fine_diagnostic_p": 2115, "aperture_nodes": adapter.ORDER,
                "schedule": {"nodes": adapter.ORDER},
                "input_sha256": adapter._read(adapter.REPO_ROOT / "reports/bressloff-spatial-387.json")["output_sha256"],
                "output_sha256": adapter.sha256(field),
                "fresh_map_validation": {"max": 1e-12},
                "fine_residual_diagnostic": {"max": 1e-12},
            }
            sidecar = root / "result.json"
            sidecar.write_text(json.dumps(base), encoding="utf-8")
            adapter.validate_field_sidecar(sidecar, field)
            base["shift"] = [0.0, 0.0]
            sidecar.write_text(json.dumps(base), encoding="utf-8")
            adapter.validate_field_sidecar(sidecar, field)

    def test_field_sidecar_rejects_nonzero_shift_bad_provenance_and_bad_residuals(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            field = root / "m96-423.npy"
            np.save(field, np.zeros((1, 1, 1), dtype=np.float64), allow_pickle=False)
            document = {
                "stationary_solve_performed": True, "n": 423, "m": 96, "p": 1269,
                "q": adapter.Q, "mu": adapter.MU, "bias": adapter.BIAS,
                "fine_diagnostic_p": 2115, "aperture_nodes": adapter.ORDER,
                "schedule": {"nodes": adapter.ORDER}, "shift": list(adapter.SHIFT),
                "input_sha256": "wrong", "output_sha256": adapter.sha256(field),
                "fresh_map_validation": {"max": 1e-12},
                "fine_residual_diagnostic": {"max": 1e-12},
            }
            sidecar = root / "result.json"
            sidecar.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(ValueError):
                adapter.validate_field_sidecar(sidecar, field)
            document["input_sha256"] = adapter._read(adapter.REPO_ROOT / "reports/bressloff-spatial-387.json")["output_sha256"]
            document["shift"] = [adapter.SHIFT[0], 0.0]
            sidecar.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(ValueError):
                adapter.validate_field_sidecar(sidecar, field)
            document.pop("shift")
            document["fresh_map_validation"] = {"max": -1.0}
            sidecar.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(ValueError):
                adapter.validate_field_sidecar(sidecar, field)
            document["fresh_map_validation"] = {"max": float("nan")}
            sidecar.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(ValueError):
                adapter.validate_field_sidecar(sidecar, field)

    def test_report_sidecar_rejects_missing_saved_first_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            sidecar = Path(directory) / "neighbor-423.json"
            sidecar.write_text(json.dumps({"status": "converged"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                adapter.validate_mode_sidecar(sidecar, "neighbor", Path(directory) / "neighbor-423.npy")

    def test_real_solver_interface_is_exposed_without_starting_eigensolve(self):
        self.assertTrue(callable(adapter.run_first))
        self.assertTrue(callable(adapter.run_neighbor))
        self.assertTrue(callable(adapter.assemble))
        self.assertEqual(adapter.solver.N, 351)
        self.assertIn("bressloff_spatial_modes_351.py", str(adapter.solver.__file__))

    def test_cli_has_first_neighbor_and_assemble_commands(self):
        parser = adapter.build_parser()
        self.assertEqual(parser.parse_args(["--first", "--input", "field.npy", "--warm", "first.npy",
                                            "--out", "first-423.npy", "--report", "first-423.json"]).first, True)
        self.assertEqual(parser.parse_args(["--neighbor", "--input", "field.npy", "--saved", "first-423.npy",
                                            "--warm", "neighbor.npy", "--out", "neighbor-423.npy",
                                            "--report", "neighbor-423.json"]).neighbor, True)
        self.assertEqual(parser.parse_args(["--assemble", "modes", "--report", "aggregate.json"]).assemble,
                         Path("modes"))

    def test_reproducible_cli_is_relative_and_memory_contract_is_conservative(self):
        document = adapter.mode_contract("neighbor", "field.npy", "warm.npy")
        self.assertTrue(document.get("reproducible_cli", "").startswith("python tools/"))
        self.assertGreaterEqual(adapter.preparation_contract()["memory_estimate"]["peak_gib_conservative"], 4.0)


if __name__ == "__main__":
    unittest.main()
