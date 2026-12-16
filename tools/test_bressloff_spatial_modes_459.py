import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import bressloff_spatial_modes_459 as adapter


class SpatialModes459PreparationTests(unittest.TestCase):
    def test_contract_uses_exact_459_schedule_and_target_shape(self):
        contract = adapter.preparation_contract()
        self.assertEqual((contract["n"], contract["m"], contract["p"]), (459, 96, 1377))
        self.assertEqual(contract["warm_n"], 423)
        self.assertEqual(contract["aperture_nodes"], 4349)
        self.assertEqual(adapter.schedule_nodes(), 4349)
        self.assertEqual(contract["shift"], list(adapter.SHIFT))
        self.assertTrue(all(np.isfinite(adapter.SHIFT)))
        self.assertNotEqual(tuple(adapter.SHIFT), (0.0, 0.0))

    def test_parameter_guard_rejects_negative_nonfinite_or_changed_values(self):
        for shift in ((-1.0, adapter.SHIFT[1]), (np.nan, adapter.SHIFT[1]),
                      (0.0, adapter.SHIFT[1])):
            with self.subTest(shift=shift), self.assertRaises(ValueError):
                adapter.validate_parameters(shift=shift)

    def test_parameter_guard_rejects_changed_model_constants_and_target(self):
        for kwargs in ({"q": adapter.Q + 1e-6}, {"mu": adapter.MU + 1e-6},
                       {"bias": adapter.BIAS + 1e-6}, {"target": 1e-8}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                adapter.validate_parameters(**kwargs)

    def test_mode_metadata_rejects_nonfinite_rate_and_wrong_constants(self):
        base = {"q": adapter.Q, "mu": adapter.MU, "bias": adapter.BIAS,
                "target_residual": adapter.TARGET, "shifted_rate": -1e-6}
        for key, value in (("q", adapter.Q + 1e-6), ("mu", adapter.MU + 1e-6),
                           ("bias", adapter.BIAS + 1e-6),
                           ("target_residual", 1e-8),
                           ("shifted_rate", np.nan),
                           ("shifted_rate", np.inf)):
            document = dict(base, **{key: value})
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                adapter._validate_mode_metadata(document, "first")

    def test_vector_integrity_rejects_tiny_wrong_shape_and_dtype(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wrong_shape = root / "wrong-shape.npy"
            wrong_dtype = root / "wrong-dtype.npy"
            np.save(wrong_shape, np.zeros((1, 1, 1), dtype=np.float64), allow_pickle=False)
            np.save(wrong_dtype, np.zeros((1, 1, 1), dtype=np.float32), allow_pickle=False)
            for path in (wrong_shape, wrong_dtype):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    adapter._validate_vector(path, "first")

    def test_validate_mode_sidecar_reads_the_supplied_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "first-459.npy"
            np.save(output, np.zeros((1, 1, 1), dtype=np.float64), allow_pickle=False)
            (root / "first-459.json").write_text(
                json.dumps({"status": "converged"}), encoding="utf-8")
            supplied = root / "supplied.json"
            supplied.write_text(json.dumps({"status": "not-converged"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                adapter.validate_mode_sidecar(supplied, "first", output)

    def test_neighbor_binding_rejects_saved_file_or_input_not_matching_first(self):
        with tempfile.TemporaryDirectory() as directory:
            saved = Path(directory) / "other.npy"
            np.save(saved, np.zeros((1, 1, 1), dtype=np.float64), allow_pickle=False)
            with self.assertRaises(ValueError):
                adapter._bind_verified_first(saved, Path("field.npy"))

    def test_mode_contract_preserves_provenance_and_uncertainty_boundary(self):
        document = adapter.mode_contract("first", "field.npy", "warm.npy")
        self.assertEqual(document["format"], "bressloff-spatial-modes-459-v1")
        self.assertFalse(document["calibration_claim_allowed"])
        self.assertFalse(document["stability_claim_allowed"])
        self.assertEqual(document["warm_start"]["source_n"], 423)
        self.assertEqual(document["aperture_nodes"], 4349)
        self.assertTrue(document["cross_budget"]["solver_residuals_separate"])
        self.assertTrue(document["cross_budget"]["integration_uncertainty_separate"])

    def test_solver_configuration_restores_isolated_core_globals(self):
        before = (adapter.solver.N, adapter.solver.M, adapter.solver.P,
                  adapter.solver.WARM_N, dict(adapter.angular_krylov.ORDERS))
        with adapter._solver_configuration():
            self.assertEqual((adapter.solver.N, adapter.solver.M, adapter.solver.P), (459, 96, 1377))
            self.assertEqual(adapter.solver.WARM_N, 423)
            self.assertEqual(adapter.angular_krylov.ORDERS[459], 4349)
        after = (adapter.solver.N, adapter.solver.M, adapter.solver.P,
                 adapter.solver.WARM_N, dict(adapter.angular_krylov.ORDERS))
        self.assertEqual(after, before)

    def _field_sidecar(self, root, **changes):
        field = root / "m96-459.npy"
        np.save(field, np.zeros((1, 1, 1), dtype=np.float64), allow_pickle=False)
        prior = adapter._read(adapter.REPO_ROOT / "reports/bressloff-spatial-423.json")
        document = {
            "stationary_solve_performed": True, "n": 459, "m": 96, "p": 1377,
            "q": adapter.Q, "mu": adapter.MU, "bias": adapter.BIAS,
            "fine_diagnostic_p": 2295, "aperture_nodes": adapter.ORDER,
            "schedule": {"nodes": adapter.ORDER},
            "input_sha256": prior["output_sha256"],
            "output_sha256": adapter.sha256(field),
            "fresh_map_validation": {"max": 1e-12},
            "fine_residual_diagnostic": {"max": 1e-12},
        }
        document.update(changes)
        sidecar = root / "result.json"
        sidecar.write_text(json.dumps(document), encoding="utf-8", newline="\n")
        return field, sidecar

    def test_unshifted_field_accepts_absent_or_zero_shift_at_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            field, sidecar = self._field_sidecar(root)
            adapter.validate_field_sidecar(sidecar, field)
            field, sidecar = self._field_sidecar(root, shift=[0.0, 0.0])
            adapter.validate_field_sidecar(sidecar, field)

    def test_field_rejects_shift_negative_nonfinite_and_bad_input_hash(self):
        cases = ({"shift": list(adapter.SHIFT)}, {"shift": [-1.0, 0.0]},
                 {"shift": [np.nan, 0.0]}, {"input_sha256": "wrong"})
        for changes in cases:
            with tempfile.TemporaryDirectory() as directory:
                with self.subTest(changes=changes):
                    field, sidecar = self._field_sidecar(Path(directory), **changes)
                    with self.assertRaises(ValueError):
                        adapter.validate_field_sidecar(sidecar, field)

    def test_field_rejects_negative_or_nonfinite_residuals(self):
        for value in (-1.0, np.nan, np.inf):
            with tempfile.TemporaryDirectory() as directory:
                field, sidecar = self._field_sidecar(Path(directory),
                                                     fresh_map_validation={"max": value})
                with self.subTest(value=value), self.assertRaises(ValueError):
                    adapter.validate_field_sidecar(sidecar, field)

    def test_real_solver_interface_is_exposed_without_starting_eigensolve(self):
        self.assertTrue(callable(adapter.run_first))
        self.assertTrue(callable(adapter.run_neighbor))
        self.assertTrue(callable(adapter.assemble))
        self.assertEqual(adapter.solver.N, 351)
        self.assertIn("bressloff_spatial_modes_351.py", str(adapter.solver.__file__))

    def test_cli_has_real_commands_and_actual_bound(self):
        parser = adapter.build_parser()
        args = parser.parse_args(["--first", "--input", "field.npy", "--warm", "first.npy",
                                  "--out", "first-459.npy", "--report", "first-459.json",
                                  "--max-seconds", "7200"])
        self.assertTrue(args.first)
        self.assertEqual(args.max_seconds, 7200.0)
        self.assertEqual(parser.parse_args(["--assemble", "modes", "--report", "aggregate.json"]).assemble,
                         Path("modes"))

    def test_reproducible_cli_is_relative_and_memory_contract_is_conservative(self):
        document = adapter.mode_contract("neighbor", "field.npy", "warm.npy")
        self.assertTrue(document["reproducible_cli"].startswith("python tools/"))
        self.assertGreaterEqual(adapter.preparation_contract()["memory_estimate"]["peak_gib_conservative"], 4.0)


if __name__ == "__main__":
    unittest.main()
