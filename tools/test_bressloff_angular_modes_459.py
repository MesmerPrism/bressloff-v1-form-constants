import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import bressloff_angular_modes_459 as module


class FakeOperator:
    def __init__(self, field, max_seconds):
        self.field = field
        self.max_seconds = max_seconds

    def apply(self, value):
        module.check_pause(*module.PAUSE_NAMES)
        return value


class FakeSolver:
    AngularModes279 = FakeOperator

    @staticmethod
    def interpolate_axial_seed(value):
        return np.ones((2, 2, 120), dtype=np.float64)

    @staticmethod
    def _solve_first(field, operator, warm, max_seconds):
        vector = np.ones((2, 2, 120), dtype=np.float64)
        return "converged", {"eigen_residual": 1e-12,
                              "shifted_rate": -1e-6,
                              "independent_check": {"physical_residual": 2e-12, "metric_residual": 3e-12}}, vector

    @staticmethod
    def _solve_neighbor(field, operator, first, warm, max_seconds):
        vector = np.full((2, 2, 120), 2.0, dtype=np.float64)
        return "converged", {"projected_residual": 1e-12,
                              "original_full_unprojected_residual": 2e-12,
                              "d_weighted_orthogonality": 1e-12,
                              "shifted_rate": -2e-6,
                              "independent_check": {"physical_residual": 3e-12, "metric_residual": 4e-12}}, vector


class AngularModes459PreparationTests(unittest.TestCase):
    def test_exact_m120_contract_and_destinations(self):
        contract = module.preparation_contract()
        self.assertEqual((module.N, module.SOURCE_M, module.M, module.P), (459, 96, 120, 1377))
        self.assertEqual(contract["input_sha256"], "6dfe90ff6f97613deb3012dccc2f3e7c71f9770a9bc7082f0a1efa4d0de58e2a")
        self.assertEqual(contract["aperture_nodes"], 4349)
        self.assertFalse(contract["stationary_solve_performed"])
        self.assertEqual(contract["destinations"]["neighbor"], "Figure38-123/angular_modes_459/neighbor-459.npy")

    def test_m96_field_is_rejected_by_m120_input_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "m120-459.npy"
            np.save(path, np.zeros((2, 2, 96), dtype=np.float64), allow_pickle=False)
            result = {"input_sha256": module.EXPECTED_INPUT_SHA256, "output_sha256": module.sha256(path),
                      "n": 459, "m": 120, "p": 1377, "q": module.Q, "mu": module.MU, "bias": module.BIAS,
                      "aperture_nodes": 4349, "fresh_map_validation": {"max": 0},
                      "fine_residual_diagnostic": {"max": 0}, "stationary_solve_performed": True,
                      "metadata": {}, "false_claims": []}
            (Path(directory) / "result.json").write_text(json.dumps(result), encoding="utf-8")
            with self.assertRaises(ValueError):
                module.validate_input(path)

    def test_real_interpolation_has_nyquist_contract(self):
        source = np.cos(2 * np.pi * 7 * np.arange(96) / 96).reshape(1, 1, 96).astype(np.float64)
        refined = module.axial_interpolate(source)
        self.assertEqual(refined.shape, (1, 1, 120))
        self.assertLess(module.axial_projection_error(source, refined)["max"], 1e-14)

    def test_positive_mocked_cli_workflow_first_neighbor_assemble(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); out = root / "angular_modes_459"; status = out / "status.json"
            warm = root / "warm.npy"; np.save(warm, np.ones((2, 2, 96), dtype=np.float64), allow_pickle=False)
            reference = root / "reference.json"; reference.write_text(json.dumps({
                "first": {"eigenpair": {"vector_sha256": module.sha256(warm)}},
                "neighbor": {"eigenpair": {"vector_sha256": module.sha256(warm)}}}), encoding="utf-8")
            input_path = root / "m120-459.npy"; input_path.write_bytes(b"mock-field")
            with mock.patch.object(module, "validate_input", return_value=(np.zeros((2, 2, 120)), "field-sha", {})), \
                 mock.patch.object(module, "verify_warm_vector", return_value={"file": "warm.npy", "sha256": module.sha256(warm), "shape": [2, 2, 96], "source_n": 459, "source_m": 96}), \
                 mock.patch.object(module, "axial_interpolate", return_value=np.ones((2, 2, 120))), \
                 mock.patch.object(module.np, "load", return_value=np.ones((2, 2, 96), dtype=np.float64)), \
                 mock.patch.object(module, "_validate_pair", side_effect=lambda kind, row, vector, input_hash, warm_hash: (vector, row)), \
                 mock.patch.object(module, "validate_sidecar", side_effect=lambda sidecar_path, *args, **kwargs: _read_json(sidecar_path)):
                first = module.run_first(input_path, warm, reference, out, status, pause_markers=(), solver=FakeSolver())
                self.assertEqual(first["status"], "converged")
                neighbor = module.run_neighbor(input_path, warm, reference, out, status, pause_markers=(), solver=FakeSolver())
                self.assertEqual(neighbor["status"], "converged")
                aggregate = module.assemble(out, root / "aggregate.json", status,
                                            input_path=input_path, reference_report=reference)
                self.assertEqual(aggregate["status"], "assembled")
                for doc in (first, neighbor, aggregate):
                    self.assertNotIn("No N459/M120 mode has been computed", str(doc))
                    self.assertNotIn(str(root), doc.get("reference_report", ""))
                    self.assertIn("python tools/bressloff_angular_modes_459.py", doc["reproducible_cli"])
                self.assertEqual(_read_json(status)["state"], "assembled")

    def test_negative_neighbor_requires_verified_first(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                module.run_neighbor(root / "field.npy", root / "warm.npy", root / "reference.json",
                                    root / "out", root / "status", pause_markers=(), solver=FakeSolver())

    def test_pause_blocks_before_mocked_solver(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "PAUSE"; marker.touch()
            with self.assertRaises(RuntimeError):
                module.check_pause(marker)

    def test_cli_contract_works_with_external_tools_path_only(self):
        env = os.environ.copy(); env["PYTHONPATH"] = str(Path(__file__).parent)
        result = subprocess.run([sys.executable, str(Path(__file__).with_name("bressloff_angular_modes_459.py")), "--contract"],
                                check=True, capture_output=True, text=True, env=env)
        self.assertIn('"stationary_solve_performed": false', result.stdout)
        self.assertNotIn("C:\\Users", result.stdout)

    def test_cli_assembly_requires_explicit_hashed_inputs(self):
        with self.assertRaises(SystemExit):
            module.main(["--assemble"])

    def test_isolated_solver_configuration_is_n459_m120_and_order_4349(self):
        if not os.environ.get("BRESSLOFF_TOOLS") and not (Path(module.__file__).parent / "bressloff_angular_modes_279.py").exists():
            self.skipTest("actual repo tools directory is required")
        solver, saved = module._configured_solver()
        try:
            self.assertEqual((solver.N, solver.M, solver.P, solver.ORDER), (459, 120, 1377, 4349))
            self.assertEqual((solver.RESIDUAL_TARGET, solver.SOLVE_TIMEOUT_SECONDS), (1e-11, 9000.0))
        finally:
            module._restore_solver(solver, saved)

    def test_real_tiny_n7_action_and_physical_check_restore_globals(self):
        if not os.environ.get("BRESSLOFF_TOOLS") and not (Path(module.__file__).parent / "bressloff_angular_modes_279.py").exists():
            self.skipTest("actual repo tools directory is required")
        solver, _ = module.source_modules()
        names = ("N", "M", "P", "ORDER", "RESIDUAL_TARGET", "SOLVE_TIMEOUT_SECONDS")
        saved = {name: getattr(solver, name) for name in names}
        try:
            solver.N, solver.M, solver.P, solver.ORDER = 7, 120, 21, 63
            solver.RESIDUAL_TARGET, solver.SOLVE_TIMEOUT_SECONDS = 1e-11, 30.0
            field = np.full((7, 7, 120), 0.5, dtype=np.float64)
            operator = solver.AngularModes279(field, max_seconds=30.0)
            vector = np.ones(operator.shape, dtype=np.float64)
            vector /= np.linalg.norm(vector)
            action = operator.action(vector)
            applied = operator.apply(vector)
            rate = float(np.vdot(vector, applied).real - solver.IDENTITY_SHIFT)
            independent = solver.verify_vector(field, vector, rate)
            self.assertTrue(np.isfinite(action).all())
            self.assertTrue(np.isfinite(applied).all())
            self.assertTrue(np.isfinite(independent["physical_residual"]))
            self.assertTrue(np.isfinite(independent["metric_residual"]))
        finally:
            for name, value in saved.items():
                setattr(solver, name, value)
        self.assertEqual((solver.N, solver.M, solver.P, solver.ORDER),
                         (saved["N"], saved["M"], saved["P"], saved["ORDER"]))

    def test_sidecar_validation_rejects_provenance_and_claim_mutations(self):
        row = {"eigenvalue_two_I_plus_J": [1.999999, 0.0], "shifted_rate": -1e-6,
               "eigen_residual": 1e-12, "vector_norm": 1.0,
               "independent_check": {"physical_residual": 2e-12, "metric_residual": 3e-12}}
        warm = {"file": "first-459.npy", "sha256": "warm-sha", "shape": [459, 459, 96], "source_n": 459, "source_m": 96}
        document = module._sidecar("first", "converged", "field-sha", warm, row, True)
        document["eigenpair"]["vector_sha256"] = "out-sha"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); sidecar = root / "first-459.json"; output = root / "first-459.npy"
            sidecar.write_text(json.dumps(document), encoding="utf-8")
            reference = root / "reference.json"
            reference.write_text(json.dumps({"first": {"eigenpair": {"vector_sha256": "warm-sha"}}}), encoding="utf-8")
            valid = mock.patch.object(module, "_validate_vector_file", return_value=np.array([1.0]))
            digest = mock.patch.object(module, "sha256", return_value="out-sha")
            with valid, digest:
                self.assertEqual(module.validate_sidecar(sidecar, "first", output,
                                                         input_hash="field-sha", reference_report=reference)["kind"], "first")
                for mutation in (
                    lambda d: d.update(phase="neighbor"),
                    lambda d: d.update(q=0.0),
                    lambda d: d.update(stability_claim_allowed=True),
                    lambda d: d.update(response_grid="5N"),
                    lambda d: d["eigenpair"].update(shifted_rate=0.3),
                    lambda d: d["eigenpair"].update(physical_residual=1e-15, independent_check={"metric_residual": 1e-15}),
                    lambda d: d["false_claim_flags"].update(calibration_claim_allowed=True),
                    lambda d: d["eigenpair"].pop("independent_check"),
                    lambda d: d["warm_start"].update(sha256="wrong-warm"),
                ):
                    altered = json.loads(json.dumps(document)); mutation(altered)
                    sidecar.write_text(json.dumps(altered), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        module.validate_sidecar(sidecar, "first", output,
                                                input_hash="field-sha", reference_report=reference)

    def test_sidecar_validation_rejects_neighbor_orthogonality_at_boundary(self):
        row = {"eigenvalue_two_I_plus_J": [1.999999, 0.0], "shifted_rate": -1e-6,
               "projected_residual": 1e-12, "original_full_unprojected_residual": 1e-12,
               "d_weighted_orthogonality": 1e-10, "vector_norm": 1.0,
               "independent_check": {"physical_residual": 1e-12, "metric_residual": 1e-12}}
        document = module._sidecar("neighbor", "converged", "field-sha",
                                   {"file": "neighbor-423.npy", "sha256": "warm-sha"}, row, True)
        document["eigenpair"]["vector_sha256"] = "out-sha"
        with tempfile.TemporaryDirectory() as directory:
            sidecar = Path(directory) / "neighbor-459.json"; sidecar.write_text(json.dumps(document), encoding="utf-8")
            with mock.patch.object(module, "_validate_vector_file", return_value=np.array([1.0])), \
                 mock.patch.object(module, "sha256", return_value="out-sha"):
                with self.assertRaises(ValueError):
                    module.validate_sidecar(sidecar, "neighbor", Path(directory) / "neighbor-459.npy",
                                            input_hash="field-sha")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
