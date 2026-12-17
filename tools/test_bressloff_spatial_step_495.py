import importlib.util
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).with_name("bressloff_spatial_step_495.py")
spec = importlib.util.spec_from_file_location("bressloff_spatial_step_495", SCRIPT)
study = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(study)


class SpatialStep495PreparationTests(unittest.TestCase):
    def _mode_fixture(self, directory, mode="first"):
        vector_path = directory / f"{mode}-495.npy"
        vector = np.array([1.0, 0.0], dtype=np.float64)
        np.save(vector_path, vector)
        pair = {"vector_sha256": study.sha256(vector_path), "vector_norm": 1.0,
                "shifted_rate": -2.0e-6,
                "independent_check": {"physical_residual": 1e-12,
                                       "metric_residual": 2e-12}}
        if mode == "first":
            pair["eigen_residual"] = 3e-12
        else:
            pair.update(projected_residual=4e-12,
                        original_full_unprojected_residual=5e-12,
                        d_weighted_orthogonality=1e-12)
        document = {"format": "bressloff-spatial-modes-495-v1",
                    "aggregate_version": "bressloff-spatial-modes-495-aggregate-v1",
                    "mode_schema": "step124-first-neighbor-v1",
                    "model_family": "bressloff_orientation_hypercolumn",
                    "source_key": "bressloff-2001", "phase": mode, "kind": mode,
                    "false_claim_flags": {"calibration_claim_allowed": False,
                                           "stability_claim_allowed": False},
                    "status": "converged", "output_written": True,
                    "input": {"sha256": "field-hash", "shape": [495, 495, 96], "dtype": "float64"},
                    "warm_start": {"sha256": "warm-hash", "shape": [459, 459, 96], "source_n": 459},
                    "n": 495, "m": 96, "p": 1485, "q": study.Q, "mu": study.MU,
                    "bias": study.BIAS, "shift": list(study.SHIFT), "aperture_nodes": 4698,
                    "response_grid": "3N", "field_provenance_grid": "5N",
                    "target_residual": 1e-11, "eigenpair": pair}
        path = directory / f"{mode}-495.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return path, vector_path, document

    def test_step_contract_and_public_api(self):
        self.assertEqual((study.N, study.M, study.P), (495, 96, 1485))
        self.assertEqual(study.ORDER, 4698)
        self.assertEqual(study.MODES, ("first", "neighbor"))
        for name in ("input_for", "integrate", "assemble", "run"):
            self.assertTrue(callable(getattr(study, name)))

    def test_refinement_budget_record_does_not_duplicate_installed_field(self):
        item = {"n": 495, "vector_sha256": "v", "field": "Figure38-124/spatial_495/m96-495.npy"}
        record = study._refinement_record(item)
        self.assertNotIn("field", record)
        self.assertEqual(record["n"], 495)

    def test_transfer_source_stays_portable_relative_string(self):
        self.assertEqual(study._transfer_source(Path("Figure38-124/spatial_495/m96-495.npy")),
                         "Figure38-124/spatial_495/m96-495.npy")

    def test_retained_motion_keeps_first_and_neighbor(self):
        previous = {"changes": {"459-first": {"motion": {"shell_norm": 1.0}},
                                 "459-neighbor": {"motion": {"shell_norm": 2.0}}}}
        retained = study._retained_motion(previous)
        self.assertEqual(retained["first"]["shell_norm"], 1.0)
        self.assertEqual(retained["neighbor"]["shell_norm"], 2.0)

    def test_relative_threshold_uses_finer_rate_magnitude(self):
        result = study.compare_rates({"n": 459, "m": 96, "rate": -2.0, "residual": 1e-6, "radius": 1e-5},
                                     {"n": 495, "m": 96, "rate": -2.001, "residual": 1e-6, "radius": 1e-5})
        self.assertEqual(result["axis"], "space")
        self.assertAlmostEqual(result["sampled"]["relative"], 0.0004997501249375)
        self.assertEqual(result["integrated"]["classification"], "below")

    def test_straddling_interval_is_unresolved(self):
        result = study.compare_rates({"n": 459, "m": 96, "rate": -1.0, "residual": 0.0001, "radius": 0.0001},
                                     {"n": 495, "m": 96, "rate": -1.0008, "residual": 0.0001, "radius": 0.0004})
        self.assertEqual(result["integrated"]["classification"], "unresolved")

    def test_malformed_sidecar_hash_and_nonfinite_vector_are_rejected(self):
        vector = np.ones((2, 2), dtype=np.float64)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vector_path = root / "first.npy"
            np.save(vector_path, vector)
            document = {"status": "converged", "output_written": True,
                        "eigenpair": {"vector_sha256": "wrong", "vector_norm": 1.0,
                                      "eigen_residual": 1e-12}}
            sidecar = root / "first.json"
            sidecar.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(ValueError):
                study.validate_mode_sidecar(sidecar, "first", vector_path)
            np.save(vector_path, np.array([[np.nan, 0.0], [0.0, 0.0]]))
            with self.assertRaises(ValueError):
                study.validate_vector(vector_path, (2, 2), "first")

    def test_valid_first_and_neighbor_sidecars_match_mode_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first_sidecar, first_vector, first = self._mode_fixture(root, "first")
            neighbor_sidecar, neighbor_vector, neighbor = self._mode_fixture(root, "neighbor")
            neighbor["saved_mode"] = {"sha256": study.sha256(first_vector)}
            neighbor_sidecar.write_text(json.dumps(neighbor), encoding="utf-8")
            study.validate_mode_sidecar(first_sidecar, "first", first_vector,
                                        field_hash="field-hash")
            study.validate_mode_sidecar(neighbor_sidecar, "neighbor", neighbor_vector,
                                        field_hash="field-hash", first_hash=study.sha256(first_vector))
            study.validate_linkage(first, neighbor)

    def test_mode_sidecar_rejects_bad_norm_edges_and_false_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sidecar, vector, document = self._mode_fixture(root)
            for value in (0.0, 1.0 + 2e-10, True, float("nan")):
                document["eigenpair"]["vector_norm"] = value
                sidecar.write_text(json.dumps(document, allow_nan=True), encoding="utf-8")
                with self.assertRaises(ValueError):
                    study.validate_mode_sidecar(sidecar, "first", vector, field_hash="field-hash")

    def test_mode_sidecar_rejects_rate_shift_provenance_and_strict_residual_edges(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sidecar, vector, document = self._mode_fixture(root)
            mutations = (("eigenpair", "shifted_rate", float("nan")),
                         ("root", "shift", [0.0, 0.0]),
                         ("root", "input", {"sha256": "wrong", "shape": [495, 495, 96], "dtype": "float64"}),
                         ("eigenpair", "independent_check", {"physical_residual": 1e-11, "metric_residual": 2e-12}))
            for section, key, value in mutations:
                fresh = json.loads(json.dumps(document))
                if section == "root":
                    fresh[key] = value
                else:
                    fresh[section][key] = value
                sidecar.write_text(json.dumps(fresh, allow_nan=True), encoding="utf-8")
                with self.assertRaises(ValueError):
                    study.validate_mode_sidecar(sidecar, "first", vector, field_hash="field-hash")
            for flag in ("calibration_claim_allowed", "stability_claim_allowed"):
                fresh = json.loads(json.dumps(document))
                fresh["false_claim_flags"][flag] = True
                sidecar.write_text(json.dumps(fresh), encoding="utf-8")
                with self.assertRaises(ValueError):
                    study.validate_mode_sidecar(sidecar, "first", vector, field_hash="field-hash")
            for key in ("input", "eigenpair", "false_claim_flags"):
                fresh = json.loads(json.dumps(document))
                del fresh[key]
                sidecar.write_text(json.dumps(fresh), encoding="utf-8")
                with self.assertRaises(ValueError):
                    study.validate_mode_sidecar(sidecar, "first", vector, field_hash="field-hash")

    def test_mode_linkage_and_orthogonality_guards(self):
        first = {"eigenpair": {"vector_sha256": "first"}}
        neighbor = {"saved_mode": {"sha256": "stale"},
                    "eigenpair": {"d_weighted_orthogonality": 2e-10}}
        with self.assertRaises(ValueError):
            study.validate_linkage(first, neighbor)
        neighbor["saved_mode"]["sha256"] = "first"
        with self.assertRaises(ValueError):
            study.validate_linkage(first, neighbor)

    def test_sign_reversal_and_known_shell_use_centered_motion(self):
        x = np.zeros((3, 3, 1), dtype=np.float64)
        x[1, 1, 0] = 1.0
        y = np.zeros((5, 5, 1), dtype=np.float64)
        y[1:4, 1:4, 0] = -0.8 * x[:, :, 0]
        y[0, 0, 0] = 0.6
        result = study.motion(x, y)
        self.assertAlmostEqual(result["absolute_cosine"], 0.8)
        self.assertAlmostEqual(result["retained_change_norm"], 0.2)
        self.assertAlmostEqual(result["shell_norm"], 0.6)

    @unittest.skipUnless(os.environ.get("BRESSLOFF_CONTROL_ROOT") and
                         os.environ.get("BRESSLOFF_CONTROL_REPORTS"),
                         "set generated control paths for the real N459 control")
    def test_real_n459_control_verifies_arrays_and_previous_transfer(self):
        root = Path(os.environ["BRESSLOFF_CONTROL_ROOT"])
        reports = Path(os.environ["BRESSLOFF_CONTROL_REPORTS"])
        previous = study._verify_previous(root, reports)
        self.assertEqual(previous["rows"]["459-first"]["n"], 459)
        self.assertLess(abs(previous["rows"]["459-first"]["rate"]), 1e-5)
        self.assertLess(previous["rows"]["459-first"]["residual"], 1e-11)
        self.assertEqual(previous["rows"]["459-neighbor"]["transfer"]["n"], 459)

    @unittest.skipUnless(os.environ.get("BRESSLOFF_CONTROL_ROOT") and
                         os.environ.get("BRESSLOFF_CONTROL_REPORTS"),
                         "set generated control paths for the real N459 control")
    def test_real_control_is_sub_percent_and_transfer_tamper_fails(self):
        root = Path(os.environ["BRESSLOFF_CONTROL_ROOT"])
        reports = Path(os.environ["BRESSLOFF_CONTROL_REPORTS"])
        previous = study._verify_previous(root, reports)
        row = previous["rows"]["459-first"]
        old = previous["rows"]["423-first"]
        comparison = study.compare_rates(old, row)
        self.assertLessEqual(comparison["integrated"]["relative_interval"][1], 0.001)
        tampered = dict(row["transfer"], transferred_radius=row["transfer"]["transferred_radius"] + 1e-12)
        with self.assertRaises(ValueError):
            study.check_transfer_radius(tampered, n=459, m=96, order=4349)

    def test_n495_schedule_and_residual_limits(self):
        self.assertEqual(study.schedule_nodes(), 4698)
        self.assertTrue(study.residual_ok(1e-12, 1e-11))
        self.assertFalse(study.residual_ok(1.0001e-11, 1e-11))
        self.assertTrue(study.residual_ok(1e-12, 1e-10))

    def test_prepare_contract_has_no_production_report(self):
        contract = study.preparation_contract()
        self.assertEqual(contract["status"], "preparation_only")
        self.assertIsNone(contract["production_report"])


if __name__ == "__main__":
    unittest.main()
