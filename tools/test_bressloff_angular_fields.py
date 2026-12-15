from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from bressloff_angular_fields import assemble_pair, field_record, make_report, triangle_range


class AngularFieldsTests(unittest.TestCase):
    def test_atomic_save_preserves_previous_good_field(self):
        from bressloff_angular_correct import _save_field_atomic
        with TemporaryDirectory() as tmp:
            target = Path(tmp)/"checkpoint.npy"
            good = np.ones((3, 3, 96))
            _save_field_atomic(good, target)
            for invalid in (good*1j, good*np.nan):
                with self.assertRaises(ValueError):
                    _save_field_atomic(invalid, target)
            np.testing.assert_array_equal(np.load(target, allow_pickle=False), good)

    def test_triangle_range_is_archived_bound(self):
        bounds = triangle_range(Path(__file__).resolve().parents[1]/"reports/bressloff-angular-pair.json")
        self.assertTrue(0 < bounds["lower"] < bounds["upper"])

    def test_field_record_validates_shape_and_hash(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "m96-243.npy"
            np.save(target, np.zeros((3, 3, 96), dtype=np.float64), allow_pickle=False)
            result = {
                "q": 1.0, "mu": 1.0, "bias": .01, "aperture_nodes": 1,
                "actual_field_sha256": "actual", "upstream_source_sha256": "upstream",
                "solver": "alternative", "raw_steps": 4, "alternative_calls": 1,
                "nonlinear_calls": 2, "fresh_map_validation": {"max": 0.0},
                "mismatch_relative_to_interpolated": {"relative_l2": 1e-6},
            }
            record = field_record(3, result, target)
            self.assertEqual(record["field_dtype"], "float64")
            self.assertEqual(len(record["field_sha256"]), 64)
            with self.assertRaises(ValueError):
                field_record(243, result, target)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                assemble_pair(tmp, {}, [{"n": 243, "field_sha256": "wrong"}, {"n": 279}])

    def test_report_metadata_disallows_calibration_and_stability_claims(self):
        report = make_report("fields.zip", {"lower": 1e-4, "upper": 2e-4}, [])
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertFalse(report["stability_claim_allowed"])
        self.assertTrue(report["stationary_solve_performed"])
