import unittest
from pathlib import Path
import sys
import tempfile
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import bressloff_aligned_midpoint as study


class AlignmentTests(unittest.TestCase):
    def test_tracked_grid_and_resolved_alignment(self):
        source = Path(study.__file__).resolve().parents[1] / "reports" / "bressloff-branch-zero.json"
        if not source.exists():
            source = Path("reports/bressloff-branch-zero.json")
        import json
        data = json.loads(source.read_text(encoding="utf-8"))
        row = study.reference_row(data)
        self.assertAlmostEqual(row["orbit_gap"]["upper"], .42816650047305, places=12)
        data["grid"]["orientations"] = 48
        with self.assertRaises(ValueError):
            study.reference_row(data)

    def test_alignment_independent_fourier_correction(self):
        field = np.random.default_rng(38).normal(size=(9, 9, 2))
        aligned = study.shift(field, (1.e-5, -2.e-5))
        check = study.check_translation(field, aligned)
        self.assertLess(check["refined_relative_gap"], 1.e-12)
        self.assertGreater(min(check["hessian_eigenvalues"]), 0)
        self.assertLess(check["final_gradient_norm"], 1.e-12)

    def test_shift_round_trip(self):
        rng = np.random.default_rng(125)
        field = rng.normal(size=(5, 5, 2))
        shifted = study.shift(field, (0.37, -0.21))
        self.assertTrue(np.allclose(study.shift(shifted, (-0.37, 0.21)), field, atol=1e-12))

    def test_pause_is_strict(self):
        with self.assertRaises(RuntimeError):
            study.pause([Path(__file__)])

    def test_reference_is_numeric(self):
        self.assertAlmostEqual(study.REFERENCE_GAP, 0.42816650046, places=11)

    def test_stale_or_corrupt_field_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "corrupt.npy"
            np.save(path, np.zeros((3, 3, 3), dtype=np.float64), allow_pickle=False)
            with self.assertRaises(ValueError):
                study.load_field(path)

    def test_object_array_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "object.npy"
            np.save(path, np.array([{"not": "a field"}], dtype=object), allow_pickle=True)
            with self.assertRaises(ValueError):
                study.load_field(path)

    def test_wrong_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "field.npy"
            np.save(path, np.zeros((study.N, study.N, study.M), dtype=np.float64), allow_pickle=False)
            with self.assertRaises(ValueError):
                study.verify_digest(path, "0" * 64)

    def test_direct_gap_bracket_guard(self):
        bounds = {"lower": 0.4, "upper": 0.5}
        self.assertTrue(study.bracket_contains(0.45, bounds))
        self.assertFalse(study.bracket_contains(0.51, bounds))

    def test_fraction_seed_weighting(self):
        positive = np.ones((2, 2, 1))
        switched = np.full((2, 2, 1), 3.0)
        self.assertTrue(np.allclose(study.seed_mix(positive, switched, 0.25), 1.5))
        self.assertTrue(np.allclose(study.seed_mix(positive, switched, 0.75), 2.5))


if __name__ == "__main__":
    unittest.main()
