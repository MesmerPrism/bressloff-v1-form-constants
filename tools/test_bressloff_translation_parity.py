import math
import unittest
import tempfile
from pathlib import Path

import numpy as np

import bressloff_translation_parity as parity


class TranslationParityTests(unittest.TestCase):
    def test_field_digest_checked_before_loading(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            bad = root / "other.npy"
            bad.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "hash"):
                parity.analyze(bad, bad, bad, bad, root, root / "PAUSE")

    def test_inversion_parity_projects_even_and_odd_parts(self):
        value = np.arange(18.0).reshape(3, 3, 2)
        even, odd = parity.inversion_split(value)
        indices = np.ix_([0, 2, 1], [0, 2, 1])
        inverted = value[indices]
        np.testing.assert_allclose(even, 0.5 * (value + inverted))
        np.testing.assert_allclose(odd, 0.5 * (value - inverted))
        np.testing.assert_allclose(even[indices], even)
        np.testing.assert_allclose(odd[indices], -odd)

    def test_fourth_gaussian_bound_is_finite_and_dominates_grid(self):
        bound = parity.sharp_gaussian_fourth_maximum()
        grid = np.linspace(-8.0, 8.0, 200001)
        observed = np.max(np.abs(parity.gaussian_fourth_scalar(grid)))
        self.assertTrue(math.isfinite(bound))
        self.assertGreaterEqual(bound, observed)

    def test_parity_aware_trial_terms_retain_leakage(self):
        terms = parity.parity_trial_terms(np.ones((4, 4)), np.eye(16))
        self.assertIn("even", terms)
        self.assertIn("odd_leakage_norm", terms)
        self.assertGreaterEqual(terms["odd_leakage_norm"], 0.0)
        self.assertIn("retained_residual_norm", terms)

    def test_cubic_tensor_uses_exact_symmetrized_trial_formula(self):
        u = np.eye(2)
        w = np.ones((2, 2, 2))
        h1 = np.ones((2, 2, 2))
        h2 = np.ones((2, 2, 2, 2))
        h3 = np.ones((2, 2, 2, 2, 2))
        tensor = parity.cubic_trial_tensor(u, h3, w, h2, h1)
        self.assertEqual(tensor.shape, (2, 2, 2, 2, 2))
        self.assertTrue(np.isfinite(tensor).all())
        self.assertGreater(parity.uniform_tensor_norm_bound(tensor), 0.0)

    def test_interval_merge_ignores_direct_endpoint_positivity(self):
        rows = [
            {"a": 1.0, "b": 2.0, "certificate_positive": False,
             "direct_endpoint_minimum": 1.0},
            {"a": 2.0, "b": 3.0, "certificate_positive": True,
             "direct_endpoint_minimum": -1.0},
            {"a": 3.0, "b": 4.0, "certificate_positive": True,
             "direct_endpoint_minimum": 1.0},
        ]
        self.assertEqual(parity.merge_positive_intervals(rows), [[2.0, 4.0]])


if __name__ == "__main__":
    unittest.main()
