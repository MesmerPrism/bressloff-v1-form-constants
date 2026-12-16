import unittest

import numpy as np

import bressloff_exchange_mask as subject


class ExchangeMaskTests(unittest.TestCase):
    def test_failed_corrector_does_not_contribute_a_rate_comparison(self):
        row = {"status": "converged", "modes": [{"rate": 1.0}, {"rate": -1.0}],
               "field_amplitudes": [0.1, 0.05, 0.05]}
        failed = dict(row, status="correction_limit")
        self.assertIsNone(subject.make_report([row, failed], "test")["comparison"])

    def test_hexagonal_mask_is_closed_under_actual_exchange(self):
        mask = subject.reflection_invariant_mask(31)
        self.assertTrue(subject.mask_closed_under_exchange(mask))
        self.assertLess(mask.sum(), 31 * 31)

    def test_square_mask_has_corner_modes_and_is_not_closed(self):
        mask = subject.square_mask(31)
        self.assertGreater(mask.sum(), subject.reflection_invariant_mask(31).sum())
        self.assertFalse(subject.mask_closed_under_exchange(mask))

    def test_exchange_physical_matches_requested_index_map(self):
        field = np.arange(3 * 3 * 4.0).reshape(3, 3, 4)
        expected = np.empty_like(field)
        for i in range(3):
            for j in range(3):
                for k in range(4):
                    expected[i, j, k] = field[i, (-i - j) % 3, (-k) % 4]
        np.testing.assert_array_equal(subject.exchange_physical(field), expected)

    def test_inversion_even_is_the_projection_used_by_p(self):
        field = np.arange(5 * 5 * 2.0).reshape(5, 5, 2)
        even = subject.inversion_even(field)
        np.testing.assert_allclose(even, subject.inversion_even(even))
        self.assertLess(np.linalg.norm(even - field), np.linalg.norm(field))

    def test_projection_projects_output_and_is_idempotent(self):
        rng = np.random.default_rng(7)
        value = rng.normal(size=(5, 5, 2))
        projected = subject.project_field(value, subject.reflection_invariant_mask(5))
        np.testing.assert_allclose(
            subject.project_field(projected, subject.reflection_invariant_mask(5)), projected)
        self.assertLess(subject.inversion_defect(projected), 1.e-13)

    def test_newton_output_projection_is_not_the_unmasked_output(self):
        value = np.zeros((5, 5, 1))
        raw = value.copy()
        raw[0, 4, 0] = 1.
        mask = subject.reflection_invariant_mask(5)
        projected = subject.project_field(raw, mask)
        self.assertNotEqual(float(np.linalg.norm(raw - projected)), 0.)
        np.testing.assert_allclose(subject.projected_newton_output(raw, mask), projected)

    def test_independent_residual_projection_is_explicit(self):
        raw = np.ones((5, 5, 1))
        raw[0, 4, 0] = 3.
        mask = subject.reflection_invariant_mask(5)
        residual = subject.projected_residual(raw, mask)
        self.assertLess(np.linalg.norm(residual - raw), np.linalg.norm(raw))

    def test_exchange_commutator_uses_physical_r(self):
        class Identity:
            def __call__(self, vector):
                return vector
        field = np.arange(5 * 5 * 2.0).reshape(5, 5, 2)
        self.assertLess(subject.exchange_commutator(Identity(), field), 1.e-13)

    def test_report_contract_disallows_global_claims(self):
        report = subject.make_report([], "python tools/bressloff_exchange_mask.py")
        self.assertFalse(report["stability_claim_allowed"])
        self.assertFalse(report["global_symmetry_claim_allowed"])
        self.assertIn("square", report["limits"][0].lower())


if __name__ == "__main__":
    unittest.main()
