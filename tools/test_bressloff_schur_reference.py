import unittest

import numpy as np

from bressloff_schur_reference import reference


class SchurReferenceTests(unittest.TestCase):
    def test_explicit_interpolation_is_identity_on_zero_field(self):
        result = reference(np.zeros((3, 3, 48)), (0.0, 0.0))
        np.testing.assert_allclose(result.slope, np.eye(3 * 3 * 48), atol=2e-12)
        np.testing.assert_allclose(result.hessian, np.eye(3 * 3 * 48) - result.mu * result.connectivity,
                                   atol=2e-12)

    def test_dense_schur_has_expected_shape_and_is_hermitian(self):
        grid = np.arange(3 * 3 * 48, dtype=float).reshape(3, 3, 48)
        field = 0.03 * np.sin(grid / 17.0) + 0.01 * np.cos(grid / 11.0)
        result = reference(field, (0.007, -0.003))
        self.assertEqual(result.schur.shape, (18, 18))
        zero = reference(field, (0.0, 0.0))
        defect = np.linalg.norm(zero.schur - zero.schur.T.conj()) / np.linalg.norm(zero.schur)
        self.assertLess(defect, 2e-12)
        self.assertEqual(result.complement.shape[1], 3 * 3 * 48 - 18)

    def test_m96_reference_replays_streamed_jacobian(self):
        grid = np.arange(3 * 3 * 96, dtype=float).reshape(3, 3, 96)
        field = 0.025 * np.sin(grid / 19.0) + 0.008 * np.cos(grid / 7.0)
        result = reference(field, (0.0, 0.0))
        self.assertLess(result.stream_j_error, 2e-11)

    def test_zero_shift_inertia_partitions_full_operator(self):
        field = 0.02 * np.sin(np.arange(3 * 3 * 48).reshape(3, 3, 48) / 13.0)
        result = reference(field, (0.0, 0.0))
        self.assertEqual(result.inertia["full"]["positive"] + result.inertia["full"]["negative"] +
                         result.inertia["full"]["near_zero"], 432)
        self.assertEqual(result.inertia["full"]["positive"],
                         result.inertia["high"]["positive"] + result.inertia["schur"]["positive"])

    def test_reference_rejects_non_n3_or_nonfinite_inputs(self):
        with self.assertRaises(ValueError):
            reference(np.zeros((5, 5, 48)))
        field = np.zeros((3, 3, 48))
        field[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            reference(field)

    def test_active_schur_crosscheck_is_tight_for_both_m(self):
        for m in (48, 96):
            grid = np.arange(9*m, dtype=float).reshape(3, 3, m)
            field = 0.02 * np.sin(grid / 13.0) + 0.005 * np.cos(grid / 9.0)
            for shift in ((0.0, 0.0), (0.007, -0.003)):
                result = reference(field, shift)
                self.assertLess(result.action_crosscheck_relative, 3e-8)
                for block in (result.hessian, result.schur):
                    self.assertLess(np.linalg.norm(block-block.T.conj())/np.linalg.norm(block),2e-12)
                self.assertIsNotNone(result.inertia)
                for sign in ("positive","negative","near_zero"):
                    self.assertEqual(result.inertia["full"][sign],
                                     result.inertia["high"][sign] + result.inertia["schur"][sign])


if __name__ == "__main__":
    unittest.main()
