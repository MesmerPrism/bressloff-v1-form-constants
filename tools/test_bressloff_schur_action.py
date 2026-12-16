import unittest

import numpy as np

from bressloff_schur_action import (
    ActualFiniteBand,
    SchurComplement,
    assemble_dense_reference,
    exceptional_angular_basis,
    nonlinear_residual,
    stationary_components,
)
import bressloff_angular_correct as ac
from bressloff_angular_rate import BIAS, MU, Q


class SchurActionTests(unittest.TestCase):
    def test_zero_action_and_stationary_guard(self):
        from bressloff_schur_action import require_stationary
        op = SchurComplement(ActualFiniteBand(np.ones((3,3,48))*.1))
        value = np.zeros((3,3,2))
        np.testing.assert_array_equal(op.apply(value),value)
        self.assertEqual(op.last_iterations,0)
        self.assertEqual(op.last_residual,0)
        with self.assertRaises(ValueError):
            require_stationary(np.ones((15,15,96)))
        with self.assertRaises(ValueError):
            require_stationary(np.zeros((15,15,96)))

    def test_actual_wider_diagonal_and_exceptional_basis(self):
        basis = exceptional_angular_basis(96)
        self.assertEqual(basis.shape, (96, 2))
        np.testing.assert_allclose(basis.T @ basis, np.eye(2), atol=1e-13)
        op = ActualFiniteBand(np.zeros((3, 3, 96)))
        self.assertEqual(op.order,  schedule_nodes(op.n))
        self.assertEqual(op.diagonal.shape, (3, 3, 96))

    def test_stationary_correction_is_unshifted_and_5n_keeps_n_band(self):
        diagonal, local, order = stationary_components(3)
        expected, expected_local = ac.correction_operator(3, Q, MU, BIAS, order)
        np.testing.assert_allclose(diagonal, expected, atol=1e-13)
        np.testing.assert_allclose(local, expected_local, atol=1e-13)
        field = np.zeros((3, 3, 96))
        self.assertEqual(nonlinear_residual(field).shape, field.shape)
        self.assertEqual(nonlinear_residual(field, response_grid=15).shape, field.shape)

    def test_matrix_free_schur_matches_independent_dense_reference(self):
        rng = np.random.default_rng(38120)
        field = 0.02 * rng.normal(size=(3, 3, 96))
        op = ActualFiniteBand(field, shift=(0.007, -0.003))
        schur = SchurComplement(op, maxiter=300, rtol=1e-10)
        dense = assemble_dense_reference(op)
        value = rng.normal(size=(3, 3, 2)) + 1j * rng.normal(size=(3, 3, 2))
        np.testing.assert_allclose(schur.apply(value).ravel(), dense["schur"] @ value.ravel(),
                                   rtol=2e-7, atol=2e-8)
        self.assertLess(schur.last_residual, 2e-8)
        self.assertLess(dense["independent_matrix_free_slope_error"], 1e-10)
        self.assertLess(dense["independent_matrix_free_connectivity_error"], 1e-10)

    def test_curvature_sign_and_zero_shift_rebuild(self):
        field = np.zeros((3, 3, 96))
        op = ActualFiniteBand(field, shift=(0.0, 0.0))
        schur = SchurComplement(op, maxiter=100, rtol=1e-10)
        value = np.ones((3, 3, 2), complex)
        self.assertTrue(np.isfinite(schur.directional_form(value)))
        rebuilt = op.rebuild_shift((0.0, 0.0))
        np.testing.assert_allclose(op.diagonal, rebuilt.diagonal, atol=1e-14)
        dense = assemble_dense_reference(op)
        self.assertLess(dense["dense_hermitian_defect"], 1e-8)


def schedule_nodes(n):
    from bressloff_continuum import schedule
    return schedule(1.0036017573926368, n)["nodes"]


if __name__ == "__main__":
    unittest.main()
