import unittest

import numpy as np

from bressloff_angular_rate import SHIFT
from bressloff_schur_spectrum import (FourierOperator, high_bound, physical_check,
                                      columns, periodize_even, translation_plane)


class SchurSpectrumTests(unittest.TestCase):
    def setUp(self):
        sample = np.random.default_rng(815).normal(size=(3,3,48))
        self.field = periodize_even(.3 * sample)

    def test_complex_physical_probe_checks_cached_5n_action(self):
        op = FourierOperator(self.field, SHIFT)
        self.assertLess(physical_check(op),1e-12)
        self.assertGreater(np.max(abs(op.diagonal - FourierOperator(
            self.field,(0.,0.)).diagonal)),1e-8)

    def test_reject_broken_inversion(self):
        self.field[1,2,1] += .2
        with self.assertRaises(ValueError):
            FourierOperator(self.field,SHIFT)

    def test_complete_reduction_against_dense_system(self):
        from scipy.linalg import null_space
        op = FourierOperator(self.field,SHIFT)
        eye = np.eye(self.field.size)
        h = np.column_stack([op.H(e.reshape(op.size,op.m)).ravel() for e in eye])
        p = np.kron(np.eye(op.size),op.basis)
        q = null_space(p.T)
        block = q.T @ h @ q
        self.assertLessEqual(high_bound(op)["coercivity"],np.linalg.eigvalsh(block)[0])
        b = q.T @ h @ p
        expected = p.T @ h @ p - b.T @ np.linalg.solve(block,b)
        matrix, data = columns(op)
        error = np.linalg.norm(matrix-expected,ord=2)
        self.assertLess(error, data["action_error"]+1e-13)
        self.assertLess(error, 1e-11)

    def test_shifted_translation_plane_is_orthonormal(self):
        op = FourierOperator(self.field,SHIFT)
        plane = translation_plane(op)
        np.testing.assert_allclose(plane.T@plane,np.eye(2),atol=1e-13)
        with self.assertRaises(ValueError):
            translation_plane(FourierOperator(np.zeros_like(self.field),SHIFT))
