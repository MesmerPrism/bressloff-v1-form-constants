import unittest

import numpy as np

import bressloff_midpoint_even_path as subject
import bressloff_midpoint_bernstein as bernstein
import bressloff_midpoint_tube as tube


class EvenPathLoaderTests(unittest.TestCase):
    def test_common_interpolation_is_imported_from_release_tube(self):
        self.assertIs(subject.interpolate_coefficients, tube.interpolate_coefficients)
        self.assertIs(subject.eval_polynomial, tube.eval_polynomial)
        self.assertIs(subject.bind_segment, tube.bind_segment)

    def test_loader_keeps_five_node_contract_and_even_projection(self):
        fields = np.zeros((5, 3, 3, 1))
        fields[:, 0, 1, 0] = np.arange(5.0)
        coefficients = subject.interpolate_coefficients(fields)
        loaded = {"coefficients": coefficients}
        np.testing.assert_allclose(subject.field_at(loaded, -2.0), fields[0])
        self.assertEqual(subject.NODE_T.tolist(), [-2., -1., 0., 1., 2.])

    def test_gain_mapping_is_affine(self):
        path = {"gains": np.asarray([1., 2., 3., 4., 5.]), "gain_slope": 1.}
        self.assertEqual(subject.gain_at(path, -2.), 1.)
        self.assertEqual(subject.gain_at(path, 2.), 5.)

    def test_shift_contract_comes_from_parity_module(self):
        self.assertEqual(subject.parity.common_shift_from_phases(.3, .2), (.5, -.3))

    def test_refined_bound_uses_shared_bernstein_helper(self):
        self.assertIs(subject.interpolate_residual, bernstein.interpolate_residual)
        result = subject.interpolate_residual(lambda t: np.asarray([t * t]), 0.0)
        self.assertEqual(result["callback_calls"], 17)


if __name__ == "__main__":
    unittest.main()
