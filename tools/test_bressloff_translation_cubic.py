import unittest
import numpy as np
from bressloff_angular_rate import MU

from bressloff_translation_cubic import (
    merge_intervals, geometric_intervals, cubic_tensor_norm,
    e2_tensor_norm, remainder_bounds, gaussian_derivative,
    ordered_cubic_term,
    _hd, annulus_lower_coefficient,
)


class CubicTranslationTests(unittest.TestCase):
    def test_gaussian_derivatives_match_centered_differences(self):
        x = np.array([-1.2, -0.3, 0.4, 1.1])
        h = 2.0e-4
        f = lambda z: np.exp(-0.5*z*z) - 0.2*np.exp(-4.5*z*z)
        third_fd = (f(x+2*h)-2*f(x+h)+2*f(x-h)-f(x-2*h))/(2*h**3)
        h4 = 2.0e-3
        fourth_fd = (f(x-2*h4)-4*f(x-h4)+6*f(x)-4*f(x+h4)+f(x+2*h4))/h4**4
        self.assertLess(np.max(np.abs(third_fd-gaussian_derivative(x, 3, 0.2))), 3e-5)
        self.assertLess(np.max(np.abs(fourth_fd-gaussian_derivative(x, 4, 0.2))), 2e-3)

    def test_tensor_norm_is_l2_of_operator_norms(self):
        t = np.zeros((2, 2, 2, 2, 2))
        t[0, 0, 0] = np.eye(2)
        t[1, 1, 1] = 2*np.eye(2)
        self.assertAlmostEqual(cubic_tensor_norm(t), np.sqrt(5.0))

    def test_remainders_are_the_requested_formulas(self):
        self.assertEqual(remainder_bounds(2, 3, 5, 7, 11, 13),
                         (4*(3*11*11/2 + 5*11/3 + 7*13*13/24) + 8*5*11*11/6,
                          4*(3*11/2 + 5*13/6)))

    def test_merge_only_contiguous_intervals(self):
        self.assertEqual(merge_intervals([(0, 1), (1, 2), (3, 4)]), [[0.0, 2.0], [3.0, 4.0]])

    def test_complement_uses_same_uniform_third_order_envelope_as_weighted_check(self):
        args = dict(a=.1, b=.2, a0_min=0., linear_norm=0., curvature_min=.01,
                    curvature_norm=.03, e0=1.e-16, e1=1.e-12, e2=.1,
                    l1=.08, l2=1., l3=14., l4=110., w=2., g=.25, tau=1.e-22)
        row = annulus_lower_coefficient(**args)
        self.assertAlmostEqual(row["complement_lower"], .25-.2*.08-.2**2/2-.2**3*14/6)
        args["g"] = .01
        failed = annulus_lower_coefficient(**args)
        self.assertIsNone(failed["normalized_lower_coefficient"])
        self.assertFalse(failed["positive"])

    def test_ordered_cubic_keeps_transposed_cross_term_and_contracts(self):
        basis = np.eye(2)
        wi = np.array([[0.7, 0.2], [0.2, -0.4]])
        h2 = np.array([[0.3, 0.8], [0.8, -0.1]])
        h3 = np.array([[0.2, -0.5], [-0.5, 0.6]])
        h1 = np.array([[0.4, 0.1], [0.1, 0.2]])
        got = ordered_cubic_term(basis, h3, h2, wi, h1)
        expected = h3/6 - (wi.T@h2 + h2.T@wi)/2 + wi.T@h1
        self.assertTrue(np.allclose(got, expected))
        self.assertGreater(np.linalg.norm(got), 1e-8)

    def test_off_axis_h3_centered_h2_and_vhvremainder(self):
        x = np.array([0.31, -0.77]); direction = np.array([np.cos(.37), np.sin(.37)])
        h = 1e-2
        scalar = float(x@direction)
        d2 = lambda z: gaussian_derivative(z, 2, .2)
        d3 = gaussian_derivative(scalar, 3, .2)
        fd = (d2(scalar+h)-d2(scalar-h))/(2*h)
        self.assertLess(abs(float(fd)-float(d3)), 2e-2)
        class Op:
            size=2; m=1
            S=lambda self,z: np.array([[1.1,.35],[-.2,.8]])@z
        op=Op(); z=np.array([[.7],[-.3]])
        apply=lambda d: (-MU*op.S(op.S(z)*d)).ravel()
        sandwich_fd=(apply(d2(scalar+h))-apply(d2(scalar-h)))/(2*h)
        sandwich_exact=_hd(op, np.array([[d3],[d3]]), z.ravel())
        self.assertLess(np.linalg.norm(sandwich_fd-sandwich_exact), 2e-2)
        u=np.array([1.1, -.4]); w=np.array([.3, .8]);
        h0=np.array([[1.2,.2],[.2,.9]]); h1=np.array([[.1,.4],[.4,-.2]])
        h2m=np.array([[.3,-.1],[-.1,.2]]); h3m=np.array([[.2,.05],[.05,-.3]])
        h4m=np.array([[.1,.02],[.02,.08]])
        def q(r):
            H=h0+r*h1+r*r*h2m/2+r**3*h3m/6+r**4*h4m/24
            v=u-r*w
            return float(v@H@v)
        r=1e-3; cubic=(q(r)-q(-r))/2
        trial=1e-3*(u@h1@u-2*w@h0@u)
        self.assertLess(abs(cubic-trial), 2e-6)


if __name__ == '__main__':
    unittest.main()
