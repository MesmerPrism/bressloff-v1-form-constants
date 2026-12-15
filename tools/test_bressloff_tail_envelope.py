import json
from fractions import Fraction
import unittest
from pathlib import Path

import numpy as np

import bressloff_tail_envelope as tail


class TailEnvelopeTests(unittest.TestCase):
    def test_exact_wider_constants_and_radius(self):
        local, q, mu, slope = tail.local_data()
        info = tail.minimum_high_radius(tail.CUTOFF, *tail.SHIFT, q)
        self.assertAlmostEqual(info["global_integer_radius"], 86.90663615450477, places=12)
        self.assertEqual(mu, tail.WIDER_MU)
        self.assertEqual(slope, tail.WIDER_SLOPE_MAX)
        self.assertTrue(np.array_equal(local, local.T))
        self.assertTrue(tail.analytic_constant_checks(q)["tau_safety_margin"] > 0)
        with self.assertRaises(tail.CertificateFailure):
            tail.analytic_constant_checks(float(tail.Q_FLOOR) - 1e-6)

    def test_masks_are_cyclic_and_have_exactly_32_ones(self):
        masks = [tail.mask(start) for start in range(48)]
        self.assertTrue(all(np.sum(current) == 32 for current in masks))
        self.assertTrue(np.array_equal(masks[1], np.roll(masks[0], 1)))
        self.assertTrue(np.array_equal(masks[-1], np.roll(masks[0], -1)))

    def test_mask_bound_beats_scalar_tau_and_has_gap(self):
        local, _, mu, slope = tail.local_data()
        tau = 0.0018440173463753517
        best, rows = tail.mask_envelope(local, tau)
        scalar = np.linalg.eigvalsh(local)[-1] + tau
        gamma = 1.0 / slope - mu * best["lambda_max"]
        self.assertEqual(len(rows), 48)
        self.assertLess(best["lambda_max"], scalar)
        self.assertGreater(gamma, 0.003)

    def test_report_names_numerical_and_uniform_bounds_separately(self):
        data = json.loads((Path(__file__).resolve().parents[1] /
                           "reports" / "bressloff-tail-envelope.json").read_text())
        self.assertIn("fixed_shift_numerical_mask_eigenvalue", data)
        self.assertIn("uniform_certified_mask_bound", data)
        self.assertNotIn("certified_high_block_bound", data)
        self.assertEqual(data["uniform_certified_mask_bound"], data["uniform_mask_bound"])

    def test_uniform_integer_certificate_and_deliberate_failure(self):
        local, _, _, _ = tail.local_data()
        certificate = tail.exact_mask_certificate(local)
        self.assertTrue(certificate["all_positive"])
        self.assertEqual(len(certificate["masks"]), 48)
        with self.assertRaises(tail.CertificateFailure):
            tail.exact_mask_certificate(local, bound_upper=tail.BOUND_UPPER - 2 * Fraction(1, 1000000))

    def test_adaptive_witness_agrees_with_high_order_quadrature(self):
        local, q, _, _ = tail.local_data()
        radius = 86.90663615450477
        angle = 0.8586439754963793
        adaptive = tail.adaptive_ray_symbol(radius, angle)
        high = tail.ray_symbol(radius, angle, order=2048)
        adaptive_value = np.linalg.eigvalsh(local + np.diag(adaptive))[-1]
        high_value = np.linalg.eigvalsh(local + np.diag(high))[-1]
        self.assertLess(np.max(np.abs(adaptive - high)), 2e-10)
        self.assertLess(abs(adaptive_value - high_value), 2e-10)
        self.assertGreater(q, 1.0)


if __name__ == "__main__":
    unittest.main()
