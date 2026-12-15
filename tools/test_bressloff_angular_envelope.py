import json
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

import bressloff_angular_envelope as envelope
import bressloff_angular_correct as correct
import bressloff_angular_defect as defect


class AngularEnvelopeTests(unittest.TestCase):
    def test_independent_96_channel_normalization(self):
        self.assertIs(correct.physical_local, defect.physical_local)
        stored = defect.physical_local(96)
        independent, harmonics = envelope.independent_local()
        self.assertLessEqual(np.max(np.abs(stored - independent)), 1e-13)
        self.assertEqual(len(harmonics), 49)
        spectrum = np.fft.fft(stored[0])
        self.assertAlmostEqual(float(np.max(np.abs(spectrum))), 1.0, places=14)
        self.assertTrue(np.allclose(stored, stored.T, rtol=0, atol=1e-14))

    def test_masks_are_cyclic_and_have_64_ones(self):
        masks = [envelope.mask(start) for start in range(96)]
        self.assertTrue(all(np.sum(mask) == 64 for mask in masks))
        self.assertTrue(np.array_equal(masks[1], np.roll(masks[0], 1)))
        self.assertTrue(np.array_equal(masks[-1], np.roll(masks[0], -1)))

    def test_certificate_is_uniform_and_has_margin(self):
        local, _, _ = envelope.local_data()
        certificate = envelope.exact_mask_certificate(local)
        self.assertTrue(certificate["all_positive"])
        self.assertEqual(len(certificate["masks"]), 96)
        with self.assertRaises(envelope.CertificateFailure):
            envelope.exact_mask_certificate(
                local, bound_upper=envelope.BOUND_UPPER - Fraction(2, 1000000))
        best, rows = envelope.mask_envelope(local, 0.0018440173463753517)
        self.assertEqual(len(rows), 96)
        self.assertGreater(1 / envelope.prior.SLOPE_UPPER -
                           envelope.prior.MU_UPPER * envelope.BOUND_UPPER, 0)
        self.assertLess(best["lambda_max"], np.linalg.eigvalsh(local)[-1] + 0.0018441)

    def test_report_records_scope_and_comparison(self):
        path = Path(__file__).resolve().parents[1] / "reports" / "bressloff-angular-envelope.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertEqual(data["orientation_count"], 96)
        self.assertEqual(data["mask_width"], 64)
        self.assertEqual(len(data["uniform_mask_certificate"]["masks"]), 96)
        self.assertGreater(data["uniform_guaranteed_gamma_H"], 0)
        self.assertIn("comparison_48", data)
        self.assertIn("no low-block", data["translation_and_stability"])
        self.assertNotIn("fixed_shift_guaranteed_gamma_H", data)
        self.assertIn("scipy.integrate.quad", data["normalization_check"]["independent_source"])
        self.assertIn("representative_minimum_pivot", data["uniform_mask_certificate"])


if __name__ == "__main__":
    unittest.main()
