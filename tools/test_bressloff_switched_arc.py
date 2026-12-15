import unittest
import numpy as np

import bressloff_switched_arc as study


class SwitchedArcTests(unittest.TestCase):
    def test_guard_rejects_roll_like_amplitudes(self):
        h = type("H", (), {"waves": np.eye(3, dtype=complex)})()
        field = np.zeros((1, 1, 3))
        self.assertFalse(study.guard(h, field)["passed"])

    def test_guard_accepts_nonzero_phase_reference_coefficients(self):
        h = type("H", (), {"waves": np.eye(3, dtype=complex)})()
        field = np.array([[[1., 1., np.exp(-1j * 1.578)]]])
        self.assertTrue(study.guard(h, field)["passed"])

    def test_save_shape_is_explicit(self):
        self.assertEqual(study.MIN_MAGNITUDE, .05)
        self.assertEqual(study.PHASE_TOLERANCE, .35)

    def test_each_physical_check_can_reject_a_step(self):
        baseline = dict(residual_3n=1e-14, residual_5n=1e-11,
                        independent_residual_3n=1e-14, translation_gauge_residual=1e-15)
        self.assertTrue(study.physical_ok(baseline))
        for key in baseline:
            for value in (1.01e-10, float("nan")):
                self.assertFalse(study.physical_ok({**baseline, key:value}))

    def test_arc_source_has_bordered_corrector(self):
        self.assertTrue(hasattr(study, "bordered_arc_corrector"))
        self.assertNotIn("solve_path", study.__dict__)


if __name__ == "__main__":
    unittest.main()
