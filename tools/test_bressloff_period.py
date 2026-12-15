import unittest

import bressloff_period as study
import numpy as np


class PeriodTest(unittest.TestCase):
    def test_change_length_without_changing_gain(self):
        for kind in ("odd", "even"):
            s = study.stationary(kind, 12, 1.05)
            base = study.Sheet(kind, 12, 24, study.em.EPS)
            self.assertEqual(s.mu, base.mu)
            self.assertAlmostEqual(study.em.wave(s.c, 1, 0)[0]*1.05, base.c["critical_q"])
            self.assertLess(s.mu*s.axes[0][3]-1, study.em.EPS)
            state, history = s.solve()
            self.assertLess(history[-1], 5.e-13)
            self.assertGreater(abs(s.amplitudes(state)[0]), .05)
            self.assertGreater(np.linalg.norm(base.rhs(state)), 1.e-6)

    def test_same_bandlimited_noise(self):
        for factor in (.95, 1., 1.05):
            c, fine = [study.domain("odd", n, factor) for n in (9,13)]
            self.assertEqual(c["cells"], 3)
            z = [study.em.spectrum(study.em.initial(t,[11]),t) for t in (c,fine)]
            axes=np.arange(-13,14)
            np.testing.assert_allclose(z[0][:,axes][:,:,axes], z[1][:,axes][:,:,axes], atol=1e-18)

    def test_pair_direction_and_amplitudes(self):
        c = study.domain("even", 13, .95)
        cell = study.stationary("even", 16, .95).solve()[0]
        u = study.match.sample(cell, c, 2, np.array([-.31,.42]))
        metrics = study.observe(c, u, cell, cell, study.em.build(c))
        self.assertEqual(metrics["rotation_deg"], 240)
        self.assertLess(metrics["relative_l2"], 1.e-4)
        self.assertGreater(metrics["pair_share"], .94)
        self.assertLess(metrics["third_ratio"], 1.e-3)

    def test_reject_incompatible_conditions(self):
        with self.assertRaises(ValueError):
            study.stationary("odd", 12, 0.)
        with self.assertRaises(ValueError):
            study.domain("even", 10, 1.)
