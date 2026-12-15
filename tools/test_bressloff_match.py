import unittest

import bressloff_emergence as em
import bressloff_match as match
import numpy as np


class MatchTests(unittest.TestCase):
    def test_all_pairs_phase_and_sign(self):
        # Build target waves directly in their physical angular basis.
        for kind in ("odd", "even"):
            c = em.setup(kind, 120, cells=3)
            axes = list(em.star(c))
            x, y = 2*np.pi*np.indices((27, 27))/27
            ref = match.Sheet(kind, 20, 24, em.EPS)
            for turn in range(3):
                u = np.zeros((27, 27, 24))
                for d, phase in enumerate((.27, np.pi)):
                    i, j, v, _ = axes[(turn+d) % 3]
                    u += 2*ref.radius*np.sqrt(24)*np.cos(i*x+j*y+phase)[..., None]*v
                rotation, phases = match.align(c, u)
                self.assertEqual(turn, rotation)
                fitted = match.sample(ref.start, c, rotation, phases)
                np.testing.assert_allclose(fitted, u, atol=2e-14)

    def test_sampling_preserves_higher_harmonics(self):
        c = em.setup("odd", 120, cells=3)
        x, y = 2*np.pi*np.indices((20, 20))/20
        wave = np.cos(7*x-2*y)[..., None]*np.ones(24)
        i, j = 2*np.pi*np.indices((27, 27))/9
        result = match.sample(wave, c, 1, [.15, .41])
        expected = np.cos(7*(j+.15)-2*(-i-j+.41))
        np.testing.assert_allclose(result[..., 0], expected, atol=5e-14)

    def test_full_field_distance_counts_gain_and_nonperiodic_perturbation(self):
        base = np.ones((27, 27, 24))
        defect = np.zeros_like(base)
        defect[:9] = 1.
        defect[9:18] = -1.
        u = 2*base + defect
        stats = match.distance(u, base)
        self.assertAlmostEqual(stats["relative_l2"], np.sqrt(5/14))
        self.assertAlmostEqual(stats["gain"], 2.)
        self.assertAlmostEqual(stats["off_cell_l2"], np.sqrt(1/7))
        self.assertAlmostEqual(stats["gain_adjusted_l2"], np.sqrt(1/7))

    def test_reject_absent_signal(self):
        with self.assertRaises(ValueError):
            match.align(em.setup("even", 120, cells=3), np.zeros((27, 27, 24)))

    def test_rhs_agrees_with_midpoint_limit_on_odd_grid(self):
        c = em.setup("even", 120, cells=3)
        kernel = em.build(c)
        mu = c["critical_mu"]*(1 + em.EPS)
        u = em.initial(c, [11])
        dt = 1.e-6
        step_rate = np.linalg.norm(em.step(u, kernel, mu, dt, 0.)-u)/dt/np.linalg.norm(u)
        self.assertAlmostEqual(match.residual(u[0], kernel, mu), step_rate, delta=1.e-6)


if __name__ == "__main__":
    unittest.main()
