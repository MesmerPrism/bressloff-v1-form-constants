import unittest

import bressloff_bridge as b
import numpy as np


class BridgeTest(unittest.TestCase):
    def test_equal_and_perturbed_fields(self):
        ref = np.ones((9, 9, 24))
        self.assertEqual(b.errors(ref, ref)["relative_l2"], 0.)
        x = ref.copy()
        x[7, 3, 5] -= .1
        self.assertAlmostEqual(b.errors(ref, x)["max_abs"], .1)
        self.assertAlmostEqual(b.errors(ref, x)["relative_l2"], .1 / np.sqrt(ref.size))
        with self.assertRaises(ValueError):
            b.errors(ref, np.ravel(ref))
        with self.assertRaises(ValueError):
            b.errors(ref, ref * np.nan)

    def test_same_input_reproduces_earlier_run(self):
        c = b.em.setup("odd", 45)
        u = b.em.initial(c, [11])[0]
        v = b.integrate(c, u, .012, 400, 1.)
        self.assertAlmostEqual(b.rms(v), b.em.run(c, .012, [11], 400)[0]["rms"][-1], places=13)
        np.testing.assert_array_equal(u, b.em.initial(c, [11])[0])
