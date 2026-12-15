import unittest

from bressloff_relaxation import amplitudes, compare
import bressloff_emergence as em
import numpy as np


class RelaxationTest(unittest.TestCase):
    def test_equal_waves_with_phase(self):
        for kind in ("odd", "even"):
            c = em.setup(kind, 120, cells=3)
            x, y = np.indices((c["n"], c["n"]))
            u = sum(2*.07*np.sqrt(c["m"])*v*np.cos((2*np.pi*(i*x+j*y)/c["n"]+.73)[...,None])
                    for i, j, v, _ in list(em.star(c))[:2])
            np.testing.assert_allclose(amplitudes(c, u), [.07,.07,0], atol=1e-13)

    def test_reference_mismatch_rejected(self):
        c = em.setup("bulk", 90, cells=3)
        with self.assertRaises(ValueError):
            compare(c, em.initial(c,[11])[0], {"field":{}, "trace":[{"star_share":0.}]})
