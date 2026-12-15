import json
import unittest

import numpy as np
import bressloff_arc_mirror as mirror


class MirrorTests(unittest.TestCase):
    def test_reflection_is_an_involution(self):
        z = np.random.default_rng(16).normal(size=(17,17,24))
        np.testing.assert_array_equal(mirror.reflect(mirror.reflect(z)), z)
        v = mirror.reflect(z)
        self.assertAlmostEqual(mirror.b.relative(z,v), mirror.b.mirror_error(z))

    def test_reflection_interchanges_the_last_two_waves(self):
        h = mirror.st.cell(17)
        x,y,z = [a.reshape(h.mode.shape) for a in h.waves.real]
        np.testing.assert_allclose(mirror.reflect(x),x,atol=2.e-12)
        np.testing.assert_allclose(mirror.reflect(y),z,atol=2.e-12)

    def test_mirror_report(self):
        data = json.loads((mirror.b.ROOT/"reports/bressloff-arc-mirror.json").read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertEqual([a["n"] for a in data["rows"]],[85,99])
        for a in data["rows"]:
            self.assertGreater(a["initial_residual"],1.e-6)
            self.assertLess(a["field"]["residual"],5.e-13)
            for k in mirror.st.NAMES:
                self.assertGreater(a["separation"][k]["translation_lower_bound"],1.e-4)
        self.assertGreater(data["rows"][1]["vs_direct"]["translation_lower_bound"],1.e-4)
