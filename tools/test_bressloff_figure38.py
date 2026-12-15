"""Figure 38 checks on synthetic examples and public aggregate metrics only."""
import unittest
import numpy as np
import bressloff_figure38 as f


class Diagram(unittest.TestCase):
    def test_invariant(self):
        for r in (.01,.2,1.,3.,100.):
            pred=f.landmarks(r)
            self.assertGreater(pred["gain_ratio"],3.)
            self.assertEqual(pred["amplitude_ratio"],1.)
            self.assertLess(pred["fold_amplitude"],.25)
            self.assertAlmostEqual(pred["fold_gain"],-r*r/(4*(3+2*r)))
        with self.assertRaises(ValueError):
            f.landmarks(-.1)

    def test_unused_heights(self):
        y=f.HEIGHTS
        x=f.cubic(y,1.3,1.5,2.)
        fit=f.compare(x,1.5)
        self.assertLess(fit["aligned"]["upper_rms"],1.e-12)
        self.assertGreater(fit["fixed"]["upper_rms"],.1)
        x[:, -1]+=1.
        other=f.compare(x,1.5)
        self.assertEqual(fit["aligned"]["p"],other["aligned"]["p"])
        self.assertGreater(other["aligned"]["upper_rms"],.2)

    def test_free_gap(self):
        x=f.cubic(f.HEIGHTS,1.3,-.25,2.)
        fit=f.free_gap(x)
        self.assertAlmostEqual(fit["free"]["d_over_a"],-.25)
        self.assertEqual(fit["nonnegative"]["d_over_a"],0.)
        self.assertGreater(fit["nonnegative"]["lower_rms"],fit["free"]["lower_rms"])
        self.assertAlmostEqual(f.free_gap(f.cubic(f.HEIGHTS,.5,.5,.2))["nonnegative"]["d_over_a"],.5)

    def test_full_field(self):
        h=f.Hexagon("bulk",17,24)
        for k in range(3):
            r=f.stationary(h,k,.002)
            self.assertLess(r["residual"],2.e-12)
            self.assertEqual(np.sign(r["excess"]),[1,-1,1][k])

    def test_mode_errors(self):
        h=f.Hexagon("even",11,24)
        for amplitudes,name in [([1,0,0],"roll"),([1,-1,-1],"hexagon"),([0,1,1],"two")]:
            u=(2*np.array(amplitudes)@h.waves.real).reshape(h.mode.shape)
            m=f.distance(h,u)
            self.assertLess(m["errors"][name],1.e-7)
            self.assertAlmostEqual(m["critical_share"],1.)

    def test_archived(self):
        d=f.read("figure38")
        self.assertFalse(d["calibration_claim_allowed"])
        j=d["published"]
        self.assertLess(j["intervals"]["gain_ratio"][1],3.)
        self.assertLess(j["intervals"]["amplitude_ratio"][1],1.)
        self.assertLess(d["edition_delta"],1.e-3)
        self.assertLess(d["sampling_delta"],1.e-5)
        self.assertLess(d["fit"]["free"]["d_over_a"],0.)
        self.assertEqual(d["fit"]["nonnegative"]["d_over_a"],0.)
        self.assertEqual(len(d["endpoints"]),3)
        for r in d["endpoints"]:
            self.assertLess(r["errors"]["two"],r["errors"]["hexagon"])
            self.assertLess(r["errors"]["hexagon"],r["errors"]["roll"])
        for c in d["controls"]:
            self.assertLess(c["max_residual"],2.e-12)
            self.assertLess(c["refinement"],2.e-5)
            self.assertEqual(c["roll_gains_stability"],c["kind"]=="bulk")
            self.assertEqual(c["roll_gains_stability"],c["d_over_a"]>0)
