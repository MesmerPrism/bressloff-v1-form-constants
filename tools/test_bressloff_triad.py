import copy
import unittest

import numpy as np
import bressloff_triad as study


class TriadTests(unittest.TestCase):
    def test_exact_convolution(self):
        coeff=study.polynomial()
        self.assertEqual(list(map(float,coeff)),[0.,-1.,-1.5,0.,.375])
        for b in (-.6,-.005,0.,.2,.9):
            self.assertAlmostEqual(study.integrate(b),np.polynomial.polynomial.polyval(b,coeff),places=13)

    def test_phase_plane(self):
        h=study.b.Hexagon("even",11,24)
        amps=np.array([.012,-.007,.014])
        for shift in ([1.,0.,-1.],[0.,1.,-1.],[1.,1.,1.]):
            delta=2*((amps*shift)@h.waves.imag).reshape(h.mode.shape)
            share=study.phase_share(h,amps,delta)
            if sum(shift)==0:
                self.assertLess(share,1.e-24)
            else:
                self.assertGreater(share,.1)
        with self.assertRaises(ValueError):
            study.phase_share(h,np.array([.012,0.,.014]),delta)

    def test_product_phase_arbitrary_and_translation_invariant(self):
        h=study.b.Hexagon("even",11,24)
        phase=np.array([.13,.37,-.2])
        for theta in (0.,.52,-1.3):
            a=np.exp(1j*(phase+theta*np.array([1.,2.,-3.])))
            field=2*(a@h.waves).real
            z=h.waves.conj()@field/field.size
            self.assertAlmostEqual(np.angle(z.prod()),.3,places=12)

    def test_phase_measurement(self):
        h=study.b.Hexagon("even",11,24)
        v,e=study.recover(h,"unequal",study.read("connection")["low"][27])
        row=study.measure(h,v,e)
        self.assertEqual(row["sign"],"negative")
        self.assertLess(row["finite_difference_residual"],1.e-9)
        self.assertLess(row["second_defect"],1.e-9)
        self.assertLess(row["second"],row["rate"])
        self.assertLess(row["translation_residual"],1.e-8)
        self.assertGreater(row["phase_share"],.99)

    def test_report(self):
        data=study.read("triad")
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertLess(data["overlap"]["finite_direct"],0.)
        self.assertLess(data["overlap"]["finite_total"],data["overlap"]["finite_direct"])
        rows=data["rows"]
        self.assertEqual(study.assemble(rows)["summary"],data["summary"])
        self.assertEqual(len(rows),21)
        self.assertEqual(len(data["summary"]["differences_25_minus_19"]),5)
        self.assertTrue(all(r["rate"]*r["cubic_phase_rate"]>0 for r in rows))
        self.assertTrue(all(r["sign"]=="positive" for r in rows if r["branch"]=="roll"))
        self.assertTrue(all(r["sign"]=="negative" for r in rows if r["branch"]!="roll"))
        for key,bad in [("phase_share",2.),("rate",0.),("p",22),("translation_residual",1.e-3),
                        ("finite_difference_residual",.1),("ratio",9.),("second",.1),
                        ("product",.2),("second_observed",.2),("excess",np.nan)]:
            invalid=copy.deepcopy(rows)
            invalid[0][key]=bad
            with self.assertRaises(ValueError):
                study.assemble(invalid)
        with self.assertRaises(ValueError):
            study.assemble(rows[:-1])
