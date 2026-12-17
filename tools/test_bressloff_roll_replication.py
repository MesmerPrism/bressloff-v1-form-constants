"""Cross-checks for the separate dense roll calculation in Paper I."""
import json
from pathlib import Path
import unittest

import numpy as np

from bressloff_roll_replication import Cell, audit, run

ROOT = Path(__file__).resolve().parents[1]


class RollReplication(unittest.TestCase):
    def test_onset_and_rotation(self):
        for name in ("finite", "wrapped", "scalar"):
            cell = Cell(name)
            self.assertAlmostEqual(np.linalg.eigvalsh(cell.transverse)[-1], 1., places=11)
            self.assertAlmostEqual(np.linalg.eigvalsh(cell.roll)[-1], 1., places=11)
            self.assertTrue(np.allclose(cell.transverse, cell.transverse.T.conj(), rtol=0, atol=1e-14))

    def test_paper_crossings_and_thresholds(self):
        paper = (ROOT/"manuscript/paper-I.tex").read_text(encoding="utf-8")
        exchange = json.loads((ROOT/"reports/bressloff-exchange.json").read_bytes())
        rows = [r for r in exchange["crossings"] if r["n"] == 33]
        self.assertEqual(len(rows), 3)
        for r in rows:
            scalar = r["kind"] == "bulk"
            case = "Scalar" if scalar else r["kernel"].title()+" contoured"
            direction = "larger, downward" if scalar else "smaller, upward"
            other = r["paired_rate" if scalar else "transverse_rate"]
            self.assertIn(f'{case} & ${r["excess"]:.10f}$ & {direction} & ${other:+.9f}$', paper)
        study = json.loads((ROOT/"reports/bressloff-aperture.json").read_bytes())
        row, = [r for r in study["rows"] if r["half_width_degrees"] == 60]
        mu = [row["parity_branches"][p]["selected_maximum"]["critical_mu"]
              for p in ("even", "odd")]
        self.assertIn(f"onset gains are ${mu[0]:.6f}$ and ${mu[1]:.6f}$", paper)

    def test_both_editions_and_scaling_table(self):
        paper = (ROOT/"manuscript/paper-I.tex").read_text(encoding="utf-8")
        geometry = json.loads((ROOT/"reports/bressloff-figure38.json").read_bytes())
        for edition in ("published", "manuscript"):
            d = geometry[edition]
            center = d["markers"]["gain_ratio"]
            lo, hi = d["intervals"]["gain_ratio"]
            self.assertLess(lo, center)
            self.assertLess(center, hi)
            self.assertLess(hi, 3.)
            self.assertIn(f"${center:.3f}$", paper)
            self.assertIn(f"${lo:.3f}$--${hi:.3f}$", paper)
        study = json.loads((ROOT/"reports/bressloff-scaling.json").read_bytes())
        fine = [r for r in study["rows"] if r["n"] == 33]
        self.assertEqual(len(fine), 15)
        for b in (.01, .005, .0025, .00125, .000625):
            values = [b]
            for case in (("even", "finite"), ("even", "wrapped"), ("bulk", "finite")):
                row, = [r for r in fine if (r["kind"], r["kernel"]) == case and r["bias"] == b]
                values.append(row["excess"]/(row["a"]*(row["eta"]/row["d"])**2))
            self.assertIn(f"{b:.6f} & "+" & ".join(f"{r:.4f}" for r in values[1:]), paper)

    def test_overlap_polynomial_by_quadrature(self):
        phi = np.pi*np.arange(64)/64
        for h in (-.11, 0., .09, .3):
            def square(t):
                return (np.cos(2*t) + h*np.cos(6*t))**2
            gap = np.mean(square(phi)*(2*square(phi-2*np.pi/3)-square(phi)))
            self.assertAlmostEqual(gap, -h-1.5*h*h+3*h**4/8, places=14)

    def test_signed_cubic_branch(self):
        for a, d, eta in [(1.5, -.03, .0006), (1., 1., .02)]:
            x = eta/d
            for y in (0., abs(x)/2, abs(x)):
                e = a*x*x + (2*a+d)*y*y
                z = np.array([x, y, y])
                rhs = e*z + eta*np.roll(z, 1)*np.roll(z, -1) - z*((a+d)*(z@z)-d*z*z)
                self.assertLess(np.max(np.abs(rhs)), 1e-17)
                if y:
                    self.assertEqual(np.sign(x*y*y), np.sign(d))
                    # Perturb the actual complex field and recover the phase-sum rate.
                    eps = 1e-6
                    perturbed = z*np.exp(1j*eps/3)
                    product = np.roll(perturbed, 1)*np.roll(perturbed, -1)
                    velocity = (e*perturbed + eta*product.conj()
                                - perturbed*((a+d)*np.vdot(perturbed, perturbed).real
                                             - d*abs(perturbed)**2))
                    rate = np.imag(velocity/perturbed).sum()/eps
                    self.assertAlmostEqual(rate, -eta*(y*y/x+2*x), places=13)
                    self.assertEqual(np.sign(rate), -np.sign(d))
            self.assertAlmostEqual(e/(a*x*x), 3+d/a)

    def test_real_brackets_and_rejection(self):
        rows = run()
        original = json.loads((ROOT/"reports/bressloff-scaling.json").read_bytes())
        result = audit(rows, original)
        self.assertEqual(len(result["rows"]), 15)
        self.assertFalse(result["stability_claim_allowed"])
        self.assertLess(result["max_relative_crossing_difference"], 2e-6)
        with self.assertRaises(ValueError):
            audit(rows[:-1], original)
        with self.assertRaises(ValueError):
            audit([rows[1], *rows[1:]], original)
        with self.assertRaises(ValueError):
            audit([dict(rows[0], left=rows[0]["right"]), *rows[1:]], original)
        with self.assertRaises(ValueError):
            audit([dict(rows[0], root=float("nan")), *rows[1:]], original)
        with self.assertRaises(ValueError):
            audit([dict(rows[0], other=0.), *rows[1:]], original)
