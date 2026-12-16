import unittest
from pathlib import Path
import sys
import hashlib
import tempfile
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import bressloff_branch_angular as study


class BranchAngularTests(unittest.TestCase):
    def test_allowed_orientations_and_nyquist_split(self):
        source = np.broadcast_to(((-1.) ** np.arange(48))[None, None, :], (3, 3, 48)).copy()
        for m in (48, 60, 72):
            result = study.axial_interpolate(source, m)
            self.assertEqual(result.shape, (3, 3, m))
            np.testing.assert_allclose(result[..., :].mean(axis=-1), 0., atol=1e-14)
            self.assertTrue(np.isfinite(result).all())
            if m == 48:
                np.testing.assert_allclose(result, source)

    def test_guarded_hexagon_parameters_depend_on_m(self):
        hs = [study.angular_hexagon(37, m) for m in (48, 60, 72)]
        self.assertEqual([h.m for h in hs], [48, 60, 72])
        self.assertGreater(max(abs(hs[i].c["critical_q"] - hs[0].c["critical_q"]) for i in (1, 2)), 1e-10)
        self.assertTrue(all(h.c["critical_mu"] > 0 for h in hs))

    def test_stock_agreement_for_supported_m(self):
        for m in (48, 72):
            result = study.stock_agreement(37, m)
            self.assertTrue(result["checked"])
            self.assertTrue(all(result["matches"].values()))

    def test_fixed_q_absolute_mu_convention(self):
        stock = study.angular_hexagon(45, 48)
        excess = 0.01032
        absolute_mu = stock.c["critical_mu"] * (1. + excess)
        fixed = study.angular_hexagon(45, 72, q_override=stock.c["critical_q"],
                                     critical_mu_override=absolute_mu / (1. + excess))
        self.assertAlmostEqual(fixed.c["critical_q"], stock.c["critical_q"], places=14)
        self.assertAlmostEqual(fixed.c["critical_mu"] * (1. + excess), absolute_mu, places=14)

    def test_branch_guards_require_nonzero_unequal_phase_distinct_triads(self):
        good = {"amplitude_magnitudes": [2., 1., 1.], "product_phase": 0.}
        switched = {"amplitude_magnitudes": [2., 1., 1.], "product_phase": -1.5}
        self.assertTrue(all(study.branch_guards(good, switched).values()))
        switched["product_phase"] = 0.
        self.assertFalse(study.branch_guards(good, switched)["switched_phase_gap"])

    def test_seed_validation_rejects_bad_shape(self):
        with self.assertRaises(FileNotFoundError):
            study.checked_seed(Path("missing.npy"), (37, 37, 48), "0" * 64)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corrupt.npy"
            np.save(path, np.zeros((37, 37, 48)), allow_pickle=False)
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            path.write_bytes(path.read_bytes() + b"corruption")
            with self.assertRaises(ValueError):
                study.checked_seed(path, (37, 37, 48), expected)

    def test_report_builder_keeps_fresh_and_verified_row_schema(self):
        h = study.angular_hexagon(37, 48)
        metrics = {"amplitudes_complex": [], "amplitude_magnitudes": [2., 1., 1.],
                   "product_phase": 0., "product_magnitude": 2.,
                   "residual_3n": 0., "residual_5n": 0.,
                   "independent_residual_3n": 0., "independent_residual_5n": 0., "rms": 0.}
        detail = {"positive": metrics, "switched": metrics,
                  "guards": study.branch_guards(metrics, {**metrics, "product_phase": -1.}),
                  "mu": h.c["critical_mu"] * 1.01030,
                  "distance": {"lower": 0., "upper": 1.}}
        rows = [study.varying_row(g, n, m, h, {}, {}, {**detail, "distance": {"lower": .4, "upper": .5}}, False)
                for g in study.GAINS for n in study.GRIDS for m in study.ORIENTATIONS]
        fresh = study.assemble_report(rows, {}, source="fresh independent replay")
        verified = study.assemble_report([{**row, "saved_output_verification": True} for row in rows], {})
        self.assertEqual(set(fresh["rows"][0]), set(verified["rows"][0]))
        self.assertEqual(set(fresh), set(verified))


if __name__ == "__main__":
    unittest.main()
