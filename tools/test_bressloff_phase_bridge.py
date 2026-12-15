import unittest

import numpy as np

import bressloff_phase_bridge as study
from bressloff_oversample import Padded, b


class PhaseBridgeTests(unittest.TestCase):
    def test_product_is_translation_invariant_and_classified(self):
        waves = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
        amps = np.array([-.2, .4, .3])
        self.assertAlmostEqual(study.triad_product(amps), -.024)
        self.assertEqual(study.product_class(-.024), "negative")
        shifted = amps * np.exp(1j * (waves @ np.array([.7, -.2])))
        self.assertAlmostEqual(abs(study.triad_product(shifted)), .024)

    def test_phase_fix_removes_two_translation_coordinates(self):
        phases = np.array([.2, -.4, .7])
        fixed, residual = study.fix_translation(phases)
        self.assertLess(residual, 1.e-12)
        self.assertAlmostEqual(fixed[1], 0.)
        self.assertAlmostEqual(fixed[2], 0.)

    def test_dense_targets_cover_open_intervals_without_endpoints(self):
        targets = study.dense_ratios((.5, .679739, 1., 1.2), points=3)
        self.assertEqual(targets[0], .5)
        self.assertEqual(targets[-1], 1.2)
        self.assertTrue(all(a < b for a, b in zip(targets, targets[1:])))
        self.assertEqual(targets.count(.679739), 1)

    def test_report_rejects_unresolved_branch_as_exclusion(self):
        self.assertEqual(study.status_for_restart(False), "unresolved_restart")
        self.assertEqual(study.status_for_restart(True), "returned_to_phase_fixed_branch")
        self.assertEqual(study.classify_restart(True, 1.e-6), "local_return_modulo_translation")
        self.assertEqual(study.classify_restart(True, 2.e-4), "converged_separated_candidate_unverified")

    def test_translation_tangents_are_physical_and_independent(self):
        h = b.Hexagon("even", 19, 48)
        u = np.zeros(h.mode.shape)
        u[1, 0, 0] = 1.0
        tx, ty = study.translation_tangents(u)
        self.assertEqual(tx.shape, u.shape)
        self.assertEqual(ty.shape, u.shape)
        self.assertGreater(np.linalg.norm(tx), 0.0)
        self.assertGreater(np.linalg.norm(ty), 0.0)
        self.assertLess(abs(np.vdot(tx, ty)), np.linalg.norm(tx)*np.linalg.norm(ty))

    def test_physical_jacobian_matches_finite_difference_at_noneven_candidate(self):
        h = b.Hexagon("even", 19, 48)
        rng = np.random.default_rng(4)
        u = rng.normal(size=h.mode.shape) * 1.e-3
        a = Padded(h, 57, .01)
        _, slope = b.response(a.lift(u), h.bias)
        v = rng.normal(size=u.shape)
        eps = 2.e-6
        fd = (a.rhs(u + eps*v) - a.rhs(u - eps*v))/(2*eps)
        actual = study.physical_jacobian(a, u, slope, v)
        self.assertLess(np.linalg.norm(fd-actual)/np.linalg.norm(fd), 2.e-7)

    def test_bordered_step_solves_j_delta_minus_rhs_and_constraints(self):
        h = b.Hexagon("even", 19, 48)
        u = np.zeros(h.mode.shape)
        u[1, 0, 0] = 1.e-3
        a = Padded(h, 57, .01)
        _, slope = b.response(a.lift(u), h.bias)
        tx, ty = study.translation_tangents(u)
        rhs = a.rhs(u)
        delta, phase_residual, code = study.bordered_newton_step(a, u, slope, rhs, (tx, ty))
        self.assertEqual(code, 0)
        self.assertLess(phase_residual, 1.e-10)
        self.assertEqual(delta.shape, u.shape)

    def test_fourier_shift_round_trip_is_exact_to_working_precision(self):
        rng = np.random.default_rng(7)
        u = rng.normal(size=(19, 19, 48))
        shifted = study.fourier_shift(u, (0.37, -0.22))
        restored = study.fourier_shift(shifted, (-0.37, 0.22))
        self.assertLess(np.max(abs(restored-u)), 2.e-13)

    def test_complex_wave_coefficients_recover_manufactured_translation(self):
        h = b.Hexagon("even", 19, 48)
        rng = np.random.default_rng(12)
        u = rng.normal(size=h.mode.shape)
        shift = np.array([0.37, -0.22])
        translated = study.fourier_shift(u, shift)
        before = study.complex_amplitudes(h, u)
        after = study.complex_amplitudes(h, translated)
        observed = np.angle(after / before)
        expected = study.reciprocal_wave_vectors(h) @ shift
        self.assertTrue(np.allclose(observed, expected, atol=2.e-13))
        self.assertTrue(np.allclose(study.triad_product(after),
                                    study.triad_product(before), rtol=2.e-12, atol=2.e-15))

    def test_phase_shift_uses_true_reciprocal_indexing(self):
        h = b.Hexagon("even", 19, 48)
        vectors = study.reciprocal_wave_vectors(h)
        shift = study.phase_shift(vectors @ np.array([0.41, -0.19]), vectors)
        self.assertTrue(np.allclose(shift, -np.array([0.41, -0.19])))

    def test_assemble_rejects_missing_or_duplicate_ratio_rows(self):
        import json
        from pathlib import Path
        report = json.loads(Path("reports/bressloff-phase-bridge.json").read_text())
        with self.assertRaises(ValueError):
            study.assemble(report["rows"][:-1])
        duplicate = list(report["rows"])
        duplicate[-1] = dict(duplicate[-2])
        with self.assertRaises(ValueError):
            study.assemble(duplicate)

    def test_assemble_rejects_malformed_candidate_resolution(self):
        import copy
        import json
        from pathlib import Path
        report = json.loads(Path("reports/bressloff-phase-bridge.json").read_text())
        rows = copy.deepcopy(report["rows"])
        target = next(row for row in rows if abs(row["ratio_target"] - .675) < 1.e-12)
        target["candidate_resolution"][0]["critical_phases_after_rad"] = [0.0]
        with self.assertRaises(ValueError):
            study.assemble(rows)
