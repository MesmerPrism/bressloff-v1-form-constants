"""Focused tests for the independent Bressloff continuous-spectrum benchmark."""

from __future__ import annotations

import unittest

import numpy as np

import bressloff_crosscheck as crosscheck
import bressloff_emergence as native


class BressloffCrosscheckTests(unittest.TestCase):
    def assert_matrix_close(self, left, right, tolerance=1.0e-12):
        difference = float(np.max(np.abs(np.asarray(left) - np.asarray(right))))
        self.assertLessEqual(difference, tolerance)

    def test_native_reference_is_symmetric_for_fixed_wavevector(self):
        for m in (16, 48):
            matrix = crosscheck.project_reference_matrix(m)
            self.assert_matrix_close(matrix, matrix.T, tolerance=1.0e-13)

    def test_independent_real_space_matrix_matches_native_m16(self):
        independent = crosscheck.independent_matrix(
            16,
            angular_order=96,
            line_order=64,
        )
        reference = crosscheck.project_reference_matrix(16)
        self.assert_matrix_close(independent, reference)

    def test_independent_real_space_matrix_matches_native_m48(self):
        independent = crosscheck.independent_matrix(
            48,
            angular_order=96,
            line_order=64,
        )
        reference = crosscheck.project_reference_matrix(48)
        self.assert_matrix_close(independent, reference)

    def test_leading_eigenvalue_and_onset_match_for_both_orientation_counts(self):
        for m in (16, 48):
            row = crosscheck.benchmark_row(m)
            self.assertLessEqual(row["matrix_max_abs_difference"], 1.0e-12)
            self.assertLessEqual(
                row["leading_eigenvalue_abs_difference"],
                1.0e-12,
            )
            self.assertAlmostEqual(
                1.0 / row["reference_onset_gain"],
                row["reference_leading_multiplier"],
                places=12,
            )
            self.assertAlmostEqual(
                1.0 / row["independent_onset_gain"],
                row["independent_leading_multiplier"],
                places=12,
            )
            self.assertAlmostEqual(
                row["reference_growth_at_gain_1"],
                row["reference_leading_multiplier"] - 1.0,
                places=14,
            )
            self.assertAlmostEqual(
                row["independent_growth_at_gain_1"],
                row["independent_leading_multiplier"] - 1.0,
                places=14,
            )

    def test_real_space_quadrature_converges(self):
        for m in (16, 48):
            result = crosscheck.convergence_check(m)
            self.assertLessEqual(
                result["coarse_to_fine_matrix_max_abs_change"],
                1.0e-10,
            )
            self.assertLessEqual(
                result["coarse_to_fine_leading_eigenvalue_abs_change"],
                1.0e-10,
            )

    def test_zero_wavevector_limit_removes_spatial_diagonal(self):
        local = np.asarray(native.local(16, "finite"), dtype=float)
        reference = crosscheck.project_reference_matrix(16, (0.0, 0.0))
        independent = crosscheck.independent_matrix(
            16,
            wavevector=(0.0, 0.0),
            angular_order=96,
            line_order=64,
        )
        self.assert_matrix_close(reference, local, tolerance=1.0e-13)
        self.assert_matrix_close(independent, local, tolerance=1.0e-13)

    def test_line_and_oblique(self):
        for m in (16,48):
            for vec in [(1.,0.),(.8,.6)]:
                ref = native.symbol("odd",m,*vec,"finite")
                self.assert_matrix_close(crosscheck.independent_matrix(m,vec,angular_order=1),ref)
                self.assert_matrix_close(crosscheck.independent_local(m),native.local(m,"finite"))

    def test_one_orientation_local_limit(self):
        local = np.asarray(native.local(1, "finite"), dtype=float)
        self.assertEqual(local.shape, (1, 1))
        self.assertAlmostEqual(float(local[0, 0]), 1.0, places=14)

    def test_project_reference_uses_the_requested_fixed_wavevector(self):
        first = crosscheck.project_reference_matrix(16, (1.0, 0.0))
        second = crosscheck.project_reference_matrix(16, (0.0, 1.0))
        self.assertGreater(float(abs(first-second).max()),1.e-4)
        self.assert_matrix_close(np.roll(first,(8,8),axis=(0,1)),second, tolerance=1.e-13)

    def test_report_contains_both_independent_checks(self):
        report = crosscheck.build_report()
        self.assertEqual(report["fixed_wavevector"], [1.0, 0.0])
        self.assertEqual(report["orientation_counts"], [16, 48])
        self.assertEqual([row["m"] for row in report["rows"]], [16, 48])
        self.assertTrue(report["limiting_cases"]["one_orientation_local_is_one"])
        self.assertTrue(
            report["limiting_cases"]["zero_wavevector_reference_local_only"]
        )
        self.assertTrue(
            report["limiting_cases"]["zero_wavevector_independent_local_only"]
        )


if __name__ == "__main__":
    unittest.main()
