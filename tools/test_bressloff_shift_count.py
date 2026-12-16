import unittest

import bressloff_shift_count as count


class ShiftCountTests(unittest.TestCase):
    def test_joint_count_uses_one_common_shift_and_strict_interior(self):
        counts = count.joint_count((1, 1), 2)
        self.assertEqual(set(counts), {20, 29})
        self.assertEqual(counts[20] + counts[29],
                         count.disk_count_at_shift(20, (1, 1), 2, strict=True)
                         + count.disk_count_at_shift(29, (1, 1), 2, strict=True))

    def test_dyadic_joint_bound_covers_exhaustive_small_grid(self):
        result = count.joint_branch_bound(max_depth=3)
        self.assertGreaterEqual(result["joint_upper"], result["witness_total"])
        self.assertEqual(result["witness_total"],
                         result["witness_counts"][20] + result["witness_counts"][29])
        for u in range(8):
            for v in range(8):
                direct = sum(count.disk_count_at_shift(r, (2*u+1, 2*v+1), 16,
                                                       strict=True)
                             for r in (20, 29))
                self.assertLessEqual(direct, result["joint_upper"])

    def test_independent_cover_at_model_wave_number(self):
        from bressloff_angular_rate import Q
        result = count.triangle_bound(*Q.as_integer_ratio())
        self.assertEqual(result["upper"],4480)
        self.assertEqual(result["strict_counts"],[1443,3037])
        self.assertEqual(result["witness_shift_over_denominator"],[19,109,128])
        with self.assertRaises(ValueError):
            count.triangle_bound(1,1)

    def test_exact_boundary_and_sign_convention(self):
        self.assertTrue(count._inside_cell(0, 0, 0, 1, 0, 1, 1, 20))
        self.assertEqual(count._q(1, 1), 1)
        self.assertEqual(count._q(1, -1), 3)

    def test_proof_guards(self):
        with self.assertRaises(ValueError):
            count.disk_count_at_shift(19, (0, 0), 4)
        with self.assertRaises(ValueError):
            count.disk_count_at_shift(20, (0, 0), 0)
        with self.assertRaises(ValueError):
            count.run(4, (48, 49))

    def test_small_exact_cover_improves_old_area_bound(self):
        report = count.joint_branch_bound(3)
        self.assertLess(report["joint_upper"], 4676)
        self.assertLessEqual(report["witness_total"], report["joint_upper"])

    def test_reproducible_rows_and_metadata(self):
        a = count.run(2, (48,))
        b = count.run(2, (48,))
        self.assertEqual(a["joint_proof"], b["joint_proof"])
        self.assertFalse(a["calibration_claim_allowed"])
        self.assertIn("coupled Schur", " ".join(a["limits"]))


if __name__ == "__main__":
    unittest.main()
