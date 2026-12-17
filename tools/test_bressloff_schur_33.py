import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import bressloff_schur_33 as target


class Schur33Tests(unittest.TestCase):
    def test_operator_contract_accepts_shift_and_exposes_n27_fields(self):
        rng = np.random.default_rng(33)
        field = rng.normal(size=(5, 5, 4))
        op = target.N33FourierOperator(field, shift=(0.0, 0.0), allow_synthetic=True)
        self.assertEqual(op.shift, (0.0, 0.0))
        for name in ("S", "H", "high", "order", "basis", "upper", "lower"):
            self.assertTrue(hasattr(op, name))
        value = np.ones((25, 4))
        self.assertEqual(op.direct_H(value).shape, value.shape)

    def test_resume_reuses_contiguous_prefix_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "reconstruction.dat"
            field = root / "field.npy"
            np.save(field, np.ones((2, 2)), allow_pickle=False)
            mm = target.create_memmap(path, (6, 4))
            mm[:, 0] = np.arange(6.0)
            mm.flush()
            config = {"version": "schur-33-v1", "shape": [6, 4]}
            target.save_progress(path, field, 1, config)
            reopened, resume, meta = target.open_memmap(path, field, (6, 4), config)
            self.assertEqual(resume, 1)
            np.testing.assert_array_equal(reopened[:, 0], np.arange(6.0))
            del reopened, mm
            with path.open("r+b") as stream:
                stream.write(b"tamper")
            with self.assertRaises(ValueError):
                target.open_memmap(path, field, (6, 4), config)

    def test_small_full_diagnostics_keep_production_schema(self):
        schur = np.diag([0.0, 0.0, 0.2, 0.4])
        metric = np.eye(4)
        absolute = np.array([0.01, 0.02])
        bound = {"coercivity": 0.5, "norm_bound": 2.0}
        result = target.final_diagnostics(schur, metric, np.eye(4), absolute, bound, 1.0,
                                         slope_upper=1.7, ritz=(0.31, [0.0, 0.0, 0.31], 0.9, 3.0))
        for key in ("schur_eigenvalues", "generalized_H_vs_S_eigenvalues", "gram_trace",
                    "three_mode_ritz_values", "coupling_sigma_residual_uncertainty",
                    "conditional_full_minus_J_lower_bound_after_two"):
            self.assertIn(key, result)
        self.assertNotIn("gram_matrix", result)
        self.assertAlmostEqual(result["error_budget"]["action_error"], np.sqrt(0.0005) * 2.0 / 0.5)
        self.assertAlmostEqual(result["coupling_sigma_residual_uncertainty"], 0.08)
        self.assertEqual(result["generalized_decay_bounds"]["upper"], 0.31)

    def test_atomic_replace_retries_transient_windows_permission_error(self):
        calls = []
        original = target.os.replace
        def flaky(source, destination):
            calls.append(1)
            if len(calls) == 1:
                raise PermissionError("transient")
            return original(source, destination)
        target.os.replace = flaky
        try:
            with tempfile.TemporaryDirectory() as folder:
                source, destination = Path(folder) / "a", Path(folder) / "b"
                source.write_text("x")
                target.atomic_replace(source, destination, retries=2, delay=0.0)
                self.assertEqual(destination.read_text(), "x")
        finally:
            target.os.replace = original

    def test_fft_cg_timing_reports_only_solver_work(self):
        op = target.N33FourierOperator(np.ones((5, 5, 4)), allow_synthetic=True)
        result = target.cg_timing(op, columns=1, require_convergence=False)
        self.assertEqual(result["columns"], 1)
        self.assertGreaterEqual(result["wall_seconds"], 0.0)
        self.assertEqual(len(result["relative_residuals"]), 1)

    def test_stationary_guard_reports_both_response_grids(self):
        original = target.ac.rhs
        target.ac.rhs = lambda field, n, grid, *args: np.zeros((n, n, 96))
        try:
            rows = target.stationary_rows(np.zeros((33, 33, 96)))
        finally:
            target.ac.rhs = original
        self.assertEqual(set(rows), {"5", "7"})
        self.assertTrue(all(row["finite"] for row in rows.values()))

    def test_strict_residual_guard_rejects_nonfinite_and_boundary(self):
        with self.assertRaises(ArithmeticError):
            target.check_relative_residual(float("nan"), 1.0)
        with self.assertRaises(ArithmeticError):
            target.check_relative_residual(1e-11, 1.0)
        self.assertAlmostEqual(target.check_relative_residual(1e-12, 2.0), 5e-13)

    def test_report_builder_has_n27_row_shape_and_cli_path(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "corrected-n33-5n.npy"
            np.save(source, np.zeros((33, 33, 96)), allow_pickle=False)
            row = {"n": 33, "m": 96, "response_grid": 165,
                   "aperture_nodes": 297, "slope_range": [1.0, 2.0],
                   "high_reconstruction": {"gram_trace": 1.0}}
            report = target.build_report(source, row)
            self.assertEqual(report["format"], "bressloff-schur-33-v1")
            self.assertEqual(report["row"]["n"], 33)
            self.assertFalse(report["calibration_claim_allowed"])
            self.assertFalse(report["stability_claim_allowed"])
            self.assertIn("--out", report["reproducible_cli"])

    def test_first_four_controls_are_declared(self):
        np.testing.assert_allclose(
            target.FIRST_FOUR_PROJECTED_NORMS,
            [0.14089010212496683, 0.1466747723222474,
             0.08610236870216227, 0.09129358430886975])
        np.testing.assert_allclose(
            target.FIRST_FOUR_DIAGONALS,
            [0.12920128645000994, 0.1346777137485906,
             0.05957978474885971, 0.06375103152957012])

    def test_control_measurements_append_actual_values(self):
        norms, diagonals = [None] * 4, [None] * 4
        target.append_control_measurement(norms, diagonals, 0, 0.123, 0.456)
        target.append_control_measurement(norms, diagonals, 4, 9.0, 9.0)
        self.assertEqual(norms, [0.123, None, None, None])
        self.assertEqual(diagonals, [0.456, None, None, None])

    def test_streaming_reconstruction_matches_dense_synthetic(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "columns.dat"
            dense = np.arange(24.0).reshape(6, 4, order="F")
            target.create_stream_file(path, dense.shape)
            for column in range(dense.shape[1]):
                target.write_column(path, column, dense[:, column])
            proxy = target.StreamingReconstruction(path, dense.shape, block_columns=2)
            vectors = np.arange(12.0).reshape(4, 3)
            np.testing.assert_allclose(proxy @ vectors, dense @ vectors)
            np.testing.assert_allclose(proxy @ vectors[:, 0], dense @ vectors[:, 0])
            np.testing.assert_allclose(target.stream_gram(path, dense.shape, block_columns=2), dense.T @ dense)

    def test_production_order_solves_suffix_before_replay_prefix(self):
        self.assertEqual(target.production_column_order(3, 6), [3, 4, 5, 0, 1, 2])
        self.assertEqual(target.production_column_order(6, 6), [0, 1, 2, 3, 4, 5])

    def test_progress_count_stays_at_verified_prefix_through_suffix_and_replay(self):
        digests = ["d"] * 3
        self.assertEqual(target.global_progress_count(3, 4, digests), 5)
        digests.extend(["d", "d"])
        self.assertEqual(target.global_progress_count(3, 0, digests), 5)

    def test_stream_gram_invokes_runtime_guard_for_each_block(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "columns.dat"
            dense = np.arange(24.0).reshape(6, 4, order="F")
            target.create_stream_file(path, dense.shape)
            for column in range(dense.shape[1]):
                target.write_column(path, column, dense[:, column])
            calls = []
            target.stream_gram(path, dense.shape, block_columns=2,
                               guard=lambda: calls.append(1))
            self.assertGreaterEqual(len(calls), 2)

    def test_free_memory_has_non_windows_fallback(self):
        if not Path("/proc/meminfo").exists() and not hasattr(target.os, "sysconf"):
            self.skipTest("portable fallback sources are unavailable on this host")
        original = target.ctypes.windll
        try:
            target.ctypes.windll = None
            self.assertGreater(target.free_memory_bytes(), 0)
        finally:
            target.ctypes.windll = original

    def test_compact_columns_has_narrow_column_guard_but_strict_analysis_guard(self):
        self.assertEqual(target.guard_thresholds(compact_columns=True),
                         (int(1.75 * 1024**3), int(2.25 * 1024**3)))
        self.assertEqual(target.guard_thresholds(compact_columns=False),
                         (int(3.0 * 1024**3), int(3.75 * 1024**3)))

    def test_report_cli_documents_explicit_compact_columns_mode(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "corrected-n33-5n.npy"
            np.save(source, np.zeros((33, 33, 96)), allow_pickle=False)
            report = target.build_report(source, {"n": 33})
            self.assertIn("--compact-columns", report["reproducible_cli"])


if __name__ == "__main__":
    unittest.main()
