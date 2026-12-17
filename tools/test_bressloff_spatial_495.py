import hashlib
import importlib.util
import inspect
import json
import sys
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).with_name("bressloff_spatial_495.py")
SPEC = importlib.util.spec_from_file_location("bressloff_spatial_495", MODULE_PATH)
field = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(field)

try:
    import bressloff_spatial_423 as imported_core
    REPO_ROOT = Path(imported_core.__file__).resolve().parents[1]
except ImportError:
    REPO_ROOT = Path(__file__).resolve().parents[1]


class Spatial495Tests(unittest.TestCase):
    def test_path_mode_uses_large_chunk_and_c_order_storage(self):
        self.assertEqual(field.PATH_CHUNK_ROWS, 8192)
        with tempfile.TemporaryDirectory() as directory:
            history = field.DiskHistory(Path(directory) / "history")
            x = np.asfortranarray(np.arange(18, dtype=np.float64).reshape(3, 3, 2))
            d = np.asfortranarray(x + 1)
            history.append(x, d)
            self.assertTrue(np.load(history.x_paths[0], allow_pickle=False).flags.c_contiguous)
            self.assertTrue(np.load(history.d_paths[0], allow_pickle=False).flags.c_contiguous)
            history.cleanup()

    def test_no_correction_exit_does_not_delete_unbound_arrays(self):
        source = inspect.getsource(field.solve)
        self.assertIn("if delta is not None", source)

    def test_validation_operator_is_built_once_and_portable(self):
        source = inspect.getsource(field.validate_output)
        self.assertEqual(source.count("correction_operator("), 1)
        self.assertNotIn("recover124", inspect.getsource(field.validate_output))

    def test_reproducible_cli_includes_low_memory(self):
        source = inspect.getsource(field.solve)
        self.assertIn("--low-memory", source)

    def test_solve_supports_explicit_report_output_without_fixed_publish(self):
        signature = inspect.signature(field.solve)
        self.assertIn("out", signature.parameters)
        source = inspect.getsource(field.solve)
        self.assertIn("if out is not None", source)

    def test_explicit_report_output_is_exclusive_and_preserves_different_data(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "report.json"
            first = {"value": 1}
            second = {"value": 2}
            field.write_success_report(first, target)
            with self.assertRaises(FileExistsError):
                field.write_success_report(second, target)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), first)

    def test_timeout_budget_is_bounded_to_95_minutes(self):
        self.assertEqual(field.DEFAULT_TIMEOUT_SECONDS, 95 * 60)

    def test_memory_wait_is_bounded_and_defaults_to_no_wait(self):
        self.assertEqual(field.DEFAULT_MEMORY_WAIT_SECONDS, 0)
        self.assertEqual(field.MAX_MEMORY_WAIT_SECONDS, 240)
        with mock.patch.object(field, "_memory_available", return_value=2 * 1024**3):
            self.assertFalse(field.wait_for_memory(0, [], started=time.monotonic()))

    def test_memory_wait_recovers_with_mocked_memory_and_checks_markers(self):
        readings = iter([2 * 1024**3, 4 * 1024**3])
        with mock.patch.object(field, "_memory_available", side_effect=lambda: next(readings)):
            with mock.patch.object(field.time, "sleep") as sleeping:
                self.assertTrue(field.wait_for_memory(5, [], started=time.monotonic()))
        sleeping.assert_not_called()

    def test_memory_wait_honors_pause_125(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "PAUSE"
            marker.touch()
            with self.assertRaises(RuntimeError):
                field.wait_for_memory(5, [marker], started=time.monotonic())

    def test_memory_wait_honors_timeout(self):
        with mock.patch.object(field, "_memory_available", return_value=2 * 1024**3):
            with mock.patch.object(field.time, "monotonic", side_effect=[0, 1000]):
                self.assertFalse(field.wait_for_memory(5, [], started=0, timeout_seconds=10))

    def test_constants_and_config_hash_are_fixed(self):
        self.assertEqual((field.N, field.M), (495, 96))
        self.assertEqual(field.CONFIG["aperture_nodes"], 4698)
        expected = hashlib.sha256(
            json.dumps(field.CONFIG, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.assertEqual(field.CONFIG_SHA256, expected)

    def test_checkpoint_roundtrip_requires_scalar_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.npz"
            x = np.zeros((2, 2, 1), dtype=np.float64)
            np.savez(path, field=x, residual=x, iteration=np.array(2),
                     rows=np.array(json.dumps([{"iteration": 1}, {"iteration": 2}])),
                     input_sha256=np.array("input"), config_sha256=np.array(field.CONFIG_SHA256))
            with np.load(path, allow_pickle=False) as saved:
                for key in ("input_sha256", "config_sha256", "iteration", "rows"):
                    self.assertEqual(saved[key].ndim, 0)
            calls, rows = field.load_checkpoint_metadata(path, "input", field.CONFIG_SHA256, 100)
            self.assertEqual(calls, 2)
            self.assertEqual(len(rows), 2)
            with self.assertRaises(ValueError):
                field.load_checkpoint(path, "other", field.CONFIG_SHA256, 100)
            with self.assertRaises(ValueError):
                field.load_checkpoint(path, "input", "other", 100)

    def test_atomic_replace_retries_transient_permission_error(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "target.txt"
            temporary = Path(directory) / "temporary.txt"
            temporary.write_text("ok", encoding="utf-8")
            real_replace = field.os.replace
            attempts = {"count": 0}

            def flaky_replace(source, destination):
                attempts["count"] += 1
                if attempts["count"] < 3:
                    raise PermissionError("transient")
                return real_replace(source, destination)

            with mock.patch.object(field.os, "replace", side_effect=flaky_replace):
                field.replace_with_retry(temporary, target, retries=4, delay=0)
            self.assertEqual(target.read_text(encoding="utf-8"), "ok")
            self.assertEqual(attempts["count"], 3)

    def test_pause_sentinels_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "PAUSE"
            marker.touch()
            with self.assertRaises(RuntimeError):
                field.check_pause([marker])

    def test_small_fixture_rejects_wrong_shape_without_solving(self):
        with self.assertRaises(ValueError):
                field.validate_field(np.zeros((3, 3, 2), dtype=np.float64))

    def test_ctypes_memory_fallback_works_without_psutil(self):
        with mock.patch.dict(sys.modules, {"psutil": None}):
            available = field._memory_available()
        self.assertTrue(available is None or isinstance(available, int))

    def test_chunked_type2_matches_verified_candidate_for_histories_zero_to_six(self):
        core = field.load_core(REPO_ROOT)
        rng = np.random.default_rng(495)
        x = rng.normal(size=(3, 3, 2))
        d = rng.normal(size=x.shape)
        for history_count in range(7):
            history_x = [rng.normal(size=x.shape) for _ in range(history_count + 1)]
            history_d = [rng.normal(size=x.shape) for _ in range(history_count + 1)]
            expected = core.ac.scaled_type2_candidate(x, d, history_x, history_d, memory=6)
            actual = field.scaled_type2_candidate_chunked(
                x, d, history_x, history_d, memory=6, chunk_rows=2)
            np.testing.assert_allclose(actual[0], expected[0], rtol=1e-12, atol=1e-12)
            self.assertEqual(actual[1], expected[1])
            self.assertAlmostEqual(actual[2], expected[2], places=22)

    def test_disk_history_nineteen_appends_preserve_unique_monotone_paths_and_candidates(self):
        core = field.load_core(REPO_ROOT)
        rng = np.random.default_rng(124)
        with tempfile.TemporaryDirectory() as directory:
            history = field.DiskHistory(Path(directory) / "fresh-history")
            for index in range(19):
                x = rng.normal(size=(3, 3, 2))
                d = rng.normal(size=x.shape)
                history.append(x, d)
                history.trim(keep=7)
                actual = field.scaled_type2_candidate_chunked(
                    x, d, history.x_paths, history.d_paths, memory=6, chunk_rows=2)
                stored_x = [np.load(path, allow_pickle=False) for path in history.x_paths]
                stored_d = [np.load(path, allow_pickle=False) for path in history.d_paths]
                expected = core.ac.scaled_type2_candidate(
                    x, d, stored_x, stored_d, memory=6)
                np.testing.assert_allclose(actual[0], expected[0], rtol=1e-12, atol=1e-12)
                self.assertEqual(actual[1], expected[1])
            self.assertEqual(len(history.x_paths), 7)
            self.assertEqual(len(set(history.x_paths)), 7)
            self.assertEqual(len(set(history.d_paths)), 7)
            self.assertEqual([p.name for p in history.x_paths], [f"x-{i:03d}.npy" for i in range(12, 19)])
            history.cleanup()

    def test_disk_history_refuses_preexisting_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preexisting"
            path.mkdir()
            with self.assertRaises(FileExistsError):
                field.DiskHistory(path)
            self.assertTrue(path.exists())

    def test_validate_only_missing_output_does_not_solve(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                field.validate_output(REPO_ROOT, Path(directory) / "input.npy", Path(directory))

    def test_report_shape_is_complete(self):
        required = {
            "stationary_solve_performed", "rows", "schedule", "tolerance",
            "inversion_validation", "relative_l2_to_n459", "warm_interpolation_drift",
            "fresh_map_validation", "fine_residual_diagnostic",
        }
        self.assertTrue(required.issubset(field.REPORT_KEYS))


if __name__ == "__main__":
    unittest.main()
