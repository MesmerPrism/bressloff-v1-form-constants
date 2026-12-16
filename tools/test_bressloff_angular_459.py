import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("bressloff_angular_459", ROOT / "tools" / "bressloff_angular_459.py")
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class Angular459PreparationTests(unittest.TestCase):
    def test_constants_and_report_contract(self):
        self.assertEqual((MODULE.N, MODULE.SOURCE_M, MODULE.M), (459, 96, 120))
        self.assertEqual((MODULE.P, MODULE.FINE_P), (3 * MODULE.N, 5 * MODULE.N))
        self.assertEqual(MODULE.EXPECTED_INPUT_SHA256,
                         "6dfe90ff6f97613deb3012dccc2f3e7c71f9770a9bc7082f0a1efa4d0de58e2a")
        self.assertEqual(MODULE.EXPECTED_APERTURE_NODES, 4349)
        contract = MODULE.preparation_contract()
        for key in ("output_sha256", "input_sha256", "n", "m", "p", "q", "mu", "bias",
                    "aperture_nodes", "fresh_map_validation", "fine_residual_diagnostic",
                    "stationary_solve_performed", "metadata", "false_claims"):
            self.assertIn(key, contract)
        self.assertFalse(contract["stationary_solve_performed"])
        self.assertIs(contract["stability_claim_allowed"], False)
        self.assertIs(contract["calibration_claim_allowed"], False)

    def test_bad_nyquist_split_is_rejected_even_if_pair_sum_is_correct(self):
        source = np.zeros((1, 1, 96))
        # A sine at the source Nyquist frequency disappears on that grid.
        refined = np.sin(2 * np.pi * 48 * np.arange(120) / 120)[None, None, :]
        self.assertLess(MODULE.axial_projection_error(source, refined)["max"], 1e-12)
        with self.assertRaises(ValueError):
            MODULE.checked_interpolation(source, refined)

    def test_real_nyquist_split_roundtrips_low_band(self):
        source = np.zeros((1, 1, 96), dtype=np.float64)
        phase = 2 * np.pi * np.arange(96) / 96
        source[0, 0, :] = np.cos(7 * phase) + .25 * np.cos(48 * phase)
        refined = MODULE.axial_interpolate(source, 120)
        self.assertEqual(refined.shape, (1, 1, 120))
        errors = MODULE.axial_projection_error(source, refined)
        self.assertLess(errors["max"], 1e-14)
        self.assertLess(errors["nyquist_half_max_error"], 1e-14)

    def test_history_count_is_nonzero_on_second_iteration(self):
        x = np.zeros((2, 2, 2), dtype=np.float64)
        d = np.ones_like(x)
        _, count, _ = MODULE.scaled_type2_candidate_streamed(x, d, [x, x + d], [d, d * .5])
        self.assertGreater(count, 0)

    def test_candidate_fallback_accepts_decreasing_damped_half_step(self):
        field = np.zeros((2, 2, 2), dtype=np.float64)
        delta = np.ones_like(field)
        proposal = np.full_like(field, 10.0)

        def evaluate(candidate):
            residual = candidate - 1.0
            return residual, np.zeros_like(candidate), MODULE.checked_metrics(residual)

        selected = MODULE.choose_decreasing_candidate(field, delta, proposal, 1.0, evaluate)
        self.assertEqual(selected[3], "half_step")
        self.assertLess(selected[2]["rms"], 1.0)

    def test_both_pause_paths_and_tolerance_bound(self):
        self.assertEqual(tuple(marker.as_posix() for marker in MODULE.DEFAULT_PAUSE_MARKERS),
                         ("Figure38-122/PAUSE", "Figure38-123/PAUSE"))
        with tempfile.TemporaryDirectory() as directory:
            for name in ("Figure38-122-PAUSE", "Figure38-123-PAUSE"):
                marker = Path(directory) / name
                marker.touch()
                with self.assertRaises(RuntimeError):
                    MODULE.check_pause(marker)
        with self.assertRaises(ValueError):
            MODULE.validate_bounds(75, 7200.0, 1.0001e-12)

    def test_checkpoint_is_atomic_and_source_linked(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            field = np.zeros((2, 2, 2), dtype=np.float64)
            path = MODULE.write_checkpoint(work, field, field, 1, [{"step": 1}], "abc")
            self.assertEqual(path.name, "checkpoint.npz")
            loaded = MODULE.load_checkpoint(path, "abc", 75, field.shape)
            self.assertEqual(loaded[2], 1)
            with self.assertRaises(ValueError):
                MODULE.load_checkpoint(path, "wrong", 75)

    def test_pause_check_is_non_mutating(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "PAUSE"
            marker.touch()
            with self.assertRaises(RuntimeError):
                MODULE.check_pause(marker)


if __name__ == "__main__":
    unittest.main()
