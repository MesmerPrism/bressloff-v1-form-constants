import hashlib
import sys
import unittest
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bressloff_midpoint_damping import (CASE_ORDER, DampingOperator, FIELD_HASHES,
                                        complete_report, load_case, run,
                                        validate_resume_prefix)


class DampingTests(unittest.TestCase):
    def test_synthetic_h_identity_and_adjoint_derivative(self):
        rng = np.random.default_rng(4)
        shape = (9, 9, 72)
        diagonal = rng.uniform(0.2, 1.3, size=np.prod(shape))
        slope = diagonal.reshape(shape)
        kernel = lambda value: (value + np.roll(value, 1, 0) + np.roll(value, -1, 0)) / 3
        padded = type("Padded", (), {
            "mu": 0.7,
            "h": type("Grid", (), {"n": 9, "m": 72})(),
            "lift": staticmethod(lambda value: value),
            "project": staticmethod(lambda value: value),
            "native": staticmethod(kernel),
        })()
        padded.derivative = lambda value, local_slope: 0.7 * kernel(local_slope * value) - value
        operator = DampingOperator(padded, slope, ())
        x = rng.normal(size=shape)
        y = rng.normal(size=shape)
        self.assertTrue(np.allclose(operator.H(x), -operator.S(operator.J(x))))
        self.assertAlmostEqual(float(np.vdot(operator.H(x), y)),
                               float(np.vdot(x, operator.H(y))), places=11)

    def test_actual_small_padded_m72_identity(self):
        from bressloff_branch_angular import angular_hexagon
        from bressloff_oversample import Padded, b
        h = angular_hexagon(5, 72)
        padded = Padded(h, 15, 0.01032)
        field = np.random.default_rng(5).normal(size=(5, 5, 72))
        _, slope = b.response(padded.lift(field), h.bias)
        operator = DampingOperator(padded, slope, ())
        x = np.random.default_rng(6).normal(size=field.shape)
        self.assertTrue(np.allclose(operator.H(x), -operator.S(operator.J(x)), atol=1e-12))

    def test_wrong_sha_guard(self):
        with self.assertRaises((FileNotFoundError, ValueError)):
            load_case("midpoint", Path(__file__))

    def test_resume_corruption_guard(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            report = Path(folder) / "report.json"
            report.write_text(json.dumps({
                "format": "bressloff-midpoint-damping-v2",
                "parameters": {"gain": 0.01032},
                "cases": [{"case": "switched", "input": {"sha256": FIELD_HASHES["switched"]}}],
            }))
            args = type("Args", (), {
                "pause": [], "case": None, "resume": "switched", "bounded_resume": False,
                "report": str(report),
                "branch_dir": ".", "midpoint": ".", "branch_tools": ".", "k": 5,
                "ncv": 36, "max_seconds": 280.0, "seed": 125,
            })()
            with self.assertRaises(ValueError):
                run(args)

    def test_bounded_resume_dispatch_guard(self):
        args = type("Args", (), {
            "pause": [], "case": None, "resume": "positive", "bounded_resume": True,
            "report": "missing.json", "branch_dir": ".", "midpoint": ".",
            "branch_tools": ".", "k": 5, "ncv": 36, "max_seconds": 280.0, "seed": 125,
        })()
        with self.assertRaises(ValueError):
            run(args)

    def test_release_parameters_match_replay_command(self):
        for key in ("seed", "k", "ncv", "max_seconds"):
            args = type("Args", (), dict(pause=[], case=None, resume=None,
                                         bounded_resume=False, report="missing.json",
                                         k=5, ncv=36, max_seconds=280.0, seed=125))()
            setattr(args, key, getattr(args, key) + 1)
            with self.assertRaisesRegex(ValueError, "release settings"):
                run(args)

    def test_malformed_data_guard(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.npy"
            np.save(path, np.zeros((3, 3, 3)))
            with self.assertRaises(ValueError):
                load_case("positive", path)

    def test_completion_clears_failure_and_preserves_rows(self):
        rows = [{"case": name, "input": {"sha256": FIELD_HASHES[name]}}
                for name in CASE_ORDER[:2]]
        report = {"status": "aborted_case_memory_guard", "cases": rows,
                  "failure": {"case": "midpoint"}}
        completed = complete_report(report)
        self.assertEqual([row["case"] for row in completed["cases"]], ["positive", "switched"])
        self.assertEqual(completed["status"], "completed")
        self.assertNotIn("failure", completed)
        self.assertIn("--branch-tools tools", completed["reproducible_cli"])
        self.assertIn("--report reports/bressloff-midpoint-damping.json", completed["reproducible_cli"])

    def test_prefix_preserves_settings_and_rejects_altered_order(self):
        import tempfile
        rows = [{"case": name, "input": {"sha256": FIELD_HASHES[name]},
                 "eigenpairs": [{"value": 0.0}] * 5} for name in CASE_ORDER[:2]]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prefix.json"
            path.write_text("{}")
            validate_resume_prefix({"cases": rows}, path, False)
            rows[1]["case"] = "midpoint"
            with self.assertRaises(ValueError):
                validate_resume_prefix({"cases": rows}, path, False)


if __name__ == "__main__":
    unittest.main()
