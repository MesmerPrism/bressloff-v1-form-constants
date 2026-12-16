"""Tests for the N27 Schur reduction."""
import unittest
import json
from pathlib import Path
import tempfile
import numpy as np
import bressloff_schur_27 as target

from bressloff_schur_27 import expected_source, stationary_rows, third_eigenvalue


class Schur27Tests(unittest.TestCase):
    def test_third_eigenvalue_is_the_zero_based_third_value(self):
        self.assertAlmostEqual(third_eigenvalue([3.0, -1.0, 0.25, 4.0]), 3.0)

    def test_stationary_rows_report_both_required_grids(self):
        calls = []

        def fake_rhs(field, n, grid, *args):
            calls.append((n, grid))
            return np.array([grid / 1000.0, -grid / 2000.0])

        original = target.ac.rhs
        target.ac.rhs = fake_rhs
        try:
            rows = stationary_rows(np.zeros((27, 27, 96)))
        finally:
            target.ac.rhs = original
        self.assertEqual(set(rows), {"5", "7"})
        self.assertEqual([grid for _, grid in calls], [135, 189])
        self.assertTrue(rows["5"]["finite"])

    def test_stationary_gate_covers_both_grids(self):
        rows = {k: {"max": 8.3e-13, "rms": 2e-13, "finite": True} for k in ("5", "7")}
        target.check_stationary(rows)
        for key in ("5", "7"):
            with self.assertRaises(ValueError):
                target.check_stationary({**rows, key: dict(rows[key], max=2e-12)})

    def test_checkpoint_rejects_false_completed_column_count(self):
        with tempfile.TemporaryDirectory() as folder:
            field = Path(folder) / "field"
            field.write_bytes(b"test")
            path = Path(folder) / "checkpoint.dat"
            path.write_bytes(bytes(48))
            info = {"shape": [3, 2], "field_sha256": target.sha256(field),
                    "reconstruction_sha256": target.sha256(path), "columns": 3}
            path.with_suffix(".dat.json").write_text(json.dumps(info), encoding="utf-8")
            with self.assertRaises(ValueError):
                target._checkpoint(path, field, (3, 1), 3, 2)

    def test_both_pause_locations(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for version in (122, 123):
                marker = root / f"Figure38-{version}" / "PAUSE"
                marker.parent.mkdir(exist_ok=True)
                marker.touch()
                with self.assertRaises(RuntimeError):
                    target._pause_check(root / "Figure38-123" / "schur_27")
                marker.unlink()

    def test_expected_source_rejects_wrong_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "corrected-n27-5n.npy"
            source.write_bytes(b"not the study array")
            with self.assertRaisesRegex(ValueError, "source hash mismatch"):
                expected_source(source, "abc")


if __name__ == "__main__":
    unittest.main()
