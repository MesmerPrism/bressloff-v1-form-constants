import bressloff_exchange
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "bressloff_roll_anchor.py"


class RollAnchorTest(unittest.TestCase):
    def test_report_is_deterministic_and_guarded(self):
        env = os.environ.copy()
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            env[key] = "1"
        with tempfile.TemporaryDirectory() as tmp:
            temp_root = Path(tmp)
            a, b = temp_root / "a.json", temp_root / "b.json"
            pauses = [temp_root / name / "PAUSE" for name in ("Figure38-123", "Figure38-124", "Figure38-125")]
            for path in (a, b):
                subprocess.run([sys.executable, str(SCRIPT), "--repo-tools", str(Path(bressloff_exchange.__file__).resolve().parent),
                                "--pause", str(pauses[0]), "--pause", str(pauses[1]),
                                "--pause", str(pauses[2]), "--out", str(path)],
                               cwd=Path.cwd(),
                               env=env, check=True, timeout=300)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            data = json.loads(a.read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertFalse(data["prediction_claim_allowed"])
        self.assertFalse(data["stability_claim_allowed"])
        self.assertEqual(data["reproducible_cli"].count("--pause "), 3)
        self.assertEqual([(x["n"], x["m"]) for x in data["cases"]], [(19, 48), (25, 48), (19, 96)])
        for case in data["cases"]:
            for name in ("broad_rate_signs", "tight_rate_signs", "narrow_rate_signs"):
                signs = case["brackets"][name]
                self.assertLess(signs[0] * signs[1], 0.0)
            self.assertLess(case["refined"]["x0_signed"], 0.0)
            self.assertGreater(case["refined"]["x0_abs"], 0.0)
            self.assertAlmostEqual(case["refined"]["x0_signed"], -case["refined"]["x0_abs"])
            self.assertAlmostEqual(case["delta_from_original"]["x0_signed"],
                                   -case["delta_from_original"]["x0_abs"], places=15)
            self.assertLess(abs(case["evidence"]["paired_rate_at_refined"]), 1e-10)
            self.assertLess(case["evidence"]["stationary_residual"], 1e-12)
            self.assertIn("tight_root_spread_xtol_le_1e-14", case["uncertainty_diagnostics"])
            self.assertLess(case["uncertainty_diagnostics"]["tight_root_spread_xtol_le_1e-14"], 1e-12)


if __name__ == "__main__":
    unittest.main()
