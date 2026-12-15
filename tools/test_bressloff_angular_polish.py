import json
import tempfile
import unittest
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bressloff_angular_polish as p


class AngularPolishTests(unittest.TestCase):
    def test_reject_mismatched_run(self):
        with tempfile.TemporaryDirectory() as d:
            data = {"status": "converged", "output_written": True,
                    "n": 279, "eigenpair": {}}
            (Path(d)/"polish-243.json").write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                p.assemble(d)

    def test_input_hash_is_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            field = Path(d) / "field.npy"; warm = Path(d) / "warm.npy"
            np.save(field, np.zeros((3, 3, 96))); np.save(warm, np.zeros((3, 3, 96)))
            with self.assertRaises(ValueError):
                p.run(field, warm, Path(d) / "out.npy", Path(d) / "out.json")

    def test_rate_denominator(self):
        path = Path(__file__).resolve().parents[1] / "reports/bressloff-angular-polish.json"
        result = json.loads(path.read_bytes())
        x, y = (result["runs"][str(n)]["rate"] for n in (243, 279))
        self.assertAlmostEqual(result["comparison"]["relative_to_N279_percent"], 100*abs((x-y)/y))
        self.assertFalse(result["comparison"]["passes_0_1_percent"])


if __name__ == "__main__":
    unittest.main()
