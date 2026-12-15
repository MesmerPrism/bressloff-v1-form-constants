import json
import sys
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bressloff_phase_plot as plot


class PhasePlotTests(unittest.TestCase):
    def test_report_rows_are_used_without_cross_grid_interpolation(self):
        data = plot.load_rows()
        self.assertEqual(len(data["n25"]), 23)
        self.assertEqual(len(data["fixed"]), 4)
        self.assertEqual(len(data["turn_rows"]["25"]), 13)
        self.assertEqual(len(data["turn_rows"]["31"]), 13)
        self.assertTrue(all(row["excess"] > 0 for row in data["n25"]))
        self.assertTrue(all(row["excess"] > 0 for row in data["fixed"]))
        self.assertEqual(data["fixed"][0]["n"], 31)

    def test_svg_is_deterministic_and_well_formed(self):
        data = plot.load_rows()
        first = plot.build_svg(data)
        second = plot.build_svg(data)
        self.assertEqual(first, second)
        self.assertIn('calibration_claim_allowed":false', first)
        self.assertNotIn("<script", first.lower())
        self.assertNotIn("href=", first)
        self.assertNotIn("xlink:href", first)
        root = ElementTree.fromstring(first)
        self.assertEqual(root.tag, "{http://www.w3.org/2000/svg}svg")
        self.assertIn("Points only", first)
        self.assertIn("mrad", first)
        for label in ("-3", "-2", "-1", "0", "0.1%", "1%", "10%"):
            self.assertIn(">" + label + "</text>", first)
        self.assertEqual((plot.ROOT / "docs/BRESSLOFF_PHASE_PLOT.svg").read_text(encoding="utf-8"), first)

    def test_cli_writes_exactly_the_generated_svg(self):
        data = plot.load_rows()
        expected = plot.build_svg(data)
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "phase.svg"
            import subprocess

            subprocess.run([sys.executable, str(Path(plot.__file__)), "--out", str(output)], check=True)
            self.assertEqual(output.read_text(encoding="utf-8"), expected)


if __name__ == "__main__":
    unittest.main()
