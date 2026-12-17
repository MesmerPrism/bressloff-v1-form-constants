"""Offline checks for Paper I's literature comparison and source package."""
import csv
import json
from pathlib import Path
import re
import unittest

from bressloff_release import sources

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "manuscript"


class PaperEvidence(unittest.TestCase):
    def test_regular_hexagon_regime(self):
        report = json.loads((ROOT / "reports/bressloff-exchange.json").read_bytes())
        text = (PAPER / "paper-I.tex").read_text(encoding="utf-8")
        beta = {}
        for c in report["coefficients"]:
            if c["m"] not in (1, 48):
                continue
            b = 0.01
            a = c["self_constant"] + b*b*c["self_bias_squared"]
            d = c["gap_constant"] + b*b*c["gap_bias_squared"]
            eta = b*c["eta_per_bias"]
            cross = 1 + d/a
            case = "scalar" if c["kind"] == "bulk" else c["kernel"]
            beta[case] = cross
            self.assertEqual(cross > 1, case == "scalar")
            roll = a*(eta/d)**2
            self.assertAlmostEqual(a*roll/eta**2, 1/(cross-1)**2, places=9)
            if cross > 1:
                amp = eta/d
                hexagon = (3*a+2*d)*amp**2 - eta*amp
                self.assertAlmostEqual(hexagon/roll, cross+2)
        self.assertIn(f'${beta["scalar"]:.4f}$ for the scalar control but '
                      f'${beta["finite"]:.4f}$ and ${beta["wrapped"]:.4f}$', text)

    def test_references(self):
        text = (PAPER / "paper-I.tex").read_text(encoding="utf-8")
        cited = {key for group in re.findall(r"\\cite(?:\[[^\]]+\])?\{([^}]+)\}", text)
                 for key in group.split(",")}
        bib = (PAPER / "paper-I.bib").read_text(encoding="utf-8")
        entries = re.findall(r"@article\{(\w+),(.*?)\n\}", bib, re.S)
        rows = [json.loads(line) for line in
                (PAPER / "citations/verified.jsonl").read_bytes().splitlines()]
        records = {r["bibkey"]: r for r in rows}
        self.assertEqual(len(records), len(rows))
        self.assertEqual(set(records), cited)
        self.assertEqual(len(entries), len(cited))
        self.assertEqual({key for key, _ in entries}, cited)
        for key, entry in entries:
            doi = re.search(r"doi\s*=\s*\{([^}]+)\}", entry).group(1)
            self.assertEqual(records[key]["url"], "https://doi.org/" + doi)
            self.assertEqual(records[key]["verification_status"], "verified_online")

    def test_review_in_sources(self):
        files = set(sources())
        for name in ("journal-options.md", "citations/README.md",
                     "citations/verified.jsonl", "citations/screen.csv"):
            self.assertIn("manuscript/" + name, files)
        with (PAPER / "citations/screen.csv").open(encoding="utf-8", newline="") as src:
            rows = list(csv.DictReader(src))
        self.assertEqual([int(r["id"]) for r in rows], list(range(len(rows))))
        self.assertEqual(len(rows), 520)
        self.assertEqual(sum(r["match"] != "other" for r in rows), 79)
        self.assertEqual(sum(int(r["abstract_available"]) for r in rows), 271)
        self.assertEqual(len({r["doi"] for r in rows if r["doi"]}), 423)
