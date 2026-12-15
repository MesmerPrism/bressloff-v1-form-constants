"""Extract numerical stability targets from the local 2001 vector PDF.

Usage from the project root: python tools/stability_targets.py
Requires PyMuPDF. The six paths below are indexed for one specific PDF layout.
The output stays in the ignored tree. No source pixels or curves enter reports.
"""
import json
from pathlib import Path

import fitz


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "private/papers/bressloff-2001-geometric-visual-hallucinations-euclidean-symmetry-striate-cortex.pdf"
OUTPUT = ROOT / "private/figure-targets/stability-v1.json"

# Page, x origin, x units per q, y origin, y units per ordinate, ordinate offset,
# vector paths, expected numbers of segments. PDF y increases downwards.
PANELS = {
    "fig16": (13, 101.9, 34.68, 168.88, 941.8, 0.9, [(23, 24), (21, 22)], [63, 63]),
    "fig17": (13, 353.85, 36.5, 188.58, 1241.0, 0.9, [(52, 53), (54, 55)], [53, 54]),
    "fig37": (24, 71.95, 37.278, 160.06, 346.15, 0., [(18, 19), (20, 21, 22)], [62, 94]),
    "fig39": (25, 92.56, 38.146, 131.38, 139.35, 0., [(14, 15), (16, 17, 18)], [60, 104]),
}


def extract(document):
    targets = {}
    for key, (page, x0, dx, y0, dy, offset, curves, counts) in PANELS.items():
        drawing = document[page - 1].get_drawings()
        targets[key] = []
        for indices, count in zip(curves, counts, strict=True):
            lines = [line for i in indices for line in drawing[i]["items"]]
            if len(lines) != count or any(line[0] != "l" for line in lines):
                raise ValueError(f"{key} vector paths changed. Check the source edition.")
            if any(a[2] != b[1] for a, b in zip(lines, lines[1:])):
                raise ValueError(f"{key} segmented path")
            points = [lines[0][1]] + [line[2] for line in lines]
            samples = [[round((x-x0)/dx, 6), round(offset+(y0-y)/dy, 7)] for x, y in points]
            if not (0 <= samples[0][0] < 0.11 and 4.9 < samples[-1][0] < 5.1
                    and all(a[0] < b[0] for a, b in zip(samples, samples[1:]))):
                raise ValueError(f"{key} axis registration failed")
            targets[key].append(samples)
    return targets


if __name__ == "__main__":
    with fitz.open(SOURCE) as pdf:
        targets = extract(pdf)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(targets, indent=2) + "\n", encoding="utf-8")
    print(f"Extracted {len(targets)} numeric panels to {OUTPUT.relative_to(ROOT)}")
