"""Create the deterministic Figure 38 phase and phase-turn SVG.

Stdlib only. The plot uses measured report rows as points and adds no fitted
curve or cross-grid interpolation.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
ACCEPTED = {"converged", "converged_relaxed", "converged_near"}


def load_rows(root: Path = ROOT) -> dict:
    endpoint = json.loads((root / "reports" / "bressloff-odd-endpoint.json").read_text())
    turn = json.loads((root / "reports" / "bressloff-phase-turn.json").read_text())
    n25 = [row for row in endpoint["rows_n25"] if row.get("status") in ACCEPTED]
    fixed = [row for row in endpoint["dealiased_fixed_steps"] if row.get("status") in ACCEPTED]
    turn_rows = {
        grid: [row for row in turn["rows"][grid] if row.get("status") in ACCEPTED]
        for grid in ("25", "31")
    }
    if not n25 or not fixed or not all(turn_rows.values()):
        raise ValueError("required accepted report rows are missing")
    return {"endpoint": endpoint, "turn": turn, "n25": n25, "fixed": fixed, "turn_rows": turn_rows}


def fmt(value: float, digits: int = 3) -> str:
    if abs(value) < 0.5 * 10 ** (-digits):
        value = 0.0
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def scale_log(value: float, lo: float, hi: float, left: float, width: float) -> float:
    return left + (math.log10(value) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * width


def scale_linear(value: float, lo: float, hi: float, top: float, height: float) -> float:
    return top + (hi - value) / (hi - lo) * height


def text(x: float, y: float, value: str, size: int = 14, anchor: str = "start", weight: str = "400", fill: str = "#17212b") -> str:
    return f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}px" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}">{esc(value)}</text>'


def line(x1: float, y1: float, x2: float, y2: float, stroke: str, width: float = 1.0, dash: str = "") -> str:
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" stroke-width="{width}"{extra}/>'


def circle(x: float, y: float, radius: float, fill: str, stroke: str = "#ffffff") -> str:
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'


def diamond(x: float, y: float, radius: float, fill: str) -> str:
    points = f"{x:.2f},{y-radius:.2f} {x+radius:.2f},{y:.2f} {x:.2f},{y+radius:.2f} {x-radius:.2f},{y:.2f}"
    return f'<polygon points="{points}" fill="{fill}" stroke="#ffffff" stroke-width="1.5"/>'


def panel_frame(parts: list[str], left: float, top: float, width: float, height: float, y_ticks: Iterable[float], y_lo: float, y_hi: float, y_label: str, x_label: str, x_ticks: Iterable[float], log_x: bool = False) -> None:
    axis = "#334155"
    grid = "#d8e0e8"
    for tick in y_ticks:
        y = scale_linear(tick, y_lo, y_hi, top, height)
        parts.append(line(left, y, left + width, y, grid, 1))
        parts.append(text(left - 12, y + 5, fmt(tick, 2), 12, "end", fill="#334155"))
    for tick in x_ticks:
        x = scale_log(tick, x_ticks[0], x_ticks[-1], left, width) if log_x else left + (tick - x_ticks[0]) / (x_ticks[-1] - x_ticks[0]) * width
        parts.append(line(x, top, x, top + height, grid, 1))
        label = f"{tick*100:g}%" if log_x else fmt(tick, 2)
        parts.append(text(x, top + height + 24, label, 12, "middle", fill="#334155"))
    parts.append(line(left, top + height, left + width, top + height, axis, 1.4))
    parts.append(line(left, top, left, top + height, axis, 1.4))
    parts.append(text(left + width / 2, top + height + 52, x_label, 14, "middle", "600"))
    parts.append(f'<text x="{left - 57:.2f}" y="{top + height / 2:.2f}" font-size="14px" text-anchor="middle" font-weight="600" fill="#17212b" transform="rotate(-90 {left - 57:.2f} {top + height / 2:.2f})">{esc(y_label)}</text>')


def build_svg(data: dict) -> str:
    width, height = 1180, 760
    left, right = 105, 66
    panel_w, panel_h = width - left - right, 218
    top1, top2 = 130, 457
    blue, orange, ink, guide = "#1769aa", "#c4512a", "#17212b", "#64748b"
    parts: list[str] = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">')
    parts.append('<title id="title">Switched phase versus gain and the near negative pi over two phase turn</title>')
    parts.append('<desc id="desc">Two-panel vector plot of accepted N25 odd-endpoint samples, N31 dealiased fixed-gain steps, and N25 and N31 phase-turn samples. Points are measured report rows. No interpolation or fitted curve is shown.</desc>')
    parts.append('<metadata>{"model_family":"bressloff_orientation_hypercolumn","source_key":"bressloff-2001","calibration_claim_allowed":false,"reports":["bressloff-odd-endpoint.json","bressloff-phase-turn.json"]}</metadata>')
    parts.append(f'<rect width="{width}" height="{height}" fill="#ffffff"/>')
    parts.append(text(left, 42, "The switched branch approaches −π/2 and turns back", 25, weight="700"))
    parts.append(text(left, 68, "A   •   Phase of the three-wave product along the stationary branch", 16, weight="600"))
    parts.append(text(width - right, 42, "Figure 38 study  /  finite model", 13, "end", fill="#475569"))

    xlo, xhi = 0.001, 0.1
    ylo, yhi = -3.25, 0.05
    y_ticks = [-3.1415926536, -1.5707963268, 0.0]
    panel_frame(parts, left, top1, panel_w, panel_h, y_ticks, ylo, yhi, "invariant phase (rad)", "model gain above onset (log scale)", [0.001, 0.003, 0.01, 0.03, 0.1], True)
    for value, label in [(-math.pi, "−π"), (-math.pi / 2, "−π/2"), (0.0, "0")]:
        y = scale_linear(value, ylo, yhi, top1, panel_h)
        parts.append(line(left, y, left + panel_w, y, guide, 1.15, "5 5"))
        parts.append(text(left + panel_w + 8, y + 4, label, 12, fill=guide))
    for row in data["n25"]:
        x = scale_log(row["excess"], xlo, xhi, left, panel_w)
        y = scale_linear(row["invariant_product_phase_unwrapped"], ylo, yhi, top1, panel_h)
        parts.append(circle(x, y, 4.5, blue))
    for row in data["fixed"]:
        x = scale_log(row["excess"], xlo, xhi, left, panel_w)
        y = scale_linear(row["invariant_product_phase_unwrapped"], ylo, yhi, top1, panel_h)
        parts.append(diamond(x, y, 4, orange))
    parts.append(circle(left + 15, 91, 4.5, blue))
    parts.append(text(left + 28, 96, "N = 25   /   varying gain", 13))
    parts.append(diamond(left + 220, 91, 4, orange))
    parts.append(text(left + 234, 96, "N = 31   /   fixed gain, denser response grid", 13))

    gap_lo, gap_hi = -3.4, 0.2
    gap_ticks = [-3, -2, -1, 0]
    panel_frame(parts, left, top2, panel_w, panel_h, gap_ticks, gap_lo, gap_hi, "phase minus (−π/2) in mrad", "normalized signed amplitude α", [16, 17, 18, 19, 20, 21, 22], False)
    parts.append(text(left, top2 - 20, "B   •   The closest sampled phase stays about 1.86 milliradians below −π/2", 16, weight="600"))
    zero_y = scale_linear(0.0, gap_lo, gap_hi, top2, panel_h)
    parts.append(line(left, zero_y, left + panel_w, zero_y, guide, 1.15, "5 5"))
    parts.append(text(left + panel_w + 8, zero_y + 4, "−π/2", 12, fill=guide))
    for grid, color, marker in (("25", blue, circle), ("31", orange, diamond)):
        for row in data["turn_rows"][grid]:
            alpha = float(row["normalized_alpha"])
            gap = 1000 * (float(row["invariant_product_phase_unwrapped"]) + math.pi / 2)
            x = left + (alpha - 16) / 6 * panel_w
            y = scale_linear(gap, gap_lo, gap_hi, top2, panel_h)
            if not gap_lo <= gap <= gap_hi:
                raise ValueError("Phase sample outside plot range")
            parts.append(marker(x, y, 7 if marker is circle else 4, color))
    parts.append(circle(left + 15, 715, 7, blue))
    parts.append(text(left + 28, 720, "N25", 13))
    parts.append(diamond(left + 85, 715, 4, orange))
    parts.append(text(left + 99, 720, "N31", 13))
    parts.append(text(width - right, 715, "Points only. The two grids nearly coincide.", 12, "end", fill="#475569"))
    parts.append(text(left, 748, "Generated data from the endpoint and phase-turn studies. Gain refers to this model realization. The published schematic supplies no gain calibration.", 12, fill="#475569"))
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "BRESSLOFF_PHASE_PLOT.svg")
    args = parser.parse_args()
    svg = build_svg(load_rows(ROOT))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(svg, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
