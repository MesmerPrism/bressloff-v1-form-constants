"""Recheck Figure 8C on finer time and beta grids and audit short periods."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from regenerate import COMMANDS, ROOT, check
from rule_crosscheck import periodic_state, multipliers


def scan(temp, dt, beta_steps=41, upper=150, scale=None):
    executable = ROOT / "rust-v1-sim/target/release" / ("bressloff-v1.exe" if os.name == "nt" else "bressloff-v1")
    output = Path(temp) / "comparison.json"
    args = COMMANDS["rule-2011-figure8"].split()
    args[args.index("--period-max") + 1] = str(upper)
    args[args.index("--source-beta-steps") + 1] = str(beta_steps)
    if scale is not None:
        args.extend(["--figure8-beta-scale", str(scale)])
    subprocess.run([executable, *args, "--preview-step", str(dt), "--out", output],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    data = json.loads(output.read_bytes())
    check("rule-2011-figure8", data)
    for row in data["points"]:
        # An extra fractional step is possible at the end of each period.
        if abs(row["orbit"]["samples"] - row["period_ms"] / dt) > 1.01:
            raise ValueError("Unexpected time step")
    return data


def audit_short_periods(data):
    rows = []
    for point in data["points"][::10]:
        period = point["period_ms"]
        state, error = periodic_state(period)
        spectrum = multipliers(period, state, [m["beta_cycles"] for m in point["modes"]])
        radius = np.max(np.abs(spectrum), axis=1)
        rust = np.array([m["max_abs_multiplier"] for m in point["modes"]])
        rows.append(dict(period_ms=period, scipy_closure=error, modes=len(radius),
                         max_abs_error=float(np.max(np.abs(radius - rust))),
                         disagreements=int(np.count_nonzero((radius > 1.) != (rust > 1.))),
                         max_determinant=float(np.prod(spectrum, axis=1).real.max())))
    return rows


def main():
    with tempfile.TemporaryDirectory() as temp:
        for dt, count in [(0.1, 41), (0.05, 41), (0.025, 41), (0.025, 81)]:
            report = scan(temp, dt, count)
            score = report["source_curve_comparison"]["fit_objective"]
            print(json.dumps(dict(dt=dt, beta_steps=count,
                                  closure_max=max(p["orbit"]["closure_linf"] for p in report["points"]),
                                  branches=len(report["boundary_curves"]),
                                  overlaps=score["overlap_point_count"],
                                  rms=score["domain_normalized_rms_beta_error"],
                                  continuity=score["continuity_score"],
                                  failed=score["failed_acceptance_checks"])), flush=True)
        for scale in [np.pi/32, 2*np.pi/32, 4*np.pi/32, 0.42868451880191133]:
            report = scan(temp, 0.1, 161, scale=scale)
            score = report["source_curve_comparison"]["fit_objective"]
            print(json.dumps(dict(beta_scale=scale,
                                  matched=score["matched_source_curve_count"],
                                  overlaps=score["overlap_point_count"],
                                  rms=score["domain_normalized_rms_beta_error"],
                                  failed=score["failed_acceptance_checks"])), flush=True)
        rows = audit_short_periods(scan(temp, 0.1, 81, upper=38))
        print(json.dumps(rows, indent=2, allow_nan=False))
        if any(row["disagreements"] for row in rows):
            raise SystemExit("Short-period stability classifications differ")


if __name__ == "__main__":
    main()
