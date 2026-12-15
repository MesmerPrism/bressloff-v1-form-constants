"""Rebuild selected simulator reports in isolation. Write only with --update."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CURVE = "reports/source-curves/rule-2011-fig8-source-curves.json"
RULE = f"--source-curve-file {CURVE} --curve-refine-tolerance 0.000001"
COMMANDS = {
    "rule-2011-fit-search": f"rule-fit {RULE} --max-trials 39 --period-min 20 --period-max 150 "
                            "--period-steps 61 --amplitudes 0.6 --mode-min 0 --mode-max 4 "
                            "--mode-steps 33 --curve-refine-steps 48",
    "rule-2011-floquet": f"rule-floquet {RULE} --validation --curve-refine-steps 64",
    "rule-2011-figure8": f"rule-floquet {RULE} --amplitudes 0.6 --period-min 20 --period-max 150 "
                         "--period-steps 61 --source-beta-min 0 --source-beta-max 1 "
                         "--source-beta-steps 41 --curve-refine-steps 64",
    "rule-2011-sweep": "rule-sweep",
    "rule-2011-sweep-dense": "rule-sweep --preset-grid dense",
    "rule-2011-regimes": "rule-report",
    "paper-calibration": "calibrate --stability-targets private/figure-targets/stability-v1.json",
    "figure-targets/bressloff-generated-stills": "bressloff-geometry --fit-geometry",
    "driven-neural-fields-registry": "driven-registry",
    "mackay-localized-input": "mackay-report --n 112 --iterations 48",
    "bolelli-time-periodic-input": "bolelli-report",
    "nicks-orthogonal-response": "nicks-report",
    "exploratory-fields": "exploratory-fields",
}


def equivalent(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-14)
    return a == b


def check(name, data):
    if name == "paper-calibration":
        rows = {r["preset"]["id"]: r for r in data["runs"]}
        rows.update({r["id"]: r for r in data["stability_reports"]})
        for key in ("fig16_odd", "fig17_even", "fig37_even_coefficients", "fig39_odd_coefficients"):
            metrics = rows.get(key, {}).get("curve_metrics") or {}
            comparison = metrics.get("source_comparison") or {}
            series = comparison.get("series") or []
            if (comparison.get("status") != "compared" or len(series) != 2 or
                    any(s.get("samples", 0) < 2 for s in series)):
                raise ValueError(f"Missing stability comparison for {key}")
    if name.startswith("figure-targets/"):
        stills = data["stills"]
        profiles = {(s.get("source_comparison") or {}).get("source_profile_id") for s in stills}
        if (len(stills) != 16 or len({s["preset"]["id"] for s in stills}) != 16 or
                len(profiles) != 16 or not all(profiles)):
            raise ValueError("Expected 16 distinct presets and source profiles")
        if data["compared_still_count"] != 16 or not all(
            s["source_comparison"]["status"] == "compared" and
            s["geometry"]["in_sample_fit"] and
            s["geometry"]["selected_score"] >= s["geometry"]["baseline_score"]
            for s in stills
        ):
            raise ValueError("Rebuild local target profiles before regenerating the reference report")
    if name in ("rule-2011-floquet", "rule-2011-figure8") and not data["source_curve_comparison"]["fit_objective"]:
        raise ValueError("Missing Figure 8 comparison")
    if name == "rule-2011-figure8" and (len(data["points"]) != 61 or not all(
        p["orbit"]["closed"] and p["orbit"]["closure_linf"] <= 1e-9 and
        p["amplitude"] == 0.6 and p["stim_i_fraction"] == 0.0 for p in data["points"]
    )):
        raise ValueError("Figure 8C needs the complete closed-orbit slice")
    if name == "rule-2011-fit-search" and not data["best_trial_id"]:
        raise ValueError("Missing Figure 8 fit")
    if name == "mackay-localized-input" and not all(x["fixed_point"]["converged"] for x in data["examples"]):
        raise ValueError("Unconverged stationary control")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true")
    parser.add_argument("names", nargs="*", help="report keys without reports/ and .json")
    args = parser.parse_args()
    exe = ROOT / "rust-v1-sim/target/release" / ("bressloff-v1.exe" if os.name == "nt" else "bressloff-v1")
    changes = {}
    with tempfile.TemporaryDirectory() as folder:
        for key in args.names or COMMANDS:
            if key not in COMMANDS:
                parser.error(f"unknown report {key}")
            target = ROOT / "reports" / (key + ".json")
            output = Path(folder) / target.name
            subprocess.run([exe, *COMMANDS[key].split(), "--out", output], cwd=ROOT, check=True)
            data = output.read_bytes()
            obj = json.loads(data)
            check(key, obj)
            old = target.read_bytes() if target.exists() else b""
            status = "identical"
            if data != old:
                if old and equivalent(obj, json.loads(old)):
                    status = "equivalent within tolerance"
                else:
                    changes[target] = data
                    status = "changed"
            print(key, status, hashlib.sha256(old).hexdigest()[:12], "->",
                  hashlib.sha256(data).hexdigest()[:12], flush=True)
        if changes and not args.update:
            raise SystemExit("Report differences detected")
        for target, data in changes.items():
            target.write_bytes(data)


if __name__ == "__main__":
    main()
