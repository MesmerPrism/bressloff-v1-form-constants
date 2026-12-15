"""Compare single-cell stability at 117 and 135 retained modes per spatial axis."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import bressloff_oversample_stability as spectral
from bressloff_oversample_stability import b
import numpy as np


N, M, P = 135, 48, 405
FILENAME = f"n{N}-m{M}-p{P}.npy"
BASELINE = "bressloff-oversample-stability"
REFERENCE = "bressloff-bandwidth"


def baseline():
    data = json.loads((b.ROOT/f"reports/{BASELINE}.json").read_bytes())
    if (data["format"], data["m"], data["kind"], data["kernel"], data["bias"],
            data["excess"], data["cell_degrees"]) != (BASELINE+"-v1", M, "even", "finite", .01, .1, 120):
        raise ValueError("Unexpected baseline conditions")
    row, = [r for r in data["rows"] if (r["n"], r["p"], r["name"]) == (117, 351, "cutoff")]
    return row


def reference():
    data = json.loads((b.ROOT/f"reports/{REFERENCE}.json").read_bytes())
    if (data["format"], data["kind"], data["kernel"], data["bias"], data["excess"],
            data["cells"], data["cell_degrees"]) != (REFERENCE+"-v1", "even", "finite", .01, .1, 1, 120):
        raise ValueError("Unexpected bandwidth conditions")
    previous, = [r for r in data["rows"] if r["key"] == "cutoff-117"]
    spectral.check_reference(baseline()["field"], previous["field"])
    row, = [r for r in data["rows"] if (r["n"], r["m"], r["p"]) == (N, M, P)]
    if (row["source"] != previous["key"] or row["field"]["excess"] != .10
            or abs(row["mu"]-previous["mu"]) > 1.e-12 or abs(row["q"]-previous["q"]) > 1.e-12):
        raise ValueError("Expected continuation of the same wavelength and gain")
    return row["field"]


def load_state(path):
    if path is None:
        from bressloff_bandwidth import first_extension
        return first_extension()
    if path.is_dir():
        return np.load(path/FILENAME, allow_pickle=False)
    with ZipFile(path) as source:
        return np.load(io.BytesIO(source.read(FILENAME)), allow_pickle=False)


def compare(previous, current):
    old, new = previous["even"], current["even"]
    both_decay = old["sign"] == new["sign"] == "negative"
    return dict(even_rate_change=new["rate"]-old["rate"],
                decay_relative_change=new["rate"]/old["rate"]-1 if both_decay else None)


def calculate(u, expected):
    op = spectral.Padded(b.Hexagon("even", N, M), P)
    obs = spectral.observe(op, u)
    spectral.check_reference(obs, expected)
    print("verified", obs, flush=True)
    metrics = spectral.analyze(op, u)
    for mode in metrics["full"]+[metrics["even"]]:
        mode["sign"] = spectral.sign(mode)
    return dict(name="cutoff", n=N, p=P, **metrics)


def report(row):
    old = baseline()
    return dict(format="bressloff-bandwidth-stability-v1",
                model_family="bressloff_orientation_hypercolumn", source_key="bressloff-2001",
                source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="comparison of one-cell rates at two spatial Fourier cutoffs",
                public_claim_level="conditional numerical diagnostic", calibration_claim_allowed=False,
                rights_status="generated summary metrics only", m=M, kind="even", bias=.01,
                kernel="finite", cell_degrees=120, excess=.10,
                reference=REFERENCE+"-v1", baseline=BASELINE+"-v1",
                seed=spectral.SEED, max_perturbation=spectral.STEP, eigen_tolerance=2.e-11,
                sign_rule="unresolved within ten times the larger spectral or finite difference residual",
                comparison=compare(old, row), rows=[old, row])


def study(path=None):
    expected = reference()
    return report(calculate(load_state(path), expected))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states", type=Path, help="Optional directory or ZIP containing "+FILENAME)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    write(args.out, study(args.states))
