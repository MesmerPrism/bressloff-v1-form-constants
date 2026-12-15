"""Summarize paired waveform responses and tied peaks in the Hewitt lab study."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from vhq import HZ, ROOT


SEED = 20261212
REPLICATES = 10_000
DIMS = ("geometric", "detail")
# Codes from the authors' Experiment 2 notebook. B and C are image checks.
CODES = (*map(str, range(len(HZ))), "A")


def ratings(rows):
    subjects = {}
    for row in rows:
        code = row["condition"]
        if code in ("B", "C"):
            continue
        subject = row["pcode"].strip()
        if not subject or code not in CODES or code in subjects.setdefault(subject, {}):
            raise ValueError("Invalid key or repeated light condition")
        subjects[subject][code] = [float(row[d]) for d in DIMS]
    if len(subjects) < 2 or any(len(s) != len(CODES) for s in subjects.values()):
        raise ValueError("Each person needs eight square conditions and the 11 Hz sine")
    values = np.asarray([[s[k] for k in CODES] for s in subjects.values()])
    if not np.all((values >= 1.) & (values <= 5.)):
        raise ValueError("Nonfinite or out-of-range rating")
    return values


def peaks(x):
    """Treat ties symmetrically, including ties in bootstrap resamples."""
    tied = np.isclose(x, x.max(axis=1, keepdims=True), rtol=0., atol=1e-10)
    n = tied.sum(axis=1)
    return tied, n


def contrast(x, y, indices):
    delta = x-y
    means = delta[indices].mean(axis=1)
    return {"mean": float(delta.mean()), "paired_ci95": np.quantile(means, [.025, .975]).tolist(),
            "positive": int((delta > 0).sum()), "tied": int((delta == 0).sum()),
            "negative": int((delta < 0).sum())}


def aggregate(rows, replicates=REPLICATES):
    data = ratings(rows)
    n = len(data)
    # One row index resamples both dimensions and all conditions for the same person.
    indices = np.random.default_rng(SEED).integers(n, size=(replicates, n))
    result = {}
    for j, dimension in enumerate(DIMS):
        x = data[:, :len(HZ), j]
        sine = data[:, -1, j]
        maxima, multiplicity = peaks(x)
        boot = x[indices].mean(axis=1)
        winners, k = peaks(boot)
        result[dimension] = {
            "n": n, "square_means": x.mean(axis=0).tolist(),
            "sine_11_mean": float(sine.mean()),
            "waveform_11_square_minus_sine": contrast(x[:, HZ.index(11)], sine, indices),
            "individual_peaks": {
                "sole_count": maxima[multiplicity == 1].sum(axis=0).tolist(),
                "including_ties_count": maxima.sum(axis=0).tolist(),
                "people_with_tie": int((multiplicity > 1).sum())},
            "group_peak_bootstrap": {
                "fractional_mass": (winners/k[:, None]).mean(axis=0).tolist(),
                "tie_fraction": float((k > 1).mean())},
            "square_contrasts": {
                f"{a}_minus_{b}": contrast(x[:, HZ.index(a)], x[:, HZ.index(b)], indices)
                for a, b in ((11, 40), (11, 80), (16, 24))}}
    return result


def report(folder):
    reference = json.loads((ROOT/"reports/vhq-growth.json").read_bytes())
    if tuple(reference["frequencies_hz"]) != HZ:
        raise ValueError("Frequency mapping changed")
    samples = {}
    for label, suffix in (("included", "_excluded"), ("all", "")):
        path = folder/f"df_vhq_lab_dims{suffix}.csv"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        previous = reference["samples"][label]
        if digest != previous["sha256"]:
            raise ValueError("Input differs from the benchmark release")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            results = aggregate(csv.DictReader(stream))
        for dim, row in results.items():
            earlier = previous["metrics"][dim]
            if row["n"] != earlier["n"] or not np.allclose(row["square_means"], earlier["means"]):
                raise ValueError("Square-wave summaries differ from the benchmark")
        samples[label] = {"metrics": results, "sha256": digest}
    return {"format": "temporal-observations-v1", "model_family": reference["model_family"],
            "source_key": reference["source_key"], "implementation_status": "paired_observation_check",
            "public_claim_level": "diagnostic", "rights_status": "group_statistics_only",
            "calibration_claim_allowed": False, "frequencies_hz": HZ,
            "bootstrap": {"unit": "participant", "replicates": REPLICATES, "seed": SEED,
                          "interval": "paired percentile 95 percent",
                          "ties": "divide one unit equally among group maxima in a resample"},
            "samples": samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT/"private/empirical")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    encoded = json.dumps(report(args.folder), indent=2, allow_nan=False)
    if args.out:
        args.out.write_bytes((encoded+"\n").encode())
    else:
        print(encoded)
