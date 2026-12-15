"""Independent summary statistics for the two Hewitt et al. recreation methods."""
import argparse
import base64
import collections
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
CODES = {"1": 11, "4": 40, "8": 80}
# One interface PNG has an extra suffix. The study parses the stem up to the first dot.
TRIAL = re.compile(r"participant_(.{4})_condition_([148])_trialn_(\d+)(?:_[\dTZ-]+)?(?:\.png_img)?\.png")


def features(values):
    """Fixed central annulus. Measure orientation energy, independent of edge polarity."""
    n, m = values.shape
    if n != m:
        raise ValueError("Expected square input")
    y, x = np.mgrid[-1:1:complex(n), -1:1:complex(n)]
    r = np.hypot(x, y)
    mask = (r >= .15) & (r <= .9)
    dy, dx = np.gradient(gaussian_filter(values.astype(float), n/192.))
    radial = ((x[mask]*dx[mask]+y[mask]*dy[mask])/r[mask])**2
    tangential = ((x[mask]*dy[mask]-y[mask]*dx[mask])/r[mask])**2
    energy = np.mean(radial+tangential)
    inner = r[mask] <= .65
    inner_energy = np.mean((radial+tangential)[inner])
    return dict(contrast=np.std(values[mask]), edge_rms=np.sqrt(energy)*n/192,
                ring_bias=np.mean(radial-tangential)/energy if energy > 1e-14 else 0.,
                inner_bias=np.mean((radial-tangential)[inner])/inner_energy if inner_energy > 1e-14 else 0.,
                flat=float(energy <= 1e-14))


def paired(records):
    for person in records.values():
        if {k: len(v) for k,v in person.items()} != {11:3, 40:3, 80:1}:
            raise ValueError("Missing or repeated trials")
    metrics = {}
    for key in next(iter(records.values()))[11][0]:
        table = np.array([[np.mean([t[key] for t in person[hz]]) for hz in (11,40,80)]
                          for person in records.values()])
        diff = table[:,0]-table[:,1]
        metrics[key] = dict(means=table.mean(0).tolist(),
                            sem=(table.std(0, ddof=1)/np.sqrt(len(table))).tolist(),
                            difference_11_40=diff.mean(), paired_sem=diff.std(ddof=1)/np.sqrt(len(diff)))
    return metrics


def read_study(path, expected):
    records = collections.defaultdict(lambda: collections.defaultdict(list))
    seen = set()
    with zipfile.ZipFile(path) as archive:
        for entry in archive.infolist():
            match = TRIAL.fullmatch(Path(entry.filename).name)
            if not match:
                continue
            person, condition, trial = match.groups()
            if (person, trial) in seen:
                raise ValueError("Duplicate trial")
            seen.add((person, trial))
            with Image.open(io.BytesIO(archive.read(entry))) as image:
                gray = np.asarray(image.convert("L"), dtype=float)/255
            records[person][CODES[condition]].append(features(gray))
    if len(records) != expected:
        raise ValueError("Unexpected participant count")
    return dict(participants=len(records), trials=len(seen), metrics=paired(records),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def report(folder):
    source = json.loads((ROOT/"reports/figure-targets/bressloff-generated-stills.json").read_bytes())
    simulations = []
    for row in source["stills"]:
        image = row["image"]
        pixels = np.frombuffer(base64.b64decode(image["data_base64"]), np.uint8)
        values = pixels.reshape(row["height"], row["width"])/255
        simulations.append(dict(preset=row["preset"]["id"], **features(values)))
    return dict(format="recreation-checks-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="hewitt_grove_seth_schwartzman_2026_2gtsy_v1",
                implementation_status="independent_reanalysis", public_claim_level="diagnostic",
                rights_status="aggregates_and_generated_metrics_only", calibration_claim_allowed=False,
                frequency_order_hz=[11,40,80], drawings=read_study(folder/"drawings.zip",55),
                interface=read_study(folder/"interface.zip",54), generated=simulations)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=ROOT/"private/empirical")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    data = json.dumps(report(args.folder), indent=2, allow_nan=False)+"\n"
    if args.out:
        args.out.write_text(data, encoding="utf-8", newline="\n")
    else:
        print(data, end="")
