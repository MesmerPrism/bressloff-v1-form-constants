"""Rebuild cortical lattices and evaluate them once on locked retinal targets."""
import argparse
import base64
import json
from pathlib import Path

from bressloff_refine_branch import survey
import numpy as np

from bressloff_holdout import (TAU, ORDERS, scalar_panels, stroke_panels, fit_scalar,
                                lattice_response, scalar_response, fit_axes, axial_error,
                                retinal_samples, refine, decode_frame)


ROOT = Path(__file__).resolve().parents[1]
SIDE = 192


def basis(points):
    """Determine two primitive reciprocal vectors for a single axial family."""
    data = np.zeros((512, 512))
    ij = np.rint(points*512/TAU).astype(int) % 512
    np.add.at(data, (ij[:, 1], ij[:, 0]), 1.)
    spec = abs(np.fft.fft2(data))/len(points)
    candidates = []
    for i, j in np.argwhere(spec > .4):
        x, y = int(j) if j <= 256 else int(j)-512, int(i)
        if y > 96 or abs(x) > 96 or (y == 0 and x <= 0):
            continue
        if spec[y, x] >= max(spec[y, x-1], spec[y, x+1]):
            candidates.append((np.hypot(x, y), -spec[y, x], x, y))
    accepted = []
    for _, _, u, v in sorted(candidates):
        k = refine(u, lambda x: lattice_response(points, (x, v)))
        if lattice_response(points, (k, v)) < .95:
            continue
        if accepted and abs(accepted[0][0]*v-accepted[0][1]*k) < 1:
            continue
        accepted.append((k, v))
        if len(accepted) == 2:
            return np.array(accepted)
    raise ValueError("No two independent primitive vectors found")


def contour_model(xy, angles):
    """Fit a Bravais lattice per axis. Quantize analytic offsets to twelfths."""
    n, phase = fit_axes(angles)
    phase = np.radians(round(np.degrees(phase)*2)/2)
    points = xy-(xy.min(axis=0)+xy.max(axis=0))/2
    labels = np.rint((angles-phase)*n/np.pi).astype(int) % n
    layers = []
    for i in range(n):
        x = points[labels == i]
        k = np.round(basis(x), 2)
        offsets = np.angle(np.exp(1j*x@k.T).mean(axis=0))/TAU
        layers.append((k, np.round(12*offsets)/12, phase+i*np.pi/n))
    return layers


def generate(layers):
    """Enumerate new lattice sites and transport their axes to a retinal disk."""
    bounds = np.array([[x, y] for x in (-TAU, 0.) for y in (-np.pi, np.pi)])
    points, axes = [], []
    for k, shift, angle in layers:
        corners = bounds@k.T/TAU-shift
        low = np.floor(corners.min(axis=0)).astype(int)
        high = np.ceil(corners.max(axis=0)).astype(int)
        q = np.mgrid[low[0]:high[0]+1, low[1]:high[1]+1].reshape(2, -1).T
        xy = ((q+shift)*TAU)@np.linalg.inv(k.T)
        x, y = xy.T
        keep = (x <= 1e-8) & (x > -TAU+1e-8) & (y >= -np.pi-1e-8) & (y < np.pi-1e-8)
        points.append(xy[keep])
        axes.append(angle+y[keep])
    return np.concatenate(points), np.concatenate(axes)


def draw(points, angles, side=SIDE):
    radius = np.exp(points[:, 0])
    center = radius*np.exp(1j*points[:, 1])*side/2
    arms = 3.5*radius*np.exp(1j*angles)
    z = center[:, None]+arms[:, None]*np.linspace(-1, 1, 17)
    i, j = np.floor(side/2-z.imag).astype(int), np.floor(side/2+z.real).astype(int)
    valid = (i >= 0) & (j >= 0) & (i < side) & (j < side)
    mask = np.zeros((side, side), np.uint8)
    mask[i[valid], j[valid]] = 1
    return mask


def scalar_model(panel, count):
    """Recover a small set of waves and apply a fixed zero-level threshold."""
    grid = np.arange(SIDE)+.5-SIDE/2
    z = (grid[None, :]-1j*grid[:, None])/(SIDE/2)
    response = np.zeros_like(z.real)
    for kx, ky in fit_scalar(panel, count):
        response += np.cos(kx*np.log(abs(z))+ky*np.angle(z))
    return ((response > 0) & (abs(z) <= 1)).astype(np.uint8)


def spectrum(mask):
    """Magnitude on a windowed log-polar annulus, omitting only the DC level."""
    samples, _ = retinal_samples(mask.astype(float))
    field = (samples-samples.mean())*np.hanning(len(samples))[:, None]
    return abs(np.fft.fft2(field)).ravel()


def metrics(mask, target):
    a, b = spectrum(mask), spectrum(target)
    return {"spectral_cosine": float((a@b)/(np.linalg.norm(a)*np.linalg.norm(b))),
            "pixel_dice": float(2*(mask*target).sum()/(mask.sum()+target.sum())),
            "density": float(mask.mean())}


def build(doc):
    panels = [(scalar_model(panel, count), None, None)
              for panel, count in zip(scalar_panels(doc[16]), ORDERS, strict=True)]
    for page in (16, 17):
        for points, axes in stroke_panels(doc[page], False):
            xy, angles = generate(contour_model(points, axes))
            keep = (xy[:, 0] >= np.log(.15)) & (xy[:, 0] <= np.log(.90))
            panels.append((draw(xy, angles), xy[keep], angles[keep]))
    return panels


def evaluate(doc, generated):
    locked = json.loads((ROOT/"reports/bressloff-holdout.json").read_bytes())["panels"]
    previous = json.loads((ROOT/"reports/figure-targets/bressloff-generated-stills.json").read_bytes())
    source = iter(pair for p in (20, 21) for pair in stroke_panels(doc[p], True))
    rows = []
    for i, (result, baseline, pair) in enumerate(zip(generated, previous["stills"], locked, strict=True)):
        mask, points, angles = result
        key = baseline["preset"]["id"]
        record = json.loads((ROOT/"private/figure-targets/derived-v2"/(key+".json")).read_bytes())
        expected = f"{29+i//2}{'ab'[i%2]}"
        if (pair["retinal_figure"] != expected or not key.startswith("fig"+expected[:-1])
                or record["preset_id"] != key):
            raise ValueError("Panel identity changed")
        target = (np.frombuffer(base64.b64decode(record["binary_mask"]), np.uint8)
                  .reshape(SIDE, SIDE) > 0).astype(np.uint8)
        old = (decode_frame(baseline) > 0).astype(np.uint8)
        item = {"id": key, "retinal_figure": expected,
                "cortical_figure": pair["cortical_figure"],
                "rust_v3": metrics(old, target), "refined": metrics(mask, target),
                "generated_mask": base64.b64encode(np.packbits(mask)).decode()}
        if points is None:
            field, logs = retinal_samples(mask.astype(float))
            item["scalar_responses"] = [scalar_response(field, logs, (m["kx"], m["ky"]))
                                        for m in pair["modes"]]
        else:
            reference, measured = next(source)
            n, phase = fit_axes(angles-points[:, 1])
            m = pair["modes"][0]
            item["generated_lattice_response"] = lattice_response(points, (m["kx"], m["ky"]))
            item["generated_axes"] = n
            item["mean_axial_error_deg"] = axial_error(measured-reference[:, 1], n, phase)
        rows.append(item)
    return rows


def main():
    import fitz
    from stability_targets import SOURCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with fitz.open(SOURCE) as doc:
        generated = build(doc)
        panels = evaluate(doc, generated)
    result = {"format": "bressloff-refinement-v1",
              "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001",
              "implementation_status": "cortical lattice synthesis and conditional fifth-order field",
              "public_claim_level": "diagnostic", "calibration_claim_allowed": False,
              "rights_status": "generated binary masks and summary metrics only",
              "mask_format": "base64 packed row-major, most significant bit first",
              "side": SIDE, "panels": panels, "branch": survey()}
    data = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_bytes((data+"\n").encode())
    else:
        print(data)


if __name__ == "__main__":
    main()
