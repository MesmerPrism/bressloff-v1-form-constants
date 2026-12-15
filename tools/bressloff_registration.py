"""Audit old scores and separate fixed from target-registered log-polar renderings."""
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import base64
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from bressloff_holdout import (PANEL_SIDE, TAU, decode_frame, retinal_samples,
                               stroke_panels)
from bressloff_refine import ROOT, SIDE, contour_model, metrics


def pack(mask):
    return base64.b64encode(np.packbits(mask)).decode()


def edges(a):
    return np.concatenate(((a[1:] != a[:-1]).ravel(), (a[:, 1:] != a[:, :-1]).ravel()))


def edge_dice(a, b):
    x, y = edges(a), edges(b)
    return float(2*(x & y).sum()/(x.sum()+y.sum())) if x.any() or y.any() else 0.


def grid(offset=(0, 0)):
    x = np.arange(SIDE)+.5-SIDE/2
    return (x[None, :]-offset[0]-1j*(x[:, None]-offset[1]))/(SIDE/2)


GRID = grid()
RINGS = np.minimum((16*np.abs(GRID)/np.max(np.abs(GRID))).astype(int), 15).ravel()
# Reproduce the legacy 24-bin calculation including points on a diagonal.
SECTORS = np.array([int((math.atan2(-z.imag, z.real) % TAU)/TAU*24) for z in GRID.flat])
LIMITS = dict(radial_profile_error=.12, angular_profile_error=.12, active_fraction_error=.08,
              edge_density_error=.04, lattice_angle_error_degrees=15., edge_overlap=.70)


def profile(m, labels):
    return np.bincount(labels, weights=m.ravel())/np.bincount(labels)


def audit(a, b):
    p, q = (profile(m, SECTORS) for m in (a, b))
    result = dict(radial_profile_error=float(abs(profile(a, RINGS)-profile(b, RINGS)).mean()),
                  angular_profile_error=float(abs(p-q).mean()),
                  active_fraction_error=float(abs(a.mean()-b.mean())),
                  edge_density_error=float(abs(edges(a).mean()-edges(b).mean())),
                  lattice_angle_error_degrees=float(abs(((p.argmax()-q.argmax())*15+90)%180-90)),
                  edge_overlap=edge_dice(a, b))
    failed = [key for key, limit in LIMITS.items()
              if (result[key]<limit if key=="edge_overlap" else result[key]>limit)]
    return dict(**result, failed_metrics=failed, passed_metric_count=6-len(failed))


def harmonic_delta(a, b, order):
    """Absolute angular phase error modulo one repeat, in degrees."""
    x, y = [np.fft.rfft(retinal_samples(m.astype(float))[0].mean(axis=0))[order]
            for m in (a, b)]
    return float(abs(np.degrees(np.angle(x*y.conjugate())))/order)


def scalar_field(modes, phases, offset=(0, 0)):
    z = grid(offset)
    logr, angle = np.log(np.maximum(abs(z), 1e-10)), np.angle(z)
    return sum(np.cos(u*logr+v*angle+phase)
               for (u, v), phase in zip(modes, phases, strict=True))


def render_scalar(modes, phases):
    return scalar_field(modes, phases) > 0


def phase_shift(xy, k):
    return np.angle(np.exp(1j*xy@k.T).mean(axis=0))/TAU


def layers_from_cortex(xy, axes):
    layers = contour_model(xy, axes)
    # A strong higher-order peak may double the inferred real-space density.
    # Check for a smaller reciprocal cell using only cortical points.
    centered = xy - (xy.min(axis=0)+xy.max(axis=0))/2
    reduced = []
    for k, shift, angle in layers:
        matches = abs(np.angle(np.exp(2j*(axes-angle)))) < np.pi/len(layers)
        x = centered[matches]
        half = k.mean(axis=0)
        if abs(half[1]-round(half[1]))<1e-6 and abs(np.exp(1j*x@half).mean())>.70:
            k = np.array([k[0], half])
            shift = np.round(12*phase_shift(x, k))/12
        reduced.append((k, shift, angle))
    return reduced


def sites(layers, radial=0., angular=0.):
    """Enumerate the log-polar cylinder through the corners of a square."""
    bounds = np.array([[x, y] for x in (-TAU, np.log(2.)) for y in (-np.pi, np.pi)])
    points, axes = [], []
    for k, shift, angle in layers:
        bias = shift + k@np.array([radial, angular])/TAU
        corners = bounds@k.T/TAU-bias
        low = np.floor(corners.min(axis=0)).astype(int)
        high = np.ceil(corners.max(axis=0)).astype(int)
        q = np.mgrid[low[0]:high[0]+1, low[1]:high[1]+1].reshape(2, -1).T
        xy = ((q+bias)*TAU)@np.linalg.inv(k.T)
        x, y = xy.T
        ok = (x <= np.log(2.)) & (x > -TAU) & (y >= -np.pi-1e-8) & (y < np.pi-1e-8)
        points.append(xy[ok])
        axes.append(angle+y[ok])
    return np.concatenate(points), np.concatenate(axes)


def render_segments(points, axes, length, width, offset=(0, 0), scale_width=True):
    """Finite straight, flat-ended strokes, clipped only at the square edge."""
    factor = 5
    radius = np.exp(points[:, 0])
    center = (1+1j+radius*np.exp(-1j*points[:, 1]))*SIDE/2+complex(*offset)
    arm = .5*np.maximum(0., length*radius-1/factor)*np.exp(-1j*axes)
    span = width*radius if scale_width else width
    perp = .5j*np.maximum(0., span-1/factor)*np.exp(-1j*axes)
    corners = np.array([center+arm+perp, center+arm-perp,
                        center-arm-perp, center-arm+perp]).T
    # Pillow includes both extreme pixels in a polygon. Shrink the outline
    # by half a supersample per edge to approximate area coverage.
    image = Image.new("L", (SIDE*factor,)*2)
    draw = ImageDraw.Draw(image)
    for polygon in np.stack((corners.real, corners.imag), axis=2).reshape(-1, 8):
        draw.polygon(tuple((polygon*factor).astype(int)), fill=255)
    return np.asarray(image.resize((SIDE, SIDE), Image.Resampling.LANCZOS))>=128


def boxes(page, paths=None):
    if paths is None:
        rectangles = [p["bbox"] for p in page.get_image_info()]
    else:
        rectangles = {tuple(p["scissor"]) for p in paths if p["type"]=="clip"}
    return sorted(rectangles, key=lambda a: (a[0]>page.rect.width/2, a[1]))


def brushes(page, retinal):
    """Measure brush statistics per panel. Discard all line coordinates."""
    paths = page.get_drawings(extended=True)
    lengths = []
    for path in paths:
        if path["type"] != "s":
            continue
        for line in path["items"]:
            if line[0]=="l":
                a, b = line[1:]
                lengths.append([*((a+b)/2), abs(a-b), path["width"]])
    x, y, length, width = np.array(lengths).T
    for box in boxes(page, paths):
        l, t, r, b = box
        mid = (t+b)/2
        for low, high in ([(t,b)] if retinal else [(t,mid), (mid,b)]):
            radius = np.hypot(x-(l+r)/2, y-(low+high)/2)/(PANEL_SIDE/2)
            sel = ((x>l) & (x<r) & (y>low) & (y<high) & (radius>.3) & (radius<.9))
            segment = length[sel]/radius[sel] if retinal else length[sel]*np.pi
            scaled = width[sel]/radius[sel] if retinal else width[sel]*np.pi
            yield (box, float(np.median(segment)*SIDE/PANEL_SIDE),
                   float(np.median(scaled)*SIDE/PANEL_SIDE),
                   float(np.median(width[sel])*SIDE/PANEL_SIDE))


def fixed_models(doc, holdout):
    """Finalize the fixed-convention arm before opening any retinal targets."""
    rows = []
    for p in holdout[:4]:
        modes = [(m["kx"], m["ky"]) for m in p["modes"]]
        rows.append((render_scalar(modes, np.zeros(len(modes))), modes, None))
    for page in [doc[16], doc[17]]:
        for (xy, axes), (_, length, width, _) in zip(stroke_panels(page, False), brushes(page, False),
                                                      strict=True):
            layers = layers_from_cortex(xy, axes)
            mask = render_segments(*sites(layers), length, width)
            rows.append((mask, layers, (length, width)))
    return rows


def registration_offset(box, record):
    crop = np.asarray(record["crop_box"]).reshape(2, 2)
    extent = crop[1]-crop[0]
    padding = (max(extent)-extent)//2
    center = np.asarray(box).reshape(2, 2).mean(axis=0)*160/72
    return ((center-crop[0]+padding)/max(extent)-.5)*SIDE


def scalar_registered(modes, target, offset):
    # Register the center by maximizing joint Fourier coherence. Phase and
    # threshold estimation use the same target, so this is a fitted arm.
    def coherence(delta):
        z = grid(offset+delta)
        band = (abs(z)>.15) & (abs(z)<.9)
        z = z[band][::4]
        y = target[band][::4].astype(float)
        x, a = np.log(abs(z)), np.angle(z)
        return sum(abs(np.mean((y-y.mean())*np.exp(-1j*(u*x+v*a)))) for u,v in modes)
    deltas = np.mgrid[-.75:.76:.125, -.75:.76:.125].reshape(2, -1).T
    adjustment = max(deltas, key=coherence)
    offset = offset+adjustment
    z = grid(offset)
    band = (abs(z)>.15) & (abs(z)<.9)
    field = target[band].astype(float)
    phases = []
    for u, v in modes:
        angle = u*np.log(abs(z[band]))+v*np.angle(z[band])
        phases.append(float(np.angle(np.mean((field-field.mean())*np.exp(-1j*angle)))))
    response = scalar_field(modes, phases, offset)
    level = float(np.quantile(response, 1-target.mean()))
    return response>level, dict(phases_rad=phases, threshold=level,
                                center_adjustment_px=adjustment.tolist())


def radial_origin(layers, observed, axes, rotation=0.):
    # For every nonvertical reciprocal vector the radial origin contributes
    # a phase kx * delta. Fit one common translation across all directions.
    kx, differences = [], []
    for k, shift, theta in layers:
        sel = abs(np.angle(np.exp(2j*(axes-observed[:, 1]-theta-rotation)))) < np.pi/len(layers)
        if not sel.any():
            raise ValueError("Missing axis in retinal panel")
        kx.extend(k[:, 0])
        differences.extend(TAU*(phase_shift(observed[sel], k)-shift))
    kx, differences = np.array(kx), np.array(differences)
    candidates = np.linspace(-np.pi/max(abs(kx)), np.pi/max(abs(kx)), 4001)
    mismatch = 1-np.cos(kx*candidates[:, None]-differences)
    cost = mismatch.mean(axis=1)
    best = int(cost.argmin())
    return float(candidates[best]), float(cost[best])


def registration_score(mask, target):
    return dict(**metrics(mask, target), **audit(mask, target))


def evaluate(doc, fixed, holdout, previous):
    rows = []
    fitting = [(box, None, None, None, None) for box in boxes(doc[19])]
    for page in [doc[20], doc[21]]:
        for brush, observed in zip(brushes(page, True), stroke_panels(page, True), strict=True):
            fitting.append((*brush, observed))
    for i, (basis, info, pair, old) in enumerate(zip(fixed, fitting, holdout, previous, strict=True)):
        independent, model, prior = basis
        box, length, width, constant_width, observed = info
        key = old["preset"]["id"]
        record = json.loads((ROOT/"private/figure-targets/derived-v2"/(key+".json")).read_bytes())
        expected = f"{29+i//2}{'ab'[i%2]}"
        if (pair["retinal_figure"]!=expected or record["preset_id"]!=key
                or not key.startswith("fig"+expected[:-1])
                or record["angle_annotation_method"]!="dominant_angular_profile_bin_center"):
            raise ValueError("Panel order or annotation changed")
        target = np.frombuffer(base64.b64decode(record["binary_mask"]), np.uint8).reshape(SIDE, SIDE)>0
        baseline = decode_frame(old)>0
        check = registration_score(baseline, target)
        discrepancy = max(abs(check[k]-old["source_comparison"][k]) for k in LIMITS)
        if discrepancy>1e-10 or sorted(check["failed_metrics"])!=sorted(old["acceptance"]["failed_metrics"]):
            raise ValueError(f"{expected} fails parity with Rust metrics")
        offset = registration_offset(box, record)
        item = dict(id=key, retinal_figure=expected, cortical_figure=pair["cortical_figure"],
                    independent_mask=pack(independent), independent=registration_score(independent, target),
                    rust_v3=check, rust_metric_max_abs_error=discrepancy)
        if observed is None:
            mask, params = scalar_registered(model, target, offset)
            if expected=="29b":
                item["alias_control"] = dict(angular_order=36, profile_bins=24, period_deg=10.,
                                             rust_phase_error_deg=harmonic_delta(baseline,target,36),
                                             registered_phase_error_deg=harmonic_delta(mask,target,36))
        else:
            angle = np.pi/4 if expected=="34b" else 0.
            delta, cost = radial_origin(model, *observed, angle)
            points, axes = sites(model, delta)
            mask = render_segments(points, axes, length, width, offset)
            constant = render_segments(points, axes, length, constant_width, offset, scale_width=False)
            item["constant_width_control"] = registration_score(constant, target)
            params = dict(log_radius_shift=delta, phase_cost=cost, length_at_unit_radius=length,
                          width_at_unit_radius=width, control_width_px=constant_width,
                          fixed_length_at_unit_radius=prior[0], fixed_width_at_unit_radius=prior[1],
                          axial_error_deg=pair["mean_axial_error_deg"])
            if expected=="34b":
                changed = render_segments(points, axes+angle, length, width, offset)
                item["axis_counterfactual"] = dict(rotation_deg=45.,
                                                    **registration_score(changed, target))
        params["center_offset_px"] = offset.tolist()
        item.update(parameters=params, generated_mask=pack(mask),
                    registered=registration_score(mask, target))
        rows.append(item)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    import fitz
    from stability_targets import SOURCE
    holdout = json.loads((ROOT/"reports/bressloff-holdout.json").read_bytes())["panels"]
    previous = json.loads((ROOT/"reports/figure-targets/bressloff-generated-stills.json").read_bytes())["stills"]
    with fitz.open(SOURCE) as doc:
        fixed = fixed_models(doc, holdout)
        rows = evaluate(doc, fixed, holdout, previous)
    report = dict(format="bressloff-registration-v1", model_family="bressloff_orientation_hypercolumn",
                  source_key="bressloff-2001", implementation_status="registration and scoring audit",
                  public_claim_level="diagnostic", calibration_claim_allowed=False,
                  rights_status="generated masks and derived metrics only",
                  mask_format="base64 packed row-major, most significant bit first",
                  side=SIDE, panels=rows, limits=LIMITS, generated_mask_arm="registered_in_sample",
                  independent_mask_arm="fixed_convention_cortical_parameters")
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_bytes((result+"\n").encode())
    else:
        print(result)


if __name__=="__main__":
    main()
