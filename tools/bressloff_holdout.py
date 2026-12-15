"""Fit cortical spectra and axial directions, then test retinal transfer.

Run from the root with an authorized local 2001 PDF. No images, per-stroke
measurements, digitized coordinates or private paths enter the result.
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar


TAU = 2*np.pi
PANEL_SIDE = 140.8
ORDERS = (2, 1, 2, 3)  # square, roll, rhombic, hexagon


def fit_axes(angles):
    """Find the smallest evenly spaced axial family supported by the strokes."""
    for order in range(1, 7):
        mean = np.mean(np.exp(2j*order*angles))
        if abs(mean) > 0.95:
            return order, np.angle(mean)/(2*order)
    raise ValueError("No consistent axial family in cortical panel")


def axial_error(angles, order, phase):
    """Mean distance in degrees to the closest learned axial direction."""
    delta = np.angle(np.exp(2j*order*(angles-phase)))
    return float(np.degrees(np.mean(np.abs(delta)))/(2*order))


def refine(estimate, score):
    return float(minimize_scalar(lambda k: -score(k), bounds=(estimate-.75, estimate+.75),
                                 method="bounded").x)


def fit_scalar(field, count):
    """Fit spatial modes using cortical pixels only, in cycles per panel."""
    field = field - field.mean()
    h, w = field.shape
    spectrum = np.abs(np.fft.fft2(field))
    ky = -np.rint(np.fft.fftfreq(h)*h).astype(int)[:, None]
    kx = np.rint(np.fft.fftfreq(w)*w).astype(int)[None, :]
    spectrum[(ky < 0) | ((ky == 0) & (kx <= 0))] = 0.
    result = []
    for _ in range(count):
        j, i = np.unravel_index(spectrum.argmax(), spectrum.shape)
        if spectrum[j, i] < 1e-8:
            raise ValueError("Insufficient independent cortical modes")
        u, v = int(kx[0, i]), int(ky[j, 0])
        line = np.fft.fft(field, axis=0)[j]
        x = TAU*np.arange(w)/w
        estimate = refine(u, lambda k: abs(line @ np.exp(-1j*k*x)))
        result.append((estimate, v))
        spectrum[(kx-u)**2 + (ky-v)**2 <= 9] = 0.
    return result


def scalar_response(field, logs, mode):
    """Evaluate the frozen log-radius slope and angular order on the retina."""
    kx, ky = mode
    angular = np.fft.fft(field - field.mean(), axis=1)[:, ky]/field.shape[1]
    return float(abs(np.mean(angular*np.exp(-1j*kx*logs))))


def lattice_response(xy, mode):
    """Length of a normalized spatial Fourier moment of glyph centers."""
    return float(abs(np.mean(np.exp(-1j*(xy[:, 0]*mode[0]+xy[:, 1]*mode[1])))))


def fit_lattice(xy):
    """Resolve the shortest strong reciprocal vector without a radial phase fit."""
    # High harmonics of a sparse lattice can exceed its first peak.
    # Quantize only for candidate discovery and then use continuous positions.
    indices = np.rint(xy*512/TAU).astype(int) % 512
    occupancy = np.zeros((512, 512))
    np.add.at(occupancy, (indices[:, 1], indices[:, 0]), 1.)
    spec = np.abs(np.fft.fft2(occupancy))/len(xy)
    candidates = []
    for y, x in np.argwhere(spec > 0.35):
        y = int(y)
        x = int(x) if x <= 256 else int(x)-512
        if y > 80 or abs(x) > 80 or (y == 0 and x <= 0):
            continue
        if spec[y, x] < max(spec[y, x-1], spec[y, x+1]):
            continue
        candidates.append((np.hypot(x, y), -spec[y, x], x, y))
    for _, _, u, v in sorted(candidates):
        k = refine(u, lambda x: lattice_response(xy, (x, v)))
        if lattice_response(xy, (k, v)) > 0.45:
            return k, v
    raise ValueError("Cortical panel lacks a resolved lattice")


def scalar_panels(page):
    import fitz
    boxes = sorted((item["bbox"] for item in page.get_image_info()),
                   key=lambda b: (b[0] > page.rect.width/2, b[1]))
    if len(boxes) != 4 or not all(135 < b[2]-b[0] < 155 and 135 < b[3]-b[1] < 155
                                  for b in boxes):
        raise ValueError("Unexpected scalar panel layout")
    for box in boxes:
        bitmap = page.get_pixmap(matrix=fitz.Matrix(4, 4), clip=box, colorspace=fitz.csGRAY)
        yield 1. - np.frombuffer(bitmap.samples, np.uint8).reshape(bitmap.height, bitmap.width)/255.


def retinal_samples(field):
    from scipy.ndimage import map_coordinates
    h, w = field.shape
    logs = np.linspace(np.log(0.15), np.log(0.9), 256)
    theta = TAU*np.arange(720)/720
    xy = np.exp(logs[:, None]+1j*theta)
    samples = map_coordinates(field, [h*(1-xy.imag)/2-.5, w*(1+xy.real)/2-.5], order=1)
    return samples, logs


def stroke_panels(page, retinal):
    paths = page.get_drawings(extended=True)
    clips = {tuple(p["scissor"]) for p in paths if p["type"] == "clip"}
    # Cortical clips enclose a pair. Retinal clips enclose one panel each.
    expected = 4 if page.number in (17, 20) else 2 if page.number == 16 else 8
    if len(clips) != expected:
        raise ValueError("Unexpected vector panel layout")
    strokes = []
    for path in paths:
        if path["type"] != "s":
            continue
        for item in path["items"]:
            if item[0] == "l":
                a, b = np.array(item[1]), np.array(item[2])
                strokes.append([*((a+b)/2), *(b-a)])
    data = np.asarray(strokes)
    # Fig. 33/34 occupy the left column, Fig. 35/36 the right.
    for l, t, r, b in sorted(clips, key=lambda x: (x[0] > page.rect.width/2, x[1])):
        if not (135 < r-l < 155 and (135 < b-t < 145 if retinal else 315 < b-t < 330)):
            raise ValueError("Unexpected PDF clip scale")
        mid = (t+b)/2
        for top, bottom in ([(t, b)] if retinal else [(t, mid), (mid, b)]):
            selected = ((l < data[:, 0]) & (data[:, 0] < r) &
                        (top < data[:, 1]) & (data[:, 1] < bottom))
            x, y, dx, dy = data[selected].T
            angle = np.arctan2(-dy, dx)
            if retinal:
                z = ((x-(l+r)/2) + 1j*((top+bottom)/2-y))/(PANEL_SIDE/2)
                keep = (np.abs(z) >= .15) & (np.abs(z) <= .90) & (np.hypot(dx, dy) > .3)
                xy = np.column_stack((np.log(np.abs(z[keep])), np.angle(z[keep])))
                angle = angle[keep]
            else:
                xy = np.column_stack((x-l, bottom-y))*TAU/PANEL_SIDE
            if len(xy) < 60:
                raise ValueError("Too few reliable line elements")
            yield xy, angle


def decode_frame(frame):
    return np.frombuffer(base64.b64decode(frame["image"]["data_base64"], validate=True),
                         np.uint8).reshape(frame["height"], frame["width"])


def cross_moment(image, stride, offset):
    """Estimate a two-axis glyph family from occupied neighbors of raster centers."""
    h, w = image.shape
    if h != w or stride < 3:
        raise ValueError("Expected square glyph raster with distinct centers")
    x, y = np.meshgrid(*[np.arange(stride//2, w-1, stride)]*2)
    z = x+.5-w/2-offset[0] + 1j*(h/2-y-.5+offset[1])
    mask = (abs(z) >= .15*w/2) & (abs(z) <= .90*w/2) & (image[y, x] > 0)
    if not mask.any():
        raise ValueError("No glyph centers in annulus")
    x, y, theta = x[mask], y[mask], np.angle(z[mask])
    # Four nearest cardinal neighbors vote +1, four diagonals vote -1.
    # A 45-degree rotation changes the sign, and a 90-degree turn preserves it.
    vote = sum((image[y+i, x+j] > 0)*(1 if i*j == 0 else -1)
               for i in [-1, 0, 1] for j in [-1, 0, 1] if i or j)/4
    return np.mean(vote*np.exp(-4j*theta))


def roll_control(frame, mode, phase, transported):
    """Post hoc test on single-mode rhombic rolls. Keep the lattice frozen."""
    params = frame["geometry"]["parameters"]
    moment = cross_moment(decode_frame(frame), params["sample_stride"], params["center_offset_px"])
    if abs(moment) < .1:
        raise ValueError("Rust raster does not support a reliable roll direction")
    generated = np.angle(moment)/4
    # The v3 spiral preset has normal 45 degrees before the fitted rotation.
    # A rhombic constituent roll instead follows its cortical reciprocal vector.
    normal = np.arctan2(mode[1], mode[0])
    corrected = generated + normal - np.radians(45+params["rotation_degrees"])
    return {"cortical_axis_deg": float(np.degrees(phase)),
            "cortical_normal_deg": float(np.degrees(normal)),
            "source_shift_45_error_deg": axial_error(transported, 2, phase+np.pi/4),
            "rust_v3_cross_magnitude": float(abs(moment)),
            "rust_v3_axis_deg": float(np.degrees(generated)),
            "rust_v3_error_deg": axial_error(transported, 2, generated),
            "normal_corrected_error_deg": axial_error(transported, 2, corrected),
            "normal_corrected_shift_45_error_deg": axial_error(transported, 2, corrected+np.pi/4)}


def compare_roll_pair(rolls):
    """Compare even and odd source glyphs without assigning a global rotation."""
    from scipy.spatial import cKDTree
    (x, a), (y, b) = rolls
    distance, index = cKDTree(y).query(x)
    if len(x) != len(y):
        raise ValueError("Unequal roll center counts")
    if len(np.unique(index)) != len(y):
        # Multiple strokes may share a center. Resolve conflicts on position alone.
        from scipy.optimize import linear_sum_assignment
        from scipy.spatial.distance import cdist
        cost = cdist(x, y)
        rows, index = linear_sum_assignment(cost)
        distance = cost[rows, index]
    if distance.max() > .02:
        raise ValueError("Roll centers differ by more than registration tolerance")
    return {"matched_centers": len(x),
            "mean_center_distance": float(distance.mean()),
            "max_center_distance": float(distance.max()),
            "mean_axial_difference_deg": axial_error(a-b[index], 1, 0.)}


def compare(doc, stills):
    # Complete all fitting before reading any retinal panel.
    scalar = [fit_scalar(panel, n) for panel, n in zip(scalar_panels(doc[16]), ORDERS, strict=True)]
    source = [pair for p in (16, 17) for pair in stroke_panels(doc[p], False)]
    vector = [(fit_lattice(points), fit_axes(angles)) for points, angles in source]
    if len(vector) != 12:
        raise ValueError("Expected 12 cortical vector panels")
    holdout = [pair for p in (20, 21) for pair in stroke_panels(doc[p], True)]
    result = []
    for i, (fit, panel) in enumerate(zip(scalar, scalar_panels(doc[19]), strict=True)):
        samples, logs = retinal_samples(panel)
        expected = ("fig29_square_noncontoured", "fig29_roll_noncontoured",
                    "fig30_rhombic_noncontoured", "fig30_hex_noncontoured")[i]
        frame = stills[expected]
        image = decode_frame(frame)
        rendered, _ = retinal_samples(image/255.)
        result.append({
            "cortical_figure": f"{19+i//2}{'ab'[i%2]}",
            "retinal_figure": f"{29+i//2}{'ab'[i%2]}",
            "modes": [{"kx": u, "ky": v, "response": scalar_response(samples, logs, (u, v)),
                       "rust_v3_response": scalar_response(rendered, logs, (u, v)),
                       "adjacent": scalar_response(samples, logs, (u, v+1))}
                      for u, v in fit],
        })
    for i, (((u, v), (order, phase)), (xy, angle)) in enumerate(zip(vector, holdout, strict=True)):
        result.append({
            "cortical_figure": f"{21+i//2}{'ab'[i%2]}",
            "retinal_figure": f"{31+i//2}{'ab'[i%2]}",
            "modes": [{"kx": u, "ky": v, "response": lattice_response(xy, (u, v)),
                       "adjacent": lattice_response(xy, (u, v+1))}],
            "axes": order,
            "mean_axial_error_deg": axial_error(angle-xy[:, 1], order, phase),
            "without_transport_deg": axial_error(angle, order, phase),
        })
        if i in (5, 7):
            key = "fig33_rhombic_even_roll" if i == 5 else "fig34_rhombic_odd_roll"
            result[-1]["roll_control"] = roll_control(
                stills[key], (u, v), phase, angle-xy[:, 1])
    return result, {"cortical_23b_24b": compare_roll_pair(source[5:8:2]),
                    "retinal_33b_34b": compare_roll_pair(holdout[5:8:2])}


def main():
    import fitz
    from bressloff_branches import analyze, compare_stability
    from stability_targets import ROOT, SOURCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Local report, otherwise stdout")
    args = parser.parse_args()
    report = json.loads((ROOT/"reports/figure-targets/bressloff-generated-stills.json").read_bytes())
    if report["format"] != "bressloff-generated-figure-stills-v3":
        raise ValueError("Check generated stills version")
    branches = analyze(json.loads((ROOT/"reports/paper-calibration.json").read_bytes()))
    with fitz.open(SOURCE) as doc:
        panels, pair = compare(doc, {r["preset"]["id"]: r for r in report["stills"]})
        branches["reference_residuals"] = compare_stability(doc)
    result = {"format": "bressloff-holdout-v1",
              "model_family": "bressloff_orientation_hypercolumn",
              "source_key": "bressloff-2001",
              "implementation_status": "cortical-to-retinal transfer",
              "public_claim_level": "diagnostic", "calibration_claim_allowed": False,
              "rights_status": "summary metrics only", "panels": panels,
              "roll_pair": pair, "branches": branches}
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_bytes((encoded+"\n").encode())
    else:
        print(encoded)


if __name__ == "__main__":
    main()
