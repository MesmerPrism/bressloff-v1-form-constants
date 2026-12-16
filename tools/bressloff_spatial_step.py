"""Spatial sensitivity of two slow rates and their centered Fourier vectors."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bressloff_angular_defect import digest
from bressloff_angular_rate import Q, MU, BIAS, SHIFT
from bressloff_continuum import schedule
from bressloff_cross_budget import verify
from bressloff_refinement_budget import compare, endpoint, integrate, read
from bressloff_spatial_rates import BENCHMARK


GRIDS = {351:118, 387:119, 423:120}
MODES = ("first", "neighbor")
FORECAST_SHA256_CRLF = "7dedeed2421085241431b8cbb8992f58c6aee311abf54c437ea4b47142c84140"
FORECAST_SHA256 = "3447cb9cceb49de991d58fdc887a18f37fc3078f08a075d7e54054c177d2f13b"


def frozen_predictions():
    path = Path(__file__).resolve().parents[1] / "reports/bressloff-spatial-tail.json"
    return checked_forecast(path.read_bytes())


def checked_forecast(data):
    """Keep the original Windows freeze and its LF checkout equivalent pinned."""
    data = data.replace(b"\r\n", b"\n")
    if (hashlib.sha256(data).hexdigest() != FORECAST_SHA256 or
            hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest() != FORECAST_SHA256_CRLF):
        raise ValueError("the prospective N423 report has changed")
    return {k:v["primary_prediction"] for k,v in json.loads(data)["fits"].items()}


def score(prediction, observation):
    a,b = prediction["interval"]
    y,r = observation["rate"],observation["radius"]
    p,limit = prediction["estimate"],prediction["asymptote"]
    if not (np.isfinite([a,b,p,limit,y,r]).all() and a <= p <= b and 0 <= r < abs(y)):
        raise ValueError("invalid forecast or observation")
    distance = max(0.,a-(y+r),y-r-b)
    return dict(predicted=p, observed=y, signed_error=y-p, relative_error=abs(y-p)/abs(y),
                point_in_forecast_band=a <= y <= b, intervals_overlap=distance == 0.,
                distance_between_intervals=distance, forecast_interval=[a,b],
                observation_interval=[y-r,y+r], predicted_limit=limit,
                projected_remaining_fraction=abs(limit-y)/abs(y))


def motion(x, y):
    """Compare real, Euclidean-normalized, centered Fourier eigenvectors."""
    n, m = x.shape[0], y.shape[0]
    if (x.ndim != 3 or y.ndim != 3 or x.shape[1] != n or y.shape[1] != m
            or x.shape[2] != y.shape[2] or m <= n or m % 2 != 1 or n % 2 != 1
            or any(not np.isrealobj(v) or not abs(np.linalg.norm(v)-1.) <= 1e-12
                   for v in (x,y))):
        raise ValueError("need nested odd square grids and real unit vectors")
    i = (m-n)//2
    inside = y[i:-i,i:-i]
    dot = float(np.einsum("ijk,ijk->", x, inside))
    delta = float(np.linalg.norm(inside - np.copysign(1.,dot)*x))
    # Sum disjoint strips directly to avoid subtracting nearly equal norms.
    strips = (y[:i], y[-i:], y[i:-i,:i], y[i:-i,-i:])
    shell2 = sum(float(np.linalg.norm(v))**2 for v in strips)
    total = delta**2 + shell2
    if abs(total - (2.-2.*abs(dot))) > 2e-11:
        raise ValueError("centered padding identity failed")
    return dict(absolute_cosine=abs(dot), retained_change_norm=delta,
                shell_norm=shell2**.5, squared_change=total,
                shell_fraction_of_squared_change=shell2/total if total else None)


def input_for(n, mode):
    if n not in GRIDS or mode not in MODES:
        raise ValueError("unknown input")
    field = read(f"spatial-{n}")
    modes = read(f"spatial-modes-{n}")
    selected = modes[mode]
    for record in (field, modes, selected):
        for key,value in dict(n=n,m=96,p=3*n,q=Q,mu=MU,bias=BIAS,
                              aperture_nodes=schedule(Q,n)["nodes"]).items():
            if record.get(key) != value:
                raise ValueError(f"{key} mismatch at N{n}")
    h = field["output_sha256"]
    if (not field["stationary_solve_performed"] or field["fine_diagnostic_p"] != 5*n
            or not 0 <= field["fresh_map_validation"]["max"] <= 1.e-12
            or not 0 <= field["fine_residual_diagnostic"]["max"] <= 1.e-12
            or selected["input"]["sha256"] != h or selected["status"] != "converged"
            or not selected["output_written"] or selected["shift"] != list(SHIFT)
            or modes["shift"] != list(SHIFT)):
        raise ValueError("failed field or shift check")
    pair = selected["eigenpair"]
    checks = ["eigen_residual"]
    if mode == "neighbor":
        if (selected["saved_mode"]["sha256"] != modes["first"]["eigenpair"]["vector_sha256"]
                or not abs(pair["d_weighted_orthogonality"]) < 1e-10):
            raise ValueError("deflation mismatch")
        checks = ["original_full_unprojected_residual","projected_residual"]
    if any(not 0 <= pair[k] < 1.e-11 for k in checks):
        raise ValueError("failed solver residual")
    if n > 351:
        old = read(f"spatial-modes-{n-36}")[mode]
        if (field["input_sha256"] != old["input"]["sha256"]
                or selected["warm_start"]["sha256"] != old["eigenpair"]["vector_sha256"]):
            raise ValueError("different continuation seed")
    folder = f"Figure38-{GRIDS[n]}"
    vector = f"{folder}/spatial_modes_{n}/{mode}-{n}.npy"
    return endpoint(n,96,h,vector,pair), f"{folder}/spatial_{n}/m96-{n}.npy"


def movement(root,n,mode):
    vectors = []
    for grid in (n-36,n):
        row,_ = input_for(grid,mode)
        path = root / row["vector"]
        if digest(path) != row["vector_sha256"]:
            raise ValueError("vector hash mismatch")
        v = np.load(path,allow_pickle=False,mmap_mode="r")
        if v.shape != (grid,grid,96) or v.dtype != np.float64:
            raise ValueError("unexpected vector grid")
        vectors.append(v)
    return motion(*vectors)


def assemble(root, transfers):
    previous = read("cross-budget")
    rows, changes = {}, {}
    for mode in MODES:
        for n in GRIDS:
            item, source = input_for(n, mode)
            key = f"{n}-{mode}"
            row = (transfers[mode] if n == 423 else previous["rows"][f"{n}-96-{mode}"])
            if any(row[k] != item[k] for k in ("rate","residual","n","m","vector_sha256","field_sha256")):
                raise ValueError(f"{key} integration mismatch")
            if n == 423:
                verify(item,source,row)
            rows[key] = row
            if n == 351:
                continue
            comparison = compare(rows[f"{n-36}-{mode}"],row)
            if n == 387 and comparison != previous["comparisons"]["spatial_387"][mode]:
                raise ValueError("1.19 baseline mismatch")
            changes[key] = dict(comparison=comparison, motion=movement(root,n,mode))
    predicted = frozen_predictions()
    return dict(format="bressloff-spatial-step-v1",
                model_family="bressloff_orientation_hypercolumn",source_key="bressloff-2001",
                implementation_status="paired spatial steps with mode shape checks",
                public_claim_level="conditional numerical diagnostic",
                rights_status="generated summary metrics only", calibration_claim_allowed=False,
                stability_claim_allowed=False, q=Q,mu=MU,bias=BIAS,shift=list(SHIFT),
                benchmark=BENCHMARK, rows=rows,changes=changes,
                forecast_sha256_lf=FORECAST_SHA256,
                forecast_sha256_crlf=FORECAST_SHA256_CRLF,
                forecast={k:score(predicted[k],rows[f"423-{k}"]) for k in MODES},
                limits=["Fixed finite bands at M96 and a single shift.",
                        "Integration estimates exclude equilibrium error, truncation and rounding.",
                        "Euclidean overlaps do not establish spectral ordering or uniqueness.",
                        "The forecast uses a heuristic band and assumes a leading inverse-N term.",
                        "The new Fourier shell does not measure the entire omitted tail."],
                reproducible_cli="python tools/bressloff_spatial_step.py --root . --out replay/spatial-step.json")


def run(root):
    transfers = {}
    for mode in MODES:
        item, source = input_for(423,mode)
        transfers[mode] = integrate(item,root,source)
    return assemble(root,transfers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.root)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
