"""Rate sensitivity for two spatial bands crossed with two angular grids, plus N387."""
import argparse
import json
import math
from pathlib import Path

from bressloff_angular_rate import Q, MU, BIAS, SHIFT
from bressloff_continuum import schedule
from bressloff_refinement_budget import compare, endpoint, integrate, read
from bressloff_spatial_rates import BENCHMARK


MODES = ("first", "neighbor")
NEW = ("279-96-neighbor", "279-120-first", "279-120-neighbor", "387-96-first", "387-96-neighbor")


def interaction(a, b, c, d):
    """Signed change in the angular increment between coarse and fine spatial grids."""
    corners = [(r["n"], r["m"]) for r in (a, b, c, d)]
    if corners != [(243, 96), (279, 96), (243, 120), (279, 120)]:
        raise ValueError("unmatched or misordered resolution rectangle")
    for record in (a, b, c, d):
        if not (math.isfinite(record["rate"]) and
                0 <= record["residual"] <= record["radius"] < abs(record["rate"])):
            raise ValueError("invalid rate uncertainty")
    signed = (d["rate"] - b["rate"]) - (c["rate"] - a["rate"])
    error = sum(row["radius"] for row in (a, b, c, d))
    base, radius = abs(d["rate"]), d["radius"]
    return dict(signed=signed, interval=[signed-error, signed+error],
                includes_zero=abs(signed) <= error,
                relative_abs_interval=[max(0., abs(signed)-error)/(base+radius),
                                       (abs(signed)+error)/(base-radius)])


def verify(expected, source, row):
    t = row["transfer"]
    if (any(row[k] != v for k, v in expected.items()) or row["field"] != source
            or t["n"] != row["n"] or t["m"] != row["m"]
            or t["aperture_nodes"] != schedule(Q, row["n"])["nodes"]
            or t["original_metric_residual"] != row["residual"]
            or t["transferred_radius"] != row["radius"]):
        raise ValueError("integration data do not match the selected eigenpair")


def inputs(label):
    if label not in NEW:
        raise ValueError("unknown eigenpair")
    if label == "279-96-neighbor":
        doc = read("neighbor-budget")
        if (doc["aperture_nodes"] != 2617 or doc["n"] != 279 or doc["m"] != 96
                or doc["input"]["sha256"] != read("angular-polish")["runs"]["279"]["field_sha256"]):
            raise ValueError("invalid N279 reference")
        return (endpoint(279, 96, doc["input"]["sha256"],
                         "Figure38-117/neighbor_budget/neighbor-279-tight.npy", doc["eigenpair"]),
                "Figure38-115/m96-279.npy")
    n, m, kind = label.split("-")
    n, m = int(n), int(m)
    family = "spatial" if n == 387 else "angular"
    field = read(f"{family}-{n}")
    modes = read(f"{family}-modes-{n}")
    for source in (field, modes):
        for key, value in dict(n=n, m=m, p=3*n, q=Q, mu=MU, bias=BIAS,
                               aperture_nodes=schedule(Q, n)["nodes"]).items():
            if source[key] != value:
                raise ValueError(f"{family} {key} mismatch")
    if modes["shift"] != list(SHIFT) or not 0 <= field["fresh_map_validation"]["max"] <= 1.e-12:
        raise ValueError("unexpected shift or unresolved stationary field")
    selected = modes[kind]
    digest = selected.get("input_sha256") or selected["input"]["sha256"]
    if digest != field["output_sha256"] or selected["status"] != "converged" or not selected["output_written"]:
        raise ValueError("mode was not verified on the corrected field")
    pair = selected["eigenpair"]
    checks = ("eigen_residual",) if kind == "first" else ("projected_residual", "original_full_unprojected_residual")
    if any(not 0 <= pair[k] < 1e-11 for k in checks):
        raise ValueError("original or projected residual failed")
    vector = f"Figure38-119/{family}_modes_{n}/{kind}-{n}.npy"
    return endpoint(n, m, digest, vector, pair), f"Figure38-119/{family}_{n}/m{m}-{n}.npy"


def assemble(transfers):
    rows = {}
    for key in NEW:
        item, source = inputs(key)
        verify(item, source, transfers[key])
        rows[key] = transfers[key]
    coarse = read("refinement-budget")
    if (coarse["shift"], coarse["q"], coarse["mu"], coarse["bias"]) != (list(SHIFT), Q, MU, BIAS):
        raise ValueError("unmatched 1.18 settings")
    for row_key, label in (("243","243-96"), ("120","243-120"), ("351","351-96")):
        for mode in MODES:
            r = coarse["rows"][f"{row_key}-{mode}"]
            rows[f"{label}-{mode}"] = {k:r[k] for k in
                ("n","m","rate","residual","radius","field_sha256","vector_sha256")}
    p, = [r for r in read("rate-budget")["rows"] if r["n"] == 279]
    rows["279-96-first"] = dict(n=279, m=96, rate=p["rate"], residual=p["metric_residual"],
                                radius=p["transfer"]["total_radius"], field_sha256=p["field_sha256"],
                                vector_sha256=p["vector_sha256"])
    for label in ("243-96", "243-120", "279-96", "279-120", "351-96", "387-96"):
        a, b = [rows[f"{label}-{mode}"] for mode in MODES]
        if a["field_sha256"] != b["field_sha256"] or a["vector_sha256"] == b["vector_sha256"]:
            raise ValueError("unmatched field or duplicate mode")
    comparisons = {}
    for name, old, new in (("angular_243","243-96","243-120"), ("angular_279","279-96","279-120"),
                           ("spatial_m96","243-96","279-96"), ("spatial_m120","243-120","279-120"),
                           ("spatial_387","351-96","387-96")):
        comparisons[name] = {k:compare(rows[f"{old}-{k}"],rows[f"{new}-{k}"]) for k in MODES}
    interactions = {k:interaction(*(rows[f"{label}-{k}"] for label in
                     ("243-96","279-96","243-120","279-120"))) for k in MODES}
    return dict(format="bressloff-cross-budget-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="paired spatial and angular rate comparisons",
                public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                calibration_claim_allowed=False, stability_claim_allowed=False, shift=list(SHIFT),
                q=Q, mu=MU, bias=BIAS, benchmark=BENCHMARK, rows=rows,
                comparisons=comparisons, interactions=interactions,
                limits=["Fixed finite bands and one shift. Each field is solved separately.",
                        "Integration covers the spatial slope and aperture at finite angular resolution.",
                        "Intervals exclude equilibrium error, truncation and rounding.",
                        "Nearby eigenvalues need not be consecutive or on the same branch."],
                reproducible_cli="python tools/bressloff_cross_budget.py --root . --out replay/cross-budget.json")


def run(root):
    transfers = {}
    for key in NEW:
        item, source = inputs(key)
        transfers[key] = integrate(item, root, source)
    return assemble(transfers)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    data = run(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
