"""Stability at corrected 10% fields with a denser spatial response quadrature."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

from bressloff_arc_stability import b, translations
import bressloff_oversample as pad
from bressloff_oversample import Padded
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh


N, M, FINER = 99, 48, 117
CASES = (("restart", 198), ("lower", 198), ("restart", 297), ("restart", 396),
         ("cutoff", 3*FINER))
SEED = 42
STEP = 1.e-5


def observe(op, u):
    h = op.h
    if u.shape != h.mode.shape or u.dtype != np.float64 or not np.isfinite(u).all():
        raise ValueError("Expected finite float64 field on the retained grid")
    residual = float(np.max(abs(op.rhs(u))))
    if not residual < 5.e-12:
        raise ArithmeticError(f"Unresolved stationary equation, max residual {residual}")
    if np.linalg.norm(u) == 0. or b.relative(b.even(u), u) > 1.e-12:
        raise ValueError("Expected a nonzero inversion-even solution")
    x, y, z = h.waves.real@u.ravel()/u.size
    if y*z <= 0.:
        raise ValueError("Unexpected phases of the larger waves")
    native = float((y+z)/2)
    return dict(x=float(x), native_y=native, y=abs(native), ratio=float(x/abs(native)),
                mode_rms=b.mode_rms(u), residual=residual)


def linearize(op, u):
    slope = b.response(op.lift(u), op.h.bias)[1]
    if not (slope > 0).all():
        raise ValueError("A positive response slope is required")
    scale = np.sqrt(slope)

    def apply(v):
        x = scale*v.reshape(scale.shape)
        return (op.mu*scale*op.kernel(x)).ravel()

    # Solve with the identity added. The tolerance stays meaningful for
    # rates near zero. The reported rates include the leak term.
    return LinearOperator((scale.size,)*2, matvec=apply, dtype=float), scale


def eigenpairs(mat, shape, even, count):
    operator = mat
    if even:
        def restrict(x):
            y = b.even(x.reshape(shape)).ravel()
            return b.even((mat@y).reshape(shape)).ravel()

        operator = LinearOperator(mat.shape, matvec=restrict, dtype=float)
    values, vectors = eigsh(operator, k=count, ncv=24, which="LA", tol=2.e-11, maxiter=160,
                            v0=np.random.default_rng(SEED).standard_normal(mat.shape[0]))
    for val, v in zip(values[::-1], vectors.T[::-1]):
        err = np.linalg.norm(mat@v-val*v)
        if not err < 1.e-9 or val <= 0.:
            raise ArithmeticError("Unresolved padded eigenpair")
        yield float(val-1), v, float(err)


def native_check(op, u, v, scale, rate):
    # Every physical right eigenvector with rate != -1 must belong to
    # the retained band. Check it in the native equation independently.
    physical = v.reshape(scale.shape)/scale
    direction = op.project(physical)
    lift_error = b.relative(op.lift(direction), physical)
    delta = direction*(STEP/np.max(abs(direction)))
    diff = (op.rhs(u+delta)-op.rhs(u-delta))/2
    err = np.linalg.norm(diff-rate*delta)/np.linalg.norm(delta)
    if not (lift_error < 1.e-8 and err < 1.e-8):
        raise ArithmeticError("Padded vector failed native finite-difference check")
    return dict(lift_error=float(lift_error), finite_difference_residual=float(err))


def analyze(op, u):
    obs = observe(op, u)
    mat, scale = linearize(op, u)
    q = translations(op.lift(u), scale)
    action = np.stack([mat@t-t for t in q.T], axis=1)
    projected = q.T@action
    tr = dict(residuals=np.linalg.norm(action, axis=0).tolist(),
              rates=np.linalg.eigvalsh((projected+projected.T)/2).tolist())

    def measure(even, count):
        rows = []
        for rate, v, error in eigenpairs(mat, scale.shape, even, count):
            shift = q.T@v
            check = native_check(op, u, v, scale, rate)
            rows.append(dict(rate=rate, eigen_residual=error, translation_share=float(shift@shift),
                             inversion_even_share=float(np.linalg.norm(b.even(v.reshape(scale.shape)))**2),
                             **check))
        return rows

    full = measure(False, 3)
    print("full", full, flush=True)
    even, = measure(True, 1)
    if even["translation_share"] > 1.e-12 or even["rate"] > full[0]["rate"]+1.e-9:
        raise ArithmeticError("Inconsistent inversion-even restriction")
    return dict(field=obs, translations=tr, full=full, even=even)


def check_reference(actual, expected):
    for key in ("x", "native_y", "y", "ratio", "mode_rms"):
        if not np.isclose(actual[key], expected[key], atol=1.e-10, rtol=1.e-8):
            raise ValueError(f"Different corrected field in {key}")


def sign(mode):
    # Conservative reporting rule, not a bound on truncation error.
    threshold = 10*max(mode["eigen_residual"], mode["finite_difference_residual"])
    if abs(mode["rate"]) <= threshold:
        return "unresolved"
    return "positive" if mode["rate"] > 0 else "negative"


def load_states(path, h):
    def filename(key):
        if key[0] == "cutoff":
            return f"cutoff-{FINER}.npy"
        return f"{key[0]}-{key[1]}.npy"

    if path is None:
        calc = b.Solver(h)
        starts = pad.sources()
        fields = {}
        for name, p in CASES:
            if name == "cutoff":
                fine = b.Hexagon("even", FINER, M)
                initial = b.interpolate(fields["restart", 297], fine.mode.shape)
                fields[name, p] = pad.correct(Padded(fine, p), b.Solver(fine), initial)[0]
            else:
                initial = starts[name] if p == 198 else fields[name, p-N]
                fields[name, p] = pad.correct(Padded(h, p), calc, initial)[0]
        return fields
    if path.is_dir():
        return {key: np.load(path/filename(key), allow_pickle=False) for key in CASES}
    with ZipFile(path) as source:
        return {key: np.load(io.BytesIO(source.read(filename(key))), allow_pickle=False)
                for key in CASES}


def references():
    data = json.loads((b.ROOT/"reports/bressloff-oversample.json").read_bytes())
    if (data["format"], data["m"], data["bias"], data["kernel"], data["kind"], data["excess"]) != (
            "bressloff-oversample-v1", M, .01, "finite", "even", .10):
        raise ValueError("Unexpected quadrature reference")
    refs = {(r["name"], r["p"]): r["field"] for r in data["corrections"]
            if r["solved"] and r["n"] == N}
    for r in data["cutoff"]:
        if r["n"] == FINER and r["solved"]:
            refs["cutoff", r["p"]] = r["field"]
    if not all(key in refs for key in CASES):
        raise ValueError("Missing corrected state in quadrature report")
    return refs


def report(fields, metrics):
    rows = []
    for name, p in CASES:
        row = metrics[name, p]
        full = [dict(mode, sign=sign(mode)) for mode in row["full"]]
        even = dict(row["even"], sign=sign(row["even"]))
        rows.append(dict(name=name, n=FINER if name == "cutoff" else N, p=p,
                         field=row["field"], translations=row["translations"],
                         full=full, even=even))
    control = b.relative(fields["lower", 198], fields["restart", 198])
    return dict(format="bressloff-oversample-stability-v1",
                model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", source_url="https://doi.org/10.1098/rstb.2000.0769",
                implementation_status="padded response Jacobian on the retained Fourier band",
                public_claim_level="conditional numerical diagnostic", calibration_claim_allowed=False,
                rights_status="generated summary metrics only", reference="bressloff-oversample-v1",
                n=N, m=M, kind="even", bias=.01, kernel="finite", cell_degrees=120, excess=.10,
                seed=SEED, max_perturbation=STEP, eigen_tolerance=2.e-11,
                sign_rule="unresolved within ten times the larger spectral or finite difference residual",
                lower_vs_restart_198=control, rows=rows)


def study(path=None):
    h = b.Hexagon("even", N, M)
    refs = references()
    fields = load_states(path, h)
    metrics = {}
    for name, p in CASES:
        op = Padded(b.Hexagon("even", FINER, M) if name == "cutoff" else h, p)
        u = fields[name, p]
        check_reference(observe(op, u), refs[name, p])
        print(name, p, flush=True)
        metrics[name, p] = analyze(op, u)
    return report(fields, metrics)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--states", type=Path, help="Optional directory or ZIP of corrected native fields")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    data = study(args.states)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())
