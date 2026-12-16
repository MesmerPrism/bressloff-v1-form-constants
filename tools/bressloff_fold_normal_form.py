"""Local saddle-node normal-form diagnostics at the locked Figure 38 fold root."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.fft import ifft2, ifftshift
from scipy.sparse.linalg import LinearOperator, eigs

import bressloff_sectors as sectors
from bressloff_oversample import Padded, b
from bressloff_orientation_stability import Restricted

PAUSE_DEFAULT = Path("Figure38-121/PAUSE")
H_STEPS = (1e-3, 5e-4, 2.5e-4, 1.25e-4)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pause(marker):
    if marker and Path(marker).exists():
        raise RuntimeError(f"pause marker present: {marker}")


def status(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(f"{key}={value}" for key, value in values.items()) + "\n", encoding="utf-8")


def load_locked(report_path, field_dir):
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    if report.get("format") != "bressloff-fold-refinement-v1":
        raise ValueError("unexpected locked report")
    rep = next(x for x in report["representatives"] if x["label"] == "root-n25")
    path = Path(field_dir) / rep["field"]["path"]
    if sha256(path) != rep["field"]["sha256"]:
        raise ValueError("locked root hash mismatch")
    field = np.load(path, allow_pickle=False)
    if tuple(field.shape) != (25, 25, 48) or rep["field"]["shape"] != list(field.shape):
        raise ValueError("locked root shape mismatch")
    return report, field, rep["field"]


def shape_mode(a, field):
    operator_field = sectors.Field(a, field)
    block = Restricted(operator_field, (0.0, 0.0))
    rate, err, vector = block.leading()
    state = ifft2(ifftshift(vector, axes=(0, 1)), axes=(0, 1), norm="forward").real
    parity = float(np.linalg.norm(state - b.even(state)) / np.linalg.norm(state))
    state = b.even(state)
    state /= np.linalg.norm(state)
    f, slope = b.response(a.lift(field), a.h.bias)
    del f
    full_residual = float(np.linalg.norm(a.derivative(state, slope).ravel() - rate * state.ravel()))
    return float(rate), float(err), state, slope, {"parity_relative": parity, "full_residual": full_residual}


def stationary_map(a, u, excess):
    return a.mu * a.native(b.response(a.lift(u), a.h.bias)[0]) - u


def factor_actions(a, slope, shape):
    # J = D S - I in retained coordinates: S is slope multiplication and
    # D is the symmetric finite-kernel convolution. This makes S v the
    # slope-weighted left-null candidate requested for this factorization.
    def s_action(v):
        return a.project(slope * a.lift(np.asarray(v).reshape(shape))).ravel()

    def d_action(v):
        return (a.mu * a.h.apply(np.asarray(v).reshape(shape))).ravel()

    def jac(v):
        return d_action(s_action(v)) - v

    def adjoint(v):
        return s_action(d_action(v)) - v

    return s_action, d_action, jac, adjoint


def normal_form(a, field, excess, marker, status_path):
    rate, eig_err, v, slope, mode_checks = shape_mode(a, field)
    v = v.ravel(); nrm = np.linalg.norm(v); v /= nrm
    s_action, d_action, jac, adjoint = factor_actions(a, slope, field.shape)
    sv = s_action(v.reshape(field.shape)).ravel()
    normalization = float(sv @ v)
    if not np.isfinite(normalization) or abs(normalization) < 1e-8:
        raise ArithmeticError("singular left/right normalization")
    w = sv / normalization
    right_residual = float(np.linalg.norm(jac(v) - rate * v))
    left_residual = float(np.linalg.norm(adjoint(w)))
    adjoint_identity = float(abs(np.dot(w, jac(v)) - np.dot(adjoint(w), v)))
    f0 = stationary_map(a, field, excess)
    f_excess = a.mu * a.native(b.response(a.lift(field), a.h.bias)[0])
    transversality = float(w @ f_excess.ravel())
    second_rows = []
    for index, h in enumerate(H_STEPS, 1):
        pause(marker)
        plus = stationary_map(a, field + h * v.reshape(field.shape), excess)
        minus = stationary_map(a, field - h * v.reshape(field.shape), excess)
        second = (plus - 2 * f0 + minus) / h ** 2
        b_value = .5 * float(w @ second.ravel())
        second_rows.append({"h": h, "b": b_value, "second_norm": float(np.linalg.norm(second))})
        status(status_path, phase="quadratic-fd", pid=os.getpid(), iterations=index, results=f"h={h}")
    b_value = float((4 * second_rows[1]["b"] - second_rows[0]["b"]) / 3)
    dr = amplitudes_derivative(a.h, field, v.reshape(field.shape))
    curvature = -b_value / transversality / dr ** 2
    return {"shape_rate": rate, "shape_eigen_residual": eig_err, "mode": mode_checks,
            "right_jacobian_residual": right_residual, "left_adjoint_residual": left_residual,
            "adjoint_identity_error": adjoint_identity, "left_normalization": normalization,
            "transversality_a": transversality, "quadratic_b": b_value,
            "quadratic_finite_differences": second_rows,
            "quadratic_richardson_from_h1_h2": b_value, "dr_du_v": dr,
            "predicted_gain_curvature": curvature, "stationary_residual": float(np.max(abs(f0))),
            "left_vector_norm": float(np.linalg.norm(w)), "right_vector_norm": float(np.linalg.norm(v))}


def amplitudes_derivative(h, field, v):
    x, y, z = h.waves.real @ field.ravel() / field.size
    dx, dy, dz = h.waves.real @ v.ravel() / field.size
    del z, dz
    return float(2 * (dx * (y + (h.waves.real @ field.ravel() / field.size)[2]) -
                      x * (dy + (h.waves.real @ v.ravel() / field.size)[2])) / (y + (h.waves.real @ field.ravel() / field.size)[2]) ** 2)


def simplicity(a, field, slope, marker, status_path):
    block = Restricted(sectors.Field(a, field), (0.0, 0.0))
    dim = int(np.prod(block.shape))
    op = LinearOperator((dim, dim), matvec=lambda x: block.action(x.reshape(block.shape)).ravel(), dtype=float)
    values, vectors = eigs(op, k=4, which="LR", ncv=32, tol=2e-11, maxiter=180,
                           v0=np.random.default_rng(42).standard_normal(dim))
    if np.max(abs(values.imag)) >= 1e-11:
        raise ArithmeticError("complex nearby spectrum")
    rates = values.real - 1.
    residuals = [float(np.linalg.norm(op @ vectors[:, i].real - values[i].real * vectors[:, i].real)) for i in range(4)]
    order = np.argsort(rates)[::-1]
    rates = rates[order]; residuals = np.asarray(residuals)[order]
    if max(residuals) >= 1e-9:
        raise ArithmeticError("nearby eigenpair residual failed")
    status(status_path, phase="simplicity", pid=os.getpid(), iterations=1, results="k=4")
    return {"rates": rates.tolist(), "residuals": residuals.tolist(), "leading_to_next_gap": float(rates[0] - rates[1]), "imaginary_max": float(np.max(abs(values.imag)))}


def run(args):
    pause(args.pause_marker)
    work = Path(args.work_dir); work.mkdir(parents=True, exist_ok=True)
    status_path = Path(args.status)
    status(status_path, phase="starting", pid=os.getpid(), iterations=0, results="hash-check")
    prior, field, descriptor = load_locked(args.prior_report, args.prior_dir)
    h = b.Hexagon("even", 25, 48, kernel="finite", bias=.01)
    excess = float(prior["root_n25"]["metrics"]["excess"])
    a = Padded(h, 3 * h.n, excess)
    normal = normal_form(a, field, excess, args.pause_marker, status_path)
    _, slope = b.response(a.lift(field), h.bias)
    simple = simplicity(a, field, slope, args.pause_marker, status_path)
    ratios = [float(row["ratio"]) for row in prior["n25_rows"]]
    gains = [float(row["excess"]) for row in prior["n25_rows"]]
    coeff = np.polyfit(ratios, gains, 2)
    report = {"format": "bressloff-fold-normal-form-v1", "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001", "implementation_status": "local fixed-grid saddle-node transversality and quadratic diagnostic", "public_claim_level": "conditional finite-grid local normal-form diagnostic; no exact fold claim", "rights_status": "generated summary metrics only", "calibration_claim_allowed": False, "stability_claim_allowed": False, "kernel": "finite", "bias": .01, "n": 25, "m": 48, "aperture_nodes": 96, "cell_degrees": 120, "excess": excess, "critical_q": h.c["critical_q"], "critical_mu": h.c["critical_mu"], "branch_descriptor": "positive X<Y unequal inversion-even root from locked fold refinement", "field_normalization": "retained real N x N x M field; Euclidean norm-one shape mode; amplitudes h.waves.real @ u.ravel()/u.size", "map_normalization": "F(u,e)=(1+e) critical_mu K R(u)-u; J=F_u; F_e=critical_mu K R(u)", "factorization": "J=D S-I in retained coordinates, S(v)=project(slope*lift(v)), D(v)=critical_mu*h.apply(v); left candidate w=S(v)/<S(v),v>", "locked_input": {"report": Path(args.prior_report).name, "field": descriptor, "root_report_ratio": prior["root_n25"]["metrics"]["ratio"]}, "normal_form": normal, "simplicity": simple, "independent_gain_fit": {"coefficients_descending": coeff.tolist(), "quadratic_coefficient": float(coeff[0]), "vertex_ratio": float(-coeff[1] / (2 * coeff[0]))}, "curvature_comparison": {"normal_form_predicted_gain_curvature": normal["predicted_gain_curvature"], "independent_gain_fit_quadratic_coefficient": float(coeff[0]), "relative_difference": float((normal["predicted_gain_curvature"] - coeff[0]) / coeff[0])}, "limits": ["The root field and its small nonzero shape rate are approximate finite-grid inputs; this does not establish an exact saddle-node.", "The quadratic coefficient is checked by finite differences of the actual stationary map at fixed q and bias; h-dependence remains part of the evidence.", "Simplicity is checked only among four leading inversion-even eigenvalues at N25 M48.", "The gain fit is the independent five-point N25 M48 fit from the locked report and is not a continuum result."], "reproducible_cli": "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONPATH='tools;' + $env:PYTHONPATH; python tools/bressloff_fold_normal_form.py --prior-report reports/bressloff-fold-refinement.json --prior-dir Figure38-121/fold_refinement --work-dir Figure38-121/fold_normal_form --status Figure38-121/fold_normal_form/status.txt --out reports/bressloff-fold-normal-form.json --pause-marker Figure38-121/PAUSE"}
    Path(args.out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status(status_path, phase="complete", pid=os.getpid(), iterations=len(H_STEPS) + 1, results="quadratic=4 simplicity=k4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior-report", type=Path, required=True); parser.add_argument("--prior-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True); parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True); parser.add_argument("--pause-marker", type=Path, default=PAUSE_DEFAULT)
    run(parser.parse_args())
