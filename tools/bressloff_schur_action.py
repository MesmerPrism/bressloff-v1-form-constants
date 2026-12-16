"""Actual WIDER finite-band, slope-congruent matrix-free Schur action."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.linalg import null_space
from scipy.signal import resample
from scipy.sparse.linalg import LinearOperator, cg

import bressloff_angular_correct as ac
from bressloff_angular_correct import preconditioned_delta, scaled_type2_candidate
from bressloff_angular_defect import physical_local, retained_fft, spatial_lift
from bressloff_angular_rate import BIAS, MU, Q, make_diagonal
from bressloff_angular_rate import response
from bressloff_continuum import schedule


SHIFT = (0.009003755154396532, 0.004017676080134898)


def exceptional_angular_basis(m):
    theta = np.pi * np.arange(m) / m
    return np.sqrt(2.0 / m) * np.column_stack((np.cos(2 * theta), np.sin(2 * theta)))


def spectral_translation_derivative(value, axis):
    n = value.shape[axis]
    freq = np.rint(np.fft.fftfreq(n) * n)
    multiplier = freq[:, None, None] if axis == 0 else freq[None, :, None]
    return np.fft.ifft2(1j * multiplier * np.fft.fft2(value, axes=(0, 1), norm="forward"),
                        axes=(0, 1), norm="forward")


class ActualFiniteBand:
    """Finite-band H=S-mu*S*D*S in physical perturbation variables."""

    def __init__(self, field, q=Q, mu=MU, bias=BIAS, shift=SHIFT):
        field = np.asarray(field, dtype=float)
        if field.ndim != 3 or field.shape[0] != field.shape[1] or not np.isfinite(field).all():
            raise ValueError("field must be finite N-by-N-by-M")
        self.field = field
        self.n, self.m, self.p = field.shape[0], field.shape[2], 3 * field.shape[0]
        self.q, self.mu, self.bias, self.shift = float(q), float(mu), float(bias), tuple(shift)
        self.order = int(schedule(self.q, self.n)["nodes"])
        self.local = physical_local(self.m)
        self.diagonal = make_diagonal(self.n, self.m, self.q, self.shift, self.order)
        self.slope_lifted = np.empty((self.p, self.p, self.m), dtype=float)
        self.slope_native = np.empty_like(field)
        for k in range(self.m):
            base = spatial_lift(field[..., k], self.p)
            slope = response(base, self.bias)[1]
            self.slope_lifted[..., k] = slope
            self.slope_native[..., k] = np.fft.ifft2(
                retained_fft(slope, self.n), axes=(0, 1), norm="forward").real
        if not np.all(self.slope_lifted > 0):
            raise ValueError("non-positive cached response slope")

    def rebuild_shift(self, shift):
        return ActualFiniteBand(self.field, self.q, self.mu, self.bias, shift)

    def slope_apply(self, value):
        value = np.asarray(value).reshape(self.field.shape)
        result = np.empty_like(value, dtype=complex)
        for k in range(self.m):
            lifted = spatial_lift(value[..., k], self.p)
            result[..., k] = np.fft.ifft2(
                retained_fft(self.slope_lifted[..., k] * lifted, self.n),
                axes=(0, 1), norm="forward")
        return result

    def connectivity_apply(self, value):
        value = np.asarray(value).reshape(self.field.shape)
        band = np.fft.fft2(value, axes=(0, 1), norm="forward")
        return np.fft.ifft2(self.diagonal * band + band @ self.local,
                            axes=(0, 1), norm="forward")

    def H_apply(self, value):
        value = np.asarray(value).reshape(self.field.shape)
        sx = self.slope_apply(value)
        return sx - self.mu * self.slope_apply(self.connectivity_apply(sx))


class SchurComplement:
    """Schur action after pointwise retention of the two exceptional harmonics."""

    def __init__(self, operator, maxiter=300, rtol=1e-10):
        self.operator = operator
        self.basis = exceptional_angular_basis(operator.m)
        self.maxiter, self.rtol = int(maxiter), float(rtol)
        self.last_iterations, self.last_residual = 0, np.nan

    def lift(self, value):
        return np.einsum("...r,mr->...m", value, self.basis)

    def retain(self, value):
        return np.einsum("...m,mr->...r", value, self.basis)

    def project_high(self, value):
        return value - self.lift(self.retain(value))

    def high_apply(self, value):
        return self.project_high(self.operator.H_apply(self.project_high(value)))

    def _solve_high(self, rhs):
        rhs = self.project_high(rhs)
        if not np.any(rhs):
            self.last_iterations, self.last_residual = 0, 0.
            return np.zeros_like(rhs)
        curvature = np.vdot(rhs, self.high_apply(rhs)).real / max(np.vdot(rhs, rhs).real, 1e-300)
        if not np.isfinite(curvature) or curvature <= 0:
            raise ArithmeticError(f"non-positive complementary curvature {curvature}")
        calls = [0]
        def matvec(flat):
            calls[0] += 1
            return self.high_apply(flat.reshape(self.operator.field.shape)).ravel()
        linear = LinearOperator((rhs.size, rhs.size), matvec=matvec, dtype=complex)
        solution, info = cg(linear, rhs.ravel(), rtol=self.rtol, atol=0.0, maxiter=self.maxiter)
        if info != 0:
            raise RuntimeError(f"complement CG failed: {info}")
        solution = solution.reshape(self.operator.field.shape)
        self.last_iterations = calls[0]
        self.last_residual = float(np.linalg.norm(self.high_apply(solution) - rhs) /
                                  max(np.linalg.norm(rhs), 1e-300))
        if self.last_residual > max(20 * self.rtol, 2e-8):
            raise ArithmeticError(f"complement residual too large: {self.last_residual}")
        return solution

    def apply(self, value):
        value = np.asarray(value, complex).reshape((self.operator.n, self.operator.n, 2))
        lifted = self.lift(value)
        direct = self.retain(self.operator.H_apply(lifted))
        high_rhs = self.project_high(self.operator.H_apply(lifted))
        feedback = self.retain(self.operator.H_apply(self._solve_high(high_rhs)))
        return direct - feedback

    def directional_form(self, value):
        value = np.asarray(value, complex)
        return float(np.vdot(value, self.apply(value)).real / max(np.vdot(value, value).real, 1e-300))

    def hermitian_defect(self, matrix=None):
        if matrix is None:
            return float("nan")
        return float(np.linalg.norm(matrix - matrix.T.conj()) / max(np.linalg.norm(matrix), 1e-300))


def _explicit_matrix(action, size, shape):
    matrix = np.empty((size, size), complex)
    for column in range(size):
        unit = np.zeros(size, complex)
        unit[column] = 1.0
        matrix[:, column] = action(unit.reshape(shape)).ravel()
    return matrix


def assemble_dense_reference(operator):
    """Independent N=3 audit: explicit S and D, then dense Schur solve."""
    shape = operator.field.shape
    size = int(np.prod(shape))
    slope = _explicit_matrix(operator.slope_apply, size, shape)
    connectivity = _explicit_matrix(operator.connectivity_apply, size, shape)
    hessian = slope - operator.mu * slope @ connectivity @ slope
    retained = np.kron(np.eye(operator.n * operator.n), exceptional_angular_basis(operator.m))
    high = null_space(retained.T.conj())
    rr = retained.T.conj() @ hessian @ retained
    rh = retained.T.conj() @ hessian @ high
    hh = high.T.conj() @ hessian @ high
    schur = rr - rh @ np.linalg.solve(hh, rh.T.conj())
    rng = np.random.default_rng(99)
    probe = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return {"slope": slope, "connectivity": connectivity, "hessian": hessian,
            "schur": schur, "independent_matrix_free_slope_error": float(
                np.linalg.norm(operator.slope_apply(probe).ravel() - slope @ probe.ravel()) /
                np.linalg.norm(slope @ probe.ravel())),
            "independent_matrix_free_connectivity_error": float(
                np.linalg.norm(operator.connectivity_apply(probe).ravel() - connectivity @ probe.ravel()) /
                np.linalg.norm(connectivity @ probe.ravel())),
            "dense_hermitian_defect": float(np.linalg.norm(schur-schur.T.conj()) /
                                             max(np.linalg.norm(schur), 1e-300)),
            "dense_min_eigenvalue": float(np.linalg.eigvalsh((schur+schur.T.conj())/2).min())}


def stationary_components(n):
    """Unshifted stationary map components owned by bressloff_angular_correct."""
    order = int(schedule(Q, n)["nodes"])
    diagonal, local = ac.correction_operator(n, Q, MU, BIAS, order)
    return diagonal, local, order


def nonlinear_residual(field, response_grid=None, return_slope=False):
    """Unshifted ac.rhs with a fixed N-band and selectable response grid."""
    field = np.asarray(field, float)
    n, m = field.shape[0], field.shape[2]
    if m != 96:
        raise ValueError("correction path requires M=96")
    diagonal, local, _ = stationary_components(n)
    p = 3*n if response_grid is None else int(response_grid)
    return ac.rhs(field, n, p, Q, MU, BIAS, diagonal, local, return_slope=return_slope)


def periodize_even(value):
    """Apply the exact inversion periodization used by the stationary corrector."""
    return 0.5 * (value + np.roll(value[::-1, ::-1], (1, 1), (0, 1)))


def metrics(value):
    return {"max": float(np.max(np.abs(value))), "rms": float(np.sqrt(np.mean(value * value))),
            "finite": bool(np.isfinite(value).all())}


def correct_field(initial, work, pause, tolerance=1e-12, max_steps=200, *, factor=3):
    x = periodize_even(initial.copy())
    diagonal, local, _ = stationary_components(x.shape[0])
    history_x, history_d, rows = [], [], []
    for iteration in range(max_steps):
        if pause.is_file():
            raise RuntimeError("PAUSE marker appeared")
        residual, slope = ac.rhs(x, x.shape[0], factor*x.shape[0], Q, MU, BIAS, diagonal, local, return_slope=True)
        current = metrics(residual)
        rows.append(dict(iteration=iteration, phase="pre", **current))
        work.write_text(f"running; pid={os.getpid()}; iterations={iteration}; results=correction {current}\n", encoding="utf-8")
        if current["max"] < tolerance:
            return x, rows
        delta = 0.5 * preconditioned_delta(residual, slope, physical_local(96), MU)
        history_x.append(x.copy()); history_d.append(delta.copy())
        candidate, count, regularizer = scaled_type2_candidate(x, delta, history_x, history_d, memory=6)
        candidate = periodize_even(candidate)
        candidate_residual = ac.rhs(candidate, x.shape[0], factor*x.shape[0], Q, MU, BIAS, diagonal, local)
        if np.sqrt(np.mean(candidate_residual**2)) >= current["rms"]:
            candidate = periodize_even(x + 0.5 * delta)
            candidate_residual = ac.rhs(candidate, x.shape[0], factor*x.shape[0], Q, MU, BIAS, diagonal, local)
        if np.sqrt(np.mean(candidate_residual**2)) >= current["rms"]:
            rows.append(dict(iteration=iteration, phase="stalled", **metrics(residual), history=count, regularizer=regularizer))
            return x, rows
        rows[-1].update(accepted=True, history=count, regularizer=regularizer)
        x = candidate
    return x, rows + [dict(iteration=max_steps, phase="limit", **metrics(ac.rhs(x, x.shape[0], factor*x.shape[0], Q, MU, BIAS, diagonal, local)))]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_stationary(field):
    if field.shape != (15,15,96) or not np.any(field) or not np.isfinite(field).all():
        raise ValueError("expected a finite nonzero N15 M96 stationary field")
    if not np.max(np.abs(nonlinear_residual(field))) < 1e-12:
        raise ValueError("3N correction failed")


def run(input_path, output_path, work_dir, n=15):
    work_dir.mkdir(parents=True, exist_ok=True)
    status = work_dir / "status.txt"
    pause = work_dir.parent / "PAUSE"
    if pause.is_file():
        raise RuntimeError("PAUSE marker present before launch")
    status.write_text(f"started; pid={os.getpid()}; iterations=0; results=loading\n", encoding="utf-8")
    source = np.load(input_path, allow_pickle=False)
    if source.shape != (243, 243, 96) or not np.isfinite(source).all() or not np.any(source):
        raise ValueError("expected verified nonzero Figure38-115 M96 N243 field")
    budget = Path(__file__).resolve().parents[1] / "reports/bressloff-cross-budget.json"
    expected = json.loads(budget.read_bytes())["rows"]["243-96-first"]["field_sha256"]
    if n != 15 or sha256(input_path) != expected:
        raise ValueError("expected the archived N243 input for the N15 test")
    initial = resample(resample(source, n, axis=0), n, axis=1).astype(float)
    corrected, correction_rows = correct_field(initial, status, pause)
    require_stationary(corrected)
    corrected_path = work_dir / "corrected-n15.npy"
    np.save(corrected_path, corrected, allow_pickle=False)
    op = ActualFiniteBand(corrected)
    schur = SchurComplement(op, maxiter=300, rtol=1e-10)
    rng = np.random.default_rng(38120)
    value = rng.normal(size=(n, n, 2)) + 1j*rng.normal(size=(n, n, 2))
    result = schur.apply(value)
    status.write_text(f"running; pid={os.getpid()}; iterations={schur.last_iterations}; results=dense-reference\n", encoding="utf-8")
    small = ActualFiniteBand(corrected[:3, :3, :])
    dense = assemble_dense_reference(small)
    small_schur = SchurComplement(small, maxiter=300, rtol=1e-10)
    small_value = rng.normal(size=(3, 3, 2)) + 1j*rng.normal(size=(3, 3, 2))
    dense_action_error = float(np.linalg.norm(small_schur.apply(small_value).ravel() - dense["schur"] @ small_value.ravel()) /
                               np.linalg.norm(dense["schur"] @ small_value.ravel()))
    zero = op.rebuild_shift((0.0, 0.0))
    zero_schur = SchurComplement(zero, maxiter=300, rtol=1e-10)
    translations = [spectral_translation_derivative(corrected, axis) for axis in (0, 1)]
    full_translation = [float(np.linalg.norm(zero.H_apply(t))/max(np.linalg.norm(t),1e-300)) for t in translations]
    retained_h = [float(np.linalg.norm(zero_schur.retain(zero.H_apply(t)))/max(np.linalg.norm(zero_schur.retain(t)),1e-300)) for t in translations]
    schur_translation = [float(np.linalg.norm(zero_schur.apply(zero_schur.retain(t)))/max(np.linalg.norm(zero_schur.retain(t)),1e-300)) for t in translations]
    defect5 = metrics(nonlinear_residual(corrected, response_grid=5*n))
    final3 = metrics(nonlinear_residual(corrected))
    report = {
        "format":"bressloff-schur-action-v3", "model_family":"bressloff_orientation_hypercolumn", "source_key":"bressloff-2001",
        "implementation_status":"actual WIDER triangular finite-band slope-congruent Schur action with independent dense N3 audit",
        "public_claim_level":"small finite-grid operator diagnostic; no stability claim", "rights_status":"generated summary metrics only",
        "calibration_claim_allowed":False, "stability_claim_allowed":False,
        "input":{"path":"Figure38-115/m96-243.npy", "sha256":sha256(input_path), "shape":list(source.shape), "verified_nonzero":True},
        "correction":{"method":"bressloff_angular_correct preconditioned Type-II components with inversion periodization", "grid_n":n, "corrected_nonzero":bool(np.any(corrected)), "converged_3n_max_below_1e-12":bool(final3["max"] < 1e-12), "residual_rows":correction_rows, "corrected_field":"Figure38-120/schur_action/corrected-n15.npy", "corrected_field_sha256":sha256(corrected_path), "final_3n_residual":final3, "final_5n_residual_same_n_band":defect5},
        "operator":{"spatial_n":n,"orientations":96,"response_grid":"3N compressed slope","q":Q,"mu":MU,"bias":BIAS,"shift":list(SHIFT),"aperture_nodes":op.order,"diagonal":"bressloff_angular_rate.make_diagonal with schedule(Q,N)['nodes']","local":"bressloff_angular_rate.physical_local"},
        "congruence":"H=S-MU*S*D*S=-S*J on physical perturbations. The retained physical space is not identified with E in C=S^-1-MU*D; they differ by slope congruence, so no positivity is borrowed between them.",
        "checks":{"matrix_free_vs_independent_dense_N3":dense_action_error,"dense_slope_reference_error":dense["independent_matrix_free_slope_error"],"dense_connectivity_reference_error":dense["independent_matrix_free_connectivity_error"],"dense_schur_hermitian_defect":dense["dense_hermitian_defect"],"dense_schur_min_eigenvalue":dense["dense_min_eigenvalue"],"cg_iterations":schur.last_iterations,"cg_residual":schur.last_residual,"random_directional_form":schur.directional_form(value),"zero_shift_rebuilt_full_translation_residuals":full_translation,"zero_shift_rebuilt_retain_H_translation_residuals":retained_h,"zero_shift_rebuilt_schur_translation_residuals":schur_translation},
        "inverse_distinction":{"compressed_slope_inverse":"not formed; complementary solve is projected H inverse in physical variables","projected_inverse_slope":"not substituted; S^-1 and P_H S^-1 P_H are different operations"},
        "continuum_vs_discretization":"All values are finite N=15/M=96 with a separate N=3 dense audit and 5N defect. No continuum inference follows.",
        "limits":["N3 dense reference is an audit, not a stability bound.","The corrected N15 field is obtained from a generated N243 M96 input by periodic resampling and bounded correction.","No calibration, Floquet, or full-spectrum stability claim is allowed."],
        "reproducible_cli":"$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONPATH='tools'; python tools/bressloff_schur_action.py --input Figure38-115/m96-243.npy --work Figure38-120/schur_action --out reports/bressloff-schur-action.json --n 15"
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    status.write_text(f"finished; pid={os.getpid()}; iterations={schur.last_iterations}; results=verified; report={output_path.as_posix()}\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True); parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True); parser.add_argument("--n",type=int,default=15)
    args=parser.parse_args(); run(args.input,args.out,args.work,args.n)
