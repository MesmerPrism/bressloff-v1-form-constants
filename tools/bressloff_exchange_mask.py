"""Bounded N31/M48 comparison of square and exchange-closed Fourier masks."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.fft import fft2, fftshift, ifft2, ifftshift
from scipy.sparse.linalg import LinearOperator, eigs, gmres


def square_mask(n):
    return np.ones((n, n), dtype=bool)


def reflection_invariant_mask(n):
    r = n // 2
    k = np.arange(-r, r + 1)
    return (np.abs(k[:, None]) <= r) & (np.abs(k[None, :]) <= r) & (np.abs(k[:, None] - k[None, :]) <= r)


def mask_closed_under_exchange(mask):
    """The frequency permutation induced by u[i,j,k]->u[i,-i-j,-k]."""
    n = mask.shape[0]
    r = n // 2
    k = np.arange(-r, r + 1)
    ii, jj = np.meshgrid(k, k, indexing="ij")
    ti, tj = ii - jj, -jj
    source = np.zeros_like(mask)
    valid = (np.abs(ti) <= r) & (np.abs(tj) <= r)
    source[valid] = mask[ti[valid] + r, tj[valid] + r]
    return bool(np.array_equal(mask, source))


def exchange_physical(field):
    field = np.asarray(field)
    n, n2, m = field.shape
    if n != n2:
        raise ValueError("exchange requires a square spatial field")
    i = np.arange(n)[:, None, None]
    j = np.arange(n)[None, :, None]
    k = np.arange(m)[None, None, :]
    return field[i, (-i - j) % n, (-k) % m]


def parity_metrics(vector):
    exchanged = exchange_physical(vector)
    norm = max(float(np.linalg.norm(vector)), 1.e-300)
    return {"even_residual": float(np.linalg.norm(vector - exchanged) / norm),
            "odd_residual": float(np.linalg.norm(vector + exchanged) / norm),
            "even_share": float(np.linalg.norm((vector + exchanged) / 2.) ** 2 / norm ** 2),
            "odd_share": float(np.linalg.norm((vector - exchanged) / 2.) ** 2 / norm ** 2)}


def centered_spectrum(field):
    return fftshift(fft2(field, axes=(0, 1), norm="forward"), axes=(0, 1))


def centered_physical(spectrum):
    return ifft2(ifftshift(spectrum, axes=(0, 1)), axes=(0, 1), norm="forward").real


def apply_mask(field, mask):
    z = centered_spectrum(field)
    z *= mask[:, :, None]
    return centered_physical(z)


def inversion_even(field):
    """Project physical spatial indices under (i,j,k)->(-i,-j,k)."""
    reversed_field = np.roll(field[::-1, ::-1, :], (1, 1), axis=(0, 1))
    return .5 * (field + reversed_field)


def project_field(field, mask):
    return inversion_even(apply_mask(field, mask))


def inversion_defect(field):
    norm = max(float(np.linalg.norm(field)), 1.e-300)
    return float(np.linalg.norm(field - inversion_even(field)) / norm)


def projected_newton_output(raw, mask):
    return project_field(raw, mask)


def projected_residual(raw, mask):
    return project_field(raw, mask)


def exchange_commutator(operator, vector):
    norm = max(float(np.linalg.norm(vector)), 1.e-300)
    return float(np.linalg.norm(operator(exchange_physical(vector)) -
                                 exchange_physical(operator(vector))) / norm)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class MaskedOperator:
    def __init__(self, base, mask, gain):
        self.base, self.mask, self.gain = base, mask, gain
        self.p5 = None

    def project(self, value):
        return project_field(value, self.mask)

    def rhs(self, value):
        value = self.project(value)
        return self.project(self.base.rhs(value))

    def correct(self, value, limit=12):
        value = self.project(value)
        history = []
        best, minimum = value.copy(), np.inf
        for _ in range(limit + 1):
            residual = self.rhs(value)
            error = float(np.max(np.abs(residual)))
            history.append(error)
            if error < minimum:
                best, minimum = value.copy(), error
            if error < 2.e-13:
                return value, history
            if not np.isfinite(error):
                break
            slope = self.base.b.response(self.base.lift(value), self.base.h.bias)[1]

            def action(x):
                # The identity term acts on raw x; only K D P x is projected.
                v = x.reshape(value.shape)
                output = self.base.mu * self.base.native(slope * self.base.lift(self.project(v)))
                return (v - projected_newton_output(output, self.mask)).ravel()

            jac = LinearOperator((value.size, value.size), matvec=action, dtype=float)
            step, status = gmres(jac, residual.ravel(), rtol=2.e-7, atol=1.e-12,
                                 restart=100, maxiter=10)
            if status:
                break
            value = self.project(value + step.reshape(value.shape))
        error = ArithmeticError(f"bounded correction failed: {history}")
        error.history = history
        error.best_value = best
        raise error

    def modes(self, value, count=2):
        slope = self.base.b.response(self.base.lift(value), self.base.h.bias)[1]

        def action(x):
            raw = x.reshape(value.shape)
            v = self.project(raw)
            # Give the excluded complement a negative sentinel eigenvalue so
            # zero modes cannot displace the leading inversion-even modes.
            return (projected_residual(self.base.derivative(v, slope), self.mask)
                    - (raw - v)).ravel()

        mat = LinearOperator((value.size, value.size), matvec=action, dtype=float)
        start = self.project(np.random.default_rng(42).standard_normal(value.shape)).ravel()
        vals, vecs = eigs(mat, k=count, which="LR", ncv=36, tol=1.e-13, maxiter=240, v0=start)
        order = np.argsort(vals.real)[::-1]
        rows = []
        for rank, index in enumerate(order, 1):
            if abs(vals[index].imag) >= 1e-10:
                raise ArithmeticError("complex eigenvalue in real mode comparison")
            rate = float(vals[index].real)
            vector = vecs[:, index].real.reshape(value.shape)
            vector /= np.linalg.norm(vector)
            eig_res = float(np.linalg.norm(action(vector.ravel()) - rate * vector.ravel()))
            p3 = self.base.__class__(self.base.h, 3 * self.base.h.n, self.gain)
            p5 = self.base.__class__(self.base.h, 5 * self.base.h.n, self.gain)
            slope3 = self.base.b.response(p3.lift(value), self.base.h.bias)[1]
            slope5 = self.base.b.response(p5.lift(value), self.base.h.bias)[1]
            three_res = float(np.linalg.norm(projected_residual(p3.derivative(self.project(vector), slope3), self.mask) - rate * vector) /
                              max(np.linalg.norm(vector), 1.e-300))
            five_res = float(np.linalg.norm(projected_residual(p5.derivative(self.project(vector), slope5), self.mask) - rate * vector) /
                             max(np.linalg.norm(vector), 1.e-300))
            unmasked_three_res = float(np.linalg.norm(p3.derivative(vector, slope3) - rate * vector) /
                                       max(np.linalg.norm(vector), 1.e-300))
            unmasked_five_res = float(np.linalg.norm(p5.derivative(vector, slope5) - rate * vector) /
                                      max(np.linalg.norm(vector), 1.e-300))
            raw = self.base.derivative(self.project(vector), slope)
            spec = centered_spectrum(raw)
            outside = ~self.mask
            rows.append({"rank": rank, "rate": rate, "eigen_residual_retained": eig_res,
                         "masked_3N_eigen_residual": three_res, "masked_5N_eigen_residual": five_res,
                         "unmasked_3N_eigen_residual": unmasked_three_res,
                         "unmasked_5N_eigen_residual": unmasked_five_res,
                         "physical_unprojected_parity": parity_metrics(vector),
                         "off_mask_leakage": float(np.linalg.norm(spec[outside]) /
                                                    max(np.linalg.norm(spec), 1.e-300)),
                         "exchange_commutator_relative": self.commutator(vector, slope),
                         "amplitude_norm": float(np.linalg.norm(self.base.h.waves.real @ vector.ravel()))})
        return rows

    def commutator(self, vector, slope):
        def jacobian(v):
            return projected_residual(self.base.derivative(self.project(v), slope), self.mask)
        return exchange_commutator(jacobian, vector)


def make_report(rows, cli):
    comparison = None
    if len(rows) == 2 and all(row.get("status") == "converged" and row.get("modes") for row in rows):
        comparison = {"first_rate_shift_invariant_minus_square": rows[1]["modes"][0]["rate"] - rows[0]["modes"][0]["rate"],
                      "second_rate_shift_invariant_minus_square": rows[1]["modes"][1]["rate"] - rows[0]["modes"][1]["rate"],
                      "field_amplitude_difference_l2": float(np.linalg.norm(np.asarray(rows[1]["field_amplitudes"]) - np.asarray(rows[0]["field_amplitudes"]))) }
    return {"format": "bressloff-exchange-mask-v1", "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001", "implementation_status": "bounded N31/M48 alpha-10 mask comparison",
            "public_claim_level": "finite-grid sampled mask diagnostic; no deployment or global symmetry claim",
            "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
            "stability_claim_allowed": False, "global_symmetry_claim_allowed": False,
            "n": 31, "m": 48, "alpha": 10.0, "gain": 0.017199455747998037, "bias": .01, "kernel": "finite",
            "exchange": "R u[i,j,k]=u[i,(-i-j)%N,(-k)%M]", "rows": rows, "comparison": comparison,
            "limits": ["The ordinary square cutoff includes exchange-unclosed corner modes; this comparison tests that finite discretization only.",
                       "Only N31, M48, alpha=10 is tested; no parameter sweep, deployment, continuum, or global symmetry claim follows.",
                       "Rates are leading two eigenvalues of the inversion-even retained Jacobian; no exchange parity is imposed on eigenvectors.",
                       "If correction limits are reached, the report preserves the best residual history and does not claim a corrected equilibrium."],
            "conclusion": "A square-versus-closed-mask difference is a finite-grid diagnostic and cannot by itself establish the cause of exchange leakage.",
            "reproducible_cli": cli}


def run(args):
    for marker in (args.pause_marker, Path(args.pause_marker).parent.parent / "Figure38-122" / "PAUSE"):
        if marker and Path(marker).exists():
            raise RuntimeError(f"pause marker present: {marker}")
    sys.path.insert(0, str(Path(args.project_tools).resolve()))
    import bressloff_oversample as oversample
    from bressloff_oversample import independent_rhs
    root = Path(args.input_base)
    source = root / "Figure38-117" / "positive_match" / "positive-match-alpha-10-n31.npy"
    expected = "7bc30b0d058fd57a69ce4e2eef12a453b9aeb95882fab7ce10c683a11917ddef"
    actual = sha256(source)
    if actual != expected:
        raise ValueError("source SHA256 mismatch")
    gain = 0.017199455747998037
    h = oversample.b.Hexagon("even", 31, 48, kernel="finite", bias=.01)
    seed = np.load(source, allow_pickle=False)
    if seed.shape != (31, 31, 48):
        raise ValueError("unexpected source shape")
    work = Path(args.work_dir); work.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, mask in (("square", square_mask(31)), ("reflection_invariant", reflection_invariant_mask(31))):
        if args.pause_marker and Path(args.pause_marker).exists():
            raise RuntimeError("pause marker present during run")
        base = oversample.Padded(h, 3 * h.n, gain)
        base.b = oversample.b
        base.h = h
        op = MaskedOperator(base, mask, gain)
        try:
            field, history = op.correct(seed)
            status = "converged"
            residuals = {}
            for mult in (3, 5):
                pad = oversample.Padded(h, mult * h.n, gain)
                masked_stationary = float(np.max(np.abs(op.project(pad.rhs(op.project(field))))))
                masked_independent = float(np.max(np.abs(op.project(independent_rhs(pad, op.project(field))))))
                residuals[str(mult)] = {"masked_stationary": masked_stationary,
                                        "masked_independent": masked_independent,
                                        "unmasked_stationary": float(np.max(np.abs(pad.rhs(field)))),
                                        "unmasked_independent": float(np.max(np.abs(independent_rhs(pad, field))))}
                if max(masked_stationary, masked_independent) > 1.e-12:
                    raise ArithmeticError(f"masked residual gate failed at {mult}N: {residuals[str(mult)]}")
            modes = op.modes(field)
            if any(max(mode["eigen_residual_retained"], mode["masked_3N_eigen_residual"],
                       mode["masked_5N_eigen_residual"]) >= 1.e-10 for mode in modes):
                raise ArithmeticError("masked eigen residual gate failed")
            amplitudes = h.waves.real @ field.ravel() / field.size
            if not np.all(amplitudes > 0.):
                raise ArithmeticError("positive amplitude gate failed")
            field_path = work / f"{name}-field.npy"
            np.save(field_path, field, allow_pickle=False)
            rows.append({"domain": name, "gain": gain, "mask_count": int(mask.sum()), "mask_fraction": float(mask.mean()),
                         "mask_closed_under_exchange": mask_closed_under_exchange(mask), "status": status,
                         "correction_history": history, "residuals": residuals,
                         "full_unmasked_residual_3N": float(np.max(np.abs(base.rhs(field)))),
                         "field_amplitudes": amplitudes.tolist(),
                         "field_parity": parity_metrics(field), "modes": modes,
                         "generated_field": {"path": f"Figure38-123/exchange_mask/{field_path.name}", "sha256": sha256(field_path)},
                         "source": {"path": "Figure38-117/positive_match/positive-match-alpha-10-n31.npy", "sha256": actual}})
        except ArithmeticError as error:
            if not hasattr(error, "best_value"):
                raise
            best = error.best_value
            np.save(work / f"{name}-field-best.npy", best, allow_pickle=False)
            p3 = oversample.Padded(h, 3 * h.n, gain)
            p5 = oversample.Padded(h, 5 * h.n, gain)
            best_modes = []
            rows.append({"domain": name, "gain": gain, "mask_count": int(mask.sum()), "mask_fraction": float(mask.mean()),
                         "mask_closed_under_exchange": mask_closed_under_exchange(mask), "status": "correction_limit",
                         "error": str(error), "best_residual_history": getattr(error, "history", None),
                         "best_projected_field_residual_3N": float(np.max(np.abs(op.project(base.rhs(best))))),
                         "residuals": {"3": {"masked_stationary": float(np.max(np.abs(op.project(p3.rhs(op.project(best))))))},
                                       "5": {"masked_stationary": float(np.max(np.abs(op.project(p5.rhs(op.project(best))))))}},
                         "full_unmasked_residual_3N": float(np.max(np.abs(base.rhs(best)))),
                         "field_amplitudes": (h.waves.real @ best.ravel() / best.size).tolist(),
                         "field_parity": parity_metrics(best), "modes": best_modes,
                         "generated_field": {"path": f"Figure38-123/exchange_mask/{name}-field-best.npy", "sha256": sha256(work / f"{name}-field-best.npy")},
                         "source": {"path": "Figure38-117/positive_match/positive-match-alpha-10-n31.npy", "sha256": actual}})
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(make_report(rows, "python tools/bressloff_exchange_mask.py --input-base . --project-tools tools --work-dir Figure38-123/exchange_mask --status Figure38-123/exchange_mask/status.txt --out reports/bressloff-exchange-mask.json --pause-marker Figure38-123/PAUSE"), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    Path(args.status).write_text(f"complete states={len(rows)}\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-base", type=Path, required=True)
    p.add_argument("--project-tools", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--status", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pause-marker", type=Path, required=True)

    run(p.parse_args())


if __name__ == "__main__":
    main()
