"""Figure38-123 finite-cutoff exchange refinement for the positive arm.

This runner deliberately imports only the checked-in model helpers.  Inputs are
the two hash-identified N31 fields from Figure38-117.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.fft import fft2, ifft2, fftshift, ifftshift
from scipy.sparse.linalg import LinearOperator, eigs


def repo_imports(repo_tools):
    global annulus
    sys.path.insert(0, str(repo_tools))
    import bressloff_connection as cn
    import bressloff_annulus as annulus
    import bressloff_oversample as oversample
    import bressloff_sectors as sectors
    return cn, oversample, sectors, annulus


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pause(marker):
    if marker and Path(marker).exists():
        raise RuntimeError(f"pause marker present: {marker}")


def exchange_physical(u):
    """Physical R u[i,j,k] = u[(-i-j)%N,(-k)%M]."""
    u = np.asarray(u)
    n, _, m = u.shape
    i = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    spatial = u[np.broadcast_to(np.arange(n)[:, None], (n, n)), (-i - j) % n, :]
    return spatial[:, :, (-np.arange(m)) % m]


def centered_fourier_pad(field, n):
    field = np.asarray(field, dtype=float)
    if field.shape[0] == n:
        return field.copy()
    spec = fftshift(fft2(field, axes=(0, 1), norm="forward"), axes=(0, 1))
    out = np.zeros((n, n, field.shape[2]), complex)
    old = field.shape[0]
    keep = min(old, n)
    a, b = old // 2 - keep // 2, old // 2 - keep // 2 + keep
    c, d = n // 2 - keep // 2, n // 2 - keep // 2 + keep
    out[c:d, c:d] = spec[a:b, a:b]
    return ifft2(ifftshift(out, axes=(0, 1)), axes=(0, 1), norm="forward").real


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def exchange_metrics(field, vector, jacobian):
    rfield = exchange_physical(field)
    rvec = exchange_physical(vector)
    if callable(jacobian):
        jv, jrv = jacobian(vector), jacobian(rvec)
    else:
        matrix = np.asarray(jacobian).reshape(vector.size, vector.size)
        jv, jrv = (matrix @ vector.ravel()).reshape(vector.shape), (matrix @ rvec.ravel()).reshape(vector.shape)
    rjv = exchange_physical(jv)
    return {
        "field_exchange_residual": relative(field, rfield),
        "vector_even_residual": relative(vector, rvec),
        "vector_odd_residual": relative(vector, -rvec),
        "commutator_residual": float(np.linalg.norm(jrv - rjv) / max(np.linalg.norm(vector), 1e-300)),
    }


class Even:
    def __init__(self, field, shift):
        self.block = annulus.Compression(field, shift)
        self.shape = self.block.shape

    def action(self, vector):
        vector = np.asarray(vector).reshape(self.shape)
        even = .5 * (vector + vector[::-1, ::-1])
        result = self.block.action(even)
        return .5 * (result + result[::-1, ::-1])

    def modes(self, count=2):
        size = int(np.prod(self.shape))
        matrix = LinearOperator((size, size), matvec=lambda z: self.action(z).ravel(), dtype=float)
        values, vectors = eigs(matrix, k=count, which="LR", ncv=max(20, 4 * count + 8),
                               tol=2e-11, maxiter=180,
                               v0=np.random.default_rng(42).standard_normal(size))
        order = np.argsort(values.real)[::-1]
        out = []
        for ix in order:
            value, vector = values[ix], vectors[:, ix].real
            vector /= np.linalg.norm(vector)
            err = float(np.linalg.norm(matrix @ vector - value.real * vector))
            if abs(value.imag) > 1e-10 or err >= 1e-7:
                raise ArithmeticError((value, err))
            out.append((float(value.real - 1.), err, vector.reshape(self.shape)))
        return out


def normalized_xyz(amps):
    norm = np.linalg.norm(amps)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("invalid wave projection")
    return (np.abs(amps) / norm).tolist()


def physical_residual(vector, action, rate):
    value = float(np.linalg.norm(action - rate * vector) / np.linalg.norm(vector))
    if not value < 1e-10:
        raise ArithmeticError("5N Jacobian check failed")
    return value


def load_inputs(base, report_path):
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    wanted = {8.0, 10.0}
    rows = [r for r in report["states"] if r.get("grid") == "N31" and float(r.get("alpha")) in wanted]
    if len(rows) != 2:
        raise ValueError("positive-even report did not provide exactly alpha 8 and 10 N31 rows")
    result = []
    for row in sorted(rows, key=lambda x: float(x["alpha"])):
        source = row["source"]
        path = base / "Figure38-117" / "positive_match" / source["path"]
        actual = sha256(path)
        if actual != source["sha256"]:
            raise ValueError(f"input hash mismatch: {path}")
        result.append({"alpha": float(row["alpha"]), "gain": float(row["gain"]),
                       "path": f"Figure38-117/positive_match/{source['path']}",
                       "actual_path": path, "sha256": actual,
                       "shape": list(np.load(path, allow_pickle=False).shape)})
    return result


def one_state(source, n, cn, oversample, sectors, out_dir, pause_marker):
    pause(pause_marker)
    h = oversample.b.Hexagon("even", n, 48)
    seed = np.load(source["actual_path"], allow_pickle=False)
    field = seed if n == 31 else cn.Corrector(h).correct(centered_fourier_pad(seed, n), source["gain"])
    if isinstance(field, tuple):
        field = field[0]
    if field.shape != (n, n, 48):
        raise ValueError(f"unexpected field shape {field.shape}")
    pads = {}
    for multiple in (3, 5):
        p = oversample.Padded(h, multiple * n, source["gain"])
        pads[str(multiple)] = {"stationary": float(np.max(abs(p.rhs(field)))),
                               "independent": float(np.max(abs(oversample.independent_rhs(p, field))))}
    amps = h.waves.conj() @ field.ravel() / field.size
    product = np.prod(amps)
    if not (amps[0].real > amps[1].real and abs(product) > 1e-12 and
            abs(np.angle(product)) < 1e-8 and max(v for x in pads.values() for v in x.values()) <= 1e-12):
        raise ArithmeticError("positive-arm guard failed")

    spectrum_pad = oversample.Padded(h, 3 * n, source["gain"])
    block = Even(sectors.Field(spectrum_pad, field), (0., 0.))
    modes = block.modes(2)
    probe_pad = oversample.Padded(h, 5 * n, source["gain"])
    mode_rows = []
    vectors = []
    slope = oversample.b.response(probe_pad.lift(field), h.bias)[1]
    def jac5(v):
        return probe_pad.derivative(v, slope)

    for rank, (rate, eigen_error, spectrum_vector) in enumerate(modes, 1):
        physical = ifft2(ifftshift(spectrum_vector, axes=(0, 1)), axes=(0, 1), norm="forward").real
        exact_resid = physical_residual(physical, jac5(physical), rate)
        em = exchange_metrics(field, physical, jac5)
        fourier = np.fft.fftshift(np.fft.fft2(physical, axes=(0, 1), norm="forward"), axes=(0, 1))
        physical_n = physical.shape[0]
        centered_i = np.arange(physical_n) - physical_n // 2
        ii, jj = np.meshgrid(centered_i, centered_i, indexing="ij")
        leakage = float(np.linalg.norm(fourier[np.abs(ii - jj) > n // 2]) / max(np.linalg.norm(fourier), 1e-300))
        vector_amps = h.waves.conj() @ physical.ravel() / physical.size
        mode_rows.append({"rank": rank, "rate": rate, "eigen_residual": eigen_error,
                          "padded_derivative_residual_5N": exact_resid,
                          "amplitude_projections_XYZ": [[float(x.real), float(x.imag)] for x in vector_amps],
                          "normalized_XYZ_projection_magnitudes": normalized_xyz(vector_amps),
                          "fourier_truncation_leakage_ratio": leakage,
                          "exchange": em, "physical_shape": list(physical.shape)})
        vectors.append(physical / np.linalg.norm(physical))
    out = out_dir / f"positive-alpha-{source['alpha']:g}-N{n}.npy"
    np.save(out, field, allow_pickle=False)
    return {"alpha": source["alpha"], "gain": source["gain"], "n": n,
            "field": {"path": "Figure38-123/exchange_refinement/" + out.name, "sha256": sha256(out), "shape": list(field.shape)},
            "amplitudes_XYZ": [[float(x.real), float(x.imag)] for x in amps],
            "product_magnitude": float(abs(product)), "residuals": pads, "modes": mode_rows,
            "_vectors": vectors}


def run(args):
    global oversample_b
    pause(args.pause_marker)
    cn, oversample_b, sectors, annulus = repo_imports(args.repo_tools)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.status.write_text(f"pid={os.getpid()} phase=running\n", encoding="utf-8")
    sources = load_inputs(args.input_base, args.positive_even_report)
    states = []
    for source in sources:
        for n in (31, 37, 45):
            pause(args.pause_marker)
            row = one_state(source, n, cn, oversample_b, sectors, args.out_dir, args.pause_marker)
            states.append(row)
            args.status.write_text(f"pid={os.getpid()} phase=complete-state alpha={source['alpha']:g} N={n}\n", encoding="utf-8")
    by_key = {(r["alpha"], r["n"]): r for r in states}
    for alpha in (8.0, 10.0):
        ref = by_key[(alpha, 31)]
        for n in (37, 45):
            cur = by_key[(alpha, n)]
            cur["rate_changes_relative_to_N31"] = [
                float((a["rate"] - b["rate"]) / max(abs(b["rate"]), 1e-300))
                for a, b in zip(cur["modes"], ref["modes"])]
            cur["adjacent_overlap_with_N31_fourier_padding"] = [
                float(abs(np.vdot(centered_fourier_pad(v31, n).ravel(), vcur.ravel()) /
                          max(np.linalg.norm(centered_fourier_pad(v31, n)) * np.linalg.norm(vcur), 1e-300)))
                for v31, vcur in zip(ref["_vectors"], cur["_vectors"])]
            if n == 45:
                previous = by_key[(alpha, 37)]
                cur["adjacent_overlap_N37_to_N45_fourier_padding"] = [
                    float(abs(np.vdot(centered_fourier_pad(v37, 45).ravel(), v45.ravel()) /
                              max(np.linalg.norm(centered_fourier_pad(v37, 45)) * np.linalg.norm(v45), 1e-300)))
                    for v37, v45 in zip(previous["_vectors"], cur["_vectors"])]
    for row in states:
        row["selected_mode_exchange_defects"] = {
            "growing_original_vector_plus_residual": row["modes"][0]["exchange"]["vector_odd_residual"],
            "decaying_original_vector_minus_residual": row["modes"][1]["exchange"]["vector_even_residual"],
        }
        row.pop("_vectors", None)
    report = {
        "format": "bressloff-exchange-refinement-v1.23", "study": "exchange_refinement",
        "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
        "implementation_status": "bounded finite-cutoff positive-arm exchange diagnostic",
        "public_claim_level": "finite-grid sampled evidence; no global symmetry or stability claim",
        "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
        "stability_claim_allowed": False, "kernel": "finite", "bias": 0.01, "orientations": 48,
        "cutoffs": [31, 37, 45], "fixed_gain_policy": "same verified N31 excess gain for every N",
        "exchange_definition": "R u[i,j,k] = u[i,(-i-j)%N,(-k)%M] after centered inverse FFT",
        "input_sources": [{k: v for k, v in s.items() if k != "actual_path"} for s in sources],
        "parent_defects": {"growing_N31": 2.75e-5, "decaying_N31": 5.52e-5},
        "states": states,
        "conclusion": "This is a finite sampled refinement of two positive-arm gains; it does not establish a global exchange symmetry, branch connection, or stability theorem.",
        "limits": ["Only verified alpha=8 and 10 N31 fields were used.", "N37 and N45 are fixed-gain corrections, not independent gain fits.", "The two leading inversion-even modes are tracked by local rate order; no global mode identity is asserted.", "Exchange defects can reflect finite cutoff, centered FFT convention, or mode conditioning; reported reductions are diagnostic only."],
        "reproducible_cli": "python tools/bressloff_exchange_refinement.py --input-base . --repo-tools tools --positive-even-report reports/bressloff-positive-even.json --out-dir Figure38-123/exchange_refinement --out reports/bressloff-exchange-refinement.json --status Figure38-123/exchange_refinement/status.txt --pause-marker Figure38-123/PAUSE"
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.status.write_text(f"pid={os.getpid()} phase=complete states={len(states)}\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-base", type=Path, required=True)
    ap.add_argument("--repo-tools", type=Path, required=True)
    ap.add_argument("--positive-even-report", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--status", type=Path, required=True)
    ap.add_argument("--pause-marker", type=Path, required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
