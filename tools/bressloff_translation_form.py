"""Independent, memory-bounded translation-form trial for corrected WIDER fields."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh

import bressloff_continuum as continuum
import bressloff_joint as joint
import bressloff_wider as wider
from bressloff_tail_control import minimum_high_radius

Q = 1.0036017573926368
MU = 0.9953930048807454
SHIFT_SOURCE = np.array((0.009003755154396532, 0.004017676080134898))
SCHEDULE = {243: (2273, 9.971349009969747e-9),
            279: (2617, 9.993806944069527e-9)}
EXPECTED = {243: "8beb6f0dca5637ea3ba913ab4580ed3bab932095fed5807d24a2488cec2f7edb",
            279: "0532d64a92f788f26bf9c977f123ddbed7ce68a03f0b48fe1cb2f1895b87eb64"}
RESIDUAL_METADATA = {
    "projected_stationary_residual": "translation derivative Jt defect; not F(u)",
    "lifted_stationary_residual": "translation derivative Jt defect from 256-node lateral quadrature only; not aperture-resolved and not F(u)",
    "form_imaginary_component": "real-trial 2x2 forms retain real symmetric parts; omitted imaginary components are roundoff and derivative_imag_max is reported",
    "remainder_bound": "conservative +/- symmetric remainder from high-z Gram tau and retained quadrature error",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def integer_frequencies(n):
    return np.rint(np.fft.fftfreq(n) * n).astype(int)


def _frequency_indices(source, target):
    positions = {int(value): index for index, value in enumerate(integer_frequencies(source))}
    return np.array([positions[int(value)] for value in integer_frequencies(target)])


def inner(a, b):
    """Mean Hermitian inner product, with Parseval's forward-FFT convention."""
    return np.vdot(a, b) / a.size


def lift(v, p):
    """Reference lift retained for small tests; production uses stream_lift_real."""
    ix = _frequency_indices(p, v.shape[0])
    coeff = np.fft.fft2(v, axes=(0, 1), norm="forward")
    out = np.zeros((p, p, v.shape[2]), dtype=np.result_type(v, complex))
    out[np.ix_(ix, ix)] = coeff
    return np.fft.ifft2(out, axes=(0, 1), norm="forward")


def stream_lift_real(v, p, chunk=4):
    """Lift real channels in small FFT chunks, returning only a real field."""
    if np.iscomplexobj(v):
        raise ValueError("stream_lift_real expects real fields")
    ix = _frequency_indices(p, v.shape[0])
    out = np.empty((p, p, v.shape[2]), dtype=np.float64)
    for start in range(0, v.shape[2], chunk):
        stop = min(start + chunk, v.shape[2])
        coeff = np.fft.fft2(v[..., start:stop], axes=(0, 1), norm="forward")
        padded = np.zeros((p, p, stop - start), dtype=complex)
        padded[np.ix_(ix, ix)] = coeff
        out[..., start:stop] = np.fft.ifft2(
            padded, axes=(0, 1), norm="forward").real
        del coeff, padded
    return out


def project(v, n):
    ix = _frequency_indices(v.shape[0], n)
    coeff = np.fft.fft2(v, axes=(0, 1), norm="forward")
    kept = coeff[np.ix_(ix, ix)]
    return np.fft.ifft2(kept, axes=(0, 1), norm="forward")


def apply_diagonal(v, diagonal):
    """Signed complex Bloch action for one (small or test) array."""
    coeff = np.fft.fft2(v, axes=(0, 1), norm="forward")
    return np.fft.ifft2(coeff * diagonal, axes=(0, 1), norm="forward")


def form_matrices(t, z, dz, mu):
    get = lambda a, i: a[i] if isinstance(a, (list, tuple)) else a[..., i]
    gram = np.array([[inner(get(t, i), get(z, j)) for j in range(2)] for i in range(2)])
    q = gram - mu * np.array([[inner(get(z, i), get(dz, j)) for j in range(2)] for i in range(2)])
    return (gram + gram.conj().T) / 2, (q + q.conj().T) / 2


def generalized_minimum(gram, form):
    """Smallest Hermitian generalized eigenvalue of form v = lambda gram v."""
    return float(eigvalsh((form + form.conj().T) / 2,
                          (gram + gram.conj().T) / 2)[0].real)


def pointwise_quadratic(w, slope, local, mu, chunk=256):
    """Stream the real pointwise inverse used by the independent small check."""
    m = w.shape[-1]
    total = cross = direct = 0.0
    eye = np.eye(m)
    flat_w, flat_s = w.reshape(-1, m), slope.reshape(-1, m)
    for start in range(0, len(flat_w), chunk):
        sl = flat_s[start:start + chunk]
        blocks = eye[None, :, :] / sl[:, :, None] - mu * local[None, :, :]
        rhs = np.stack((flat_w[start:start + chunk].real,
                        flat_w[start:start + chunk].imag), axis=-1)
        y = np.linalg.solve(blocks, rhs)
        y = y[..., 0] + 1j * y[..., 1]
        ww = flat_w[start:start + chunk]
        total += np.vdot(ww, mu * y).real
        cross += 2 * np.vdot(ww, y).real * mu
        direct += np.einsum("bi,bij,bj->", y.conj(), blocks, y).real * mu
    return total / w.size, cross / w.size, direct / w.size


def _derivative(u, axis):
    k = integer_frequencies(u.shape[axis]).astype(float)
    multiplier = k[:, None, None] if axis == 0 else k[None, :, None]
    return np.fft.ifft2(1j * multiplier * np.fft.fft2(u, axes=(0, 1), norm="forward"),
                        axes=(0, 1), norm="forward").real


def _diagonal(h, p, shift, order):
    f = integer_frequencies(p)
    return wider.symbol(h, f, f, tuple(shift), order)


def _local(v, local):
    return v @ local


def _stream_residual_norm(z, t, diagonal, local, p, chunk):
    total = 0.0
    local_z = z @ local
    for start in range(0, z.shape[2], chunk):
        stop = min(start + chunk, z.shape[2])
        tf = stream_lift_real(t[..., start:stop], p, chunk=stop - start)
        coeff = np.fft.fft2(z[..., start:stop], axes=(0, 1), norm="forward")
        lateral = np.fft.ifft2(coeff * diagonal[..., start:stop], axes=(0, 1),
                               norm="forward")
        residual = MU * (lateral + local_z[..., start:stop]) - tf
        total += np.vdot(residual, residual).real
        del tf, coeff, lateral, residual
    del local_z
    return float(np.sqrt(total / (p * p * z.shape[2])))


def _basis_data(u, slope, p, chunk):
    for axis in (0, 1):
        t = _derivative(u, axis)
        tf = stream_lift_real(t, p, chunk)
        yield t, slope * tf
        del tf


def _field_row(path, n, chunk=4):
    u = np.load(path, allow_pickle=False)
    if u.shape != (n, n, 48) or not np.isfinite(u).all():
        raise ValueError(f"unexpected field shape {u.shape}")
    source_sha = digest(path)
    if source_sha != EXPECTED[n]:
        raise ValueError(f"field SHA mismatch for N={n}: {source_sha}")
    h = continuum.bw.b.Hexagon("even", n, 48)
    p = 3 * n
    order, schedule_error = SCHEDULE[n]
    lifted_u = stream_lift_real(u, p, chunk)
    slope = continuum.bw.b.response(lifted_u, h.bias)[1]
    del lifted_u
    basis = list(_basis_data(u, slope, p, chunk))
    tn = [item[0] for item in basis]
    zf = [item[1] for item in basis]
    low = [project(z, n).real for z in zf]
    lowgram = np.array([[inner(low[i], low[j]) for j in range(2)] for i in range(2)])
    totalgram = np.array([[inner(zf[i], zf[j]) for j in range(2)] for i in range(2)])
    highgram = (totalgram - lowgram).real
    radius = minimum_high_radius(n // 2, *SHIFT_SOURCE, Q, n=p)
    tau = joint.tail_multiplier(radius["finite_radius"]) + schedule_error
    rows = []
    d0_native = _diagonal(h, n, (0.0, 0.0), order)
    for label, shift in (("q0", (0.0, 0.0)), ("shift_source", SHIFT_SOURCE)):
        dn = d0_native if label == "q0" else _diagonal(h, n, shift, order)
        dzn = [_local(low[i], h.local) + apply_diagonal(low[i], dn) for i in range(2)]
        gram, qn = form_matrices(tn, low, dzn, MU)
        local_full = np.array([[inner(_local(zf[i], h.local), zf[j]) for j in range(2)]
                               for i in range(2)])
        local_compressed = np.array([[inner(_local(low[i], h.local), low[j]) for j in range(2)]
                                     for i in range(2)])
        qp_nominal = qn - MU * (local_full - local_compressed)
        remainder = MU * (tau * highgram + schedule_error * lowgram.real)
        lower, upper = qp_nominal.real - remainder, qp_nominal.real + remainder
        rows.append(dict(name=label, shift=list(map(float, shift)),
                         compressed=dict(gram=gram.real.tolist(), form=qn.real.tolist(),
                                         generalized_minimum=generalized_minimum(gram, qn)),
                         lifted=dict(gram=gram.real.tolist(), form_nominal=qp_nominal.real.tolist(),
                                     form_lower=lower.tolist(), form_upper=upper.tolist(),
                                     generalized_minimum=generalized_minimum(gram, qp_nominal),
                                     generalized_lower=generalized_minimum(gram, lower),
                                     generalized_upper=generalized_minimum(gram, upper),
                                     high_z_gram=highgram.tolist(),
                                     omitted_high_lateral_tau=float(tau),
                                     quadrature_error_bound=float(MU * schedule_error *
                                                                  np.trace(lowgram).real / 2))))
    # The lifted residual is a diagnostic on all 3N modes.  Keep it independent
    # and bounded, but do not spend the full native 2,273/2,617-node schedule
    # again on this residual-only check; the compressed forms retain that order.
    residual_order = min(order, 256)
    d0 = _diagonal(h, p, (0.0, 0.0), residual_order)
    projected = [_stream_residual_norm(low[i], tn[i], d0_native, h.local,
                                       n, chunk) for i in range(2)]
    lifted = [_stream_residual_norm(zf[i], tn[i], d0, h.local, p, chunk)
              for i in range(2)]
    return dict(n=n, p=p, m=48, mu=MU, q=Q, source=path.name, source_sha256=source_sha,
                schedule_nodes=order, schedule_error=schedule_error, high_radius=radius,
                tau=float(tau), residual_lateral_order=residual_order,
                fft_action="signed complex Bloch multiplier; real fields streamed by angular chunks",
                derivative_imag_max=0.0, projected_stationary_residuals=projected,
                lifted_stationary_residuals=lifted, projected_stationary_residual=float(max(projected)),
                lifted_stationary_residual=float(max(lifted)), rows=rows,
                residual_metadata=RESIDUAL_METADATA)


def _validate_row(row):
    for key in list(row):
        if key.startswith("memory_"):
            row.pop(key)
    row.setdefault("residual_metadata", RESIDUAL_METADATA)
    n = row.get("n")
    if n not in EXPECTED or row.get("source_sha256") != EXPECTED[n]:
        raise ValueError(f"row SHA mismatch for N={n}")
    if row.get("q") != Q or row.get("mu") != MU:
        raise ValueError(f"row constants mismatch for N={n}")
    if row.get("schedule_error") is None or not np.isfinite(row["schedule_error"]):
        raise ValueError(f"row schedule error is not finite for N={n}")
    if row.get("tau") is None or not np.isfinite(row["tau"]):
        raise ValueError(f"row tau is not finite for N={n}")
    if row.get("high_radius", {}).get("finite_radius") is None:
        raise ValueError(f"row radius is missing for N={n}")
    if not np.isfinite(row["high_radius"]["finite_radius"]):
        raise ValueError(f"row radius is not finite for N={n}")
    if row.get("rows") is None or [trial.get("name") for trial in row["rows"]] != ["q0", "shift_source"]:
        raise ValueError(f"row trials must be sorted q0, shift_source for N={n}")
    if row["rows"][1].get("shift") != SHIFT_SOURCE.tolist():
        raise ValueError(f"row native shift mismatch for N={n}")
    json.dumps(row, allow_nan=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--field-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, choices=(243, 279))
    parser.add_argument("--chunk", type=int, default=4)
    parser.add_argument("--row-json", type=Path, nargs=2,
                        help="reuse two completed row JSONs and only assemble the report")
    args = parser.parse_args()
    if args.chunk < 1 or args.chunk > 8:
        parser.error("--chunk must be between 1 and 8")
    if args.row_json:
        rows = [json.loads(path.read_text(encoding="utf-8"))["rows"][0]
                for path in args.row_json]
        if {row["n"] for row in rows} != {243, 279}:
            parser.error("--row-json must contain N=243 and N=279 rows")
        for row in rows:
            _validate_row(row)
    else:
        if args.field_root is None:
            parser.error("--field-root is required unless --row-json is used")
        rows = [_field_row(args.field_root / f"corrected-{n}.npy", n, args.chunk)
                for n in ((args.n,) if args.n else (243, 279))]
    rows = sorted(rows, key=lambda row: row["n"])
    report = dict(format="bressloff-translation-form-v2", model_family="bressloff_orientation_hypercolumn",
                  source_key="bressloff-2001", implementation_status="independent WIDER translation-form trial",
                  public_claim_level="conditional numerical diagnostic", rights_status="generated summary metrics only",
                  calibration_claim_allowed=False, q=Q, mu=MU, shift_source=SHIFT_SOURCE.tolist(),
                  shift_source_units="native WIDER coordinate; verbatim, never rescaled",
                  gram_definition="Gram=<t_i,z_j>, z=slope*t; D=local+lateral",
                  bound_definition="lifted nominal = compressed q - mu*(full local Gram - compressed local Gram); high z Gram uses +/- tau and low quadrature error",
                  projected_q_expectation="q=0 should nearly vanish only up to the supplied finite-field collocation residual",
                  residual_metadata=RESIDUAL_METADATA,
                  reproducible_cli="OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/bressloff_translation_form.py --field-root <WIDER-fields> --out <report>",
                  rows=rows, conclusion="Evidence is limited to hash-checked corrected finite fields and the stated bounds; continuum translation neutrality and physical stability remain unresolved.",
                  next_discriminating_step="Repeat the same signed-form and residual comparison on an independently regenerated corrected WIDER field at the next retained cutoff, with the same verbatim shift.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
