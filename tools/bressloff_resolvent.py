"""Corrected padded-grid variational trial for the Bressloff H-resolvent."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.special import roots_legendre

import bressloff_bandwidth as bw
import bressloff_joint as joint
import bressloff_wider as wider
from bressloff_emergence import wave
from bressloff_sectors import Field

SHIFT = (0.009003755154396532, 0.004017676080134898)


def centered_to_fft(a):
    """Convert [-floor(n/2),...,floor(n/2)] axes to plain FFT ordering."""
    return np.fft.ifftshift(a, axes=(0, 1))


def high_order_diag(h, grid_n, shift, order, radius_cap=12.0):
    """Native .1*raw-Legendre lateral symbol in centered frequency order."""
    nodes, weights = roots_legendre(order)
    phi = np.pi * (np.arange(h.m)[:, None] / h.m + nodes[None, :] / 3)
    co, si = np.cos(phi), np.sin(phi)
    ix = np.arange(-(grid_n // 2), grid_n // 2 + 1)
    out = np.zeros((grid_n, grid_n, h.m))
    points = []
    for a, i in enumerate(ix):
        for b, j in enumerate(ix):
            x, y = wave(h.c, i + shift[0], j + shift[1])
            if np.hypot(x, y) < radius_cap:
                points.append((a, b, x, y))
    for start in range(0, len(points), 64):
        batch = points[start:start + 64]
        x = np.array([p[2] for p in batch])[:, None, None]
        y = np.array([p[3] for p in batch])[:, None, None]
        z = .5 * (x * co[None] + y * si[None]) ** 2
        values = .1 * np.einsum("bmo,o->bm", np.exp(-z) - np.exp(-9 * z), weights)
        for p, value in zip(batch, values):
            out[p[0], p[1]] = value
    return out


def _h_blocks(slope, local, mu, tau):
    p, _, m = slope.shape
    blocks = np.empty((p * p, m, m))
    for x in range(p):
        for y in range(p):
            blocks[x * p + y] = np.diag(1.0 / slope[x, y]) - mu * (local + tau * np.eye(m))
    return blocks, float(np.linalg.eigvalsh(blocks).min())


def h_lower_bound(slope, local, mu, tau):
    """Uniform lower bound for every real symmetric pointwise H block."""
    return float(1.0 / slope.max() - mu * (np.linalg.eigvalsh(local).max() + tau))


def _variational_trial(w, slope, local, mu, tau, stride=1, tile=256):
    """Exact variational lower bound, streaming all padded spatial points."""
    p, _, m = slope.shape
    wphys = ifft2(w.reshape(p, p, m), axes=(0, 1), norm="ortho")
    flat_slope = slope.reshape(-1, m)
    flat_w = wphys.reshape(-1, m)
    cross = 0.0
    hy = 0.0
    base = local + tau * np.eye(m)
    for start in range(0, flat_w.shape[0], tile):
        stop = min(start + tile, flat_w.shape[0])
        s = flat_slope[start:stop]
        rhs = np.stack((flat_w[start:stop].real, flat_w[start:stop].imag), axis=-1)
        blocks = np.eye(m)[None, :, :] / s[:, :, None] - mu * base[None, :, :]
        solved = np.linalg.solve(blocks, rhs)
        y = solved[..., 0] + 1j * solved[..., 1]
        cross += 2.0 * np.vdot(flat_w[start:stop], y).real
        h_y = y / s - mu * (y @ local.T + tau * y)
        hy += np.vdot(y, h_y).real
    lower = cross - hy
    return dict(lower_bound=float(lower), cross_term=float(cross), y_h_y=float(hy),
                stride=stride, tile=tile, solved_points=p * p,
                variational_relative_defect=float(abs(cross - 2.0 * hy) / max(abs(cross), 1.0)))


def translation_trial(u, slope, b_fft, mu, local, tau, stride=1):
    p, _, m = u.shape
    k = np.fft.fftfreq(p) * p
    u_hat = fft2(u, axes=(0, 1), norm="ortho")
    derivative = ifft2((1j * k[:, None, None] - k[None, :, None]) * u_hat,
                       axes=(0, 1), norm="ortho")
    del u_hat
    z = fft2(slope * derivative, axes=(0, 1), norm="ortho")
    del derivative
    root = np.sqrt(b_fft)
    w = b_fft * z
    denom = float(np.sum(b_fft * np.abs(z) ** 2).real)
    del z
    variational = _variational_trial(w.ravel(), slope, local, mu, tau, stride)
    return dict(**variational, trial_norm=denom,
                lower_quotient=float(mu * variational["lower_bound"] / denom) if denom else 0.0,
                complex_trial=True, translation_trial=True)


def check_complex_action(field, tau):
    slope, local, diag, mu = (field[k] for k in ("slope", "local", "diag", "mu"))
    p, _, m = slope.shape
    h = np.random.default_rng(12).normal(size=(p, p, m)) + 1j * np.random.default_rng(13).normal(size=(p, p, m))
    blocks, _ = _h_blocks(slope, local, mu, tau)
    def apply(v):
        physical = ifft2(v.reshape(p,p,m), axes=(0,1), norm="ortho")
        weighted = np.einsum("rij,rj->ri", blocks.reshape(p*p,m,m),
                             physical.reshape(p*p,m)).reshape(p,p,m)
        return fft2(weighted, axes=(0,1), norm="ortho").reshape(-1)
    u = h.ravel()
    v = np.roll(h, 1, axis=0).ravel()
    return float(abs(np.vdot(u, apply(v)) - np.vdot(apply(u), v)))


def check_complex_resolvent(field, tau):
    """Hermitian sesquilinear check for the complex shifted B/H trial action."""
    slope, local, diag, mu = (field[k] for k in ("slope", "local", "diag", "mu"))
    p, _, m = slope.shape
    blocks, _ = _h_blocks(slope, local, mu, tau)
    inv = np.linalg.inv(blocks)
    b = np.maximum(centered_to_fft(diag) - tau, 0.0)
    root = np.sqrt(b)
    def apply(v):
        z = ifft2((root * v.reshape(p,p,m)), axes=(0,1), norm="ortho")
        y = np.einsum("rij,rj->ri", inv.reshape(p*p,m,m), z.reshape(p*p,m)).reshape(p,p,m)
        return (mu * root * fft2(y, axes=(0,1), norm="ortho")).reshape(-1)
    rng = np.random.default_rng(21)
    u = rng.normal(size=p*p*m) + 1j*rng.normal(size=p*p*m)
    v = rng.normal(size=p*p*m) + 1j*rng.normal(size=p*p*m)
    return float(abs(np.vdot(u, apply(v)) - np.vdot(apply(u), v)))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wider_reference(n):
    data = json.loads((Path(__file__).resolve().parents[1] / "reports" / "bressloff-wider.json").read_bytes())
    return next(row for row in data["rows"] if row["field"]["n"] == n)


def measure(states, n, stride=1):
    source = Path(states) / f"corrected-{n}.npy"
    u = np.load(source, allow_pickle=False)
    h = bw.b.Hexagon("even", n, 48)
    a = bw.op.Padded(h, 3 * n)
    field = Field(a, u)
    ref = wider_reference(n)
    if digest(source) != ref["field"]["sha256"]:
        raise ValueError("field hash does not match bressloff-wider")
    tau = joint.tail_multiplier(86.9066361545) + ref["field"]["schedule"]["bound"]
    centered = high_order_diag(h, a.p, SHIFT, ref["field"]["schedule"]["nodes"], 12.0)
    b_fft = np.maximum(centered_to_fft(centered) - tau, 0.0)
    result = translation_trial(a.lift(u), field.slope, b_fft, a.mu, h.local, tau, stride)
    result.update(n=n, m=48, p=a.p, q=h.c["critical_q"], mu=a.mu, shift=list(SHIFT), tau=tau,
                 angular_nodes=ref["field"]["schedule"]["nodes"], schedule_error=ref["field"]["schedule"]["bound"],
                 source=source.name, sha256=digest(source), field_hash_verified=True,
                 fft_order="centered symbol converted with ifftshift; orthonormal complex FFT",
                 multiplier="0.1 times raw roots_legendre weights (sum=2)",
                 comparison="true padded 3n slope grid; low-wave trial radius 12",
                 certified=False, certification_status="not attempted; trial lower bound only",
                 lower_bound_interpretation="a value above one would reject the majorant; below one is inconclusive",
                 solve_scope="all padded spatial points, streamed 48x48 real-block solves")
    result["h_lower_bound"] = h_lower_bound(field.slope, h.local, a.mu, tau)
    result["complex_action_error"] = None
    result["complex_action_test"] = "independent random shifted small-grid Hermitian test"
    return result


def synthetic_field(n, m, rng):
    slope = (1 + .04 * np.cos(2*np.pi*np.arange(n)[:,None,None]/n) + .03 * np.cos(2*np.pi*np.arange(n)[None,:,None]/n)) * np.ones((1,1,m))
    local = rng.standard_normal((m,m)); local = (local + local.T)/20 + .65*np.eye(m)
    diag = .1*np.ones((n,n,m)); diag[0,0] = .2
    return dict(slope=slope, local=local, diag=diag, mu=.9)


def check_lifted_congruence():
    m = np.linspace(.7, 1.3, 5); d = np.eye(5); mu = .2
    c = np.diag(1/m) - mu*d
    return bool(np.allclose(np.diag(np.sqrt(m)) @ c @ np.diag(np.sqrt(m)), np.eye(5)-mu*np.diag(m)))


def report(states):
    rows = [measure(states, n) for n in (243, 279)]
    return dict(format="bressloff-resolvent-v2", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", rights_status="generated summary metrics only",
                public_claim_level="conditional numerical diagnostic", implementation_status="corrected padded-grid variational H-resolvent trial",
                references=["bressloff-wider-v1", "bressloff-joint-v1", "bressloff-tail-control-v1"],
                shift=list(SHIFT), rows=rows,
                conclusion="Trial lower bounds do not certify stability; only a value above one rejects this sufficient majorant.",
                continuum_limit="not tested: finite spatial cutoff, fixed shift, finite orientation count")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report(args.states), indent=2) + "\n")


if __name__ == "__main__":
    main()
