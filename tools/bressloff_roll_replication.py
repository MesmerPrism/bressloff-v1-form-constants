"""Reconstruct the Paper I coarse roll crossings without the project solvers.

Only the cell dimensions, wave numbers, response and kernel conventions are
shared. The reference report is first opened after the root searches.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.linalg import block_diag, eigvalsh, solve
from scipy.optimize import brentq
from scipy.special import roots_legendre

WAVES = {"finite": 1.003601721904298, "wrapped": 1.0058471725331024,
         "scalar": 0.9963205775924944}
BIASES = tuple(.01 / 2**k for k in range(5))
N = 17
WIDTH = .0002


def local(name, phi):
    if name == "scalar":
        return np.ones((1, 1))
    # Cosine synthesis with a single Nyquist term. For the wrapped kernel
    # integrate the unwrapped Gaussian against periodic test functions.
    stop = math.pi / 2 if name == "finite" else 10*math.pi/3
    def coefficient(p):
        return sum(sign*quad(lambda t: math.exp(-.5*(t/sigma)**2)*math.cos(2*p*t)/sigma,
                             0., stop, epsabs=2e-14, epsrel=2e-14, limit=200)[0]
                   for sign, sigma in [(1, math.pi/9), (-1, math.pi/3)])
    m = len(phi)
    coeff = [coefficient(k) for k in range(m//2+1)]
    delta = phi[:, None]-phi
    return sum((1 if k in (0, m//2) else 2)*v*np.cos(2*k*delta)
               for k, v in enumerate(coeff))/(m*coeff[1])


class Cell:
    def __init__(self, name):
        self.name = name
        m = 1 if name == "scalar" else 24
        self.m = m
        phi = np.arange(m)*np.pi/m
        base = local(name, phi)
        nodes, weights = roots_legendre(160)
        angle = phi[:, None] + nodes*np.pi/(2 if m == 1 else 3)
        q = WAVES[name]

        def symbol(i, j):
            proj = q*((i-j/2)*np.cos(angle) + np.sqrt(3)*j/2*np.sin(angle))
            line = np.exp(-.5*proj**2)
            return base + np.diag(.1*((line-line**9) @ weights))

        spectrum, vectors = np.linalg.eigh(symbol(1, 0))
        top = spectrum[-1]
        h = N//2
        # The real cosine basis fixes roll phase. Retain all signed indices
        # for j=1, where the symbol is not even in the longitudinal index.
        self.roll = block_diag(*(symbol(i, 0) for i in range(h+1))) / top
        self.transverse = block_diag(*(symbol(i, 1) for i in range(-h, h+1))) / top
        self.mode = vectors[:, -1]*np.sqrt(m)
        self.x = 2*np.pi*np.arange(N)/N
        basis = np.cos(np.outer(self.x, np.arange(h+1)))*np.sqrt(2/N)
        basis[:, 0] /= np.sqrt(2)
        self.synthesis = np.kron(basis, np.eye(m))
        self.analysis = self.synthesis.T
        self.action = self.roll @ self.analysis
        self.seed = self.analysis @ (2*np.outer(np.cos(self.x), self.mode)).ravel()
        self.block_cos = np.cos(np.outer(np.arange(N), self.x))/N

    def inertia_pair(self, bias, excess):
        gain = 1+excess
        coeff = self.seed*np.sqrt(excess/np.mean(self.mode**4))
        for _ in range(16):
            z = self.synthesis @ coeff
            # Equivalent shifted sigmoid in exponential coordinates.
            u = np.expm1(2*z)
            denom = 2+(1-bias)*u
            value = u/denom
            slope = 4*(1+u)/denom**2
            error = coeff - gain*(self.action @ value)
            residual = float(np.linalg.norm(error, np.inf))
            if residual < 1e-14*np.max(abs(coeff)):
                break
            jac = np.eye(len(coeff)) - gain*((self.action*slope) @ self.synthesis)
            coeff -= solve(jac, error)
        else:
            raise ArithmeticError("unresolved roll")
        if abs(coeff @ self.seed) < .5*np.sqrt(excess)*(self.seed @ self.seed):
            raise ArithmeticError("lost roll")
        # Congruence by the inverse square root of the response slope
        # preserves inertia and zero crossings. These eigenvalues measure
        # signs only. They are not dynamical rates.
        inverse = self.block_cos @ (1/slope).reshape(N, self.m)
        matrix = gain*self.transverse
        i = np.arange(N)
        j = np.arange(self.m)
        blocks = matrix.reshape(N, self.m, N, self.m)
        blocks[i[:, None, None], j, i[None, :, None], j] -= inverse[abs(i[:, None]-i)]
        size = len(matrix)
        values = eigvalsh(matrix, subset_by_index=[size-2, size-1])
        return values, residual


def run():
    rows = []
    for name in WAVES:
        cell = Cell(name)
        index = 1 if name == "scalar" else 0
        for b in BIASES:
            def target(x):
                return cell.inertia_pair(b, x*b*b)[0][index]
            root = float(brentq(target, 1., 10., xtol=1e-10)*b*b)
            pair, residual = cell.inertia_pair(b, root)
            sides = [float(cell.inertia_pair(b, root*(1+s*WIDTH))[0][index]) for s in (-1, 1)]
            rows.append(dict(case=name, q=WAVES[name], m=cell.m, bias=b, root=root,
                             left=sides[0], right=sides[1], zero=float(pair[index]),
                             other=float(pair[1-index]), residual=residual))
    return rows


def audit(rows, reference):
    keys = {(name,b) for name in WAVES for b in BIASES}
    if len(rows) != len(keys) or {(r["case"],r["bias"]) for r in rows} != keys:
        raise ValueError("incomplete or duplicated cases")
    results = []
    for r in rows:
        name = r["case"]
        scalar = name == "scalar"
        direction = -1 if scalar else 1
        if not all(math.isfinite(v) for k,v in r.items() if k != "case"):
            raise ValueError("nonfinite result")
        if not (r["root"] > 0 and direction*r["left"] < 0 < direction*r["right"]
                and direction*r["other"] > 0 and abs(r["zero"]) < 1e-13
                and 0 <= r["residual"] < 1e-13):
            raise ValueError("unresolved crossing")
        old, = [v for v in reference["rows"] if v["n"] == N and v["bias"] == r["bias"]
                and v["kind"] == ("bulk" if scalar else "even")
                and v["kernel"] == ("finite" if scalar else name)]
        if (r["q"] != WAVES[name] or old["q"] != r["q"] or old["m"] != r["m"]
                or old["branch"] != ("leading" if scalar else "paired")
                or not direction*old["left_rate"] < 0 < direction*old["right_rate"]):
            raise ValueError("reference mismatch")
        if not math.isfinite(old["excess"]) or old["excess"] <= 0:
            raise ValueError("invalid crossing")
        change = abs(r["root"]/old["excess"]-1)
        if not change < 2e-6:
            raise ValueError("crossing mismatch")
        results.append(dict(r, reference=old["excess"], relative_difference=change))
    return dict(format="bressloff-roll-replication-v1", source_key="bressloff-2001",
                model_family="bressloff_orientation_hypercolumn",
                implementation_status="separate cosine solve and inertia check",
                rights_status="generated summary metrics only",
                public_claim_level="finite one-cell comparison at specified wave numbers",
                calibration_claim_allowed=False, stability_claim_allowed=False,
                n=N, relative_bracket_half_width=WIDTH, aperture_nodes=160,
                spectrum="congruent matrix signs only, not rates",
                max_relative_crossing_difference=max(v["relative_difference"] for v in results),
                rows=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    rows = run()
    path = Path(__file__).resolve().parents[1]/"reports/bressloff-scaling.json"
    result = audit(rows, json.loads(path.read_bytes()))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    print(result["max_relative_crossing_difference"])
