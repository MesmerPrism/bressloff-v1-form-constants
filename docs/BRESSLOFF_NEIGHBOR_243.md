# Bressloff 1.18 N243 neighbor refinement

This bounded refinement deflates the polished N243 first mode in the retained
response-slope (`D`) metric and uses the verified 1.16 N243 neighbor as its
warm start. It uses the accepted 1.17 settings: GL2273, `k=1`, `ncv=12`,
`tol=2e-12`, and `maxiter=300`, with a 2,700-second runtime bound.

The report records the exact weak shift, `Q`, `mu`, bias, input hashes, the
shifted rate, vector hash, projected/original checks, D-orthogonality, and
independent physical/metric residuals. It compares N243 with the verified
N279 tight vector using centered Fourier overlap and a residual-aware finer
denominator. No calibration, stability, continuum, or spectral-ordering claim
follows.

## Reproduce

From the repository root, with the generated Figure38-115 through Figure38-117
directories available:

```text
python tools/bressloff_neighbor_243.py --field Figure38-115/m96-243.npy --saved Figure38-116/angular_polish/tight-243.npy --warm Figure38-116/angular_neighbor/neighbor-243.npy --reference Figure38-117/neighbor_budget/neighbor-279-tight.npy --polish-report reports/bressloff-angular-polish.json --raw-report reports/bressloff-angular-neighbor.json --reference-report reports/bressloff-neighbor-budget.json --out Figure38-118/neighbor_243/neighbor-243-tight.npy --report Figure38-118/neighbor_243/result.json --max-seconds 2700
```

The command writes generated data and the report only under Figure38-118.
It rejects missing or mismatched hashes, nonfinite arrays, non-unit vectors,
invalid intermediate Ritz checks, and independent residuals at or above
`1e-11`. The independent check uses 2273 aperture nodes to match the solve. A second check uses 2617 nodes. The measured change from N243 to N279 is 0.18478%, above the 0.1% benchmark.
