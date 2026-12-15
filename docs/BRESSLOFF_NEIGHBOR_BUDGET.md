# Bressloff 1.17 neighbor budget

This snapshot tightens the unresolved N279 neighboring mode from 1.16. It
deflates the polished N279 mode in the retained response-slope (`D`) metric,
using the verified 1.16 raw N279 neighbor as the warm start. The solve is
bounded at `ncv=12`, `tol=2e-12`, `maxiter=300`, and 1,800 seconds.

The generated report records input hashes, the centered real unit vector,
projected and original residuals, D-orthogonality, independent physical and
metric residuals at aperture order 2617, centered Fourier overlap with N315,
and the sampled rate budget. The raw 1.16 comparison is retained separately.
No calibration, stability, continuum, or spectral-ordering claim follows.

The new N279 rate is −2.130020064 × 10⁻⁶ with a slope-metric
residual of 2.63 × 10⁻¹², down from 2.71 × 10⁻⁸. The N315 rate is
−2.127029257 × 10⁻⁶. The overlap is 0.99977646. With the N315
magnitude in the denominator the difference is **0.14061%**. The
sampled residual interval is 0.14037% to 0.14085%. This clears the
ambiguity in the original 0% to 1.415% interval and puts the difference
above the 0.1% benchmark. These intervals include solver error only.
They say nothing about the order of the two eigenvalues within the full
spectrum. See the [rate comparison](../reports/bressloff-neighbor-budget.json).

## Reproduce

From the repository root, with the Figure38-115, Figure38-116 and Figure38-117 generated
directories available:

```text
python tools/bressloff_neighbor_budget.py --field Figure38-115/m96-279.npy --saved Figure38-116/angular_polish/tight-279.npy --warm Figure38-116/angular_neighbor/neighbor-279.npy --n315 Figure38-117/spatial_pair/neighbor-315.npy --n315-report Figure38-117/spatial_pair/neighbor-315.json --polish-report reports/bressloff-angular-polish.json --raw-report reports/bressloff-angular-neighbor-fine.json --out Figure38-117/neighbor_budget/neighbor-279-tight.npy --report Figure38-117/neighbor_budget/bressloff-neighbor-budget.json --max-seconds 1800
```

The command writes only generated data and the report under the Figure38-117
directory. It rejects missing or mismatched hashes, nonfinite arrays,
non-unit vectors, failed intermediate reports, and residuals at or above
`1e-11`. The independent check is `angular_krylov.verify_vector(order=2617)`.
