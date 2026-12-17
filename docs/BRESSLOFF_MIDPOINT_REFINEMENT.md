# Figure 38 · midpoint refinement

We repeated the [midpoint calculation](BRESSLOFF_MIDPOINT_EXTENSION.md)
at 1.032% above onset. Starting from the corrected field at 45 sites
per spatial axis and 72 orientations, we changed one resolution at a time.

* We increased the orientation count to 96 at fixed spatial width.
* We increased the spatial width to 63 at fixed orientation count.

The source report and source field are supplied explicitly. The report records
the source SHA-256, shape, dtype, critical parameters, accepted-array digest,
3N/5N/7N residuals, invariant triad metrics, translation-gauge residual, and
the direct-translation correction metric. No reverse-branch comparison is
made.

The operator is the project `bressloff_branch_angular` path: finite even
kernel, `critical("even", M, "finite")`, and
`mu = critical_mu * (1 + excess_gain)`. Angular transfer uses
`scipy.signal.resample` on the angular axis; spatial transfer uses the same
periodic resampler independently on axes 0 and 1. The incorrect even-spatial
Nyquist branch is not used because N45 and N63 are odd grids. Correction uses
`fixed_gain_correct(..., max_newton=12)` with the two QR translation gauges.

Direct translation is a spatial Fourier-phase optimization over `(dx, dy)`;
it is never implemented by subtracting a translation field. Relative L2 uses
the corrected finer field as denominator. The report retains the unrounded
sensitivity fraction and a boolean stating whether it is at most 0.001 (0.1%).
We measured relative changes of `1.26e-8` for angular refinement and
`5.11e-9` for spatial refinement.

Run the following command from the package root with fresh output paths.

```text
python tools/bressloff_midpoint_refinement.py \
  --repo-root . \
  --study-root Figure38-125 \
  --source-report reports/bressloff-midpoint-extension.json \
  --out reports/bressloff-midpoint-refinement.json \
  --data Figure38-125/midpoint_refinement \
  --pause Figure38-123/PAUSE Figure38-124/PAUSE Figure38-125/PAUSE
```

The implementation checks free memory before each case, checks pause markers
before and between cases, uses one BLAS/OMP/MKL thread, and writes each
accepted array only once before verifying its digest. A failure is retained as
a case-level partial report and stops the ordered run.
