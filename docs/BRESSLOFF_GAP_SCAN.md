# Figure 38 generalized zero-shift gap scan

This diagnostic checks whether the third generalized rate of the
inversion-symmetric real Fourier pair `(H,S)` rebounds above `0.0015`.
It uses the physical identity `H = -S J`, with `J = -I + mu D S`; reported
rates are therefore generalized `-J` rates, not Schur eigenvalues.

The canonical N243/M96 field is resampled and freshly corrected at N21, N27,
and N33 using the repository `bressloff_schur_refinement` correction path.
Both 5N and 7N stationary defects are recorded. The matrix-free solve uses
`scipy.sparse.linalg.eigs` on `2I+J`, `which=LR`, with a reproducible seed and
no zero shift-invert. Full unshifted `J` and `H - rate*S` residuals, realness,
weighted orthogonality, translation overlaps, parity, spatial-frequency
localization, and a translation-inclusive three-vector Ritz upper bound are
reported.

The independent residual is `H - rate*S` (alongside the direct `J` residual),
with rates defined as generalized eigenvalues of `-J`.

## Findings

The third generalized rates are `0.001263776276192230` at N21,
`0.002034469598953814` at N27, and `0.001510272835858695` at N33.
The rate is below `0.0015` at N21 and above it at N27 and N33. The N33
rebound is marginal. Fresh canonical corrections took 74, 74, and 81 recorded
iterations at N21, N27, and N33. The N21 corrected-field hash matches the
confirmed 1.20 hash and the replayed third rate differs by
`-3.353861404212276e-6`.

This is a finite generated diagnostic only. `calibration_claim_allowed` and
`stability_claim_allowed` are false. The N99 M48 96-node filter gap is listed
only as a comparison on a different finite model; it provides no inference
for this scan. No dense WIDER N>21 block is formed.

Reproduce from the repository root with one BLAS thread.

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_gap_scan.py --source-root Figure38-115 --work Figure38-121/gap_scan --out reports/bressloff-gap-scan.json
```

The generated corrected fields and `status.txt` are external work products in
`Figure38-121/gap_scan`. The JSON summary is the report output.
