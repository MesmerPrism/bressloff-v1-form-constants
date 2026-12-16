# Figure 38 generalized zero-shift gap extension

This report extends the M96 zero-shift generalized `(H,S)` calculation to
N33, N39, and N45. The physical operator is `J = -I + mu D S` and
`H = -S J`. Reported rates are generalized `-J` rates rather than Schur
eigenvalues.

Each field is regenerated from the canonical N243/M96 state with the fixed
5N correction schedule. The 7N stationary residual is a separate check.
The eigensolver uses `scipy.sparse.linalg.eigs` on `2I+J` with `which=LR`, a
fixed seed, and no zero-shift inversion. The first four unshifted J residuals,
the separate H minus rate times S residuals, realness, weighted
orthogonality, translation-plane S-metric checks, parity, spatial-frequency
content, and the three-vector Ritz calculation are recorded.

## Findings

The third generalized rates are `0.001510272835858695` at N33,
`0.001782374754427440` at N39, and `0.001565307507928493` at N45. All three
are above `0.0015`. The series is non-monotone because it rises at N39 and
falls at N45. Centered Fourier-padding absolute cosines are `0.9953604768`
from N33 to N39 and `0.9959050623` from N39 to N45.

Fresh 5N corrections took 81, 59, and 73 iterations at N33, N39, and N45.
The archived fields and third modes have separate SHA256 records in the
JSON report. The three-vector Ritz upper bounds are
`0.001510272835861151`, `0.001782374754427391`, and
`0.001565307507930455` in the same grid order.

The angular sensitivity audit reevaluates each saved stationary field and real
third mode with `scipy.signal.resample` at fixed 7N spatial response samples.
It changes only the diagonal angular order from the scheduled value to that
value plus 50. The orders are 297 to 347 at N33, 352 to 402 at N39, and 407
to 457 at N45. This is a separate fixed-mode evaluation from the generalized
operator residual check. No new eigensolve is used for this audit, and the
labels do not assert statistical independence.

At N33 the scheduled audit rate is `0.001510272835861255`, differing from the
scan rate by `2.56e-15`. The angular-order rate change is `1.05e-16`. The
largest recorded residual is `2.70e-15`. The acceptance limits are `1e-10`
for rate differences and `1e-9` for residuals. The same checks are recorded
for N39 and N45.

The N99 M48 96-node filter gap is a comparison on a different finite model.
This extension makes no inference about it.

## Reproduction

Run from the integrated repository root with one BLAS thread.

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:PYTHONPATH='tools'
python tools/bressloff_gap_extension.py --source-root Figure38-115 --work Figure38-122/gap_extension --out reports/bressloff-gap-extension.json
```

The generated corrected fields, third-mode archives, and `status.txt` are
external work products in `Figure38-122/gap_extension`. The JSON report is
the tracked summary. The metadata keeps
`calibration_claim_allowed=false` and `stability_claim_allowed=false`.

An explicit archive replay can verify the report in a fresh external folder
without an eigensolve. It copies the hash-checked fields and modes, then
recomputes the angular audit.

```powershell
python tools/bressloff_gap_extension.py --source-root Figure38-115 --work Figure38-122/gap_extension/replay_check --out Figure38-122/gap_extension/replay_check/bressloff-gap-extension.json --replay-report reports/bressloff-gap-extension.json --replay-archive-root Figure38-122/gap_extension
```

Limits include the finite N33/N39/N45 grids, the fixed M96 angular sampling,
the bounded correction and eigensolver tolerances, and the absence of a
continuum or stability claim.
