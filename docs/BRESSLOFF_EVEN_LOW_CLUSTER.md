# Figure 38 · N45/M48 low-gain decaying-mode cluster

This generated diagnostic tests the weak second-rank overlap reported between
2% and 3% on the positive even arm. It uses the three saved N45/M48 fields at
2%, 3%, and 4% from `Figure38-123/positive_odd_extension`. No stationary solve
is performed.

At zero shift, four leading inversion-even modes are computed independently
from the 3N action. Each mode is checked against the full retained 5N action
and an independent 5N response probe. The report retains the normalized
absolute overlap matrix, best full permutation, assignment margins, signed
mode correlations, exchange correlations, source hashes, phase/ratio controls,
and the three-mode negative-rate subspace QR principal-angle cosines.

## Controls and rates

| gain | four rates, descending | max field residual | max 5N action residual |
|---:|---|---:|---:|
| 0.02 | 0.002876412608, -0.005634175785, -0.007191599481, -0.014234537365 | 2.44e-15 | 5.63e-12 |
| 0.03 | 0.003346069940, -0.007126168435, -0.007511392110, -0.015771816945 | 3.39e-15 | 1.75e-11 |
| 0.04 | 0.003547009882, -0.007062725444, -0.008280836480, -0.016818911478 | 6.66e-16 | 4.13e-12 |

The saved-field phase/product and `2x/(y+z)` ratio controls are recorded per
state. The first two rates agree with
`reports/bressloff-positive-even-bridge.json` to below 8.0e-15, and the saved
field hashes agree exactly with both input reports.

## Four-mode matching

The best full permutation between 2% and 3% is `[0, 2, 1, 3]`. Thus the
two-mode comparison missed a change of rank. The 2% rank-2
mode matches the 3% rank-3 mode at 0.979053362984. The leading overlap is
0.996979396115, equal to the installed bridge leading overlap to numerical
precision. Between 3% and 4%, the permutation is `[0, 1, 2, 3]`. The leading
overlap is 0.997560184342 and the rank-2 overlap is 0.999280550938.

All four selected overlaps exceed the 0.9 per-mode threshold. Margins are
retained even when smaller than the leading-mode margins. The table shows
the principal-angle cosines for the three decaying modes (ranks 2–4).

| interval | cosines |
|---|---|
| 2% → 3% | 0.998883102177, 0.993418300451, 0.986907821613 |
| 3% → 4% | 0.999280550955, 0.994631800458, 0.991391929589 |

These subspace values support a quantitative decaying-cluster comparison, but
they do not locate an exact crossing or establish a sign flip.

## Reproduction

Run with one BLAS thread and with both PAUSE markers absent.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_even_low_cluster.py --study-root . --project-tools tools --odd-report reports/bressloff-positive-odd-extension.json --bridge-report reports/bressloff-positive-even-bridge.json --work-dir Figure38-124/even_low_cluster --status Figure38-124/even_low_cluster/status.txt --out reports/bressloff-even-low-cluster.json --pause-marker Figure38-123/PAUSE --pause-marker Figure38-124/PAUSE
```

The study is a finite-grid sampled diagnostic. It does not claim calibration,
global stability, an exact crossing, a sign flip, or a branch connection.
