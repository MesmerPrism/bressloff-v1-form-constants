# Positive-product odd-sector spectral test

`tools/bressloff_positive_odd.py` tests the saved positive-product Figure 38
states at the four existing matched gains. It does not solve new gains.
Inputs are SHA-256 checked against `reports/bressloff-positive-match.json` and
must be finite, periodic-even under
`0.5*(x + roll(x[::-1,::-1],(1,1),(0,1)))`.

The helper `bressloff_odd_switch._odd_pair` solves two leading modes of the compressed inversion-odd Fourier
operator built from `triad.Odd` on a 3N response grid. Each returned compressed
mode is then converted by `triad.probe` to a full physical perturbation and
checked against the real Jacobian with a finite-difference residual on the
independent probe grid (5N by default).

Both translation derivatives are computed spectrally from FFT wave numbers.
Their singular values must have numerical rank two. Their physical Jacobian
null residuals are separately checked. Returned modes with squared overlap
with this translation basis at or above `1e-6` are excluded. A sign bracket is
reported only for adjacent retained modes whose mode overlap is at least 0.9.
No interpolation or root refinement is performed.

## Regenerated N31/M48 result

| alpha | excess gain | closest retained rate | 5N residual | 5N independent | previous-mode overlap |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.003703197 | −3.640575e−4 | 5.51e−15 | 5.50e−15 | — |
| 6 | 0.006998253 | −1.093135e−3 | 9.99e−16 | 1.14e−15 | 0.9981 |
| 8 | 0.011553729 | −2.507883e−3 | 7.63e−15 | 7.72e−15 | 0.9975 |
| 10 | 0.017199456 | −4.409587e−3 | 4.88e−15 | 4.95e−15 | 0.9957 |

No adjacent tracked pair changes sign, so the report contains no sign bracket.
The 3N odd-sector rates have full physical probe residuals below `5e-9`.
3N/5N/7N stationary and independent residuals, invariant phase, periodic-even
residual, translation singular values, and null residuals are retained in the
JSON report.

Run from the repository root with one BLAS thread:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_positive_odd.py --input-root Figure38-117/positive_match --match-report reports/bressloff-positive-match.json --n 31 --out reports/bressloff-positive-odd.json --work-dir Figure38-120/positive_odd --status Figure38-120/positive_odd/status.txt --pause-marker Figure38-120/PAUSE
```

Metadata keeps `calibration_claim_allowed=false` and
`stability_claim_allowed=false`. Limits: four saved gains only; two compressed
odd modes are not a complete spectrum; finite-grid residual agreement is not a
continuum proof; no global stability, calibration, branch connection, or
Figure 38 identification follows.
