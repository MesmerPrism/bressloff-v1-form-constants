# Figure 38 · How close to zero shift does the bound hold?

The [15-site calculation](BRESSLOFF_TRANSLATION_PARITY.md) and
[21-site calculation](BRESSLOFF_TRANSLATION_WEIGHTED.md) now give
a conditional damping bound in every direction down to a common
radius of **0.000037**. We first reconstructed all 24 original
intervals on each grid from the two reports.

The fixed outer radius is `b=7e-5`, linking to the prior
`[7e-5, 4.5e-4]` interval. Each grid is bisected independently in `a` using
its own parity or weighted formula. The primary allowance remains `5e-12`.

## Independent thresholds

| grid | failed/successful threshold | rounded-up endpoint | status at common endpoint |
|---|---:|---:|---|
| N15 parity | `3.53708e-5` | `3.6e-5` | positive |
| N21 weighted | `3.63348e-5` | `3.7e-5` | positive |

The conservative shared endpoint is therefore `3.7e-5`, the maximum of the
two rounded endpoints. At `[3.7e-5, 7e-5]`, the reconstructed new
coefficients are `3.5752676573080325e-4` (N15) and
`1.4359656639887635e-4` (N21). This is a conditional fixed-grid statement;
there is no claim at `r=0` or below the shared endpoint.

The N15 parity formula uses its stored projected intercept, parity trial
constants, cubic bound, E2 bound, complement loss, and Schur penalty. The N21
formula uses the stored weighted E2 branch and also replays the old penalty.
The weighted coefficient alone sets the N21 threshold. The old
penalty provides a comparison. With b fixed, reducing a increases
the losses involving 1/a and 1/a². This monotonicity lets us bracket
the sign change of the bound by bisection. A negative lower bound
leaves the physical sign unresolved.

## Allowance sensitivity

At `1e-11`, the rounded endpoints are `5.0e-5` (N15) and `5.1e-5` (N21).
At `2e-11`, N15 reaches `7.0e-5`; N21 is unresolved because its threshold
exceeds the fixed outer radius `b=7e-5`. These diagnostics do not replace the
primary allowance.

The arithmetic allowance sets most of the inner limit. At the shared
endpoint, the curvature contribution is 5.68 × 10⁻¹² on N15 and
5.52 × 10⁻¹² on N21. The assumed allowance alone consumes 5 × 10⁻¹².
The measured intercepts cost another 1.94 × 10⁻¹³ and 3.20 × 10⁻¹³.
The calculation retains those departures from exact neutrality.

## Reproduction

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_translation_inner.py `
  --parity reports/bressloff-translation-parity.json `
  --weighted reports/bressloff-translation-weighted.json `
  --out reports/bressloff-translation-inner.json --pause Figure38-123/PAUSE
python -m unittest discover -s tools -p test_bressloff_translation_inner.py
```

The report is generated summary data only. It makes no continuum, calibration,
stability, global, or source-reproduction claim.
