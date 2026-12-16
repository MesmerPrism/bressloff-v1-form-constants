# Bressloff Figure 38 parity-aware translation diagnostic

This 1.23 study is a finite N15/M96 follow-up to the verified translation
window and translation-expansion diagnostics. It reuses their generated field,
reports, and numerical primitives. These generated inputs are read-only.

## Method

The trial is `V = U - r W(d)`. The ordinary low basis and each projected
complement solve are retained. Spatial inversion uses the native Fourier
permutation `k -> -k`; the measured low subspace is diagonalized in that
involution, classifying both columns as odd. The report records the residual
of this classification and the residuals of the first derivative actions.
The largest classification defect is 9.33e-15 or less. The first derivative
reverses parity with action residuals below 1.6e-16. The calculation uses
full cubic and E2 data and preserves the measured intercept.

The Gaussian fourth derivative is bounded directly from
`(t^4 - 6 t^2 + 3) exp(-t^2/2)`, with stationary candidates and the full
chain factor, including both Gaussian scales and four `du` factors. The
existing second-order low-basis norms, WIDER cutoff tail, complementary gap,
true gap, measured solve residuals, and `5e-12` margin are preserved.

Old and new formulas are evaluated on the identical field and fresh projected
solves. Four prior annuli are compared with twenty adjoining geometric bands
from `5e-4` through the documented weak-shift distance
`0.009859479091980988`. Direct eigensolver spot checks are separate from
coverage and never extend an all-angle interval.

## Result

Each interval is recomputed from its own `(a,b)` values. The new primary
annulus `[0.0001, 0.0005]` has normalized lower coefficient
`0.00362674103239298`, up from `0.0005119358` using the previous formula.
The final adjoining log band has a coefficient of
`0.00136071586336945`. All overlapping positive ranges merge by overlap or
adjacency into one connected conditional interval,
`[0.00007, 0.00985947909198099]`.

The direct endpoint checks at `0.0005` and `0.00985947909198099` are reported
separately and do not create or extend that coverage result.

The full cubic tensor bound is `1.19805905815088e-16`; the four actual E2
entry norms are retained, with aggregate bound `0.0967547450272116`. The
fourth-derivative scalar supremum is `3.0`, with diagonal bound `112.30349532` and full operator bound
`111.808474238501`. Centered H3/H2 relative errors are
below `3e-10`, and polynomial trial remainder controls are retained. The
report also retains the nonzero intercept, angular circle, complementary gap,
finite WIDER tail, solve residuals, and endpoint eigensolver residuals.

## Reproduction

Run from the repository root with the generated data present.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_translation_parity.py `
  --field Figure38-120/schur_spectrum/corrected-n15-5n.npy `
  --spectrum reports/bressloff-schur-spectrum.json `
  --gap reports/bressloff-schur-gap.json `
  --window reports/bressloff-schur-window.json `
  --work Figure38-123/translation_parity `
  --out reports/bressloff-translation-parity.json `
  --pause Figure38-123/PAUSE
```

```powershell
python -m unittest discover -s tools -p test_bressloff_translation_parity.py
```

The 5e-12 numerical allowance remains an assumption. The argument leaves
zero shift, radii below 7e-5, larger radii and the continuum unresolved.

## Claim limits and metadata

`model_family` is `bressloff_orientation_hypercolumn`, `source_key` is
`bressloff-2001`, and the report marks calibration and stability claims false.
This is generated summary data only. It makes no claim of rigorous rounding,
continuum validity, exact neutrality, or global stability. Direct signs,
finite differences, parity residuals, and the angular enclosure are finite
N15/M96 diagnostics and do not replace an interval proof.
