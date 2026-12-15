# Figure 38 · Mixed high/low Schur obstruction

This pass corrects the earlier interpretation of the translation trial. That
trial is not a low-only `C` trial supported on `|i|,|j|<=99` in the Euclidean
response norm. Its quadratic form is not a low-block margin and supplies no
coupling threshold.

The clean obstruction below uses a genuine low-block vector. It is conditional
on the two stored finite fields, the fixed weak oblique shift, 48 orientations,
and the stated sampled positive response slopes.

## Compatible form and witness

All inputs use the finite even model, bias `0.01`, gain excess `0.1`, 48
orientations, low cutoff `|i|,|j|<=99`, and native shift

```text
(s1,s2) = (0.009003755154396532, 0.004017676080134898).
```

The response-variable selfadjoint form is

```text
C = M^(-1) - μD,
```

and the mixed block is `P_H M^(-1) P_L`. Positive coercivity of `C` is the
relevant sufficient direction; the high-block gap is represented as a
positive number after this sign convention.

Take a unit constant spatial response times the first angular cosine
harmonic, `cos(2*pi*j/48)`, at periodic spatial index `(i,j)=(0,0)`. It lies
entirely in the low block for every Bloch shift. The finite-even local matrix
is normalized so its Rayleigh quotient on this harmonic is exactly `1`. The
native shifted `k=0` lateral symbol is checked pointwise nonnegative; its
Rayleigh quotient is positive, so it only strengthens the obstruction.

For sampled slope minimum `a`, the witness gives the upper bound

```text
lambda_min(C_L) <= 1/a - μ*local_Rayleigh - μ*lateral_Rayleigh.
```

Even dropping the lateral term gives an upper bound near `0.555`; retaining
the measured nonnegative lateral term gives about `0.55529`. This is an upper
bound on the true low minimum, not a low-block certificate.

## Quantified obstruction

| field | sampled `a` | low upper bound, local only | low upper bound, local+lateral | finite-rule penalty | uniform tail penalty |
|---:|---:|---:|---:|---:|---:|
| 243 | 0.644867861 | 0.555312281 | 0.555287807 | 28.3914130 | 25.1173290 |
| 279 | 0.644867684 | 0.555312705 | 0.555288230 | 28.3914569 | 25.1173676 |

The penalties are `kappa²/gamma_H` using the same global midpoint coupling
bound. The finite-rule gaps are the per-field tail-control gaps, including
their finite angular schedule error. The uniform tail-envelope gap is
`0.0030196927276070484`, from the continuous-aperture 48-channel mask
certificate with fixed sampled slopes. It is a separate assumption and does
not replace finite schedule or field certification.

Thus no sharpening of the low-block estimate alone can close this sufficient
condition: both global midpoint penalties exceed the low witness upper bound
by more than a factor of 45. The required next step is a sharper coupling
estimate in the same response metric or a genuinely nonuniform Schur
complement.

## Limits and prerequisites

The script cross-checks the 243/279 field hashes across the control,
translation-form, and resolvent inputs, and checks cutoff, orientation count,
shift, response coordinates, signs, local positivity, and lateral
nonnegativity. The translation and resolvent reports are prerequisites and
compatibility checks only.

This is a finite-field, fixed-direction, fixed-orientation-count,
positive-coercivity obstruction. It is not a physical-instability proof, a
continuum result, or a claim that the actual low spectrum equals the witness
value. `calibration_claim_allowed=false` is recorded in the report.

## Reproduction

No field solve is needed:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_schur_screen.py --out replay/schur-screen.json
python -m unittest discover -s tools -p 'test_bressloff_schur_screen.py'
git diff --check -- tools/bressloff_schur_screen.py `
  tools/test_bressloff_schur_screen.py reports/bressloff-schur-screen.json `
  docs/BRESSLOFF_SCHUR_SCREEN.md
```

The exact next discriminating step is to preserve this low witness and obtain
either a sharper coupling bound or a nonuniform Schur estimate; improving the
low-block estimate alone cannot close the current screen.
