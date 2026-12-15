# Figure 38 · 96-orientation continuous high-block envelope

This 1.15 diagnostic extends the 1.14 high-frequency mask certificate from
the fixed 48-channel matrix to the actual 96-orientation WIDER local matrix.
It uses the same spatial cutoff `|i|,|j| <= 99`, the same WIDER parameters and
the continuous aperture. No field is loaded or solved.

## Result

The stored 96-channel local matrix is checked independently by evaluating each
cosine harmonic with `scipy.integrate.quad(weight="cos", wvar=2*k)` on
`[0, pi/2]`, then reconstructing the matrix with the explicit cosine DFT.
The independent comparison is within `1e-13` of the stored float matrix.
The finite axial kernel is normalized by its first harmonic
(`harmonic[1] = 1`). The two existing helper functions are known to be the
same imported function by reference and are not treated as independent
evidence.

For every Bloch shift in `[-1/2,1/2]^2`, the continuous-aperture lateral
diagonal is a positive mixture of cyclic masks with exactly 64 of 96
consecutive entries active. Convexity of the largest Hermitian eigenvalue
reduces the bound to these 96 masks. The 1.14 rational tail constants remain
valid because the spatial cutoff, WIDER `q`, aperture and radius argument are
unchanged.

| quantity | 96 orientations | 48 comparison |
|---|---:|---:|
| cyclic mask width | 64 of 96 | 32 of 48 |
| fixed-shift numerical mask maximum | 1.0014847634103476 | 1.0014853093522205 |
| rational uniform upper envelope | 1.001494 | 1.001494 |
| certified high-block margin | 0.0030196927276070974 | 0.0030196927276070974 |

The margin is the rational calculation

```text
1 / (10001001/10000000) - (9953931/10000000) * (500747/500000)
```

The fixed-shift numerical values are diagnostics only. The uniform result is
the rational upper envelope after outward rounding of the 96×96 local matrix
at scale `10^15`, a `1/10^8` diagonal loading allowance, and exact
fraction-free Bareiss pivots. The rounded local matrix is checked to be
exactly circulant. Therefore every cyclic mask matrix is permutation-congruent
to the representative start-0 matrix; its 96 positive leading pivots certify
all 96 masks without storing 96 pivot vectors. The report retains the
representative minimum pivot and the per-mask count. The rounding allowance
is computed exactly with `Fraction.from_float` from the unsymmetrized raw
entries, including asymmetry and floating-operation rounding, and is required
to fit under the diagonal loading.

## Scope and limitations

This is a high-block certificate for the finite response-variable operator
outside the square `|i|,|j| <= 99`, uniform over the stated Bloch box. It is
not a full stability result: no positive low-block margin, mixed low/high
Schur-complement bound, zero-shift translation-neutrality proof, or continuum
claim is made. The exact next discriminating step is an independently bounded
low-block and coupling estimate using this high-block margin.

The generated report sets `calibration_claim_allowed=false`, identifies the
model family and source key, and keeps the 48-channel comparison separate from
the 96-channel certificate.

## Replay and tests

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_angular_envelope.py --out replay/angular-envelope.json
python -m unittest tools/test_bressloff_angular_envelope.py
git diff --check -- tools/bressloff_angular_envelope.py `
  tools/test_bressloff_angular_envelope.py reports/bressloff-angular-envelope.json `
  docs/BRESSLOFF_ANGULAR_ENVELOPE.md
```
