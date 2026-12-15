# Figure 38 · Selfadjoint mixed high/low control

This pass uses the corrected 243- and 279-mode fields from
`Figure38-wider-fields.zip`. Their angular schedules are 2273 and 2617 nodes,
respectively; the calculation does not substitute the 96-node baseline. The
fields retain 48 orientations, bias 0.01, the finite even kernel, gain 10%
above onset, and the fixed nonzero shift used by the 0.1% rate comparison.

The result is a finite-field obstruction, not a continuum stability proof.

## Selfadjoint form

The sampled Jacobian has the nonselfadjoint ordering `A = μ D M`, where `M`
is multiplication by the positive response slope and `D` is the symmetric
spatial/orientation operator. Stability of `I-A` is equivalent by congruence to
positivity of

```text
C = M⁻¹ − μD.
```

For the low/high spatial projections `|i|, |j| <= 99` and its complement,
`D` is block diagonal, so the off-blocks of `C` come from `M⁻¹` only. For a
selfadjoint multiplication operator with values in `[a,b]`, its off-block
norm is bounded by the midpoint cancellation estimate `(b-a)/2`. Here
`a=1/slope_max` and `b=1/slope_min`, giving the reported coupling
`0.27540264` at both fields. This avoids the invalid `||HL||²/gap` argument
for the nonselfadjoint `D M` ordering.

The high block uses the analytic continuous angular bound
`bressloff_joint.tail_multiplier(r)` at the minimum radius of the high mask.
For comparison with the finite angular rule, the wider report’s own schedule
error is added: `9.9713490e-9` at 243 and `9.9938069e-9` at 279. The high
coercivity estimate is

```text
gamma_H >= 1/slope_max − μ (||local||₂ + tail_multiplier(r_min) + schedule_error).
```

| field | aperture nodes | `r_min` (also infinite lattice) | high gap | midpoint coupling | Schur remainder |
|---:|---:|---:|---:|---:|---:|
| 243 | 2273 | 86.90663615 | 2.6714632e-3 | 0.27540264 | 28.3914130 |
| 279 | 2617 | 86.90663615 | 2.6714632e-3 | 0.27540285 | 28.3914569 |

The remainder is `coupling² / gamma_H`. No independent positive low-block
margin was established, so `certified=false` is required. The estimate does
not establish whole-domain stability.

## Beyond the retained modes

The squared wave-number form is positive definite. Outside the square
`|i|,|j|<=99`, a minimum must lie on the boundary `|i|=100` or `|j|=100`; the
nearest integer projection on the other coordinate was checked. With the
actual shift and `q`, this gives `r_min=86.9066361545`. Enumerating every mode
in the finite 243/279 masks gives the same value. Thus the continuous angular
tail bound applies to all integer modes beyond the retained bands as well,
not only to the sampled high complement. This does not control orientation,
field, or low-block errors in the continuum limit.

## Independent small-grid check

The archived 243 response slope was Fourier-resampled to 11×11. At the actual
nonzero shift, a dense assembly of `C=M⁻¹−μD` is selfadjoint to the recorded
floating-point tolerance. Its off-block norm is `0.1988076642`, below the
midpoint bound `0.2838008032`. The separate matrix-free action check has error
`1.7508801e-16`. Translation modes were not measured or counted in this check.

## Limits and next step

The 0.1% benchmark remains a fixed-disturbance rate-sensitivity criterion; it
is not a tolerance for the Schur remainder. This pass is finite-field,
fixed-direction, fixed orientation count, and inherits the wider fields’
2273/2617-node finite angular schedules. It makes no angular-continuum or
whole-domain claim. Zero-shift translation neutrality is not asserted here;
the calculation uses the nonzero benchmark shift.

The next discriminating step is a verified positive low-block bound for `C`
in the response-variable metric, with the same two-sided projection and an
independent small-grid check. Without that low-block margin, the present
remainder quantitatively narrows but does not close the continuum question.

## Replay

Extract `Figure38-wider-fields.zip` into a temporary directory, then run:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_tail_control.py `
  --states replay/wider `
  --out replay/bressloff-tail-control.json
python -m unittest discover -s tools -p "test_bressloff_tail_control.py"
git diff --check -- tools/bressloff_tail_control.py `
  tools/test_bressloff_tail_control.py reports/bressloff-tail-control.json `
  docs/BRESSLOFF_TAIL_CONTROL.md
```

The report verifies each field SHA-256 against `reports/bressloff-wider.json`
and records the corresponding aperture schedule and finite quadrature error.
