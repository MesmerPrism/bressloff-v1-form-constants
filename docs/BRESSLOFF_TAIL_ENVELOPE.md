# Figure 38 · Continuous high-block tail envelope

This pass bounds the response-variable high block uniformly over Bloch shifts
`s1,s2 in [-1/2,1/2]`, outside the square `|i|, |j| <= 99`, for the actual
WIDER parameters:

```text
q0       = 1.0036017573926368
mu       = 0.9953930048807454
slope_max= 1.000100010001
shift    = (0.009003755154396532, 0.004017676080134898)
orientations = 48
```

The local matrix is constructed with `Hexagon("even", 11, 48)`; it is
independent of the spatial cutoff.  The minimum shifted radius outside the
99-square obeys
`r >= q*sqrt(3)/2*99.5`.  For an explicit rational safety margin the report
uses

```text
q_floor   = 1003601/1000000 < q0
sqrt3_floor = 433/250 < sqrt(3)
r_floor   = 86477287367/1000000000 = 86.477287367
tau_upper = 9267/5000000 = 0.0018534
mu_upper  = 9953931/10000000
slope_upper = 10001001/10000000
```

`joint.tail_multiplier(r_floor)` is `0.0018532514903776616`. Analytically,
using `pi > 3.14159`, `(7979/10000)^2 > 2/3.14159`,
`(86105/1000)^2 < r_floor^2-64`, and a 61-term positive Taylor sum proving
`e^32 > 5e13` (hence `e^-32 < 2e-14`), the tail is below
`0.0018533186226179273`, leaving `8.1377e-8` of rational tau safety margin.
The rational constants are checked against the exact WIDER values in the
report and tests.

## Certified mask bound

For a fixed high ray, write the nonnegative angular diagonal as an integral
over one axial period.  Apart from measure-zero endpoints, exactly 32 of the
48 axial centers lie in the `2pi/3` aperture, and those centers are
contiguous cyclically.  Therefore the diagonal is a positive mixture of
cyclic masks with 32 consecutive ones.  The total scalar mixture mass is
bounded by the fixed-shift value
`tau = joint.tail_multiplier(86.90663615450477) = 0.0018440173463753517`.
For the uniform Bloch box, the proof uses the larger rational `tau_upper`
above, with the explicit analytic inequalities just stated.

Convexity of the largest Hermitian eigenvalue then gives the all-radius,
all-angle bound

```text
sup lambda_max(local + diag(lateral))
  <= max_start lambda_max(local + tau*diag(mask_start)).
```

The 48 mask matrices give a fixed-shift numerical eigensolver comparison of
`1.0014853093522202`; this value is not the machine certificate. The uniform
rational certificate uses the conservative `tau_upper`, symmetrizes the stored local
floats, bounds their measured entrywise asymmetry plus `1e-15` integer
rounding in the infinity norm, and applies a diagonal loading margin of
`1e-8`.  Its integer Bareiss
certificate proves the upper bound `1.001494` for every one of the 48 masks.
In the JSON, these are named `fixed_shift_numerical_mask_eigenvalue` and
`uniform_certified_mask_bound`, respectively; `uniform_mask_certificate`
contains the exact pivot record.
Using the rational `mu_upper` and `slope_upper`, the uniform guarantee is

```text
gamma_H >= 1/slope_upper - mu_upper*1.001494
        = 0.0030196927276070974.
```

The exact integer check uses fraction-free Bareiss leading principal pivots
of `B I - (local_rounded + tau_upper*mask + rounding_margin I)`.  All 48
leading-pivot sequences are positive.  Cyclic rotation is not assumed to
reduce the check: every rotation is checked and stored.  A deliberately
under-loaded bound fails the test.

This scope is the stored local 48-channel matrix, its stated input rounding,
continuous aperture, and the uniform high block only.  It does not provide a
positive low-block margin, a Schur stability certificate, zero-shift
translation neutrality, or global stability.

## Witness quadrature

The existing fixed-shift ray witness is retained for comparison and is
diagnostic rather than part of the uniform proof.  The old
192-node quadrature is retained only as a convergence comparison because it
can miss the narrow high-radius peaks.  The report recomputes the witness at
192, 768 and 2048 Legendre nodes and independently with adaptive integration
to `2e-13` absolute and relative tolerances.  The high-order and adaptive
values are required to agree in the focused tests.

The fixed-shift mask eigensolver values remain numerical comparisons.  The
uniform result is instead based on the exact integer positive-definiteness
certificate after rational rounding/loading; it is still scoped to the
stored local matrix and the declared input rounding.  The exact next
stability step is an independent positive low-block margin in the same
response-variable metric.

## Replay

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_tail_envelope.py --out reports/bressloff-tail-envelope.json
python tools/test_bressloff_tail_envelope.py
git diff --check -- tools/bressloff_tail_envelope.py `
  tools/test_bressloff_tail_envelope.py reports/bressloff-tail-envelope.json `
  docs/BRESSLOFF_TAIL_ENVELOPE.md
```

The calculation is operator-only, uses no field solve, and records generated
summary data with `calibration_claim_allowed=false`.
