# Figure 38 · Testing a continuous segment on the finite grid

Can the pattern found by correcting the midpoint at 1.032% above
onset be followed to the last saved pattern of the reverse run at
1.270173%? We tested a continuous path between these gains on the
45 × 45 grid with 72 orientations and a 135 × 135 response grid.
We restricted the calculation to fields unchanged by inversion
about a [common center](BRESSLOFF_MIDPOINT_PARITY.md).

**All four closed intervals passed the numerical contraction test.**
If the estimated bounds hold, the equation has a continuous family
of solutions within **1.645 × 10⁻⁶ RMS** of the centered path. This
is a bound in field units. The smaller number 2.28 × 10⁻¹⁰ bounds
the residual in the equation.

## What we checked

The [approximation](BRESSLOFF_MIDPOINT_EVEN_PATH.md) interpolates
five centered fields with a degree-four polynomial in t. The coordinate
t varies linearly with gain. On each interval we estimated a
[lower bound on the response slope](BRESSLOFF_MIDPOINT_INTERVAL.md)
and an upper envelope at every point of the fine grid. We then
checked the [Schur complement](BRESSLOFF_MIDPOINT_COERCIVITY.md)
at a common trial value τ = 0.0003.

| Interval in t | Minimum slope estimate | Lower estimate for the smallest Schur eigenvalue |
|---|---:|---:|
| −2 to −1 | 0.93222 | 0.0007313 |
| −1 to 0 | 0.92935 | 0.0007796 |
| 0 to 1 | 0.92652 | 0.0008135 |
| 1 to 2 | 0.92373 | 0.0008263 |

Entries are rounded down. The calculation retained six directions
in the Schur matrix and accounted for 72,930 complementary
directions through two residual corrections. A separate calculation
using direct Fourier synthesis on the response grid reproduced all
four Schur estimates within 2 × 10⁻¹³.

The [uniform contraction test](BRESSLOFF_MIDPOINT_RADIUS.md) used the
largest residual and Jacobian variation estimates and the smallest
inverse margin across all four intervals. The inverse margin was
0.00027712, above the required 0.00018122. At the selected radius
the estimated contraction factor was below 0.428, and the map used
less than 71.4% of the available radius.

## Limits

The calculation uses floating point without outward-rounded interval
arithmetic. The bounds support a conditional conclusion on this
finite grid. They do not prove exact existence or identify the rest of
the path back to 10%. They also leave open connections to the positive
and switched patterns and stability under perturbations outside the
inversion-even subspace. Removing the two translation directions from
this calculation does not establish their stability.

## Reproduction

Use the generated 1.25 fields and sidecars. The calculation checks
the normalized input report hashes before evaluating the intervals.

```powershell
python tools/bressloff_midpoint_validation.py --root . --segment-report reports/bressloff-midpoint-segment.json --parity-report reports/bressloff-midpoint-parity.json --even-report reports/bressloff-midpoint-even-path.json --out reports/bressloff-midpoint-validation.json --subdivisions 4
```
