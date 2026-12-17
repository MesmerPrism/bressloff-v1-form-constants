# Figure 38 · How closely does the centered path satisfy the equation?

The [five stationary fields](BRESSLOFF_MIDPOINT_SEGMENT.md) span gains
from 1.032% to 1.270173% above onset. We applied the [same translation](BRESSLOFF_MIDPOINT_PARITY.md)
to every field and averaged each one with its spatial inversion.
A degree-four polynomial in the gain passes through the five
resulting fields. We evaluated the stationary equation along this
path at 45 sites per axis and 72 orientations, with the response
sampled at 135 sites per axis.

**The estimated upper bound on the root mean square residual is
2.28 × 10⁻¹⁰ across the full interval.** The largest measured value
at 33 distinct gains was 1.35 × 10⁻¹⁰, rounded up. It fell between
the gains used for the interpolation.

## Comparing the estimates

Let t increase from −2 to 2 with equal steps between the five gains.
For the centered path the [original estimate](BRESSLOFF_MIDPOINT_TUBE.md)
gave 5.15 × 10⁻⁹. It used the five nodal residuals and an estimate of
the fifth derivative between them. To tighten the estimate, we kept
the same path and interpolated its **residual** separately in each
of four intervals. Each interval uses five equally spaced gains.
This gives 17 distinct samples, with 16 more held back for checks.

| Interval in t | Estimated upper bound on RMS residual | Largest RMS interpolation error at held-out gains |
|---|---:|---:|
| −2 to −1 | 2.211 × 10⁻¹⁰ | 1.087 × 10⁻¹³ |
| −1 to 0 | 8.137 × 10⁻¹¹ | 1.155 × 10⁻¹³ |
| 0 to 1 | 8.187 × 10⁻¹¹ | 1.210 × 10⁻¹³ |
| 1 to 2 | 2.279 × 10⁻¹⁰ | 1.252 × 10⁻¹³ |

We rounded entries up. The [Bernstein calculation](BRESSLOFF_MIDPOINT_BERNSTEIN.md)
bounds the norm of the interpolated residual and adds 5.03 × 10⁻¹²
for the remainder, rounded up. This reduces the upper estimate by
a factor of 22.6. The held-out errors check only the interpolation.

At the five original gains the maximum absolute difference between
the residual and its inversion was below 2.78 × 10⁻¹⁶. Applying the
linearization to one even test field at each gain gave differences
below 5.56 × 10⁻¹⁶. These observations agree with inversion symmetry
of the finite convolution and response.

The estimates use floating-point arithmetic. A small residual can
still occur far from a solution if the equation is nearly singular.
We need uniform control of the inverse linearization in the even
subspace to estimate the distance to a true branch.

## Reproduction

Run from the repository root with the generated 1.25 fields and
sidecars. Use one thread for each numerical library.

```powershell
python tools/bressloff_midpoint_even_path.py --root . --segment-report reports/bressloff-midpoint-segment.json --parity-report reports/bressloff-midpoint-parity.json --out reports/bressloff-midpoint-even-path.json --verify-eighth-points
```
