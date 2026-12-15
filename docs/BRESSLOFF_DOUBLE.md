# Figure 38 · A disturbance that alternates between two cells

The [larger-domain study](BRESSLOFF_SECTORS.md) repeats this case with
a second solver and checks other directions, periods and spatial cutoffs.

**The strongest alternating disturbance decays at the tested resolution.**
The largest rate in this sector was **−0.00186395 per model time unit**.
Doubling the period along the first lattice coordinate therefore revealed
no new linear instability in this calculation. The near-neutral shifts
of the original cell belong to a different sector. Their signs remain
unresolved.

## Which perturbations are included

We used the saved corrected restart at 10% above onset from the
[oversampling study](BRESSLOFF_OVERSAMPLE.md). The reference has 99
retained spatial modes per direction, 297 samples per direction for
the nonlinear response, 48 orientations, bias 0.01 and the finite
angular kernel. This is the even orientation model on the 120°
reciprocal lattice based on [Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).

The [one-cell calculation](BRESSLOFF_OVERSAMPLE_STABILITY.md) allowed
only disturbances that repeat with the original field. We repeated
the stationary field twice along the first lattice coordinate. We let
the disturbance change sign across one cell along that coordinate and
repeat along the second. Its Bloch shift is (½, 0). In units of the
original reciprocal basis it has half-integer first indices from
−49.5 to 49.5 and integer second indices from −49 to 49. Both edges
are included so each mode has its conjugate. No new integer modes
enter the stationary field.

## How we checked the rate

The [calculation](../tools/bressloff_double.py) reuses the Fourier
sector solver and the corrected response slope. In the symmetric
Jacobian we multiply by the square root of the slope before and after
applying the projected kernel. The local angular term and the lateral
term both use the same spatial cutoff. The square root is real and
even under spatial inversion, so its Fourier convolution is real.
We solved for the largest algebraic rate with a seeded starting vector.

For an independent check we reconstructed a real physical disturbance
on the entire 594 × 297 response grid, undid the slope weighting and
used two opposite perturbations of maximum amplitude 10⁻⁵. In this
calculation the full nonlinear response is resampled to 199 × 99
coefficients, retaining both odd and even indices along the long axis.
The physical wavevector has half the first index. We compared the
centered difference of the two vector fields with the rate times the
disturbance, normalizing the error by the disturbance norm.

| Check | Value |
|---|---:|
| Largest alternating growth rate | −0.001863948716 |
| Fourier eigenpair residual | 5.92 × 10⁻¹⁴ |
| Maximum stationary residual on the doubled strip | 6.55 × 10⁻¹⁴ |
| Relative projection and reconstruction error | 1.14 × 10⁻¹⁵ |
| Normalized finite-difference residual | 2.401 × 10⁻¹⁰ |

## Limits

This tests one direction, one period, one Fourier cutoff, one gain and
one corrected field. It does not cover doubling the other direction,
longer periods or the continuum. The [resolution comparison](BRESSLOFF_BANDWIDTH.md)
showed that the 99-mode field still changes on refinement. A sign at
this cutoff needs independent confirmation on finer fields. This is
a linear test and gives no prediction of the final nonlinear pattern.

## Reproduce

From the source package root, place `restart-297.npy` from the
Figure38-bandwidth-fields.zip or Figure38-oversampling-fields.zip
archive in `fields/`. The array's SHA-256 is
`d053f4dca93106bced4147c067e7eb957d590ace1651301b6fe463cafb104431`.
The [earlier solver](BRESSLOFF_OVERSAMPLE.md) also produces it with
`--save fields`. Compare with the [archived report](../reports/bressloff-double.json).

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_double.py --field fields/restart-297.npy --out replay/double.json
python -m unittest discover -s tools -p "test_bressloff_double.py"
```
