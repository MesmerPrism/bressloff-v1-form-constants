# Figure 38 · Separating translations from the next mode at N27

On the corrected N27 field at 10% above onset, two nearly neutral
modes complicate the interpretation of slow decay. We asked how
far the next eigenvalue lies from zero at zero Bloch shift.
The calculation uses 96 orientations and a 5N response grid.
The maximum stationary residual was below 8.35 × 10⁻¹³ on both
5N and 7N.

## Two eigenvalue problems

Write S for the projected response derivative and J for the
linearized dynamics. The symmetric matrix H = −SJ has the same
quadratic form sign as the generalized problem H v = λ S v.
Their eigenvalues differ. The generalized eigenvalues are the
decay rates of the dynamics.

We eliminated the complementary angular components using 1,458
linear solves. The resulting Schur matrix retains two coefficients
per spatial frequency. Its third ordinary eigenvalue is 0.00190602.
The largest relative residual in a complementary solve was below
10⁻¹¹. The estimated action and diagonalization errors sum to less
than 4.00 × 10⁻¹¹.

To obtain a lower bound for the full ordinary problem, we use
the smaller of the error-adjusted third Schur eigenvalue and the
complementary lower bound. We divide by the squared norm bound
for the change of variables, 1.08594. For the generalized problem
we also divide by an upper bound on the slope. A three-dimensional
lifted trial space supplies an independent upper bound.

| Full problem after the first two modes | Conditional lower bound | Direct estimate | Trial upper bound |
|---|---:|---:|---:|
| Generalized decay rate | 0.00175500 | 0.00203447 | 0.00203460 |

The [earlier direct scan](BRESSLOFF_GAP_SCAN.md) lands inside this
interval. The [Schur report](../reports/bressloff-schur-27.json)
includes the spectra, residuals and lift estimates. The interval
is conditional on floating-point calculations at this finite
resolution. It leaves the signs of the first two modes open and
does not extend to other shifts or to the continuum.

## Reproduction

Run from the package root with the N27 field from Figure38-121.
Allow about 0.82 GB for the reconstruction file. A completed
checkpoint can be reused after its shape and hashes pass validation.

```powershell
python tools/bressloff_schur_27.py --source Figure38-121/gap_scan/corrected-n27-5n.npy --work Figure38-123/schur_27 --out reports/bressloff-schur-27.json
```
