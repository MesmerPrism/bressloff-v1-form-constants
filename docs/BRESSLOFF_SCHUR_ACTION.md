# Figure 38 · Applying the coupled Schur complement

The [calculation](../reports/bressloff-schur-action.json) separates
the two first angular harmonics from the remaining harmonics at each
spatial frequency. A conjugate-gradient solve accounts for the response
of the remaining harmonics to the selected perturbation. At N15 the
largest shifted radius lies below 20, so we keep both first harmonics
at every frequency.

The field uses M96 and an unshifted stationary solve. At the weak
Bloch shift only the perturbation operator changes. The diagonal is
the triangular WIDER aperture integral with 134 quadrature nodes.
For the compressed response slope S and connectivity D the form in
physical perturbation variables is

    H = S − μ S D S = −S J.

The positive slope makes this form congruent to C = S⁻¹ − μ D.
The selected harmonics in the two coordinate systems need not
correspond under that transformation. We do not apply the complement
bound from [the rank argument](BRESSLOFF_RANK_REDUCTION.md) directly
to the physical-space split.

## Effect of response sampling

Starting from the archived N243 field, we resampled to N15, enforced
periodic inversion and corrected the stationary field on a 3N grid.
The maximum residual was 9.31 × 10⁻¹³. At the same retained bandwidth,
evaluating the response on 5N instead raised it to 2.06 × 10⁻⁹.
At zero shift the two retained translation directions gave normalized
Schur residuals of 1.19 × 10⁻⁸ and 1.92 × 10⁻⁸. This sensitivity
motivated [a finer response calculation](BRESSLOFF_SCHUR_SPECTRUM.md).

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_schur_action.py `
  --input Figure38-115/m96-243.npy `
  --work Figure38-120/schur_action `
  --out reports/bressloff-schur-action.json `
  --n 15
```

The N3 check builds dense blocks from the same slope and connectivity
actions, then solves the reduced problem independently. A second
[reference calculation](BRESSLOFF_SCHUR_REFERENCE.md) constructs the
blocks from explicit Fourier matrices. These are small-grid controls.

For each translation we check the full H action, its retained part,
and the Schur action on the retained translation separately. A positive
curvature check on a single right-hand side gives no guarantee for
all directions. The results describe finite grids and sampled shifts.
