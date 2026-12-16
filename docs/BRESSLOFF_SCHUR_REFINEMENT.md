# Figure 38 · N21 Schur refinement

This report is a finite-grid refinement of the physical Fourier Schur spectrum
at `N=21`, `M=96`. It starts from the generated canonical
`Figure38-115/m96-243.npy` cross-budget field, resamples it to N21, and uses
`bressloff_schur_action.correct_field(..., factor=5)` for the unshifted
stationary correction. The correction is checked independently on both 5N and
7N response grids at a maximum residual below `1e-12`.

Both zero shift and the exact `bressloff_angular_rate.SHIFT` are evaluated with
the parent `bressloff_schur_spectrum.evaluate` function. Every one of the 882
retained Schur columns is assembled; progress is recorded every 15 columns in
the external work directory. The report includes the complete generated
eigenvalue spectra, first-four translation overlaps, complement bounds, and
actual residual diagnostics.

## Results

The [corrected field and two spectra](../reports/bressloff-schur-refinement.json)
come from 74 field updates followed by two complete reductions. The maximum
stationary defects were 9.604 × 10⁻¹³ at 5N and 9.602 × 10⁻¹³ at 7N.

| Shift | Positive | Unresolved | Negative | Smallest three Schur eigenvalues |
|---|---:|---:|---:|---|
| Zero | 880 | 2 | 0 | −3.22e−13, 3.87e−13, 1.18413e−3 |
| Weak | 882 | 0 | 0 | 4.00497e−7, 2.25069e−6, 1.18609e−3 |

Both numerical error estimates are below 3.79 × 10⁻¹¹. The two unresolved
directions project onto the plane of translations with squared overlaps
above 0.999999. The sign counts agree with the [N15 study](BRESSLOFF_SCHUR_SPECTRUM.md)
after accounting for the 432 extra directions. The weak minimum falls by
about 2.8% relative to N15. The third zero-shift eigenvalue falls by
about 58%, so the size of the gap remains sensitive to the spatial grid.

These are numerical Schur-form diagnostics only. Their eigenvalues are not
physical growth rates. The estimate omits rounding errors, uncertainty in
the field, shifts between samples and transfer beyond the retained grid.
The generated field and status file are external to the repository.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_schur_refinement.py `
  --source Figure38-115/m96-243.npy `
  --work replay/schur_refinement `
  --out replay/schur-refinement.json
```

The command regenerates the field from its N243 input. A `replay/PAUSE`
marker stops correction or spectral evaluation at the next progress check.
