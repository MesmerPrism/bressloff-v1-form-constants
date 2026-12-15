# Bressloff N315 spatial field

This diagnostic continues the validated `Figure38-115/m96-279.npy` M96 field
to N315 at fixed `q`, `mu`, bias, and the aperture schedule returned by
`bressloff_continuum.schedule(q, 315)`. The nonlinear response is sampled on
the streamed 3N grid. It performs no eigenvalue calculation.

The solve reached the 10⁻¹² maximum residual target in 59 accepted
iterations. Reapplying the full 3N map gave 9.714 × 10⁻¹³ maximum error
and 7.334 × 10⁻¹⁴ RMS. The N315 field differs from the interpolated N279
seed by 0.018243% relative RMS using the seed as denominator. The largest
pointwise difference is 0.00658. The aperture uses 2,962 nodes. See the
[iteration history](../reports/bressloff-spatial-field.json) and the
[independent field checks](BRESSLOFF_FIELD_RECHECK.md).

Run from the repository root in an empty output directory.

```powershell
$work = "Figure38-117/spatial_field"
python tools/bressloff_spatial_field.py --input Figure38-115/m96-279.npy --work $work
python -m unittest discover -s tools -p "test_bressloff_spatial_field.py"
```

The solver verifies the source hash before interpolation. It saves the
field, residual and iteration history after each accepted step. Resuming
from a checkpoint in the same directory restarts the six-difference
Anderson history, which can change subsequent iterates. For a direct
comparison use a fresh directory. The report counts nonlinear iterations,
including any rejected final trial, separately from residual evaluations.
The final array and report require a fresh finite residual below tolerance.
