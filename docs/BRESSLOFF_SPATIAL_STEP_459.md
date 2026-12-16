# Figure 38 · N423 to N459 spatial-step integration

This is the 1.22 integration path for a measured N423-to-N459 spatial
refinement. It reads the generated stationary field and two mode sidecars,
validates their provenance and independent residuals, and then emits the
spatial-step comparison. The field and both modes must pass validation
before the comparison is written.

The module [bressloff_spatial_step_459.py](../tools/bressloff_spatial_step_459.py)
reuses the 1.20 spatial-step module for the N423 baseline, endpoint checks,
transfer integration, rate comparison, and centered Fourier shell motion. It
exports three small APIs:

```python
input_for(n, mode)
integrate(item, root, source)
assemble(root, transfers)
```

The output uses the spatial-step keys `423-first`, `423-neighbor`,
`459-first`, and `459-neighbor`. The [forecast test](BRESSLOFF_SPATIAL_HOLDOUT.md)
reads these four rows.

## Measured step at 96 orientations

| Mode | N423 rate | N459 rate | Relative change | Including integration uncertainty |
|---|---:|---:|---:|---:|
| First | −3.86693058 × 10⁻⁷ | −3.86523329 × 10⁻⁷ | 0.043912% | 0.041525% to 0.046299% |
| Neighbor | −2.12133909 × 10⁻⁶ | −2.12010603 × 10⁻⁶ | 0.058161% | 0.057842% to 0.058479% |

Both rates remain negative and move closer to zero. Each upper
endpoint stays below the 0.1% threshold for this single step.
Angular resolution and the remaining spatial error are separate
questions.

## Input checks

The N459 field must be finite float64 `(459,459,96)`, have a zero stationary
shift (the field JSON may omit `shift` or state `[0,0]`, but not state `null`
or a nonzero value), use `p=1377`, the 5N provenance check, `4349` aperture nodes, and retain
the verified `Q`, `MU`, and `BIAS`. Its sidecar output hash and source hash are
checked against the original N423 field report.

Each mode must be converged, match the corrected N459 field hash, use the
corresponding verified N423 warm vector, and pass the eigen residual below
`1e-11`. The neighbor additionally must reference the N459 first vector,
pass projected and original unprojected residual checks, and have weighted
orthogonality below `1e-10`. The perturbation operator retains the existing
nonzero `SHIFT`; the stationary field itself must remain unshifted.

Before a comparison is assembled, the copied N423 transfer is checked against
the original 1.20 report, field hash, vector hash, rate, residual, source, and
aperture metadata. The 423-to-459 comparison records both solver-only and
integration-radius intervals, plus centered retained-vector and new-shell
motion. The raw solver measurements and transfer-radius uncertainty remain
separate. The 0.1% criterion is a comparison rule, not a forecast or
stability claim.

## Reproduction

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_spatial_step_459.py --root . --out reports/bressloff-spatial-step-459.json
python -m unittest discover -s tools -p test_bressloff_spatial_step_459.py
```

The emitted report sets `calibration_claim_allowed=false` and
`stability_claim_allowed=false`; it does not certify the full spectrum,
stability, calibration, or continuum behavior. The relative CLI above is
usable from the repository root once the generated inputs are complete.
