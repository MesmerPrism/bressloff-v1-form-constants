# Switched N45 forward continuation

Starting from the saved 5N-corrected field at 10.4991428047% above onset,
46 bordered steps reached 15.0940557686%. The tangent gain component
stayed positive throughout. The invariant phase at the last point was
−1.58471 radians. The first step crossing 15% was retained at its actual
gain, without interpolating the field.

All [accepted steps](../reports/bressloff-switched-forward.json) have 5N
and 7N stationary residuals below 1.13 × 10⁻¹⁴. The 3N residual grows
to approximately 5 × 10⁻⁹. We use 3N as a sampling diagnostic and require
both finer residuals, the wave and phase guards, the translation gauges
and the arclength constraint to pass. The RMS scale is fixed for each solve.
These are checks at fixed spatial and angular resolution.

## Reconstructing the initial direction

The 1.15 inputs include the pre-10% field, the 10% field and the
10.4991428047% field. Five preliminary solves reconstruct a direction.
The second predictor uses the secant from the pre-10% field to the first
replay solution. Subsequent predictors use adjacent points. The resulting
fifth field differs from the archived endpoint by 5.70 × 10⁻⁹ RMS and
its gain differs by 9.97 × 10⁻¹¹. The replay tolerances are 10⁻⁸ and
2 × 10⁻¹⁰ respectively. These checks serve only to initialize the tangent.

The continuation starts from the original saved endpoint and its exact
gain, using the fourth replay field for the secant. The two retained
restart fields are steps 45 and 46. The [matched comparison](BRESSLOFF_MATCHED_FORWARD.md)
uses steps 26 and 46. Absence of a sampled turn leaves connections
at other gains or along other branches open.

```powershell
python tools/bressloff_switched_forward.py --endpoint Figure38-115/switched-45-refined.npy --previous Figure38-115/switched-45-prev.npy --out replay/switched_forward --status replay/switched_forward/status.txt --resume
python -m unittest discover -s tools -p test_bressloff_switched_forward.py
```
