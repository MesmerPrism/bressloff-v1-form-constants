# Figure 38 · Increasing angular resolution at fixed spatial width

We started from the [459-site stationary field](BRESSLOFF_SPATIAL_459.md)
at 10% above onset. We kept both spatial dimensions, the gain, bias,
wavenumber and 4,349 aperture nodes fixed, and used 120 orientations
in place of 96.

Real periodic interpolation splits the old angular Nyquist coefficient
between its positive and negative frequencies. The largest error in
either half was 1.35 × 10⁻¹⁷ or less. Recombining and comparing all
retained input coefficients gave a maximum error below 1.75 × 10⁻¹⁶.

## Correcting the interpolated field

The stationary solver uses a local preconditioner and Type-II
Anderson acceleration with six differences. Each accepted update
reduces the RMS residual and preserves spatial inversion. The solver
accepted 17 steps, then recomputed the residual from the final field.

| Response sampling | Maximum absolute residual |
|---|---:|
| 3N, width 1,377 | 8.29212 × 10⁻¹³ |
| 5N, width 2,295 | 8.29267 × 10⁻¹³ |

Both meet the 10⁻¹² criterion. The inversion defect was zero to
working precision. The relative L2 distance from the interpolated
starting point was 3.50 × 10⁻⁷, using the corrected field norm as
the denominator. This measures a change in the stationary field.
The sensitivity of individual slow decay rates needs its own test.

## Reproduction

Run from the repository root with the generated Figure38-122 data.
Use a fresh work directory for a full replay. A resumed calculation
starts with the last saved field and clears the acceleration history.

```powershell
python tools/bressloff_angular_459.py --input Figure38-122/spatial_459/m96-459.npy --work Figure38-123/angular_459 --out Figure38-123/angular_459/m120-459.npy --report Figure38-123/angular_459/result.json --pause Figure38-122/PAUSE --pause Figure38-123/PAUSE
```

The [report](../reports/bressloff-angular-459.json) matches the saved
result.json and records input and output hashes and all accepted steps.
