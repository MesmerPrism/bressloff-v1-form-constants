# Figure 38 · A corrected field at 96 preferred orientations

Starting from the 48-orientation WIDER field at N = 279, the corrected
96-orientation field meets the requested maximum stationary residual of
10⁻¹². The final field differs from the interpolation by 2.6270 × 10⁻⁶
in relative L². Its restriction to the original angles differs from
the archived field by at most 2.0112 × 10⁻⁶ in absolute value.

We held the wave number, gain, bias, 2617-node aperture quadrature and 3N
response sampling fixed, as in the [interpolation test](BRESSLOFF_ANGULAR_DEFECT.md).
Each map evaluation lifts one orientation at a time and retains the signed
spatial Fourier band. The axial residual splits into inherited modes
(`|k| ≤ 24`) and a higher angular band. The [report](../reports/bressloff-angular-correct.json)
contains the iteration history and a fresh evaluation of the final field.

| Stage | RMS residual | Maximum residual |
|---|---:|---:|
| Interpolation | 1.09595 × 10⁻⁶ | 1.08187 × 10⁻⁵ |
| Four fixed-point updates | 2.38240 × 10⁻⁸ | 1.20739 × 10⁻⁷ |
| 23 preconditioned Type-II Anderson updates | 6.31228 × 10⁻¹⁴ | 5.05679 × 10⁻¹³ |

The initial updates use `v ← v + F(v)`, with F the complete projected
residual. The successful solver (`alternative`) then uses
`d = 0.5 P F(v)`, where P inverts the local linearized operator on
the native grid with slope fixed after the initial updates. The coefficient
fit minimizes the regularized norm of `d − ΔD γ`. The update subtracts
`(ΔX + ΔD) γ` from `v + d` using up to six history entries and a relative
regularizer of 10⁻¹² times the maximum absolute diagonal of the normal matrix.
The final high-band RMS was 1.02078 × 10⁻¹⁵.

For comparison, the earlier solver (`primary`) used two differences and
omitted the ΔD term in the update. After 30 mixing steps its maximum
residual was 2.06965 × 10⁻⁹. Another 40 damped local inverse steps lowered
it to 1.72342 × 10⁻¹¹. That run stopped above tolerance.

## Replay

Place the generated WIDER archive in the project root or change the path.
The first command regenerates the numerical result in the report. The
second runs the earlier solver for comparison. Each uses a separate output.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$archive = 'Figure38-wider-fields.zip'
python tools/bressloff_angular_correct.py --solver alternative --alternative-calls 60 --fields $archive --n 279 --out replay/angular-correct.json
python tools/bressloff_angular_correct.py --solver primary --accel-calls 30 --precond-calls 40 --fields $archive --n 279 --out replay/angular-primary.json
python -m unittest discover -s tools -p test_bressloff_angular_correct.py
```

The archive SHA-256 covers the input ZIP. The actual field SHA-256
identifies the N = 279 array, while the upstream source hash identifies
the earlier WIDER input. These solves leave the archived fields intact.
The measurement establishes stationarity at this resolution only.
An angular stability check requires a fresh spectral calculation.
