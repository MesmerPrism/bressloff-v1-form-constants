# Figure 38 · Field and weak-wave changes at 96 orientations

The [paired study](BRESSLOFF_ANGULAR_PAIR.md) bounded the RMS field
difference from the size of the two corrections. The [saved solutions](BRESSLOFF_ANGULAR_FIELDS.md)
let us measure that difference directly. We also check whether agreement
over the full field hides a discrepancy in the weakest principal wave.

The [data](../reports/bressloff-angular-waves.json) compare N = 243 and
N = 279 at 96 orientations. Each grid uses its WIDER aperture order. The
comparison therefore includes the change in aperture quadrature. At each
fixed N we also compare the periodically interpolated 48-orientation field
against the corrected 96-orientation solution. These comparisons use the
same phase convention, with no translation or amplitude fitting.

| Relative difference | N = 243 to 279 | Acceptance limit |
|---|---:|---:|
| Whole field | 0.0246944% | 0.1% |
| Weak wave | 0.0009972% | 1% |
| Signed projection | 0.0010131% | 1% |

Spatial frequencies beyond the smaller square account for 79.67% of
the squared field difference. The remaining 20.33% comes from changes
in coefficients present on both grids.

## What is measured

For each preferred orientation we compute the normalized spatial Fourier
coefficients. In the frequency square shared by the grids, we sum the squared
differences between corresponding signed coefficients. Outside it we sum the
squared magnitudes present on the finer grid. Parseval's identity gives the
total RMS difference. This calculation independently checks the [direct
Fourier interpolation](BRESSLOFF_ANGULAR_FIELDS.md).

The weak wave is the full complex spatial coefficient at (1,0) across
orientations. Its scalar projection is the signed real component along the
critical angular eigenfunction, scaled to unit RMS. We check that the
48-channel normalization reproduces the stored WIDER projections before
applying the same convention at 96 channels. Each error is relative to the
corresponding quantity on the finer corrected field. The established limits
are 0.1% for the field, 1% for the weak wave and 1% for the projection.
These are comparisons of numerical fields. They supply no error bound at
infinite resolution and no spectral stability test.

## Replay

Use the WIDER archive and the directory containing both corrected arrays.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_angular_waves.py --archive Figure38-wider-fields.zip --fields Figure38-115 --out replay/angular-waves.json
python -m unittest discover -s tools -p test_bressloff_angular_waves.py
```
