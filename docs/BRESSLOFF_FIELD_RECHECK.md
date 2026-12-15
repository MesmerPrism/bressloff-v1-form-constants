# Bressloff frozen-field recheck

This diagnostic independently compares the frozen M96 transfer field with the
corrected field at the next spatial cutoff. It measures the stationary-map
residual of the periodic N243 field lifted to N279 against the corrected N279
field on N279. When the independently produced N315 field is present, it also
compares N279 lifted to N315 against N315 on N315.

The operator uses the full unshifted symbol constructed as
`make_diagonal(n, 96, Q, (0., 0.), schedule(Q, n)['nodes'])`. Each physical
angle is evaluated on a native-layout 3N padded FFT, restricted by signed
frequencies, and applied as `MU*(diag*z + z@physical_local)`. The corrected
fine field is additionally checked on a 5N response grid. The report records
imaginary leakage, maximum absolute residual, RMS residual, relative RMS, and
the coarse-to-fine drift divided by fine-field RMS.

| Fine grid | Lifted maximum residual | Corrected 3N | Corrected 5N |
|---|---:|---:|---:|
| N279 | 3.313 × 10⁻⁴ | 5.058 × 10⁻¹³ | 5.177 × 10⁻¹³ |
| N315 | 2.622 × 10⁻⁴ | 9.713 × 10⁻¹³ | 9.684 × 10⁻¹³ |

At N315 the maximum residual falls by more than eight orders of magnitude
after correction. This is a finite-grid test of the stationary equation.
The check uses a full zero-shift symbol, while the
[stationary solve](BRESSLOFF_SPATIAL_FIELD.md) reconstructs the symbol
from a half grid. Both implementations share the aperture quadrature and
response function. They cannot rule out a common error in those components.

Run from the repository root with the generated inputs in the paths shown.

```powershell
python tools/bressloff_field_recheck.py --n243 Figure38-115/m96-243.npy --n279 Figure38-115/m96-279.npy --n315 Figure38-117/spatial_field/m96-315.npy --n315-result Figure38-117/spatial_field/result.json --work Figure38-117/field_recheck --report Figure38-117/field_recheck/result.json
python -m unittest tools/test_bressloff_field_recheck.py
```
