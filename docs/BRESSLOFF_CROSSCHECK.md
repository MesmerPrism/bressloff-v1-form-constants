# Independent check of the angular operator

The [eight comparisons](../reports/bressloff-crosscheck.json) test how a
spatial plane wave couples orientation channels in our realization of
[Bressloff et al.](https://doi.org/10.1098/rstb.2000.0769). One calculation
uses the analytic Fourier transform of the two lateral Gaussians.
The [second calculation](../tools/bressloff_crosscheck.py) evaluates the
wave at real positions along each ray with Gauss–Hermite quadrature.
It also obtains the local angular coefficients by separate adaptive
integration over the finite axial interval.

We use 16 and 48 orientations, directions (1, 0) and (0.8, 0.6), and
either a line or an aperture of half-width 60°. Both waves have unit
length. The largest discrepancy in any matrix entry is below 6.70 × 10⁻¹⁵.
Leading multipliers agree within 2.67 × 10⁻¹⁵. Both are well below the
10⁻¹² absolute tolerance. The DC test checks cancellation of the lateral
lobes at zero wave number. The scalar local control gives one.

The reciprocal of a leading multiplier is the onset gain **at this wave**.
Finding the earliest instability requires varying wave number, as in the
[aperture scan](BRESSLOFF_APERTURE.md). These tests cannot assess nonlinear
selection, boundaries, or another implementation's conventions. The
[interactive experiment](../viewer/orientation-gpu/README.md) has its own
step-by-step comparison against a CPU implementation.

```powershell
python tools/bressloff_crosscheck.py --out "$env:TEMP/bressloff-crosscheck.json"
Get-FileHash "$env:TEMP/bressloff-crosscheck.json",reports/bressloff-crosscheck.json
python -m unittest discover -s tools -p test_bressloff_crosscheck.py
```
