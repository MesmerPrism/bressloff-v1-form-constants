# Wavelengths and directions on tripled cells

The six larger square runs in the [emergence study](BRESSLOFF_REPRODUCTION.md)
retain substantial power near the predicted critical wavenumber even though
they lose power from the original two directions. Five of six dominant waves
lie on neighboring shells. The [domain report](../reports/bressloff-domains.json)
also includes four fresh angular-field runs on a tripled 120° lattice.

## What changed by time 1,800

The table gives the leading reciprocal indices, their physical wavenumber,
the original star's share of nonuniform power, the share within ±10% of the
critical wavenumber, local directional coherence and relative change in the
full field over the last 200 units. The scalar field is called bulk in the data.

| Cell | Field | Seed | Peak | q | Star | ±10% | Coherence | Change |
|---|---|---:|---|---:|---:|---:|---:|---:|
| 90° | Scalar | 11 | (3,1) | 1.0502 | 32.0% | 94.0% | 0.834 | 14.5% |
| 90° | Scalar | 23 | (3,1) | 1.0502 | 25.7% | 92.7% | 0.790 | 14.9% |
| 90° | Odd | 11 | (2,2) | 0.9904 | 21.2% | 97.1% | 0.431 | 11.0% |
| 90° | Odd | 23 | (0,3) | 1.0504 | 53.1% | 97.2% | 0.760 | 9.7% |
| 90° | Even | 11 | (1,−3) | 1.0603 | 5.8% | 97.6% | 0.697 | 10.4% |
| 90° | Even | 23 | (2,2) | 0.9483 | 32.0% | 98.2% | 0.641 | 14.7% |
| 120° | Odd | 11 | (3,3) | 1.0504 | 98.7% | 99.1% | 0.441 | 5.1% |
| 120° | Odd | 23 | (0,3) | 1.0504 | 98.4% | 98.6% | 0.393 | 3.8% |
| 120° | Even | 11 | (3,3) | 1.0058 | 97.2% | 98.2% | 0.366 | 9.3% |
| 120° | Even | 23 | (0,3) | 1.0058 | 96.3% | 99.2% | 0.489 | 2.8% |

At time 200, the ±10% band held 78–91% on squares and 33–44% on the
120° lattice. At 1,200 it held over 93% in each run. The available modes
explain some of this geometry dependence. On the square, the adjacent
shells at √8/3 and √10/3 times the critical wavenumber lie 5.72% below
and 5.41% above it. Narrowing the band to ±5% reduces the final square
shares to 6.36–53.05%. Widening to ±15% adds no square modes. On the
120° lattice the ±5% and ±10% bands both contain just the critical shell.
The star measures the projection onto its leading angular eigenvectors,
whereas a band counts all angular components.

The 120° fields still change appreciably. Concentration in three allowed
directions cannot establish a stationary two-wave solution or its stability.
Two seeds per condition and three cell repeats per side give limited
evidence about larger domains.

## What remains at time 12,000

The [extended experiment](../reports/bressloff-relaxation.json) restarts
each of the ten seeds from the same noise and verifies the preview bytes,
RMS amplitude and both original and ±10% power shares at time 1,800.
It then continues the full state. The saved previews are for display only.

| Cell | Field | Seed | Strongest direction bins | Original modes | Within ±10% | Change over 200 units |
|---|---|---:|---|---:|---:|---:|
| 90° | Scalar | 11 | 0° | 99.34% | 99.63% | 0.279% |
| 90° | Scalar | 23 | 0° | 99.31% | 99.63% | 0.286% |
| 90° | Odd | 11 | 0° and 45° | 51.91% | 99.28% | 0.00006% |
| 90° | Odd | 23 | 45° and 90° | 51.91% | 99.28% | 0.00006% |
| 90° | Even | 11 | 75° and 105° | <0.001% | 99.02% | 0.0124% |
| 90° | Even | 23 | 45° and 90° | 51.46% | 98.90% | 0.00021% |
| 120° | Odd | 11 | 0° and 60° | 98.86% | 99.42% | 0.0189% |
| 120° | Odd | 23 | 60° and 120° | 98.86% | 99.42% | 0.0395% |
| 120° | Even | 11 | 0° and 60° | 96.41% | 99.37% | 0.0093% |
| 120° | Even | 23 | 60° and 120° | 96.41% | 99.37% | 0.0044% |

The direction labels are 15° bin centers. The scalar runs approach rolls.
All four angular square runs put at least 47% of power into each of two
bins. The small square's preference for a single roll does not extend to
these larger squares. For even seed 11, nearly all the power has shifted
to a shell 5.41% above the original frequency. On the other three angular
squares, the second direction draws power from the lower neighboring shell.

In the four 120° runs, the two largest original amplitudes are within
0.01% of one another and the third is under 0.5% of the strongest. The
strong pair is near 0.06794 for odd and 0.06933 for even, within 0.02%
of the [single-cell stationary amplitudes](BRESSLOFF_TWOMODE.md).
The [stability study](BRESSLOFF_SIDEBANDS.md) independently predicts decay
of disturbances on these repeated cells. These observations are consistent
with approach to a translated or rotated two-wave state. They leave the
exact full-field distance and the size of its basin of attraction open.

## Measurement and data layout

The [script](../tools/bressloff_domains.py) uses the emergence solver on
27 × 27 sites with 24 angular samples for odd and even fields. It starts
from Gaussian noise of standard deviation 0.0001, with the wrapped kernel,
centered response, 1.2% gain excess and midpoint steps of one. Each
square rerun matches its saved RMS series, final star share, dominant
indices, relative change, preview scale and quantized preview. The earlier
report holds no full field for a pointwise comparison.

* Each run's `trace` samples times 0, 32, 200, 600, 1200, 1600 and 1800.
  Fourier power sums across angular channels and excludes spatial DC.
  `peak.share` counts both conjugates. `radial_q_share` lists final
  shell wavenumbers rounded to ten decimals and fractions of total power.
  `narrow_share`, `ring_share` and `wide_share` use ±5%, ±10% and ±15%.
* `angular_share` folds wavevector directions modulo 180° into 15° bins
  centered at 0°, 15°, …, 165°. `global_coherence` is the magnitude of the
  power-weighted mean of exp(2iθ). Directions describe normals to stripes.
* At each site, form the spatial gradient g = ∂x u + i∂y u using the physical
  reciprocal coordinates. Sum g² and |g|² separately over angular channels
  and smooth both with a periodic Gaussian of standard deviation one quarter
  of the critical wavelength. Their ratio gives a local double-angle vector.
  Its magnitude ranges from zero for balanced orthogonal gradient energy to
  one for parallel gradients. `local_coherence` averages this magnitude
  weighted by smoothed gradient energy. `local_angular_share` bins directions
  weighted by that energy times coherence. This measures spatial structure,
  distinct from the preferred orientation of a hypercolumn.
* `local_xy_i8` stores the final vector's real and imaginary parts multiplied
  by 127 and rounded to signed bytes, interleaved in row-major lattice order
  and Base64 encoded. The `field` preview uses the original emergence format.
  Both arrays use lattice coordinates, so a square raster skews the 120° cell.

## Repeat from the repository root

```powershell
python -m unittest discover -s tools -p test_bressloff_domains.py
python tools/bressloff_domains.py --out "$env:TEMP/bressloff-domains.json"
Get-FileHash "$env:TEMP/bressloff-domains.json", "reports/bressloff-domains.json"
python -m unittest discover -s tools -p test_bressloff_relaxation.py
python tools/bressloff_relaxation.py --reference "$env:TEMP/bressloff-domains.json" --out "$env:TEMP/bressloff-relaxation.json"
Get-FileHash "$env:TEMP/bressloff-relaxation.json", "reports/bressloff-relaxation.json"
```

By default the reference is [the archived emergence report](../reports/bressloff-emergence.json).
Use `--reference` to check a regenerated copy. The comparison requires exact
preview bytes and numerical agreement within relative tolerance 10⁻⁷ plus
absolute tolerance 10⁻¹². Floating-point variation may change hashes.
