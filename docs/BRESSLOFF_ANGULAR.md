# Angular resolution changes the Dynamics gain threshold

The original Rust Dynamics field develops a growing spatial mode as gain
increases on all 16 grids tested. At a fixed width of 64 sites, increasing
the number of orientations from 12 to 16 moves the onset from 4.599 to
5.698. At width 24 the same change moves it in the opposite direction,
from 5.345 to 4.858. A single adjustment to the gain would miss this
dependence on both resolutions.

## What we varied

The [calculation](../tools/bressloff_angular.py) crosses four spatial widths
with four orientation counts. It extends the [12-channel comparison](BRESSLOFF_BRIDGE.md#which-part-of-the-original-spatial-sampling-matters)
on the same unit periodic square. Each row below holds the spatial grid
fixed. Each column holds the orientation count fixed. The entries are the
first detected critical gain μ for the exported Rust stencil on the common
set of 441 Fourier modes, with both integer components from −10 to 10.

| Sites per side | 8 angles | 12 angles | 16 angles | 24 angles |
|---:|---:|---:|---:|---:|
| 24 | 5.362 | 5.345 | 4.858 | 4.305 |
| 32 | 5.689 | 5.486 | 5.294 | 4.915 |
| 48 | 4.966 | 5.151 | 5.666 | 4.962 |
| 64 | 4.769 | 4.599 | 5.698 | 4.826 |

We use the existing clipped logistic response, unit decay, lateral weight
3 and radial zero crossing 0.064. At each gain we solve for the spatially
uniform equilibrium, allowing each orientation channel its own value.
We follow the branch in gain steps of 0.25 and refine the first detected
zero of the largest rate. A narrow positive interval could be missed.

## What the common window misses

We repeated the gain search over every Fourier mode of each exported
grid. Fourteen thresholds agree with the table. The other two grids,
both with 24 orientations, develop instabilities at the shortest
wavelength the lattice can represent.

| Sites per side | First full-grid mode | Full-grid onset | Common-window onset |
|---|---|---:|---:|
| 24 | (12, 12) | 4.059 | 4.305 |
| 32 | (0, 16) | 4.783 | 4.915 |

The first mode alternates sign between adjacent sites along both axes.
The second alternates along one axis. Their sensitivity to grid spacing
limits any conclusion about wavelengths in a continuous field.

The [report](../reports/bressloff-angular.json) also records sampling error
against direct polar integration of each pair of opposite sectors. At width
64 the RMS error in the spatial multiplier rises from 0.0331 at eight
angles to 0.0728 at 24 angles. Narrower sectors contain fewer grid points.
At width 24, four of the 24 sectors have no spatial taps.

## Separating angular weights from spatial sampling

The first control adjusts the zero-offset coefficient in each channel to
restore the exact response to a spatial constant. The second integrates
the entire spatial kernel over the sectors. Both preserve the original
local angular interaction. A dash means that the maximum linear rate stays
negative on the angular-uniform branch for the tested Fourier modes.

| Spatial control | 8 angles | 12 angles | 16 angles | 24 angles |
|---|---:|---:|---:|---:|
| Constant restored, 24 sites | 3.596 | 4.062 | 2.827 | 2.199 |
| Constant restored, 32 sites | 3.613 | 4.212 | — | 2.821 |
| Constant restored, 48 sites | 4.115 | 4.272 | — | — |
| Constant restored, 64 sites | 4.228 | 4.963 | — | — |
| Polar integral | 4.280 | 5.081 | — | — |
| Polar integral with fixed local subtraction | — | 5.081 | 4.974 | 4.920 |

The last row isolates a feature of the [Rust angular sum](../rust-v1-sim/src/payload.rs).
Dynamics skips the term from the same orientation channel. The omitted
weight is 1/m for m channels. Thus doubling m changes the strength of the
local interaction even when the spatial integral is evaluated accurately.
For this control alone we add 1/m − 1/12 to the local diagonal to keep
the subtraction equal to its 12-channel value. This restores a crossing
at 16 and 24 angles and removes it at eight. The viewer defaults are
unchanged.

## Why the crossing can disappear

For either spatial control the zero-frequency block has a common row sum
A > 0. On the angular-uniform equilibrium, u = μ A S(u), where
S(u) = 1/(1 + exp(−2u)) below clipping. Let λ be the largest connectivity
eigenvalue across the 441 modes. Then the leading rate is

    μ S′(u) λ − 1 = 2u λ / [A (1 + exp(2u))] − 1.

The maximum occurs at 2u = 1 + exp(−2u), or u ≈ 0.6392. Above the clip
at u = 4 the slope vanishes. We evaluate the maximum directly and solve
for the first zero on the rising side whenever the maximum is nonnegative.
This avoids stepping past a narrow crossing. With polar integration, the
peak rates at 8, 12, 16 and 24 angles are respectively +0.25583,
+0.00100, −0.08222 and −0.14840. Increasing the number of orientations
raises λ but also raises the equilibrium input through A. Saturation
reduces the slope enough to reverse the sign.

The diagnostic concerns a particular equilibrium and frequency window.
It leaves other branches and finer scales open. The centered spectral
field has its own normalization and response law. These calculations
provide no gain conversion between the two models.

## Reproduce

Use the [Rust comparison build](BRESSLOFF_BRIDGE.md#reproduce-the-comparison)
with NumPy and SciPy installed.

```powershell
python tools/bressloff_angular.py --exe "$env:TEMP/bressloff-compare-target/release/bressloff-v1.exe" --out "$env:TEMP/bressloff-angular.json"
Get-FileHash "$env:TEMP/bressloff-angular.json", reports/bressloff-angular.json
python -m unittest discover -s tools -p test_bressloff_angular.py
```
