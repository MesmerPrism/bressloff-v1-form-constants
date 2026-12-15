# Which differences come from the numerical implementation?

The [Rust spectral solver](../rust-v1-sim/src/models/bressloff/spectral.rs)
and [Python reference](../tools/bressloff_emergence.py) now evolve the
same periodic field. With identical initial arrays, their final values
agree to within 8.5 × 10⁻¹³ relative error over 26 trials. The original
Rust Dynamics mode remains available with its previous parameters.
A separate check of that implementation also succeeds.

## Run a new experiment

From the checkout or extracted archive, use a free local port.

```powershell
cargo run --release --locked --manifest-path rust-v1-sim/Cargo.toml -- serve --host 127.0.0.1 --port 8892 --root .
```

Open [Solver comparison](http://127.0.0.1:8892/viewer/reproduction.html#solvers)
and scroll to **Try a new random start in Rust**. Use **Odd · Rhombic lattice**
at +1.2% with seed 11, then keep the seed and compare gains below and above onset.
The server returns the final field, and the viewer draws both cortical
activity and its visual projection. Below RMS 0.001 the viewer reports
the small signal instead of normalizing a nearly empty image to full contrast.
Use the standalone HTML to inspect the saved comparisons offline.
Only the server can integrate new fields.

The live solver uses SplitMix64 and a Box–Muller transform to draw Gaussian
noise with standard deviation 10⁻⁴. Python uses NumPy's default generator.
The same seed selects different initial fields across these two generators.
For the matched comparisons, Python sends the entire initial field to Rust.
Neither generator imposes a target pattern. The periodic geometry determines
which wave directions are available.

## Two equations and two checks

| Choice | Periodic research model | Original Dynamics |
|---|---|---|
| Local weights | Wrapped Gaussian difference, normalized first harmonic, diagonal retained | Gaussian difference at shortest angular distance, own channel omitted |
| Spatial coupling | Directional Fourier multiplier or scalar average | Distance-weighted taps grouped into angular sectors |
| Response | Centered tanh, slope 1 at zero for the primary runs | Clipped logistic with value and slope 0.5 at zero |
| Equilibrium | Zero | Spatially homogeneous and potentially angle dependent |
| Time integration | Explicit midpoint | Classical Runge–Kutta of order four |
| Independent implementation | Rust, compared with Python's spectral operator | Python Fourier reconstruction of Rust's exported weights |

### Periodic field

The [comparison driver](../tools/bressloff_bridge.py) supplies the chosen
critical wavenumber and gain. Rust independently constructs the angular
weights by Fourier summation and the spatial multipliers for each channel.
For the even field it integrates over ±60° with 16 panels of eight Gaussian
nodes. Python uses a single 96-node rule. For the scalar reduction, Rust
uses a periodic 192-point orientation average and Python uses a scaled
Bessel function. The odd field has zero angular spread. Spatial transforms
use full complex FFTs in Rust and real-input FFTs in Python.

The primary matrix includes three fields and three lattice angles at
+1.2%, seed 11, time 1,800. With seed 23 the sensitivity checks on
the 120° domain cover decay at −1.2% to time 400, spatial refinement
to 13 × 13, a +0.12 response bias, a half step, three repeats per axis,
and 48 channels for angular fields. The [report](../reports/bressloff-bridge.json)
retains error metrics and signed display previews. The metric compares
all final field entries before projection, with no phase, rotation or
amplitude adjustments. Its denominator is the Euclidean norm of the
Python field. The largest absolute difference was 3.21 × 10⁻¹³.

The live preset uses the previously calculated onset for each field.
The comparison checks the kernel and time integration at shared inputs.
It leaves the accuracy of the common critical parameter choice to the
[independent harmonic calculation](BRESSLOFF_SELECTION.md).

### Original Dynamics

The Python control reconstructs the spatial Fourier matrix from Rust's
actual stencil weights, applies the clipped sigmoid and integrates from
the same Rust initial state at gain 5, seed 11 and uniform noise of
half-width 0.05. It runs 48 steps of 0.08. Across grids (24,12), (32,12),
(32,24) and (48,12), the relative field error stayed below 2.7 × 10⁻¹⁶.
Subtracting the spatial mean in each channel before comparison gives
errors below 2.9 × 10⁻¹⁴. This second check guards against the uniform
background hiding differences in the spatial pattern.

These checks reduce the likelihood of an implementation error in either
time integrator. The second test shares the exported weights, so it
cannot independently validate how those weights are derived. The
[stencil study](../reports/bressloff-stencil.json) still shows a
resolution-dependent threshold. No conversion between the two models'
gain scales follows from this agreement.

## Which part of the original spatial sampling matters?

The [sampling check](../tools/bressloff_sampling.py) compares the exported
spatial weights against direct integration over the same angular sectors.
We keep 12 orientation channels, the original local weights and decay,
the unit periodic square, lateral coefficient 3, and radial zero crossing
0.064. All comparisons use the same 441 Fourier modes, with each signed
integer component from −10 through 10. We test the first detected crossing
on this set. This leaves modes outside the window untested.

The finite stencil samples a difference of two Gaussian profiles divided
by distance. In polar coordinates the area element cancels that division.
We integrate both opposite sectors out to 3.5 times the broader width,
using 32 nodes on each of radius and angle. Repeating with 48 nodes
changes the spatial multipliers by less than 10⁻¹⁵. At zero frequency the
analytic integral is 0.000689 in every channel. At grid width 48, the
sampled values range from −0.0849 to +0.1098. This makes the equilibrium
angle dependent even for a spatially uniform input.

The control adjusts each channel's zero-offset spatial weight to restore
that uniform response. This adds a constant to all Fourier multipliers in
that channel. We recompute the equilibrium and onset after the change.
Errors below are RMS errors across the 441 modes and 12 angular channels,
before multiplication by the lateral coefficient.

| Grid width | Sampled error | Adjusted error | Sampled onset | Adjusted onset |
|---|---:|---:|---:|---:|
| 24 | 0.06062 | 0.05285 | 5.345 | 4.062 |
| 32 | 0.05496 | 0.05392 | 5.486 | 4.212 |
| 48 | 0.05042 | 0.03935 | 5.151 | 4.272 |
| 64 | 0.04549 | 0.02239 | 4.599 | 4.963 |
| Polar integral | 0 | 0 | 5.081 | 5.081 |

The [report](../reports/bressloff-sampling.json) recovers the four earlier
sampled thresholds within 10⁻¹⁰. The correction reduces multiplier error
at all four widths but improves threshold agreement only at width 64.
At 64 the critical mode also shifts from the coordinate axis to a
symmetry-equivalent direction of the integrated reference. This evidence
does not support applying a universal gain adjustment.

Changing the response alone also matters. Holding the integrated
connectivity fixed and replacing the clipped logistic with centered tanh
moves the estimated onset from 5.081 to 1.780. A centered field has zero
equilibrium and unit slope, so the latter threshold is the reciprocal of
the largest connectivity eigenvalue on the sampled set. Even after this
change the kernel differs from the research solver's kernel. These tests
isolate two sources of disagreement while preserving the original viewer.

## Reproduce the comparison

The [angular follow-up](BRESSLOFF_ANGULAR.md) varies orientation and spatial
sampling independently. At 24 orientations, two coarse grids have a growing
mode outside the common 441-mode window. Compare the full-grid onset before
interpreting a restricted calculation.

```powershell
cargo build --locked --release --manifest-path rust-v1-sim/Cargo.toml --target-dir "$env:TEMP/bressloff-compare-target"
python tools/bressloff_bridge.py --exe "$env:TEMP/bressloff-compare-target/release/bressloff-v1.exe" --out "$env:TEMP/bressloff-bridge.json"
python tools/bressloff_sampling.py --exe "$env:TEMP/bressloff-compare-target/release/bressloff-v1.exe" --out "$env:TEMP/bressloff-sampling.json"
python -m unittest discover -s tools -p test_bressloff_bridge.py
cargo test --locked --manifest-path rust-v1-sim/Cargo.toml spectral
```

The `bressloff-spectral` command reads one JSON object with `config` and
`initial` on standard input and returns a flat final array. The driver
shows the exact schema. The last index is orientation. Only odd spatial
sizes 9 through 39 are supported, which avoids ambiguous Nyquist lines.
The live endpoint restricts grids to one or three repeats of nine sites
per side and limits time to 2,400 steps. Floating-point details and
previews near rounding boundaries may vary across platforms.
