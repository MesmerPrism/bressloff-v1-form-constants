# Figure 38 · Which disturbances decay most slowly?

**The weakest long-wave decay occurs near 26.45° in the quadratic
calculation.** Direct measurements there give negative rates on both
spatial grids. A wave with length 128 times the reference wavelength
takes about 1.77 million model time units to halve on the finer grid.
A short simulation would barely distinguish this from a uniform shift.

This study uses the corrected periodic solution of our implementation of
[Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769) at
10% above onset. It uses the even branch, a 120° reciprocal basis,
bias 0.01, the finite angular kernel and 96 aperture quadrature nodes.
The main comparison uses 48 orientations. We retain 99 or 135 Fourier
modes per axis and sample the response at 297 or 405 sites per axis.
All rates refer to linear disturbances in model time. The
[report](../reports/bressloff-longwave.json) describes a generated
solution. It does not establish a match to the printed figure.

## Repeated cells

| Repeats per side | Coverage per spatial grid | Largest measured rate, 99 modes | Largest measured rate, 135 modes |
|---:|:---|---:|---:|
| 8 | All 63 nonzero shifts, 33 distinct up to conjugacy | −2.02341 × 10⁻⁴ | −2.00870 × 10⁻⁴ |
| 32 | 12 directions | −1.28131 × 10⁻⁵ | −1.27186 × 10⁻⁵ |
| 128 | 12 directions | −8.01410 × 10⁻⁷ | −7.95499 × 10⁻⁷ |

Each entry is the rate closest to zero among the tested nonzero shifts
at that size. All six correspond to (1, 0) divided by the repetition
count D. The 8 × 8 grid adds 19 cases per spatial grid to the
[earlier checks](BRESSLOFF_SECTORS.md). Nine of its 33 representatives
already occur at periods 2 and 4, and five were sampled at period 8.
The zero shift is the [original cell](BRESSLOFF_BANDWIDTH_STABILITY.md).

For D = 32 and 128 we added (1, 2), (3, 1), (3, 2), (1, −2),
(2, −1), (1, 3) and (2, 3) to the five earlier pairs. A shift
(i, j)/D has Cartesian components (i − j/2, √3 j/2)/D in units of
the critical wave number. The twelve directions modulo 180° are
0°, ±19.11°, ±30°, ±40.89°, ±60°, ±79.11° and 90°. Their lengths
differ. To compare directions at fixed wavelength we divide the
rates by squared wave number and check the small-wave expansion.

## Between sampled directions

| Modes per axis | Angle of slowest predicted decay | Largest quadratic coefficient | Upper bound over angles | Direct rate at length 128 | Relative error of prediction |
|---:|---:|---:|---:|---:|---:|
| 99 | 26.4467° | −0.00646913 | −0.00646556 | −3.94960 × 10⁻⁷ | 0.02946% |
| 135 | 26.4486° | −0.00642219 | −0.00641866 | −3.92096 × 10⁻⁷ | 0.02969% |

These direct checks use a freely chosen Bloch shift of magnitude
1/128. Its lattice components generally do not fit an integer 128 × 128
tiling. This explains why the decay is slower than in the table of
repeated cells. The weakest predicted coefficient changes about 0.73%
with spatial refinement. The 0.1% tolerance in the
[field study](BRESSLOFF_BANDWIDTH.md) concerns stationary fields.
We have no evidence of that precision for the growth rates.

The curve has a second shallow minimum near −26°. We also tested the
reflection of each selected direction at the same wave number.
At −26.4467° the 99-mode rate was −3.97579 × 10⁻⁷. At −26.4486°
the 135-mode rate was −3.93981 × 10⁻⁷. Both decay slightly faster
than their positive-angle partners. Reflection of just one coordinate
is different from simultaneous reversal of both coordinates, which
relates complex conjugates.

At 99 modes we held the 26.4467° direction and magnitude 1/128
fixed in critical-wave-number units. At 48, 72 and 96 orientations
the rates were −3.949604, −3.948994 and −3.949698 in units of 10⁻⁷.
The direction was chosen at 48 orientations. We did not reoptimize it
at the other two counts. The [orientation study](BRESSLOFF_ORIENTATION_STABILITY.md)
compares three additional disturbances. Spatial angle, orientation
count and aperture quadrature are independent choices.

At 99 modes the rate at 26.4467° fell in magnitude to 9.87176 × 10⁻⁸
when the relative wavelength doubled from 128 to 256. At 1,024 it
was 6.16871 × 10⁻⁹. Both signs were negative. The latter corresponds
to a predicted half-life of 112 million model time units. We inferred
this from a linear growth rate. We did not run a trajectory that long.
The relative prediction error was 0.00665% at 256 and 0.01184% at
1,024. The agreement need not improve indefinitely because the
numerical zero-shift error stays finite while the decay rate shrinks.

## Checking the rates

The two grids contribute 66 new discrete shifts and eight freely
chosen waves, counting the two orientation repeats and two longer
wavelengths. The separate orientation study contributes six more
solves. We test every new eigenvector with the
[nonlinear phase probe](../tools/bressloff_sector_probe.py). It uses
three phase pairs, two perturbation sizes and Richardson extrapolation
to approximate the Jacobian action independently. We require each
rate magnitude to exceed ten times the larger of the eigenpair and
nonlinear difference residuals to resolve its sign. This checks an
eigenpair. It does not certify that an iterative solver found every
possible faster-growing vector.

All 80 rates cleared the sign check and were negative. The largest
eigenpair and nonlinear difference residuals were both below
1.954 × 10⁻¹¹. The largest absolute difference between the two rate
estimates was below 7.7 × 10⁻¹⁵. The quadratic prediction is less
accurate for shorter waves. Across the twelve directions and both
spatial grids its largest relative error fell from 2.059% at D = 32
to 0.139% at D = 128, rounding both bounds upward. The comparison
uses the measured rate magnitude as denominator.

## How the estimate works

The [calculation](../tools/bressloff_longwave.py) uses the same
projected response slope S as the [finite shifts](BRESSLOFF_SECTORS.md).
The shifted linearization L(δ) = μ K(δ) S − I is self-adjoint in
the S-weighted inner product. The shift δ changes only the kernel
symbol near zero. We differentiate the symbol analytically and check
both derivatives against centered differences.

We form the two spatial derivatives of the pattern and orthonormalize
them in the S metric. In centered Fourier coordinates we can drop the
common factor of i. These translation vectors are odd under joint
inversion. The first-order forcing is even and its projection onto
the translations is zero to numerical precision. For each translation
t and Cartesian direction a we solve

    −L(0) w_a = μ (∂_a K) S t

on the even subspace using weighted conjugate gradients. All eight
corrector residuals were below 2.7 × 10⁻¹³. For a unit direction e
we project the sum of the direct term μ (∂²_e K) S t / 2 and
the correction μ (∂_e K) S w_e onto the two translations.
The mixed coefficient includes both derivative orderings. The resulting
two-by-two symmetric matrix is

    P(θ) = cos²(θ) Pxx + sin(θ) cos(θ) Pxy + sin²(θ) Pyy.

The predicted rate at magnitude ε is ε² times the larger eigenvalue
of P. The estimate treats the two translations as neutral. In the
actual sampled problem the combined residual norms of the two normalized
translations are 4.70 × 10⁻¹¹ and 1.46 × 10⁻¹¹. The projected zero-shift
matrices and separate direct and correction terms are in the report.

For the upper bound we sample 32,768 angles over a half-turn.
The nearest sample is at most π / (2 × 32,768) radians away.
The largest eigenvalue changes by at most that distance times
‖Pxx − Pyy‖₂ + ‖Pxy‖₂, from differentiating P and applying the
symmetric eigenvalue perturbation bound. We also refine the largest
sample locally to select the angle for a direct solve.

**The bound covers the computed quadratic matrices only.** It does
not include numerical error in their entries, finite-wave corrections,
a uniform bound on the other eigenvalues or the residual displacement
of translation rates from zero. The [translation study](BRESSLOFF_TRANSLATIONS.md)
identifies response aliasing as the leading error on the coarser
grid. Exact neutrality, stability at every finite wave vector and
nonlinear stability remain open.

## Reproduce

Extract Figure38-bandwidth-fields.zip into `fields/`. Use
`restart-297.npy`, `n135-m48-p405.npy`, `n99-m72-p297.npy` and
`n99-m96-p297.npy`. The [sampling](BRESSLOFF_OVERSAMPLE.md) and
[resolution](BRESSLOFF_BANDWIDTH.md) studies describe how to regenerate
the fields. The earlier sector report supplies the reused cases.
Use NumPy and SciPy for the calculation and Matplotlib for the plot.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_longwave.py --states fields --work replay/longwave --out replay/longwave.json
python tools/bressloff_longwave_plot.py --out replay
python -m unittest discover -s tools -p "test_bressloff_longwave*.py"
```

For parallel work use separate combinations of `--n 99` and `--n 135`
with `--group eight`, `--group long` and `--group pencil`. Omit
`--out` for these six jobs. Share a fresh work directory, then run
`python tools/bressloff_longwave.py --group assemble --work replay/longwave --out replay/longwave.json`.
Existing discrete eigenvectors are reused and probed again. The plot
and 56-row CSV read the archived reports. CSV predictions for the
orientation controls use the 48-orientation expansion. Floating-point
results can differ across libraries.
