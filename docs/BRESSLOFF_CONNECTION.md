# Figure 38 · Following the corrected pattern back to a hexagon

**The pattern at 10% above onset can now be traced numerically to a
zero-phase hexagon.** Follow the two strong waves toward smaller
amplitudes and the gain first falls, turns near **0.06405%** above onset,
then rises to **0.07097%**, where all three amplitudes agree. The field
at that junction matches a separately solved hexagon to 1.37 × 10⁻⁸
in relative L². A different family approaches the known roll crossing.
A connection from the hexagon to the roll along the entire line marked
RA in [Bressloff et al. (2001), Figure 38](https://doi.org/10.1098/rstb.2000.0769)
remains unestablished.

The [comparison with the schematic](BRESSLOFF_FIGURE38.md) explains
why the printed drawing supplies no calibrated gain threshold. The gains
here refer to a particular realization of the even orientation model.
We use the [finite kernel and shifted logistic](BRESSLOFF_EXCHANGE.md)
at bias 0.01, a 120° reciprocal basis, 48 orientations and 96 aperture
nodes. The [report](../reports/bressloff-connection.json) records
fractional excess e = μ/μc − 1. Multiply by 100 for the percentages here.

## Two paths to the same field

Each step solves the full stationary equations in the inversion-even
subspace. For N retained spatial modes per direction, we evaluate the
nonlinear response on a 3N × 3N grid before projecting it back. We use X
for the distinct wave amplitude and Y for the mean of the other two
after a phase shift making both positive. The correction leaves the
latter two free to differ. At N = 99 and 10% they differ by 1.68 × 10⁻⁶
and the relative mirror discrepancy of the whole field is 0.00175.

| Gain above onset | N | X | Y | X / Y |
|---|---:|---:|---:|---:|
| 10% | 99 | 0.00363415 | 0.21089129 | 0.01723 |
| 6% | 99 | 0.00250970 | 0.16136673 | 0.01555 |
| 2.5% | 99 | 0.00143214 | 0.10198626 | 0.01404 |
| 1.27017% | 99 | 0.00111590 | 0.07143150 | 0.01562 |
| 0.06405% · sampled turn | 19 | 0.00907548 | 0.01335142 | 0.67974 |
| 0.07097% · shape crossing | 19 | 0.01272895 | 0.01272895 | 1 |

At N = 99 we continued the [corrected 10% state](BRESSLOFF_OVERSAMPLE.md)
downward to 6%. We independently began at 1.27017% with just three waves
from the [earlier low-gain calculation](BRESSLOFF_CONTINUATION.md) and
corrected upward to 6%. The downward solver acts on grid values and
the upward solver uses a Fourier Jacobian with convolution by the
response derivative. Both use a square-root gain predictor for the
first step, followed by secant predictions. The two 6% fields agree to
3.37 × 10⁻¹³ in relative L² after translating one field by half a cell in
the second coordinate. The comparison includes every retained harmonic,
without amplitude fitting.

At N = 45 both directions cover the entire interval with the same
Fourier solver. The largest disagreement at 14 equal gains is
1.14 × 10⁻¹⁰ or less. Changing N from 45 to 99 moves the field by
2.62 × 10⁻⁸ at the low end and 0.00702 at 10%. Thus the directional
checks resolve branch identity much better than the shape at high
gain. See [retained bandwidth](BRESSLOFF_BANDWIDTH.md) for the separate
question of spatial convergence.

## Crossing the turn

At 1.27017%, switching from N = 19 to 45 initially changes the field by
5.80 × 10⁻⁵ relative to the finer solution. Transferring the field and
correcting at fixed gain in each direction recovers the destination
solution to within 1.18 × 10⁻¹³. This is the numerical link between
cutoffs. Different cutoffs solve different finite systems.

At N = 19 we solve 47 states. After the anchor we prescribe Y at 21
previously sampled values and then prescribe X / Y at 25 ratios.
The gain becomes an unknown in the Newton solve. The first 22 states
match the archived small-X path within 4.54 × 10⁻⁹ in X and 1.44 × 10⁻⁹
in gain. The following two checks distinguish the turn from the meeting
with the hexagon.

* At X / Y = 0.679739 the sampled gain is below both neighbors.
  The leading inversion-even rate goes from −1.446 × 10⁻⁸ at 0.679
  to +1.482 × 10⁻⁸ at 0.6805. This supports a fold in the unequal
  branch. The ratio for the central sample comes from the earlier
  calculation.
* At X / Y = 1 the constraint alone would also accept any equal
  hexagon. Instead we average states on either side at offsets
  0.0025 and 0.005 and extrapolate linearly in the square of the
  offset to zero. This gives e = 0.000709729102. We solve equal
  hexagons separately on the native grid and check their residuals
  with the oversampled equation. At e ± 2 × 10⁻⁷ the leading
  inversion-even rates are −8.835 × 10⁻⁹ and +8.836 × 10⁻⁹.
  More than 99.6% of the squared mode norm lies in differences of the
  three amplitudes. Interpolating the rates gives e = 0.000709729083,
  where we solve again to compare full fields.

Independent finite differences of the nonlinear equation confirm the
shape rates. The largest absolute field residual across the measured
states and junction estimates is below 1.73 × 10⁻¹² in both evaluations.
At the turn and the two closest unequal states to the hexagon, even
interpolation to N = 45 without correction gives residuals below
1.8 × 10⁻¹². Farther away that residual reaches 1.65 × 10⁻⁶ at e ≈ 0.00984.

At the same nine sampled gains we also correct those interpolants at
N = 45. The largest relative field correction is 3.04 × 10⁻⁵, at the
turn. There X / Y moves from 0.679739 to 0.679792 despite a tiny
stationary residual before correction. Near a fold a small equation
residual can coexist with appreciable uncertainty in the solution.
The two ratios nearest the hexagon remain on opposite sides of unity,
changing by less than 6 × 10⁻⁸. We also check the modes on the wider
band at the turn and both neighbors. The outer two rates retain
opposite signs at −1.446 × 10⁻⁸ and +1.482 × 10⁻⁸. The central
corrected state lies slightly on the growing side (+1.04 × 10⁻⁹).
This fixed-gain test cannot by itself locate the exact refined fold.

These rates concern patterns on one cell with inversion symmetry.
They do not determine stability to general or longer-period perturbations.

## Why the roll end remains open

Translations cannot change the product of the three wave coefficients
because their wavevectors sum to zero. Inversion symmetry makes the
product real when centered. It is positive at all sampled points from
the corrected state through the hexagon and negative at all six tested
points near the roll. A continuous connection between these two sets
must pass through a zero coefficient or leave the real-product
constraint. At a roll two coefficients vanish, so this is a local
obstruction to identifying the sampled paths, with no global
disconnection theorem.

With Y prescribed from 0.0001 through 0.0032, the roll-side solutions
have X < 0. We average each of the two smallest solutions with its
half-period translate and extrapolate to Y = 0 linearly in Y². The
result agrees with the independent one-dimensional roll at
e = 0.000249125107 to 1.15 × 10⁻¹² in gain and 6.49 × 10⁻⁹ in relative
field norm. The [full transverse spectrum](BRESSLOFF_EXCHANGE.md)
puts the **smaller** rate at zero and the larger at +1.666 × 10⁻⁵.
The nearest unequal state also has a growing shape mode, at
+1.6663 × 10⁻⁵.

This ordering follows locally from the cubic rates −d R² ± η R at roll
amplitude R > 0. For the chosen contoured model d < 0 and η > 0, so
the plus rate stays positive at cubic order. The larger rate cannot
supply the stabilizing transition depicted in the schematic in that
approximation. Other full-field crossings or symmetry changes farther
away require separate evidence. See [extended roll tests](BRESSLOFF_ROLL_LIMIT.md).

## Reproduce

Extract `restart-297.npy` from `Figure38-oversampling-fields.zip` into
`fields/`. Use the repository root and the [Python dependencies](BRESSLOFF_REPRODUCTION.md).
The optional plot uses Matplotlib and the checked-in JSON. Unit tests
require no restart arrays.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_connection.py --states fields --work replay/connection --out replay/connection.json
python tools/bressloff_connection.py --plot replay/connection.png
python -m unittest discover -s tools -p test_bressloff_connection.py
```

For staged runs use the same `--work` directory and `--states` path
for each invocation. Run `--group forward-45`, `reverse-45`, `forward-99`,
`reverse-99` and `near` separately, then `--group refine` and `--group check`. Only the
final `--group assemble --out replay/connection.json` needs the output
argument. Assembly checks phase, equal-gain distances, residuals,
the roll limit and both changes of shape rate. Compare floating-point
results with tolerances across numerical libraries.
