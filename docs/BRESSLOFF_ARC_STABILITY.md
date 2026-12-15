# Figure 38 · Growth of small disturbances at 10% above onset

**Sampling update, 13 December 2026.** The measurements below use the
original sampling. [Recomputing stability](BRESSLOFF_OVERSAMPLE_STABILITY.md)
after [oversampling the response](BRESSLOFF_OVERSAMPLE.md) changes the
conclusion at the same 99-mode cutoff.

**All 18 sampled fields have a growing disturbance on their own grid.**
The leading disturbance in each case is odd under spatial inversion.
Among disturbances that preserve the field's inversion symmetry, the
first solution's leading disturbance decays. The second and third
solutions and the two corrected reflections still have growing
disturbances. An infinitesimal spatial shift cannot explain these
12 instabilities.

The rows follow the starting fields from the [turn in gain](BRESSLOFF_ARC.md).
The first field came from 6%, the second from a fixed-gain restart, and
the third from continuing around the turn. Labels track these starting
fields even when the order of the ratios X/Y changes. The first number
in each pair is the unrestricted rate and the second is the inversion-even
rate. The table multiplies both rates by **1,000**.

| Spatial grid and transfer | First | Second | Third |
|---|---:|---:|---:|
| 81 × 81 | +1.030 / −1.878 | +3.324 / +1.357 | +2.471 / +0.607 |
| 85 × 85 | +1.089 / −1.777 | +3.218 / +1.573 | +2.257 / +0.821 |
| 93 × 93, four-site steps | +1.247 / −1.536 | +2.944 / +1.807 | +1.795 / +1.063 |
| 97 × 97, four-site steps | +1.364 / −1.359 | +2.760 / +1.699 | +1.575 / +1.060 |
| 99 × 99, shifted | +1.441 / −1.231 | +2.647 / +1.554 | +1.628 / +1.006 |
| 99 × 99, direct from 81 | +0.366 / −2.006 | — | — |

The [refinement study](BRESSLOFF_ARC_REFINEMENT.md) advanced from 85
sites by increments of four. Each shifted 99-site calculation started
from a 97-site field shifted by half a cell along the second lattice
axis before correction. We linearized at the solved samples in their
native positions. The [direct transfer](BRESSLOFF_ARC_GRID.md) reached
only the first solution on 99 sites.

At 97 sites the second and third X/Y ratios are 0.017371 and 0.017400.
The second solution's leading disturbance grows about 75% faster than the
third's despite only a 0.17% gap in X/Y. Following a single largest rate
at 10% cannot establish how many eigenvalues change sign at the turn.

The two routes to a first solution on 99 sites give unrestricted rates
that differ by a factor of 3.94. The direct solution's leading disturbance
has a 90.3% squared overlap with infinitesimal translations, compared
with 72.8% after the shift. Both rates can depend on the position of the
field relative to the sampled grid. The effect of refining the grid
further remains open.

### Reflections of the third solution

The [reflection study](BRESSLOFF_ARC_MIRROR.md) also solved the stationary
equation starting from a reflection of the third field at each of two
resolutions. Each correction yielded a distinct solution. Its two leading
rates are smaller than those of the original third solution on 85 sites
and larger on 99 sites. Both corrected fields are unstable on their grids.

| Spatial grid | Corrected X/Y | Unrestricted × 1,000 | Inversion-even × 1,000 |
|---|---:|---:|---:|
| 85 × 85 | 0.020212 | +2.122 | +0.678 |
| 99 × 99, shifted | 0.016912 | +1.725 | +1.037 |

## What the rates measure

We use the same finite orientation kernel, bias 0.01, 48 orientations and
one periodic cell with 120° reciprocal basis as in the
[continuation study](BRESSLOFF_ARC.md). These are generated numerical
diagnostics of a model based on
[Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).
The rates have units of inverse model time. A positive eigenvalue means
that a disturbance grows initially on the sampled cell. This leaves the
long-term pattern and the continuum limit open.

The [calculation](../tools/bressloff_arc_stability.py) checks each field
against the corresponding archived projections and the orientation RMS
of its whole (1, 0) Fourier coefficient. It also checks the maximum
absolute residual of the stationary equation against 5 × 10⁻¹³.

Let K be the convolution including the local angular term, μ the gain
and D the diagonal matrix of positive response slopes at the field.
The physical Jacobian is J = μKD − I. For S = √D, the similar matrix
A = SJS⁻¹ = μSKS − I is symmetric. We ask for the largest algebraic
eigenvalue of A, starting from a random vector with fixed seed 42. We
repeat with the projection P onto fields even under simultaneous
inversion of both spatial coordinates. The second operator is
PAP − 2(I − P). This assigns −2 to the unused odd directions. Each
unit eigenvector v must pass the full residual test ‖Av − λv‖₂ < 10⁻⁹.

An inversion-even field has odd spatial derivatives. Fourier
differentiation along the two lattice axes, multiplication by S and
orthonormalization give a basis Q for infinitesimal translations in
the coordinates of A. The reported share is ‖Qᵀv‖₂². On a discrete
grid, shifts by arbitrary fractions of a sample can change the
stationary residual. We keep all directions in the unrestricted solve
and record ‖Aq‖₂ for each basis column q. We also evaluate the Rayleigh
quotient of v − QQᵀv. A negative value for this one vector cannot rule
out other growing disturbances.

Across the 18 unrestricted leading vectors, the translation shares range
from 50.4% to 90.3% and all 18 projected Rayleigh quotients are negative.
In the separate inversion-even solve, translation shares are below
2 × 10⁻³¹. The largest full eigenpair residual across all 36 tests is
1.51 × 10⁻¹².

## Nonlinear check

For each leading direction, we undo the similarity transform and scale
S⁻¹v to a maximum absolute perturbation of 10⁻⁵. Two initial conditions
on opposite sides of the stationary field evolve under the nonlinear
equation for 32 explicit midpoint steps of length h = 0.125. The
[time integrator](../tools/bressloff_emergence.py) evaluates the response
and convolution independently of the eigenvalue routine. We take the log
of the factor by which the Euclidean separation changes and divide by
four model time units. The corresponding linear midpoint prediction is
log(1 + hλ + (hλ)²/2)/h.
All 36 observed rates agree with this prediction within 1.77 × 10⁻¹¹.

## Reproduce locally

Use Python, NumPy and SciPy from the repository root. The default run
reconstructs the fields with the [refinement solver](../tools/bressloff_arc_refinement.py)
in a temporary directory. Re-solving all continuation paths and both
eigenproblems per field can take considerable CPU time.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_arc_stability.py --out "$env:TEMP/bressloff-arc-stability.json"
Get-FileHash "$env:TEMP/bressloff-arc-stability.json", reports/bressloff-arc-stability.json
python -m unittest discover -s tools -p 'test_bressloff_arc_stability.py'
```

To reuse the fields, add `--states` followed by the directory written by
the refinement solver's `--save` option or a local `Figure38-refinement.zip`
containing those arrays at its root. The two corrected reflections can
also be loaded with `--mirrors Figure38-mirror.zip`. Otherwise the
[reflection solver](../tools/bressloff_arc_mirror.py) computes them
from the third fields. Only summary metrics are in the
[report](../reports/bressloff-arc-stability.json). The unrestricted values
are in each row and the inversion-even results are nested under `even`.
Compare residuals, rates and overlaps across numerical libraries, since
roundoff can change the hashes.
