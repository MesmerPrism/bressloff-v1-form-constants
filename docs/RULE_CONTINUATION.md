# Rule periodic branches and spatial instability

The [local report](../reports/rule-continuation.json) follows six branches
of the two-site model and tests linear stability at 6,664 parameter pairs
on each of two periodic domains. The branches include 104 unstable samples
and six numerically resolved folds. These are generated model predictions.
The [independent validation](RULE_INDEPENDENT_VALIDATION.md) explains the
choice of effective drive D = A² for these panels of
[Rule, Stoffregen and Ermentrout (2011)](https://doi.org/10.1371/journal.pcbi.1002158).
There is no inhibitory stimulus or per-panel fit in this calculation.

## Reproduce locally

Run from the implementation repository with NumPy and SciPy installed.
The script uses the existing
[field probes](../reports/rule-independent-validation.json) for the final
comparison. Regenerate those first if their model or parameters change.
This report has no public asset mapping.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/rule_continuation.py --out "$env:TEMP\rule-continuation.json"
Get-FileHash "$env:TEMP\rule-continuation.json", reports/rule-continuation.json
python -m unittest discover -s tools -p "test_rule_continu*.py"
```

The report stores eight significant digits. Numerical errors below that
precision refer to the unrounded solves. Adaptive integration and linear
algebra can vary slightly across platforms.

## Two-site periodic solutions

The [shooting solver](../tools/rule_continuation.py) uses Equation 3 for
[Figure 7](https://doi.org/10.1371/journal.pcbi.1002158.g007) with A = 0.65
and fractions 0.05 and 0.3 of excitatory and inhibitory coupling sent to
the other site. State order is E1, I1, E2, I2 at stimulus phase zero.
Depth is the maximum absolute difference in excitatory activity and peak
is the maximum excitatory activity across both sites, sampled at 48
phases per forcing period.

| Branch | Endpoint periods (ms) | Stable samples | Unstable samples | Simple folds (ms) |
|---|---|---:|---:|---|
| Equal sites, T | 18.891 to 270.712 sampled | 126 | 54 | None found |
| Equal sites, 2T | 34.006 and 38.779 | 7 | 14 | 38.807 |
| Exchanging sites, 2T | 60.925 and 73.833 | 29 | 0 | None found |
| Exchanging sites, 2T | 88.450 and 96.408 | 27 | 6 | 90.657, 91.354 |
| Unequal sites, T | 133.458 and 177.856 | 61 | 0 | None found |
| Exchanging sites, 4T | 35.212 and 38.807 | 20 | 30 | 35.064, 37.656, 37.936 |

The first row spans the chosen 20–270 ms interval with one step of
overshoot. The other endpoints are roots on a parent branch. A fold can
extend a branch beyond the endpoint periods. The 4T upper junction and
the equal-site 2T fold are separated by only about 0.00001 ms in this
model. Treat them as near-coincident at the precision of this comparison.

Let P advance one period and S exchange sites. The solver integrates
state, state derivatives and the derivative with respect to T/100 in
normalized time. It solves Pᵏ(u) = u or S Pᵏ(u) = u. For the latter the
full return derivative is the square of the exchanged derivative by
equivariance. Tests also integrate each exchange seed for its full period.
Equal-site solutions use the invariant symmetric subspace for shooting,
with both symmetric and antisymmetric perturbations retained for stability.
A sample is stable when all four full-period multipliers have modulus
below one.

The predictor follows the unit null vector of the shooting Jacobian in
state and scaled period. Newton correction imposes a hyperplane normal to
that vector. Excessive curvature or a failed correction halves the step.
The solver stops after bracketing the equivalent copy under exchange or a
one-period time shift. For each junction it solves parent closure and a
zero characteristic determinant at +1 or −1 in the indicated sector.
At candidate folds it solves closure and singularity of the state
Jacobian together, checks a single null direction and records the
parameter and second directional derivatives projected onto the left
null vector. These checks distinguish simple folds from symmetry crossings.

DOP853 uses relative tolerance 2 × 10⁻⁸ and absolute tolerance 2 × 10⁻¹⁰.
Reintegrating every eighth sample and each final sample at 100 times
tighter tolerances gives 55 checks, maximum closure error 5.21 × 10⁻⁹ and
maximum radius change 4.30 × 10⁻⁸. The report retains sampled stability
changes as adjacent indices. It does not certify every possible
bifurcation or exclude detached and higher-period branches.

## Spatial instability

The [grid solver](../tools/rule_continuation_grid.py) tests the homogeneous
T-periodic orbit on the 100-site ring for
[Figure 3](https://doi.org/10.1371/journal.pcbi.1002158.g003) and a 64 by 64
periodic square for [Figure 6](https://doi.org/10.1371/journal.pcbi.1002158.g006).
These domains match the earlier generated fields. Grid rows cover 25 to
160 ms in 1 ms increments. Columns cover A = 0.2 to 1.4 in steps of 0.025.
For each cell, Newton shooting closes the homogeneous orbit. Fourth-order
Runge–Kutta propagates each retained mode's two-dimensional variational
system along that orbit.

The normalized discrete Gaussians have widths 2 and 5 sites. The Fourier
gains use the full sampled kernels, separable on the square. Reflections
and coordinate permutations give identical gains. Since the sigmoid slope
is at most one quarter, a mode with maximum absolute row sum of the
gain-weighted coupling matrix below four contracts in the infinity norm
throughout the period. After this exclusion 16 ring and 53 square nonzero
modes remain. The reported spatial radius and leading squared wave number
refer to these retained modes. Excluded modes cannot change the instability
classification. The zero-mode radius is stored separately.

| Measurement | Ring | Square |
|---|---:|---:|
| Cells with spatial radius above one | 1,403 | 1,443 |
| Of these, cells with stable zero mode | 1,029 | 1,093 |
| Cells with unstable zero mode | 395 | 395 |
| Bracketed amplitude crossings | 148 | 165 |
| Maximum radius change from 128 to 256 steps | 0.0000402 | 0.0002071 |
| Changed spatial classifications | 0 | 0 |
| Maximum interpolated crossing shift on time refinement | 0.0000081 | 0.0000136 |
| Agreement with field contrast above 0.001 | 56/60 | 6/6 |

Each boundary records the original sampled bracket, a linear estimate
and eight bisections at 256 steps, giving a final bracket width below
0.000098 in amplitude. The convergence comparisons use the initial linear
estimates on matched edges. A coarser 0.05 amplitude step pairs all 148
ring edges and 157 of 165 square edges. The square loses narrow stable
gaps near A = 0.859 to 0.877 at 109 ms and 0.919 to 0.927 at 112 ms.
An unresolved gap or a lobe ending between period rows can still escape
this scan. Domain length and spatial sampling remain fixed.

The field comparison uses the final four periods of 32 ring or 16 square
periods, with seed 1. Contrast averages absolute excitatory deviations
from the first site over space and time. The 0.001 cutoff is a diagnostic
choice. Agreement ranges from 50 to 56 of 60 and from five to six of six
at cutoffs 0.0001, 0.001 and 0.01. The report retains every disagreement.
These probes cover about 0.90% and 0.09% of the grids. Finite-time pattern
formation can differ from linear growth around a homogeneous T orbit,
especially when the uniform state itself is unstable. Full nonlinear
phase diagrams, convergence with domain size and a direct match to
published boundary coordinates remain open.
