# Figure 38 · Refining the spatial band and lateral aperture together

The [earlier aperture test](BRESSLOFF_CONTINUUM.md) found that increasing
the order of the angular integral changed the stationary equation on
the 225-mode field. Here we solve the equation again at both fine
spatial cutoffs, then measure the same weak disturbance on each new
solution. The [report](../reports/bressloff-joint.json) contains the
solver histories, growth rates and residuals.

**The disturbance still decays on both grids. The rate changes by
0.11100%, above the 0.1% benchmark.** The updated field passes the
separate spatial tolerance. Refining the angular integral therefore
leaves the weak rate sensitive to further spatial refinement.

| Modes | Rate at 96 nodes × 10⁷ | Recomputed rate × 10⁷ | Change at fixed cutoff | Nonlinear probe residual |
|---:|---:|---:|---:|---:|
| 207 | −3.89298839 | −3.89238482 | 0.01551% | 9.89 × 10⁻¹² |
| 225 | −3.88864734 | −3.88806897 | 0.01488% | 1.09 × 10⁻¹¹ |

Across cutoffs the old rate change was 0.11163% with a conditional
interval of 0.10503–0.11824%. The new interval is **0.10439–0.11761%**
with endpoints rounded outward. Both lie above 0.1%. They overlap,
so the small change in the comparison itself is unresolved. At fixed
cutoff the effects of updating the field and operator together are
resolved under the same assumptions, with intervals of 0.00923–0.02178%
and 0.00795–0.02180%, respectively.

These are adjacent-grid comparisons for one disturbance. They do
not bound the distance to an infinite-resolution rate. The
[conditional all-direction result](BRESSLOFF_CLOSURE.md) still applies
only at its own cutoff and aperture order.

## What stays fixed

The test starts from the 96-node fields in our implementation of
[Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).
It holds gain at 10% above onset, bias at 0.01 and the even finite
kernel at the original 48 orientation samples. It preserves the
120° cell, critical wave number, phase convention and three response
samples per retained mode per spatial axis. The disturbance has angle
26.44665676° and magnitude 1/128 of the critical wave number. The
number of integration nodes within each lateral aperture changes.
The number of preferred orientations remains fixed.

## Stationary fields

| Modes per axis | Aperture nodes | Initial maximum residual | Final maximum residual | Full field change from 96 nodes |
|---:|---:|---:|---:|---:|
| 207 | 1,930 | 4.744 × 10⁻⁶ | 3.328 × 10⁻¹⁵ | 0.0008393% |
| 225 | 2,101 | 4.696 × 10⁻⁶ | 5.465 × 10⁻¹⁵ | 0.0008487% |

Residuals are rounded up. Both runs took two Newton steps.
The [solver](../tools/bressloff_joint.py) reconstructs the signed
Fourier diagonal from the stationary real transform. Negative second
indices reverse **both** frequency indices under conjugation. This
ensures the residual and Newton derivative use the same angular rule.
Independent separable resampling gives residuals below 5.47 × 10⁻¹⁵.
These are residuals of the padded finite equations.

From 207 to 225 modes the corrected field changes by 0.022855%,
the weak wave by 0.003511% and its scalar projection by 0.003565%.
All meet the original field tolerances. The weak-to-strong ratio at
225 modes is 0.0173200. Nothing here identifies an additional branch.

## How the rate is checked

For shifted indices x, y with |x|, |y| ≤ N/2 the squared wave number
is q²(x² − xy + y²) ≤ 3 q² N²/4, including half turns. This is the
radius used by the [angular integration estimate](BRESSLOFF_CONTINUUM.md).
The sufficient orders bound absolute lateral multiplier quadrature
error below 10⁻⁸ in exact arithmetic. That estimate alone cannot bound
the relative error in a rate of order 10⁻⁷.

The shifted operator evaluates the multiplier anew at the selected
order. A separate [nonlinear probe](../tools/bressloff_sector_probe.py)
uses 128 more nodes, three phase pairs, two perturbation amplitudes
and the angular projections of the two reciprocal basis vectors.
For Gaussian exponent d = t²/2 the operator omits terms with d ≥ 50
and the check omits terms with d ≥ 72. Positivity and normalization
of the weights bound the additional absolute multiplier errors by
0.2 exp(−50) and 0.2 exp(−72), respectively.

For two rates the reported change is their absolute difference divided
by the magnitude of the second. The [conditional residual intervals](BRESSLOFF_SPATIAL_RATES.md)
bound the change between nearby eigenvalues given the measured slope
range and residual. They do not establish that the eigenvalues found
are the largest, or cover all operator, field or rounding errors.
The comparisons at fixed spatial cutoff include **both** the movement
of the equilibrium and the change to its shifted operator.

## What very high frequencies can contribute

For the **continuous lateral aperture with 48 preferred orientations**,
one can rule out a nonnegative Rayleigh quotient supported only on
high frequencies in response coordinates. This calculation uses the
fixed gain and wave number of this study. It does not require the
stationary solution at infinite spatial resolution to have been found.

Let S be the slope operator at a bounded field, K the sum of the local
and lateral kernels, and μ the gain. Assume the model constants checked
by `high_modes()` in the [script](../tools/bressloff_joint.py).
The local 48 × 48 symmetric matrix has largest eigenvalue at most
1.000000001 and third largest at most 0.664, allowing for numerical
error. Also μ ≤ 0.995394 and q ≥ 1.0036. The shifted logistic gives
0 < S ≤ I/(1−0.01²). The symmetric linearization is
μ S^(1/2) K S^(1/2) − I. For test vector v use y = S^(1/2) v.
The quotient becomes

    μ ⟨y, K y⟩ / ⟨y, S⁻¹ y⟩ − 1.

For wave radius R > 8, the angular integrand is nonnegative with
period π. Enlarge the aperture to a full period, keeping its original
normalization 3/(2π). Over the part with |t| ≤ 8 substitute t = R cos θ.
The Jacobian is bounded above by 1/√(R²−64). Extend the resulting
nonnegative Gaussian difference integral to the real line, giving
0.2 √(2π) (1−1/3) before normalization. Bound the rest of the period
by π × 0.2 exp(−32). The largest lateral multiplier is therefore at most

    L(R) = 0.2 √(2/π) / √(R²−64) + 0.3 exp(−32).

When y has support only at R ≥ 40, its quotient is at most
0.995394 (1.000000001 + L(40))/(1−0.01²) − 1 < −0.000453.
Outside the shifted square of side N, at least one absolute index
exceeds N/2. Completing the square gives R ≥ √3 q N/4.
Thus the corresponding upper bounds are −0.002733 for N = 207
and −0.002876 for N = 225, rounded toward zero.

At lower frequencies, restrict y to the orthogonal complement of
the top two local angular eigenvectors at each wave vector. The
lateral multiplier never exceeds 0.2, so the resulting quotient
is at most 0.995394 (0.664 + 0.2)/(1−0.01²) − 1 < −0.1398.
The two restrictions combine because K acts separately at each
frequency and the denominator bound is uniform. Count the low
frequencies by surrounding each point of the shifted triangular
lattice with its centered fundamental parallelogram of area √3/2
and circumradius √3/2 in units of q. All such cells with R < 40
fit in a disk of radius 40/1.0036 + √3/2. Their areas give at most
6,015 points. By the min–max principle the nonnegative spectral
subspace has dimension at most **12,030 per shift** in these equations.

This bounds a compression. The slope varies across the field and
mixes spatial frequencies. A potentially growing mode can carry
both low and high frequencies. Controlling this coupling and
establishing a stationary solution in the spatial limit remain
necessary. The integral bound does not apply to a fixed finite
angular quadrature extended to arbitrarily high frequencies.

## Replay

Extract Figure38-continuum-fields.zip into fields. It contains the
96-node restarts. Use single-threaded BLAS and run from the project root.

    python tools/bressloff_joint.py --states fields --work replay/joint --out replay/joint.json
    python tools/bressloff_joint_plot.py --out replay/Figure38-joint.png
    python -m unittest discover -s tools -p test_bressloff_joint.py

To run the two sizes separately, add --n 207 or --n 225 and omit
--out. The --group field and --group rate options split each run.
To replay saved measurements, extract Figure38-joint-fields.zip into
replay/joint and use the following command.

    python tools/bressloff_joint.py --group assemble --work replay/joint --out replay/check.json

The plot reads the archived reports. The source archive omits all
field arrays. Their hashes bind each measurement to its restart.
Different libraries can change last digits and array hashes.
