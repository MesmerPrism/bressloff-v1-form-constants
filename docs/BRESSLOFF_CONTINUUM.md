# Figure 38 · Increasing the spatial cutoff beyond 171 modes

The [follow-up](BRESSLOFF_JOINT.md) repeats the 207 and 225 calculations
after correcting the stationary solutions with the refined aperture rules.

We keep the direction and wave number fixed at 26.44665676° and
1/128 of the critical wave number, as in the
[five-grid study](BRESSLOFF_SPATIAL_RATES.md). All three larger calculations
start independently from the corrected 171-mode field at 10% above
onset. We keep 48 orientations, the finite 96-node aperture, bias 0.01,
the 120° reciprocal basis and three response samples per retained mode
per axis. These are choices for our implementation of
[Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).

**The disturbance decays on all three finer grids.** The field
passes the earlier comparison tests, but the decay rate changes by
more than 0.1% even between the two finest grids. This tests one
disturbance on the selected restart branch. It cannot establish
stability for all disturbances or identify the branch in Figure 38.

| Modes per axis | Response samples per axis | Growth rate × 10⁷ | Independent field residual | Nonlinear probe residual |
|---:|---:|---:|---:|---:|
| 189 | 567 | −3.89775581 | 2.69 × 10⁻¹⁵ | 1.57 × 10⁻¹² |
| 207 | 621 | −3.89298839 | 3.41 × 10⁻¹⁴ | 9.83 × 10⁻¹² |
| 225 | 675 | −3.88864734 | 4.42 × 10⁻¹⁵ | 1.09 × 10⁻¹¹ |

| Modes compared | Full field change | Rate change | Conditional rate interval |
|---|---:|---:|---:|
| 171 → 189 | 0.03451% | 0.16100% | 0.15990–0.16210% |
| 189 → 207 | 0.02790% | 0.12246% | 0.11894–0.12598% |
| 207 → 225 | 0.02285% | 0.11163% | 0.10503–0.11824% |
| 153 → 189 | 0.06527% | 0.34584% | 0.34354–0.34813% |
| 171 → 207 | 0.05171% | 0.28366% | 0.27981–0.28751% |
| 189 → 225 | 0.04214% | 0.23423% | 0.23037–0.23809% |

## What the spatial test measures

The [calculation](../tools/bressloff_continuum.py) interpolates the
171-mode field to each wider Fourier band, fixes position by joint
inversion symmetry and corrects the stationary equation by Newton
iteration. At each step we solve the linear system by conjugate
gradients in the positive response-slope metric on the even subspace.
The full retained equation residual is checked again by independent
separable resampling. The [growth rate](BRESSLOFF_SECTORS.md) comes
from the largest real part found by Arnoldi. A nonlinear difference
check uses three phase pairs and two amplitudes.

We use the original field tolerances of 0.1% for the full field
and 1% for the weak wave and its projection. The rate benchmark of
0.1% is a separate sensitivity test. All changes divide the absolute
difference by the magnitude of the finer value. The [report](../reports/bressloff-continuum.json)
uses the [residual distance calculation](BRESSLOFF_SPATIAL_RATES.md)
to bracket differences between nearby eigenvalues of the sampled
operators. This estimate does not certify maximality, field accuracy
or the rounding errors in the operators.

### Predicting the finer-grid results

We tested three simple laws of the form λ(N) = L + A/Nᵖ. Each uses
the 135- and 171-mode results to determine L and A. We then compare
the predictions with the three new measurements. The last column
shows how L changes when fitted to 189 and 225 modes instead.

| Power p | Error at 189 | Error at 207 | Error at 225 | Initial L × 10⁷ | Refit L × 10⁷ |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.00590% | 0.00009% | 0.00385% | −3.84055 | −3.84083 |
| 2 | 0.03067% | 0.05521% | 0.09142% | −3.87603 | −3.86682 |
| 3 | 0.05189% | 0.09990% | 0.15904% | −3.88763 | −3.87539 |

The inverse-N law predicts these sampled rates best. Even its
refitted limit differs from the 225-mode rate by **1.23%**.
The three powers are trial assumptions. Their predictions give
neither an error bound nor a continuum limit. All use the same
96-node aperture, which introduces a separate issue below.

### Changing the aperture rule on the 99-mode grid

The orientation count, the number of angular nodes **inside** the
lateral aperture and the spatial response grid control different
parts of the calculation. To isolate the aperture we take the
[previously corrected 768-node state](BRESSLOFF_BANDWIDTH.md)
at 99 modes, 48 orientations and 297 response samples per axis.
We keep the same physical gain, critical wave number and disturbance
as in the 96-node calculation. We recompute the shifted kernel with
768 nodes before estimating the eigenpair.

The rate changes from −3.94960422 × 10⁻⁷ to −3.94902412 × 10⁻⁷.
The relative difference is **0.01469%**, with a conditional residual
interval of 0.00785% to 0.02153%. This small change is resolved by
the residual test on this grid.

An independent check estimates the response derivative from real
and imaginary perturbations of maximum amplitude 0.0002 and 0.0001,
then integrates the shifted kernel in polar coordinates with
1,024 nodes. Its largest multiplier change from the 768-node
Cartesian calculation is 1.29 × 10⁻¹⁰ or less. Applied to the same
eigenvector on the same field, the check gives a rate within
5.43 × 10⁻¹⁵ and a residual below 1.09 × 10⁻¹¹. This is a check
of one vector. Neither that small difference nor the 99-mode
comparison bounds aperture sensitivity on the finer spatial grids.

## A limitation of fixed angular quadrature

Even arbitrarily many retained spatial modes cannot give operator-norm
convergence to the continuous lateral aperture with a fixed set of
angular quadrature nodes. The following argument concerns the kernel
acting on arbitrary Fourier data. A particular smooth solution or
eigenmode can have very little power at the problematic frequencies.

Take one orientation, here zero, and let the spatial wave vector
be k = q (i − j/2, √3 j/2) with integer i, j and critical wave number
q. At aperture angle φ the kernel samples

    g(t) = 0.2 (exp(−t²/2) − exp(−9t²/2)),
    t = q [i cos φ + j cos(φ − 2π/3)].

The normalized aperture average is the integral over [−π/3, π/3]
divided by 2π/3. It tends to zero as |k| tends to infinity along
any fixed direction, by dominated convergence. This also holds if
the direction varies, by taking a subsequence of converging directions
from any sequence contradicting the limit. The integrand tends to
zero except at perpendicular directions, which have measure zero.

At one fixed quadrature node write t = ai + bj with a nonzero.
There are arbitrarily large integer pairs with projection approaching
a. If b/a is rational, add integer multiples of an integer vector
orthogonal to (a,b) to (1,0). Otherwise take denominators of rational
approximations to b/a whose errors are below the inverse square of
the denominator, with i chosen to cancel the nearest integer to
jb/a and add one. Such approximations follow by partitioning the unit
interval into L equal parts and applying the pigeonhole principle to
the fractional parts of 0, b/a, …, Lb/a as L increases.
All weights and contributions are nonnegative. At the first positive
node of the 96-point rule, φ ≈ 0.017045 radians, the single weighted
term approaches 0.00193242. This lower bounds the limsup of the
operator error on the expanding bands, before multiplying by gain
and applying the response slope. The lower bound concerns the
difference between quadratures on the same retained modes.

### Finite-band examples

We set j to the maximum retained index and round i to the nearest
integer to 1 − jb/a. At these directions write R = |k| and let θ
be the angle of k. The map t = R cos(θ − φ) is monotone across the
aperture, with range covering [−8, 8]. In this central interval the
Jacobian dφ/dt lies between 1/R and 1/√(R² − 64). Integrate g(t)
there by the Gaussian error function. Bound the omitted portion of
the angular average by 0.2 exp(−32). This gives analytic bounds
independent of the higher quadrature orders. The table rounds the
interval endpoints outwards and uses floating-point arithmetic.

| Modes per side | Fourier indices | 96 nodes | Continuous aperture range | 768 nodes |
|---:|:---:|---:|---:|---:|
| 171 | (42, 85) | 0.00290335 | 0.00215997–0.00217276 | 0.00216026 |
| 189 | (47, 94) | 0.00246906 | 0.00195321–0.00196265 | 0.00195343 |
| 207 | (51, 103) | 0.00231527 | 0.00178251–0.00178968 | 0.00178268 |
| 225 | (55, 112) | 0.00225039 | 0.00163921–0.00164479 | 0.00163934 |

The report includes two more distant examples where even 768 nodes
are insufficient. These are individual multiplier errors. They cannot
be assigned directly to the weak-wave growth rate.

### One sufficient joint refinement schedule

There is a way to control this source of error uniformly on a finite
band. With N modes per axis the shifted reciprocal indices have
absolute values at most N/2. Thus R ≤ √3 q N/2. Parameterize the
integrand by z = 3φ/π. On the Bernstein ellipse of parameter exp(h),
the imaginary part of z is bounded by sinh h. Consequently

    |Im t| ≤ R sinh((π/3) sinh h) = B,
    |g(t)| ≤ 0.4 exp(4.5 B²) = M.

Expanding the analytic integrand in Chebyshev polynomials on [−1, 1]
bounds the coefficient at degree k ≥ 1 by 2M exp(−kh). This follows
by substituting z = (w + 1/w)/2 and bounding the Laurent coefficients
on |w| = exp(h). The polynomial through degree 2m − 1 has uniform
tail at most 2M exp(−2mh)/(1 − exp(−h)). The m-point Gauss–Legendre
rule integrates this polynomial exactly. Both normalized averaging
operations have norm one, so twice the tail bounds the error.

The script chooses h from a finite positive grid to minimize a
sufficient m. At fixed tolerance this gives a conservative
O(N log N) schedule in exact arithmetic by taking h proportional to
1/N. For uniform absolute multiplier error below 10⁻⁸, sufficient
orders for 99, 171, 189, 207 and 225 modes are respectively 909,
1,588, 1,759, 1,930 and 2,101 nodes. These conservative orders
can exceed the number needed in practice. This controls the lateral
aperture integral only. The stationary solution, orientation count,
spatial projection, response integration and spectral estimates each
need their own convergence checks.

### Holding the 225-mode field fixed

We evaluated the stationary equation again on the **same field**
after increasing the aperture to 2,101 nodes. Both calculations
use 48 orientations and 675 response samples per spatial axis.

| Aperture nodes | RMS stationary residual | Maximum absolute residual |
|---:|---:|---:|
| 96 | 2.419 × 10⁻¹⁶ | 4.524 × 10⁻¹⁵ |
| 2,101 | 9.579 × 10⁻⁷ | 4.695 × 10⁻⁶ |

The change in residual agrees to within 10⁻¹⁵ in maximum norm
with applying just the difference of the two lateral multipliers
to the projected response and multiplying by gain. The largest
multiplier change was 0.001901. Its effect on this particular
field is small relative to the field RMS of 0.444, yet much larger
than the Newton residual.

For this fixed field, Parseval's identity bounds the remaining RMS
residual change from replacing the 2,101-node rule with the exact
aperture average. Multiply the uniform multiplier bound by gain
and by the RMS of the projected response. The result is below
4.03 × 10⁻⁹ in exact arithmetic. The continuous aperture therefore
leaves a resolved stationary defect at the current spatial cutoff
and orientation count. This estimate covers only angular integration
inside the aperture and excludes floating-point errors.

The defect measures the equation evaluated at the old solution.
Converting it to a change in the field or a growth rate needs
additional information. The next test is to correct each stationary
field again at increased aperture order and repeat the same rate
comparison using the corresponding shifted multipliers. This would
separate spatial refinement from aperture error in the decay rate.

## Reproduce

Extract Figure38-bandwidth-fields.zip into `fields/`. The only inputs
needed here are `n153-m48-p459.npy` for the wider comparison and
`n171-m48-p513.npy` for the common start, and `locked-n99-m48-p297.npy`
for the aperture control. Their regeneration is described in the
[resolution study](BRESSLOFF_BANDWIDTH.md). Use NumPy and SciPy.
The chart uses Matplotlib and the archived report.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_continuum.py --states fields --work replay/continuum --out replay/continuum.json
python tools/bressloff_continuum.py --states fields --work replay/continuum --assemble --out replay/check.json
python tools/bressloff_continuum.py --plot replay/Figure38-continuum.png
python -m unittest discover -s tools -p "test_bressloff_continuum.py"
```

For parallel work run `--n 99`, `--n 189`, `--n 207` and `--n 225` as separate jobs with
the same work directory and no `--out`, then use the assembly command.
To skip the expensive solves, extract `Figure38-continuum-fields.zip`
into `replay/continuum/` and start at the assembly command.
The report stores the generated array hashes to bind the rate and
field checkpoints to the same solutions. Last digits and hashes can
differ across numerical libraries.
