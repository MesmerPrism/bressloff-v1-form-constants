# Figure 38 · A weak disturbance at fixed direction and wavelength

**The disturbance decays on the finest grid. Its rate still changes by
more than 0.1% with spatial refinement.** From 153 to 171 retained modes
per axis, the stationary field changed by 0.04434% in relative norm.
The rate changed by 0.1845%. The field passed the
[stationary criteria](BRESSLOFF_BANDWIDTH.md). We use 0.1% as a
separate diagnostic benchmark for the rate. It is not a tolerance
specified by the source paper.

We use the corrected 10% restart in our implementation of
[Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).
The even branch, 120° reciprocal basis, bias 0.01, finite kernel, 48
orientations and 96 aperture nodes are fixed. Every grid has the
same critical wave number and the same gain. These are measurements
of a numerical solution. The paper does not supply these rates.

## Equal-wave comparison

The [earlier study](BRESSLOFF_LONGWAVE.md) selected 26.44665676° at
99 modes and 26.44864961° at 135. Here we retain the former direction
and a wave number of 1/128 in units of the critical wave number. The
shift in the two reciprocal coordinates is approximately
(0.0090037551544, 0.0040176760801). This is a free Bloch wave, which
need not fit exactly on a 128 × 128 repetition. We did not maximize
the growth rate again at each cutoff.

N is the number of retained spatial Fourier modes per axis. P is the
number of response samples per axis before projection. All changes
divide the absolute difference by the magnitude of the finer result.
The [report](../reports/bressloff-spatial-rates.json) imports the
99-mode rate from the earlier study and the field differences from
the resolution study. The other rates are new eigenvalue solves.

| N | P | Signed rate per time unit × 10⁷ | Field change from previous N | Rate change from previous N |
|---:|---:|---:|---:|---:|
| 99 | 297 | −3.949604 | — | — |
| 117 | 351 | −3.932904 | 0.10615% | 0.42463% |
| 135 | 405 | −3.920958 | 0.07902% | 0.30466% |
| 153 | 459 | −3.911236 | 0.05658% | 0.24858% |
| 171 | 513 | −3.904031 | 0.04434% | 0.18454% |

Over 36-mode steps the rate differences are 0.73058% (99 to 135),
0.55400% (117 to 153) and 0.43358% (135 to 171). Across the entire
range the decay magnitude changed by 1.16733% relative to the finest
grid. The changes shrink over this sequence. We do not extrapolate
a limiting rate from five samples. The finest linear estimate gives
a half-life of about 1.78 million model time units.

At 135 modes the difference from using the earlier optimized direction
is only 3.44 × 10⁻¹⁵ in absolute rate, below the eigenpair residuals.
The tiny change of direction therefore has no resolved effect here.

Increasing P from 405 to 540 at N = 135 gave −3.920957 × 10⁻⁷ on
the field corrected at P = 540. The absolute rate change was
1.12 × 10⁻¹³, also below the solver residuals. This tests quadrature
at one spatial cutoff. It does not isolate all possible sampling
errors on other grids.

## What the numerical errors can tell us

The [solver](../tools/bressloff_spatial_rates.py) first checks the
stationary residual, the archived projections and the spatial phase.
It computes the leading eigenpair with the
[shifted Fourier operator](BRESSLOFF_SECTORS.md). The
[phase probe](../tools/bressloff_sector_probe.py) independently
estimates the Jacobian action from the nonlinear response to real
perturbations at three phases and two sizes. For a resolved sign we
require a rate magnitude exceeding ten times both residual norms.
All six rates clear that check. The largest eigenpair and phase
residuals are each below 1.09 × 10⁻¹¹. The two estimates of any
rate differ by at most 6.64 × 10⁻¹⁵.

One can also relate a measured residual to distance from the spectrum
of the sampled problem. Write L = μKS − I, where the shifted kernel K
is symmetric and S is the projected response derivative. On the fixed
band, evaluation on the oversampled grid with normalized Fourier
columns is an isometry. The carrier has unit modulus. Consequently S
is positive definite and its eigenvalues lie between the smallest
and largest sampled slopes, denoted by a and b. Restricting the
quadratic form to real coefficients preserves these bounds.

The similar matrix S^(1/2) L S^(−1/2) is symmetric. For a unit
eigenvector estimate v, rate estimate λ and residual r = Lv − λv,
the distance from λ to **some** eigenvalue of L satisfies

    distance ≤ ‖S^(1/2) r‖ / ‖S^(1/2) v‖ ≤ √(b/a) ‖r‖.

The report uses this last expression as a radius for each measured
rate. For estimates x, y with radii u, v, let d = |x − y|. We bound
the relative change between the two nearby eigenvalues by

    lower = max(0, d − u − v) / (|y| + v)
    upper = (d + u + v) / (|y| − v), when |y| > v.

Across the six checks √(b/a) stayed below 1.246. All seven spatial
comparisons remain above the 0.1% rate benchmark after allowing for
these residuals. For the final 153-to-171 step the interval is
0.18192% to 0.18716%, rounded outwards. For the 135-to-171 step
it is 0.43251% to 0.43465%. The response-only comparison at 135
modes gives 0% to 0.000725%. The spatial differences are larger
than can be attributed to these measured solver residuals.

These are conditional residual estimates for the measured matrices.
We did not use interval arithmetic to enclose floating-point rounding,
field error or the truncation of the operator. They cannot certify
that the solver found the largest eigenvalue, bound the continuum
rate or rule out another instability elsewhere.

## Reproduce

Extract Figure38-bandwidth-fields.zip into `fields/`. The calculation
reads `restart-297.npy`, `cutoff-117.npy`, `n135-m48-p405.npy`,
`n153-m48-p459.npy`, `n171-m48-p513.npy` and `n135-m48-p540.npy`.
The [resolution study](BRESSLOFF_BANDWIDTH.md) describes how to
regenerate the fields. Run the five new solves sequentially with
NumPy and SciPy.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_spatial_rates.py --states fields --work replay/rates --out replay/spatial-rates.json
python tools/bressloff_spatial_rates.py --assemble --work replay/rates --out replay/check.json
python -m unittest discover -s tools -p "test_bressloff_spatial_rates.py"
```

The second command assembles the report from six slope ranges and
five rate checkpoints without a new solve. Compare rates, signs and
residuals across numerical libraries. Final digits may vary.
