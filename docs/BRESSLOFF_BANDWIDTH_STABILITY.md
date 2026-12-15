# Figure 38 · Stability at two spatial Fourier cutoffs

**The leading disturbance after the two shifts decays at both
resolutions.** Its decay rate decreases by 0.93% when the spatial
cutoff increases from 117 to 135 modes per axis. The two leading
directions agree with infinitesimal spatial shifts to numerical
precision. Their rates are too small to determine a sign.

| Retained modes per axis | Response samples per axis | First rate | Second rate | Third rate |
|---:|---:|---:|---:|---:|
| 117 | 351 | unresolved | unresolved | −0.001555357 |
| 135 | 405 | unresolved | unresolved | −0.001540881 |

At 135 modes the two shift rates are about +3.06 × 10⁻¹³ and
−2.21 × 10⁻¹³. Both magnitudes are below the corresponding eigenpair
residuals. Squared translation overlaps are within 2 × 10⁻¹³ of one.
The third mode is even under spatial inversion and has negligible
overlap with either shift. Its rate agrees with the independent
inversion-even calculation to within 3 × 10⁻¹⁵ at both resolutions.
At 135 modes the four spectral residuals were below 1.01 × 10⁻¹¹ and
the four finite-difference residuals were below 2.59 × 10⁻¹⁰.

The change in decay rate remains measurable. This two-point comparison
does not determine the continuum rate or test disturbances that require
a larger periodic domain.

## What the comparison holds fixed

The [bandwidth study](BRESSLOFF_BANDWIDTH.md) extends the calculation
at 10% above onset. We compare one periodic cell with 120° reciprocal
basis, 48 orientations, finite angular kernel and bias 0.01. In each
spatial direction the nonlinear response is sampled at three times the
number of retained Fourier modes. The underlying orientation model is
based on [Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).
The rates here are generated numerical diagnostics per model time unit.

The [report](../reports/bressloff-bandwidth-stability.json) uses the
117-mode row directly from the [previous stability report](../reports/bressloff-oversample-stability.json).
For 135 modes, the [comparison script](../tools/bressloff_bandwidth_stability.py)
checks the stationary residual, inversion symmetry, wave projections
and the orientation RMS of the complete (1, 0) coefficient before
calling the [same stability solver](BRESSLOFF_OVERSAMPLE_STABILITY.md).

The solver computes the three largest algebraic rates on the full
periodic cell and independently solves for the largest rate among
disturbances even under joint spatial inversion. It includes both
translation directions in the full solve. Translation shares are
squared overlaps with the span of the two spatial derivatives in
the symmetric coordinates. Each eigenvector must also pass a centered
finite difference of the nonlinear equation on the retained grid.
The sign is unresolved when the rate magnitude is within ten times
the larger of the spectral and finite-difference residuals.

## Reproduce locally

Use Python, NumPy and SciPy from the repository root. The default run
reconstructs the stationary field. Only the 135-mode eigenproblems
are solved again.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_bandwidth_stability.py --out "$env:TEMP/bressloff-bandwidth-stability.json"
Get-FileHash "$env:TEMP/bressloff-bandwidth-stability.json", reports/bressloff-bandwidth-stability.json
python -m unittest discover -s tools -p 'test_bressloff_bandwidth_stability.py'
```

To supply the stationary field, add `--states` followed by the folder or
ZIP containing `n135-m48-p405.npy` at its root. The archived bandwidth
report is still required. Compare rates and residuals across numerical
libraries, since roundoff can affect the nearly neutral directions
and change the hashes.
