# Two-mode stability on the 120° cell

The [larger-domain follow-up](BRESSLOFF_SIDEBANDS.md) checks perturbations
that span several copies of this stationary solution.

The [stationary solver](../tools/bressloff_twomode.py) finds a branch
with two equal leading waves and a missing third wave in the
[unforced orientation field](../tools/bressloff_emergence.py). At 1.2%
above onset a perturbation in the third wave **decays** for both angular
parities. Very close to onset it **grows**, in agreement with the
[cubic amplitude calculation](BRESSLOFF_SELECTION.md). This explains why
a late two-mode response can persist even when its cubic approximation
predicts an instability.

The [local report](../reports/bressloff-twomode.json) contains 34
stationary solutions and four zero crossings. The calculation uses one
periodic cell and a centered tanh response. In the odd sector the state
is a translated representative of the two-wave patchwork quilt in the
[Bressloff et al. analysis](https://doi.org/10.1098/rstb.2000.0769).
The even sector here also has an odd response function, which removes
the quadratic term of the generic even amplitude equation. Applying this
result to an even field with a nonzero quadratic term would require a
separate calculation.

## What changes with distance from onset

Write ε = μ/μc − 1. Rates below are the largest eigenvalues after
identifying the two translation directions, in inverse field time units.
The n = 16 grid has 24 angular samples and the pattern is centered on a
grid point. Parentheses give the number of growing directions outside
the two translations.

| ε | Odd | Even |
|---:|---:|---:|
| 0.000001 | +2.628 × 10⁻⁸ (2) | +8.064 × 10⁻⁹ (2) |
| 0.00005 | +1.282 × 10⁻⁶ (2) | +2.170 × 10⁻⁷ (2) |
| 0.0001 | +2.499 × 10⁻⁶ (2) | +5.728 × 10⁻⁸ (1) |
| 0.0005 | +9.972 × 10⁻⁶ (2) | −1.415 × 10⁻⁵ (0) |
| 0.002 | +6.309 × 10⁻⁶ (1) | −2.244 × 10⁻⁴ (0) |
| 0.012 | −4.880 × 10⁻⁴ (0) | −2.007 × 10⁻³ (0) |

With unit-RMS critical vectors v₁ and v₂, put a = mean(v₁⁴) and
g = mean(v₁²v₂²). The cubic expansion of tanh gives
R² = ε / [(1 + ε)(a + 2g)] for each nonzero amplitude. The inactive
wave has two real directions with common cubic rate
λ = ε(a − 2g)/(a + 2g), while the difference between the two occupied
amplitudes has rate −2λ. At ε = 10⁻⁶ the leading measured rate divided
by λ is 0.99950 for odd and 0.99063 for even. The amplitude differs
from R by less than 0.003% in each case.

In the full field the two inactive directions split. Tracking the cosine
and sine relative to the centers of the occupied waves gives the
following sign changes.

| Angular parity | Missing sine crosses zero at ε | Missing cosine crosses zero at ε |
|---|---:|---:|
| Odd | 0.00080980 | 0.00232049 |
| Even | 0.00008216 | 0.00010764 |

Each root uses a bracketed solve at n = 12 and 24 angular samples. The
half-cell diagonal shift leaves the linearization invariant and separates
the inactive wave from translations. Spatial inversion distinguishes its
two phases. The solver checks that each crossing eigenvector has over
90% of its power in the inactive wave. Evaluating each root again with
n = 16, or with 48 angular samples on n = 12, leaves absolute rates below
2 × 10⁻¹⁰. These are checks on rates at the estimated roots.

## Stationary state and unrestricted spectrum

The solver uses the same wrapped angular kernel, critical wavenumber,
orientation spread and spatial Fourier symbols as the time integration.
The initial approximation is the cubic pair of cosine waves with mode
indices (1, 0) and (0, 1). Newton iterations with GMRES corrections
preserve joint spatial inversion and change sign on translation by half
a cell along both coordinates. This excludes the third fundamental
(−1, −1) from the stationary solve. The amplitudes are free to differ.
The solver evaluates the residual −u + μK tanh(u) on the entire field.
Its largest absolute component across all 34 solutions is below 7 × 10⁻¹⁵.

For D = diag(sech²u), the derivative −I + μKD is similar to the real
symmetric operator −I + μ√D K√D. The ten largest eigenvalues of this
operator use unrestricted perturbations. The maximum eigenpair residual
is below 3 × 10⁻¹³. At ε = 0.012, n = 16 and 24 angular samples the
two occupied amplitudes are 0.0679402 in the odd state and 0.0693294 in
the even state. Doubling the angular sample count changes the leading
nontranslation rate by less than 1.1 × 10⁻⁸. Increasing n from 16 to
20 changes it by less than 2.4 × 10⁻⁷.

### Translation pinning

Continuous translations are approximate on a collocation grid. The
report identifies translation directions by overlap with the span of
√D times the two spectral spatial derivatives. Each reported translation
eigenvector has over 99% of its squared norm in that span. The report
retains both translation rates, the derivative residual and the largest
unrestricted rate. At ε = 0.012 the largest unrestricted rate changes
sign when both pattern coordinates shift by half a grid step.

| Grid | Odd centered | Odd shifted | Even centered | Even shifted |
|---|---:|---:|---:|---:|
| 12 | +1.21 × 10⁻⁶ | −3.89 × 10⁻⁷ | +5.20 × 10⁻⁶ | −4.06 × 10⁻⁶ |
| 16 | +2.10 × 10⁻⁸ | −7.21 × 10⁻⁹ | +1.66 × 10⁻⁷ | −1.41 × 10⁻⁷ |
| 20 | +4.19 × 10⁻¹⁰ | −1.52 × 10⁻¹⁰ | +5.74 × 10⁻⁹ | −5.15 × 10⁻⁹ |

The centered discrete solution has small growing translation directions.
The shifted representative has strictly negative leading rates at this
excess. The shrinking sign-dependent effect is consistent with grid
pinning. The negative shape rates persist at both origins. These
single-cell results leave long-wavelength perturbations on larger
domains, other branches and basin sizes open. They do not establish that
any particular time-integrated sample reached the exact stationary state.

## Reproduce locally

Use the implementation repository with NumPy and SciPy installed.
The solver limits common numerical thread pools to one thread. The
report has no public asset mapping.

```powershell
python tools/bressloff_twomode.py --out "$env:TEMP\bressloff-twomode.json"
Get-FileHash "$env:TEMP\bressloff-twomode.json", reports/bressloff-twomode.json
python -m unittest discover -s tools -p "test_bressloff_twomode.py"
```
