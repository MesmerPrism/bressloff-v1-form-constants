# How the sigmoid offset affects unequal waves

The [unequal-wave calculation](BRESSLOFF_RECTANGLE.md) found two stable
contoured shapes at offset b = 0.01. **Both lose stability as the response
approaches a centered sigmoid.** On the same periodic cell the roll has a
growing mode at every sampled gain. These results hold for both angular
kernels on both grids in the [offset sweep](../reports/bressloff-bias.json).

## What stays fixed

[Bressloff et al. (2001), §6(c)](https://doi.org/10.1098/rstb.2000.0769)
illustrate a positive quadratic triad coefficient in Figure 38. The figure
gives no numerical value for the sigmoid offset. In the [author manuscript,
Eq. 2.2](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf)
the logistic has slope parameter γ and threshold ζ. Subtract the resting
output, normalize the slope at zero and use z = γa/2. Then

    b = tanh(γζ/2)
    F(z) = tanh(z)/(1 − b tanh(z)).

At fixed relative gain, changing γ and ζ while keeping their product
fixed leaves this equation unchanged. Also F(−z,−b) = −F(z,b), so
reversing both field and offset preserves the spectrum. Positive b gives
the positive-triad convention used here. The b = 0 rows are separate
controls with a vanishing quadratic term.

We use the [roll calculation's kernel conventions](BRESSLOFF_EXCHANGE.md)
with lateral widths 1 and 3, spread π/3, β/W₁ = 0.4 and local widths 20°
and 60°. The finite local kernel integrates over one axial interval. The
wrapped version periodizes the Gaussians. Each kernel uses its own even
critical wave number and onset μc.

Prescribe three positive Fourier amplitudes X, Y, Z with Y = Z and
ratio r = X/Y. For each b and r we solve for the stationary unequal field
and its excess e = μ/μc − 1. We then evaluate both the zero-phase hexagon
and the roll at **that same e**. This follows a fixed shape ratio as b
changes. The gain generally changes with it. These comparisons do not give
a stability threshold at fixed μ.

## Where stability changes

The [report](../reports/bressloff-bias.json) has 72 comparisons. Each
combination of two angular kernels, two grids and two shape ratios uses
five common offsets and four extra offsets bracketing the changes in sign.
We chose the brackets after exploratory runs. Both kernels and both grids
give the same signs at their endpoints.

| X/Y | Unequal pattern gains stability between b values | Equal hexagon loses stability between b values at the matched gain |
|---|---|---|
| 0.25 | 0.00007 and 0.00008 | 0.00215 and 0.00225 |
| 0.50 | 0.0011 and 0.0012 | 0.025 and 0.030 |

The table below gives the locally stable patterns among the three tested
at each common offset. Each column has its own matched gain.

| b | X/Y = 0.25 | X/Y = 0.50 |
|---:|---|---|
| 0 | hexagon | hexagon |
| 0.001 | unequal and hexagon | hexagon |
| 0.01 | unequal | unequal and hexagon |
| 0.04 | unequal | unequal |
| 0.10 | unequal | unequal |

The most sensitive comparison is near r = 0.50 and b = 0.0011.
The finite kernel's leading shape rate is only about +2.95 × 10⁻⁹
per decay time. At b = 0.0012 it falls to about −3.64 × 10⁻⁸. A
short time series would poorly distinguish growth from decay at these
rates. The conclusions here use the spectrum at a stationary field.

## Independent normalization and numerical checks

The [solver](../tools/bressloff_bias.py) works with z = exp(s) w.
The two constraints on w are X(w) = r and (Y(w)+Z(w))/2 = 1. This keeps
the zero shape out of the Newton solve. The unknowns are w, log scale
s and excess e. With K the kernel at onset the normalized residual is

    (1+e) K F(exp(s) w) / exp(s) − w.

The initial estimate uses a cube-root dependence on offset to seed
the iteration. The solver preconditions the field block with (I−K)⁻¹
on the noncritical subspace and identity on the critical modes. Joint
spatial inversion fixes translation phases during the solve. We check the
unscaled residual and Y−Z separately. At b = 0.01 the tests compare this
normalization directly against the previous bordered solve.

The [hexagon eigensolver](BRESSLOFF_HEXAGON.md) admits all perturbations
on the cell and identifies two translation eigenvectors. For rolls
the transverse Fourier block provides a growing direction by itself.
We compare 15² spatial samples and 24 angular bins with 17² samples
and 48 bins. These are simultaneous refinements. They do not separate
angular and spatial truncation errors.

All 36 grid pairs agree in the signs of the three reported rates.
The largest relative changes under refinement are 9.6 × 10⁻⁷ for the
unequal shape, 4.1 × 10⁻⁶ for the hexagon and 2.8 × 10⁻⁷ for the roll,
rounded upward. In each row the largest translation-rate magnitude is
less than 0.006% of the smallest compared rate magnitude. The maximum
stationary residual is below 4.7 × 10⁻¹⁴. The absolute Y−Z difference
stays below 2.2 × 10⁻¹⁰.

The sampled signs do not establish uniqueness, complete stability
intervals, selection from noisy starts or stability to longer wavelengths.
The offset choices are numerical probes. No human data or source drawing
was used to select them.

## Reproduce

Use Python, NumPy and SciPy. The tests read the previous unequal-wave
report and this sweep. The generator needs no private inputs.

```powershell
python tools/test_bressloff_bias.py
python tools/bressloff_bias.py --out "$env:TEMP/bressloff-bias.json"
Get-FileHash "$env:TEMP/bressloff-bias.json", reports/bressloff-bias.json
```
