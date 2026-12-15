# Stability of the positive-triad hexagon in Figure 38

The [roll test](BRESSLOFF_EXCHANGE.md) found a zero crossing of the
smaller transverse rate for the even contoured roll. At that same gain
the hexagon is stable on the periodic cell. **The hexagon loses stability
later, while the contoured roll still has a growing mode.** The scalar
control gives a different sequence. There the roll gains stability before
the hexagon loses it.

[Bressloff et al. (2001), §6(c)](https://doi.org/10.1098/rstb.2000.0769)
give one schematic for the contoured and non-contoured cases.
The [author manuscript, Eqs. 6.14–16 and Figure 38](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf)
motivates following the upper, zero-phase hexagon at positive η.
The following thresholds are conditional numerical results. Figure 38
does not specify numerical gain values.

## What changes sign

Use the [same shifted logistic and kernel assumptions](BRESSLOFF_EXCHANGE.md)
as for rolls with b = tanh(γζ/2) = 0.01 and relative excess
e = μ/μc − 1. This choice of b tests a small positive quadratic response.
The scalar control retains only p = 0. The finite and wrapped local kernels
retain orientation channels and the 60° lateral spread.

| Branch | Roll crossing e | Hexagon loss e | Cubic hexagon loss e |
|---|---:|---:|---:|
| Finite contoured | 0.00024913 | 0.00070972 | none |
| Wrapped contoured | 0.00020319 | 0.00058557 | none |
| Scalar | 0.00037938 | 0.00223296 | 0.00162235 |

In the contoured cases the roll crossing adds instability. In the scalar
case it removes instability. For the finite hexagon the largest rate
excluding translations rises from −7.19 × 10⁻⁶ at e = 0.0005 to
+1.64 × 10⁻⁵ at e = 0.001. The wrapped values are −2.86 × 10⁻⁶ and
+2.31 × 10⁻⁵. In the scalar case it rises from −2.65 × 10⁻⁵ at
e = 0.002 to +7.73 × 10⁻⁵ at e = 0.003. The scalar roll and hexagon
are therefore both stable at e = 0.0005 and 0.001, modulo translations.

At each hexagon crossing over 99% of the leading perturbation's squared
norm lies in unequal changes of the three wave amplitudes. We measure
this fraction after converting the symmetric eigenvector back to field
coordinates. These directions are consistent with a possible secondary
rectangular branch. The linear test cannot establish its connection or
stability, or identify the state selected by a perturbed field.

## Comparison with cubic order

Use the coefficients a, d and η from the roll calculation, including
feedback through noncritical modes. Write H = 3a + 2d. The upper branch
has equal real Fourier amplitudes R. Its nontranslation eigenvalues are

    R = (η + √(η² + 4He))/(2H)
    common amplitude      ηR − 2HR²
    amplitude differences 2R(dR − η)   twice
    collective phase      −3ηR

Both contoured values of d are negative. Every displayed rate is then
negative on the upper branch above onset. For positive d the difference
pair passes through zero at e = (H − d)(η/d)². This gives the scalar
prediction in the table. The full-field sign reversal for contoured
hexagons highlights the limits of the cubic truncation for this system.

## Numerical checks

The [solver](../tools/bressloff_hexagon.py) starts each Newton solve from
the upper cubic solution on a periodic 120° cell. Joint spatial inversion
fixes the two translation phases during the solve. No equal-amplitude
constraint is imposed. The stability calculation admits arbitrary
perturbations on the cell. It diagonalizes the symmetric operator
obtained by multiplying perturbations by the square root of the logistic
slope. Two modes must project with squared overlap above 0.99 onto the
span of the transformed spatial derivatives. The largest remaining rate
defines the crossing. The [report](../reports/bressloff-hexagon.json)
keeps the translation rates, spectral residuals, amplitude spread,
critical-mode projections and bracketing samples.

The contoured calculation uses 17² spatial sites with 24 angles and
19² with 48 angles. The scalar grids use 21² and 25² sites. The root
search uses absolute tolerance 2 × 10⁻⁸ in e. The shifts on refinement
are smaller than that tolerance. At all reported solutions the maximum
stationary residual is below 5 × 10⁻¹⁴ and the relative amplitude
spread is below 2 × 10⁻¹². Translation rates have magnitude below
2 × 10⁻¹³ and the normalized derivatives have residuals below
2 × 10⁻⁷. These local checks cannot
rule out other crossings, instability on larger domains, or dependence
on the unspecified operating point.

Run with NumPy and SciPy after generating the roll report.

```powershell
python tools/test_bressloff_hexagon.py
python tools/bressloff_hexagon.py --out "$env:TEMP/bressloff-hexagon.json"
Get-FileHash "$env:TEMP/bressloff-hexagon.json", reports/bressloff-hexagon.json
```
