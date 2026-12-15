# Unequal waves near the loss of hexagon stability

The stability statements here apply within one cell. [Larger domains](BRESSLOFF_MULTICELL.md)
admit a growing disturbance for both X/Y = 0.25 and 0.50. See also the
[signed continuation](BRESSLOFF_CONTINUATION.md) and [response offsets](BRESSLOFF_BIAS.md).

The [rectangular branch calculation](../reports/bressloff-rectangle.json) finds stationary patterns with three positive amplitudes, one different from the other two. At an excess gain of 0.00066938, both the unequal pattern and the equal hexagon resist small shape changes on one periodic cell. At 0.00090299 the unequal pattern still resists them while the equal hexagon and the roll each have a growing disturbance.

## Comparisons at the same gain

The table gives the leading shape rates per decay time on the 19 × 19 grid with 48 orientations. A negative rate indicates local decay. The roll column gives the transverse rate. Each row uses the gain found by solving for the indicated amplitude ratio.

| X/Y | Excess gain | Unequal pattern | Equal hexagon | Roll |
|---:|---:|---:|---:|---:|
| 0.25 | 0.00090299 | −3.578 × 10⁻⁵ | +1.017 × 10⁻⁵ | +7.614 × 10⁻⁵ |
| 0.50 | 0.00066938 | −6.223 × 10⁻⁶ | −1.708 × 10⁻⁶ | +5.077 × 10⁻⁵ |
| 0.90 | 0.00067385 | +1.280 × 10⁻⁶ | −1.527 × 10⁻⁶ | +5.121 × 10⁻⁵ |
| 1.10 | 0.00075938 | +6.156 × 10⁻⁶ | +2.304 × 10⁻⁶ | +6.001 × 10⁻⁵ |

On the 17 × 17 grid with 24 orientations, the leading shape rate changes from −1.97 × 10⁻⁷ at ratio 0.67 to +5.10 × 10⁻⁹ at 0.68. The sampled excess gain reaches a minimum near 0.00064049 there. This suggests a fold. The sampled points closest to equal amplitudes, ratios 0.99 and 1.01, both have growing shape disturbances. At the other end, the stable samples extend down to ratio 0.10. All three waves remain present.

## How we found the solutions

We use the shifted logistic model from the [roll calculation](../reports/bressloff-exchange.json), with finite angular kernel, bias 0.01 and one periodic cell whose critical reciprocal vectors meet at 120°. The amplitudes X, Y and Z are projections on the three critical waves with unit RMS angular vectors. The rectangular label refers to the X:Y:Y symmetry.

Along the positive unequal branch the cubic amplitude equations alone would give X = η/d, where η is the quadratic triad coefficient and d is cross-saturation minus self-saturation. For the contoured field η is positive and d negative at this bias. That approximation misses the positive unequal solutions. For the scalar control both coefficients are positive and the cubic estimate supplies a starting point.

For each prescribed ratio r we solve the full stationary field equation and X − r(Y + Z)/2 = 0 together. The extra unknown is the excess gain μ/μc − 1. We start from three waves, using an amplitude estimate from exploratory solves for the contoured field. Newton corrections use GMRES with spatial inversion to fix phase. We verify the unprojected equation and check Y and Z separately. Across 48 accepted points the maximum absolute equation residual was below 5 × 10⁻¹⁴ and the Y–Z mismatch below 1.2 × 10⁻¹².

The unrestricted spectrum uses the [hexagon solver](../tools/bressloff_hexagon.py). We remove the two translation-like eigenvectors by their overlap with the weighted field derivatives. Their eigenvalues have magnitude below 4 × 10⁻¹². All eight paired refinements agree within 4.8 × 10⁻¹¹ in excess and 3.4 × 10⁻¹² in leading shape rate. At ratio 0.50 we added opposite disturbances along the leading shape eigenvector with peak amplitude 10⁻⁵. Over 64 midpoint steps, the separation gave rates within 1.2 × 10⁻¹¹ of the predictions on both grids.

All ten scalar samples have growing disturbances. At ratio 16 the excess is 0.00038429 and the leading shape rate is +5.00 × 10⁻⁶. Exploratory Newton starts reached the iteration limit at contoured ratios 2, 2.5 and 3 and scalar ratios 0.80 and 0.85. The solver uses independent starts at each ratio and could miss additional solutions or turns. The endpoints and connections to rolls or two-wave patterns remain open.

These are local tests on one cell. They leave larger domains, selection from noisy starts and the correspondence to Figure 38 of [Bressloff et al.](https://doi.org/10.1098/rstb.2000.0769) unresolved.

## Reproduce the report

```powershell
python tools/bressloff_rectangle.py --out "$env:TEMP\bressloff-rectangle.json"
Get-FileHash "$env:TEMP\bressloff-rectangle.json", reports/bressloff-rectangle.json
python -m unittest discover -s tools -p test_bressloff_rectangle.py
```
