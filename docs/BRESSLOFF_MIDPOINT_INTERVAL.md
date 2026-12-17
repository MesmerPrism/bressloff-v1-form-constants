# Figure 38 · Bounding changes in the response slope

The [centered approximate path](BRESSLOFF_MIDPOINT_EVEN_PATH.md)
is a polynomial of degree four in t. To bound the slope of the
response over an entire interval, first lift the five polynomial
coefficients to the finer response grid. Lifting is linear and
acts independently on each orientation. We process three orientations
at a time using the same lifting operation as the residual calculation.

## From field values to slopes

On each interval we convert the polynomial to Bernstein form.
At each fine-grid location and orientation, the minimum and maximum
coefficients bound the range of the field x. The response slope
for bias b is

    f′(x) = (1 − tanh² x) / (1 − b tanh x)²
          = sech²(x − atanh b) / (1 − b²).

The minimum slope occurs at one of the endpoints of the field
range. The maximum occurs at x = atanh b if the range includes
that point, and at an endpoint otherwise. This also covers
negative bias.

We take the larger upper estimate and smaller lower estimate at
each inversion-related pair of sites. We then enlarge both bounds
to allow for numerical error and cap the upper value at the
analytic maximum d = 1/(1 − b²). That last step keeps the difference
between d and the upper slope nonnegative.

The result consists of a single positive lower estimate for the
whole grid, a pointwise upper estimate and a record of the
assumptions and grid dimensions. The floating-point allowance
is heuristic. It does not provide an interval arithmetic guarantee.

## Checks

The tests use a small padded grid and compare the estimated
ranges with direct evaluations at multiple gains. They also
exercise an interior maximum for negative bias and reject
non-real fields, broken inversion symmetry and invalid allowances.

```powershell
python -m unittest discover -s tools -p test_bressloff_midpoint_interval.py
```
