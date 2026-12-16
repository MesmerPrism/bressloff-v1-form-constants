# Figure 38 · Which waves change when the pattern loses symmetry?

The [previous calculation](BRESSLOFF_FIGURE38_122.md) found a
growing change of shape on both sides of the equal hexagon. The
direction of that change matters. If we force two wave amplitudes
to stay equal while solving for a pattern, we can miss a perturbation
that makes them unequal.

## The growing direction switches at the hexagon

Write X for the distinct amplitude and Y for the mean of the other
two. We use a reflection that exchanges the two similar waves.
An exchange-even change preserves their equality to first order.
An exchange-odd change increases one amplitude and decreases the
other. Both changes preserve inversion through the origin.

On the [25-site grid](BRESSLOFF_SHAPE_EXCHANGE.md), the two growth
rates change sign in opposite directions between the nearest samples
on either side of the equal hexagon. A positive rate means growth.

| X/Y | Exchange-even rate | Exchange-odd rate |
|---:|---:|---:|
| 0.9975 | +4.66 × 10⁻⁸ | −1.41 × 10⁻⁷ |
| 1.0025 | −4.73 × 10⁻⁸ | +1.41 × 10⁻⁷ |

At [12 samples with X > Y](BRESSLOFF_TRANSVERSE_ARM.md) the growing
shape mode consistently separates the two similar amplitudes.
This explains how a calculation confined to equal amplitudes for
that pair can preserve a pattern that is unstable to other changes
of shape. The result supports a local change of stability near the
junction. It leaves open a connection to the family from the roll.

## How much of the asymmetry comes from the grid?

The numerical modes only approximately obey the reflection.
At 1.719946% above onset, [increasing the spatial width](BRESSLOFF_EXCHANGE_REFINEMENT.md)
from 31 to 45 reduces the growing mode's reflection defect from
2.75 × 10⁻⁵ to 6.66 × 10⁻⁷.

A [second test](BRESSLOFF_EXCHANGE_MASK.md) kept the width at 31.
We removed Fourier frequencies whose reflected partners lay outside
the retained square and solved again. The defect fell to 2.39 × 10⁻¹².
The growing rate changed by less than 6 × 10⁻¹² and remained positive.
The cutoff accounts for most of the reflection error in this test.
The two truncations solve different equations, so we also report
the error on the discarded frequencies.

## An exchange in decay rates away from the junction

We also tested changes that reverse sign under spatial inversion.
After removing translations, we [tracked two such modes](BRESSLOFF_POSITIVE_ODD_EXTENSION.md)
at six gains from 1.719946% to 6% above onset on a 45-site grid.
At 2% the slower mode approximately preserves the exchange symmetry.
At 3% the slower mode approximately reverses it. Matching the mode
shapes between samples shows that the two modes trade places in
the ranking. **Both still decay.** This change in order supplies
no sign change that would locate a new branch.

On the [same grid at higher gains](BRESSLOFF_POSITIVE_ODD_HIGH.md),
both modes continued to decay at 7% and 8%. At 9% the stationary
residual passed on the 3N grid but exceeded the tolerance by a
factor of five on the 5N grid. We excluded this point from the
mode comparison and increased the retained spatial resolution.

The [63-site calculation](BRESSLOFF_POSITIVE_ODD_REFINED.md)
passed at 9%, where both tracked modes still decay. At 10% its
5N residual reached 7.65 × 10⁻¹². Even at 8%, where both grids
passed the stationary checks, the rates differed by 1.18% and
1.34% relative to the finer grid. The signs agree at these
samples, but the values miss the 0.1% refinement benchmark.

Increasing the [spatial grid to 81 sites](BRESSLOFF_POSITIVE_ODD_ENDPOINT.md)
changed the rates at 9% by 1.23% and 1.42%. The 5N residual at
9.5% still exceeded the tolerance. To separate the effect of
response sampling from spatial resolution, we next kept the
63-site Fourier cutoff fixed.

At this fixed cutoff, [using 5N samples in the solve](BRESSLOFF_POSITIVE_ODD_QUADRATURE.md)
recovered a 10% solution that passed a separate 7N check. The
maximum residual at 7N was 5.00 × 10⁻¹⁵. Both inversion-odd
shape modes still decay at 9%, 9.5% and 10%. The earlier
rejection arose from sampling the nonlinear response too
coarsely. Passing this check leaves the spatial convergence
question open.

On those same fields a [shape change that preserves inversion](BRESSLOFF_POSITIVE_EVEN_HIGH.md)
**grows at all three gains**. Its growth rate decreases from
0.003445 to 0.003379. Thus this positive arm has a direction of
instability even where both tracked inversion-odd modes decay.
We have not followed the growing mode continuously from 1.72%
to 9% above onset.

The mode with the second-highest rate has an overlap of just
0.084 between 9% and 9.5%. When we [track four modes](BRESSLOFF_EVEN_CLUSTER.md)
by their shapes, the second and third exchange places. Both decay
at all three gains. The two matched overlaps exceed 0.995 and each
mode keeps its own sign under approximate exchange. The samples
do not resolve an exact crossing between them.

## Damping near translation at 10% above onset

Here we return to a different solution, the corrected 10% pattern.
A Bloch shift changes the phase between neighboring copies of this
pattern. Radius is the Euclidean length of the shift in native lattice
coordinates. Earlier bounds covered all directions from radius 0.00007
to 0.0005. The two grids with 96 orientations now give a conditional
damping bound from **0.000037 to 0.00985948** in every direction.
The outer number is rounded from the length of the shift used for
the fine-grid comparisons.

* On the [15-site grid](BRESSLOFF_TRANSLATION_PARITY.md), retaining
  the cubic term and bounding the fourth derivative extends coverage
  to that shift radius.
* On the [21-site grid](BRESSLOFF_TRANSLATION_CUBIC.md), the same
  approach reaches 0.00731755. Accounting for the [different costs of
  exciting other modes](BRESSLOFF_TRANSLATION_WEIGHTED.md) closes
  the two remaining radial intervals.
* The [inner radius](BRESSLOFF_TRANSLATION_INNER.md) depends mainly
  on the assumed numerical allowance of 5 × 10⁻¹². Doubling it raises
  the common inner endpoint to 0.000051 for the small interval tested.

The [27-site zero-shift calculation](BRESSLOFF_SCHUR_27.md) bounds
the third decay rate between 0.00175500 and 0.00203460. A direct
estimate of 0.00203447 falls inside this interval. This check
separates the next mode from the translation pair but leaves
the signs of those two modes at the center open.

Including the coupling to those other modes on the
[27-site grid](BRESSLOFF_TRANSLATION_27.md) gives the same
conditional damping interval as on the two smaller grids, from
0.000037 to 0.00985948 in radius. This agreement concerns
the corrected 10% pattern, distinct from the X > Y arm above.

These are floating-point estimates for fixed fields. We have
not verified the arithmetic allowance by interval arithmetic.
The center, larger shifts and the continuum remain unresolved.

## What changes with more orientations?

On the [459-site grid](BRESSLOFF_ANGULAR_459.md), increasing the
orientation count from 96 to 120 and solving again changed the
interpolated stationary field by **0.000035%** in relative L2 norm.
The maximum stationary residual was below 8.30 × 10⁻¹³ at both
threefold and fivefold response sampling. The small change in the
field alone does not bound the change in its slow decay rates.

We therefore measured [two slow modes](BRESSLOFF_ANGULAR_MODES_459.md)
at one nonzero shift. Both decay. Increasing the orientation count
from 96 to 120 at width 459 changed the first rate by 0.000109%
and the second by 0.000013%. With solver and integration uncertainty
included, the upper limits are 0.00193% and 0.00038%.

The [comparison across four grids](BRESSLOFF_ANGULAR_BUDGET_459.md)
shows a larger spatial effect. At 120 orientations, increasing
the width from 279 to 459 changed those same rates by **0.359%**
and **0.468%**. The estimates at 96 orientations agree to the shown
precision. Each change exceeds our 0.1% threshold over this wide
step, even though the earlier 423-to-459 step passed. We still need
to measure the remaining spatial error before extrapolating these
two rates to the continuum.
