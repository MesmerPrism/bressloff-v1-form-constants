# Figure 38 · Which perturbations grow near the hexagon?

[The previous study](BRESSLOFF_FIGURE38_121.md) located a turn in the
unequal branch that returns to the equal hexagon. Here we examine
the meeting point itself, then follow the arm on which the distinct
wave amplitude X exceeds the mean Y of the other two. Gain percentages
measure the excess above the onset of pattern formation.

## The meeting point and the growing direction

Immediately around **0.070973%**, two independent changes in the
relative amplitudes of the three waves are nearly neutral. They
preserve spatial inversion. Translating the whole pattern gives two
more near-neutral directions, which reverse sign under inversion.

At each measured gain we subtracted the equal hexagon from the
unequal field. The resulting differences on opposite sides point in
nearly opposite directions. As we halved the offset in X/Y from
0.005 to 0.0025, their normalized dot product moved from −0.99999742
to −0.99999935. The residual of the centered direction under the
Jacobian fell by a factor of four, from 1.18 × 10⁻⁸ to 2.96 × 10⁻⁹.
Both [19- and 25-site grids](BRESSLOFF_HEXAGON_JUNCTION.md) gave
the same trend.

The [angular refinement](BRESSLOFF_JUNCTION_ANGULAR.md) tested the
equal hexagon at gains just below and above the junction. At 48
and 72 orientations, both shape modes decay at 0.07097191% and grow
at 0.07097391%. The signs agree whether we recompute the preferred
wavenumber and onset or hold them fixed. On each nearby unequal
pattern, one shape mode grows and the other decays.

On the X > Y arm, the [leading inversion-even shape perturbation](BRESSLOFF_POSITIVE_EVEN.md)
**grows at all 12 sampled states**. Its rate goes from +0.00000125 at
0.071934% to +0.00265821 at 1.719946%. The previously measured
[inversion-odd perturbation](BRESSLOFF_ODD_ONSET.md) decays on
[these same fields](BRESSLOFF_POSITIVE_ODD.md). The sign difference
explains why testing only one symmetry could miss an instability.
The two tests use identical input arrays, checked by hash.

This is strong local evidence for the two unequal sides meeting the
equal hexagon. The connection to the switched family from the roll
remains open. These twelve points also lie well below the 10% field
tested in the next section.

## A band of perturbations in every direction at 10% gain

A Bloch shift specifies the phase change between copies of the periodic
pattern. Radius here means the Euclidean length of its two native
shift coordinates. Zero means the perturbation repeats on one cell.

On the 15-site grid with 96 orientations, the two nearly neutral
directions at zero match the [translation derivatives](BRESSLOFF_TRANSLATION_EXPANSION.md)
computed with all angular channels. Their normalized residuals are
below 1.5 × 10⁻¹². We retained the measured departures from zero.

For this fixed sampled field the [coupled calculation](BRESSLOFF_TRANSLATION_WINDOW.md)
gives a positive quadratic form for every direction at radii from
**0.00007 to 0.0005**, conditional on the earlier spectral bounds
and an assumed 5 × 10⁻¹² arithmetic allowance. The calculation
accounts for the response of the other modes. It bounds variation
between sampled angles and over each of four overlapping radial
intervals. A fresh run reproduced the report byte for byte.

A positive form corresponds to damping in this sign convention.
The result leaves a gap between zero and the inner radius. It gives
no general sign outside the band, and the arithmetic allowance has
not been verified by interval arithmetic.

The [21-site repeat](BRESSLOFF_TRANSLATION_REFINEMENT.md) gives
the same conditional sign throughout the same band. Eight adjoining
intervals also cover the band, and direct eigenvalue checks at four
angles agree at radii 0.0001 and 0.0005. The estimated lower bound
on the quadratic coefficient drops from 0.004151 to 0.004030.
After allowing for the other errors, the lower bound over
[0.0001, 0.0005] drops from 0.000512 to 0.000243. The sign persists,
but the margin depends on resolution.

At zero shift the [next decay rate after the two translations](BRESSLOFF_GAP_EXTENSION.md)
rises from 0.00151027 at N33 to 0.00178237 at N39 and falls to
0.00156531 at N45. The mode shapes stay similar, with adjacent
absolute cosines above 0.995. Adding 50 angular quadrature nodes at
fixed 7N response sampling changed the measured rates by less than
2 × 10⁻¹⁶. This check isolates the aperture quadrature on the saved
fields. It leaves the spatial variation in the rates unexplained.

## Testing the spatial forecast

The [459-site stationary field](BRESSLOFF_SPATIAL_459.md) differs
from the interpolated 423-site field by 0.007004% in relative L2
norm. With 96 orientations and 4,349 aperture nodes, the maximum
stationary residual is below 9.17 × 10⁻¹³ at both threefold and
fivefold response sampling.

The [two slow modes](BRESSLOFF_SPATIAL_MODES_459.md) concern a single
nonzero shift of radius about 0.00986, well outside the small band
above. The [spatial comparison](BRESSLOFF_SPATIAL_STEP_459.md) measures
the change in each rate relative to its magnitude on the finer grid.
The [forecast test](BRESSLOFF_SPATIAL_HOLDOUT.md) compares both rates
with seven predictions fixed before the 459-site calculation.

Both rates moved toward zero. The first changed by **0.04391%**
and its neighbor by **0.05816%**. Including integration uncertainty
keeps both changes below our 0.1% comparison threshold.

Yet all seven forecasts missed the numerical allowance for both
rates. The closest prediction for the first mode used an inverse
power of 1.5, while the neighbor was closest to a simple inverse
law. Neither won on both modes. The small change over one grid step
therefore gives us little basis for extrapolating to the continuum.
