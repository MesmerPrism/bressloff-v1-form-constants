# Figure 38 · Which results survive a finer grid?

The [previous study](BRESSLOFF_FIGURE38_123.md) found a growing change
of shape on the positive-product family where the distinct wave X
is larger than the mean Y of the other two. We followed that change
through the missing intermediate gains and checked how much its
growth rate depends on spatial resolution.

## The growing mode persists across the sampled gains

The [intermediate samples](BRESSLOFF_POSITIVE_EVEN_BRIDGE.md) span
1.72% to 9% above onset. The growth rate reaches about 0.00362 at
5% to 6% and then decreases. The smallest overlap between leading
modes at adjacent gains is 0.99698. At 6% the two spatial grids
give an overlap of 0.99995 after Fourier interpolation.

Combined with the earlier results near the hexagon and at 10%,
these samples support a persistent instability on this arm. The
mode approximately reverses sign when the two similar waves
exchange places. A calculation that requires those waves to remain
equal can miss it. The sampled states leave open the behavior
between gains and a global connection to the family from the roll.

One apparent break in the decaying modes has a simple explanation.
Between 2% and 3%, matching by rank gave an overlap below 10⁻⁶.
When we [tracked four modes by shape](BRESSLOFF_EVEN_LOW_CLUSTER.md),
the second and third exchanged rank with overlaps of 0.97905 and
0.99888. This comparison uses the same 45-site grid at both gains.

## The sign is more consistent than the rate

At 10% the [growing mode](BRESSLOFF_EVEN_BANDWIDTH.md) has rate
+0.00337861 on the 63-site grid and +0.00335588 on the 81-site grid.
The difference is **0.677%** of the finer-grid value. The sign
agrees, but the measured change exceeds our 0.1% threshold. Both
calculations use 48 orientations and fivefold response sampling,
with a separate sevenfold check.

The ranking of two decaying modes is also sensitive to resolution.
At 9% the second and third modes change places across grids when
matched by shape. At 9.5% and 10% they keep their rank. The
available gains do not locate an exact crossing.

On the same three fields, both [inversion-odd modes](BRESSLOFF_POSITIVE_ODD_BANDWIDTH.md)
decay after removing translations. Their rates change by 2.479% and
2.192% at 10% above onset when we refine from 63 to 81 sites. Neither
rate meets the 0.1% threshold at any of the three gains. The growing
inversion-even mode means that odd-mode decay alone cannot establish
stability of the pattern.

## Checking the calculations on the other solution

The long-wavelength damping tests concern the corrected X < Y
field at 10% above onset. Before increasing the grid, we checked
the [Fourier implementation](BRESSLOFF_SCHUR_FFT.md) against the
previous dense calculation at 27 sites and direct multiplication
at 33 sites. The four test columns agree in each comparison.

At zero shift the [33-site calculation](BRESSLOFF_SCHUR_33.md)
places the third decay rate between 0.00130633 and 0.00151036
under the stated numerical assumptions. The independent estimate
of 0.00151027 lies inside. The two smaller eigenvalues are within
the error allowance, so this check leaves their signs open.

For nonzero shifts we [included the coupling](BRESSLOFF_TRANSLATION_33.md)
between the two slow modes and the remaining modes. At 33 sites and
96 orientations, all 26 radial intervals passed the same test as on
the [27-site grid](BRESSLOFF_TRANSLATION_27.md). Together they give
a conditional damping bound in every direction from radius
**0.000037 to 0.00985948** in lattice coordinates, with the upper
endpoint rounded. Six direct calculations at three radii and two
directions also gave positive damping.

The bound assumes a numerical allowance of 5 × 10⁻¹². It leaves
smaller and larger shifts open. Agreement across these finite
grids cannot establish stability in the continuum.

## Refining the stationary pattern

With 96 orientations, the [495-site field](BRESSLOFF_SPATIAL_495.md)
differs from the interpolated 459-site field by 0.005765% in relative
L2 norm. Rechecking the saved field at threefold and fivefold response
sampling gave maximum stationary residuals below 8.25 × 10⁻¹³.

We also [followed two decaying modes](BRESSLOFF_SPATIAL_MODES_495.md)
at the same nonzero shift. Each finer-grid mode had an overlap above
0.99994 with its interpolated starting vector. Independent checks of the
two eigenvalue equations gave residuals below 1.48 × 10⁻¹² in both
physical space and the weighted norm.

| Tracked mode | Signed rate at 495 sites | Change from 459 sites |
| --- | ---: | ---: |
| First | −3.863831 × 10⁻⁷ | 0.03630% |
| Neighbor | −2.119081 × 10⁻⁶ | 0.04836% |

The [comparison](BRESSLOFF_SPATIAL_STEP_495.md) divides each absolute
change by the magnitude of the finer-grid rate. Including the
estimated solver and integration errors puts the first change in
0.03450% to 0.03809% and the second in 0.04816% to 0.04855%.
Both intervals stay below 0.1% on this refinement at 96 orientations.
New Fourier frequencies account for 84.06% and 81.68% of the
squared changes in the corresponding mode shapes. Two tracked
modes at one shift leave open the rest of the spectrum, other shifts
and the size of the remaining discretization error.
