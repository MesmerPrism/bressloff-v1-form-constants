# Figure 38 · What happens when one wave disappears?

The corrected 10% pattern has three prominent spatial waves. In the
[previous study](BRESSLOFF_FIGURE38_124.md) we followed their growth
and decay under small perturbations. Here we ask whether one of them
can vanish on the way to a roll, a pattern with just one wave direction.

Each spatial wave has a profile across orientations. The amplitude X
measures the part of the first wave aligned with a particular orientation
profile, the one that becomes critical at onset. **Setting X to zero
still leaves a measurable wave.** We therefore tested two constraints
separately, on the solution with X smaller than the other two amplitudes.

## Removing the critical component

At 6% above onset we [reduced X in four steps](BRESSLOFF_CONSTRAINED_PATH.md)
to zero. After each step we solved for the remaining field and measured
the residual in the direction we had removed. To hold that state fixed,
an external input must cancel the residual. A stationary point of the
unforced model would have zero residual in that direction too.

The [45-site calculations](BRESSLOFF_CONSTRAINED_GAINS.md) and
[99-site checks](BRESSLOFF_CONSTRAINED_REFINEMENT.md) gave the following
signed residuals projected onto X. We use the same amplitude normalization
on both grids.

| Gain above onset | 45 sites | 99 sites |
|---|---:|---:|
| 2.5% | 4.491 × 10⁻⁶ | Untested |
| 6% | 9.243 × 10⁻⁶ | 9.245 × 10⁻⁶ |
| 10% | 1.362 × 10⁻⁵ | 1.374 × 10⁻⁵ |

At 6% on the finer grid, the [linear response](BRESSLOFF_CONSTRAINED_RESPONSE.md)
predicted 9.260 × 10⁻⁶. This exceeds the measured residual by 0.163%.
The agreement gets us close to the cost of the constraint. It does
not supply an unforced path.

## Removing the entire wave

At X = 0 on the 99-site grid, the [remaining spatial wave](BRESSLOFF_CONSTRAINED_HARMONICS.md)
has an RMS amplitude of 0.000700 at 6% above onset. This includes both
conjugate Fourier coefficients. The RMS of a single coefficient across
orientations is smaller by a factor of √2.

We next required the first wave to vanish at every orientation.
The [45-site](BRESSLOFF_CONSTRAINED_WAVE.md) and
[99-site](BRESSLOFF_CONSTRAINED_WAVE_99.md) solutions both required
a nonzero input. On the finer grid its maximum magnitude was 0.00048948.
The two input profiles differed by 0.00584% in relative L2 norm.
The fields themselves differed by 0.09671% after Fourier interpolation.
Both comparisons use the finer result as denominator.

The [response decomposition](BRESSLOFF_WAVE_ORIGIN.md) helps explain
why this wave returns. The other two waves combine through the quadratic
term in the response to produce a contribution along the missing wave.
On the 99-site grid this contribution projects onto the total residual
with a coefficient of +1.689. The remaining quadratic interactions
contribute −0.430, higher even terms −0.190 and nonlinear odd terms
−0.068. The opposing contributions bring the sum back to one, up to
rounding. The calculation holds the field fixed.

These constrained solutions leave the unforced connection open.
A different gain, phase or branch could give a different result.
All calculations above use 48 orientations and one periodic cell.

## Which way does the branch leave the roll?

Close to onset we can approach the question from the other end.
At a roll, two of the three wave amplitudes vanish together. In
our convention the surviving amplitude X is negative, near −0.01283.
Let Y be the signed mean of the other two amplitudes. Reversing
both small amplitudes corresponds to a translation by half a period.

On [both the 19- and 25-site grids](BRESSLOFF_ROLL_BEND.md),
the three-wave solutions near the roll bend toward **more negative X**.
On each grid we also tried two steps just across the crossing toward
X = 0. Both small amplitudes fell below 5 × 10⁻⁹. Those four trials
returned to a roll and gave us no continuation of the three-wave branch.

We then [expanded the stationary equation](BRESSLOFF_ROLL_CURVATURE.md)
about the roll itself. For the finite models with 48 orientations,
the leading changes in X and in the fractional gain excess e are

```text
X − X₀ ≈ −90.57850 Y²
e − e₀ ≈  +6.44238 Y²
```

The signs agree with the direct solutions. A direct path toward X = 0
on this real branch would require a change of direction. Other paths,
including solutions with different relative phases, remain open.

As a check, we used these coefficients to [predict solutions for both
signs of Y](BRESSLOFF_ROLL_PREDICTION.md). When we halved |Y| from
0.001 to 0.0005, the errors in X and e both fell by about a factor of
16. The same factor did not persist down to the smallest amplitudes.
Two more Newton corrections reduced the residual of the equations
without removing the discrepancy in the coordinates.

The [location of the roll crossing](BRESSLOFF_ROLL_ANCHOR.md)
accounts for part of the discrepancy. Refining the crossing in the
one-dimensional roll calculation moved X₀ by less than 10⁻¹¹.
That small change matters when the predicted and computed values
of X already agree to about eleven decimal places. We kept both
quadratic coefficients fixed and changed only the reference values
X₀ and e₀. Over the final halving, from |Y| = 0.00025 to 0.000125,
the ratio of successive absolute errors in X moved from 23.9–24.9
to 17.5–17.9 across both signs and grids. We cannot assign a
precise limiting order from these samples.

## Does a point between the two patterns lead to a third solution?

At 1.032% above onset, the [earlier midpoint test](BRESSLOFF_BRANCH_ZERO.md)
stopped after 12 Newton steps. The residual was still 1.72 × 10⁻⁸.
We recovered that result with the original input fields on the
45-site grid with 72 orientations.

**Two more Newton updates gave a stationary pattern distinct from
both endpoints.** In the [longer run](BRESSLOFF_MIDPOINT_EXTENSION.md)
the first twelve residuals and linear solver outcomes matched the
short run exactly. After 14 updates, the residual at sevenfold
sampling was below 5 × 10⁻¹⁶. The translation constraint was
within 1.22 × 10⁻¹⁴. The three amplitudes were approximately
0.00108143, 0.06402153 and 0.06402153.

Even allowing for translations, rotations and reflections, the
relative distances from the positive and switched patterns exceeded
53% and 55%, respectively. This distinguishes three solutions
at the same gain. It leaves open how their branches connect.

We [tested five perturbations of each pattern](BRESSLOFF_MIDPOINT_DAMPING.md)
with the same spatial period. The damping form had one negative
value for the positive pattern and two for the switched pattern.
These directions indicate growth. For the midpoint pattern we
found two translation modes near zero and three positive values,
the smallest **0.00177859**. The sample leaves open whether we missed
a growing mode or whether a longer period changes the result.

### Does this solution match a pattern we have seen before?

The [calculation that started at 10%](BRESSLOFF_CONNECTION.md)
already gave us a sequence of patterns with one small wave and
two strong waves. We took its last saved 45-site field at 1.27017%
above onset, interpolated from 48 to 72 orientations, and corrected
it at 1.032%. We used the midpoint result only for the comparison.

After a translation, the [two independently corrected fields](BRESSLOFF_MIDPOINT_MATCH.md)
agreed to **1.94 × 10⁻¹² in relative L²**, including the higher
harmonics. This identifies the midpoint solution with the pattern
recovered from the 10% calculation at the same gain and resolution.
A direct correction between two gains can jump between solutions.
It cannot establish continuity along the intervening segment.

We therefore [traced the segment from both ends](BRESSLOFF_MIDPOINT_SEGMENT.md).
We started one sequence at the midpoint solution and the other at
the field from the reverse calculation. Both sequences used 45 sites
per axis and 72 orientations. At each gain we compared the full fields
after a translation. The amplitude ratio divides the smallest wave
amplitude by the mean of the other two.

| Gain above onset | Amplitude ratio | Relative L² difference |
|---:|---:|---:|
| 1.032000% | 0.01689170 | 1.36 × 10⁻¹³ |
| 1.091543% | 0.01650041 | 1.03 × 10⁻¹³ |
| 1.151087% | 0.01616417 | 9.44 × 10⁻¹⁴ |
| 1.210630% | 0.01587379 | 9.03 × 10⁻¹⁴ |
| 1.270173% | 0.01562197 | 8.30 × 10⁻¹⁴ |

The two calculations recover the same five patterns to numerical
precision. This strengthens the evidence for a shared segment.
It leaves open what happens between samples and whether this segment
connects to either of the other solutions at 1.032%.

We also [compared the changes between successive patterns](BRESSLOFF_MIDPOINT_GEOMETRY.md).
We aligned all ten fields to the central pattern and ordered both
sequences by increasing gain. The directions of change agreed to
within 1.3 × 10⁻¹² in relative norm across the two runs. From one
interval to the next, those directions turned by 0.326°, 0.315°
and 0.304°. At the center, halving the gain step changed the
estimated derivative by 0.0935%. About 13.4% of its norm remained
after removing the component along the pattern itself. A change
in amplitude alone would leave no such component.

We next [interpolated the five fields](BRESSLOFF_MIDPOINT_TUBE.md)
and evaluated the stationary equation between them. The largest
root mean square residual at the four intermediate gains was
1.22 × 10⁻¹⁰. From the derivatives of the equation we estimated
an upper bound of **5.16 × 10⁻⁹ across the entire gain interval**
on this grid. We have a continuous path of approximate solutions.
We still need to establish how close it is to an exact solution
at every gain.

Can we remove the ambiguity from translations? We [chose one center](BRESSLOFF_MIDPOINT_PARITY.md)
from the two strongest waves at the central gain and used it for all
nine samples. At most 4.51 × 10⁻¹⁵ of the field norm remained in the
part that changes sign under spatial inversion. The two translation
derivatives lay almost entirely in that odd subspace. This gives
us a way to look for solutions in the even subspace while keeping
the center fixed.

With that center fixed we [averaged each field with its inversion](BRESSLOFF_MIDPOINT_EVEN_PATH.md)
and estimated the residual separately over four intervals. The
upper estimate fell by a factor of 22.6 to **2.28 × 10⁻¹⁰**. This
improves how tightly we can bound the error in the equation. It
leaves the distance to an exact solution unresolved.

We then [checked a single correction radius](BRESSLOFF_MIDPOINT_VALIDATION.md)
across all four intervals. The calculation combines the
[response slope](BRESSLOFF_MIDPOINT_INTERVAL.md), a
[lower estimate for the linearized problem](BRESSLOFF_MIDPOINT_COERCIVITY.md)
and a [uniform contraction test](BRESSLOFF_MIDPOINT_RADIUS.md).
All four intervals passed. If the numerical estimates hold, a
continuous family of stationary fields lies within **1.645 × 10⁻⁶
RMS** of the centered path from 1.032% to 1.270173% above onset.
We have no rigorous enclosure of the rounding errors. This result
covers a short segment on one grid. The connection to 10% and the
relationship to the other two patterns remain open.

We also [refined one grid at a time](BRESSLOFF_MIDPOINT_REFINEMENT.md)
starting with the midpoint solution itself. The table gives the
relative L² change from the interpolated field to the corrected
field, using the corrected norm as the denominator.

| Sites per axis | Orientations | Relative change |
|---|---|---:|
| 45 | 96 | 1.26 × 10⁻⁸ |
| 63 | 72 | 5.11 × 10⁻⁹ |

Both changes are below the 0.1% comparison threshold. These checks
apply to this stationary pattern at 1.032% above onset. They leave
the convergence of the decay rates at 10% open.

### Does alignment change where the solver ends up?

We then [aligned the two patterns](BRESSLOFF_ALIGNED_MIDPOINT.md)
before averaging them. The best retained alignment used a translation
alone. The translation optimizer reached its iteration limit. We
checked the distance independently in Fourier space and obtained
0.428166500472 relative to the positive pattern, inside the earlier
interval.

We formed three starting fields by varying the share of the switched
pattern in the mixture. The two endpoints were the unequal positive
pattern with X > Y and the switched pattern from the roll side.

| Switched share | Solution after correction | Relative distance to that solution after translation |
|---|---|---:|
| 25% | Positive | 3.81 × 10⁻¹⁴ |
| 50% | Positive | 2.09 × 10⁻¹³ |
| 75% | Switched | 1.13 × 10⁻¹³ |

All three corrections returned to known solutions. Each distance
uses the norm of the matching endpoint. Moving the patterns relative
to each other changed the outcome of the midpoint test. These
iterations describe how the solver responds to its starting field.
They do not trace a path of stationary solutions between the endpoints.

## What sets the apparent offset of the translation modes?

A uniform translation of a stationary pattern should leave it
stationary in the translation-invariant model. Our numerical
calculation had left two tiny offsets at zero shift. We separated
two possible sources by using the same 33-site field with 96
orientations, then changing the field slightly.

* With [threefold sampling](BRESSLOFF_TRANSLATION_ORIGIN.md), the
  nonlinear response introduces an error of order 10⁻¹⁰ in the
  translation test. At fivefold sampling and above, its contribution
  falls below 5 × 10⁻¹⁶. The remaining offset tracks the derivative
  of the stationary residual.
* [One more Newton correction](BRESSLOFF_TRANSLATION_POLISH.md)
  changes the field by only 1.51 × 10⁻¹⁰ in relative L2 norm.
  The larger absolute value in the projected translation test falls
  from 2.75 × 10⁻¹³ to 1.49 × 10⁻¹⁶.

This explains why the apparent signs near zero need caution.
These values come from the damping form restricted to translations.
We cannot establish exact neutrality from them. The earlier damping
interval applies to the original field under the same numerical
allowance of 5 × 10⁻¹².

## How far does the damping estimate extend?

The [earlier calculation](BRESSLOFF_FIGURE38_124.md) stopped at a
shift radius of 0.00985948. We kept that value as the inner radius
and [increased the outer radius](BRESSLOFF_TRANSLATION_OUTER.md)
until the sufficient inequality for damping failed. On all three
grids, the inequality still holds through **0.0105** under the same
assumptions on the finite model. The 21-site grid limits the common
interval.

| Sites per axis | Last passing radius rounded down to nine decimal places |
|---|---:|
| 21 | 0.010531582 |
| 27 | 0.014714162 |
| 33 | 0.012304099 |

These numbers tell us where the estimate stops giving an answer.
They do not locate the onset of an instability. All three calculations
use 96 orientations.

We then [averaged over the aperture](BRESSLOFF_TRANSLATION_MOMENT.md)
when bounding the third and fourth derivatives. The projection of a
shift onto the sampled directions varies across the aperture. Its
average squared projection is at most 0.71 times the squared shift
length. Applying this factor to the two derivative bounds raises
the common radius to **0.010552790**. The 21-site grid still limits
the estimate. These calculations use the same fields and the same
assumptions on the other terms.

The [next slowest mode](BRESSLOFF_TRANSLATION_RANK.md) accounts for
much of the uncertainty in how strongly a shift can affect the other
modes. We measured its coupling separately and used the fourth
eigenvalue estimate for the modes that remain. This gives a
[conditional estimate](BRESSLOFF_TRANSLATION_RELATIVE.md) in every
shift direction through **radius 0.016** on all three grids.

| Sites per axis | Separate third mode | Also average over the aperture |
|---:|---:|---:|
| 21 | 0.014913554 | 0.016181853 |
| 27 | 0.015148016 | 0.017154184 |
| 33 | 0.014952022 | 0.016637426 |

These are the last passing outer radii rounded down to nine decimal
places, with the inner radius fixed at 0.0105. The calculation
allows up to 10⁻⁸ for both the coupling residual and the magnitude
of the third mode's first derivative. The translation pair and the
third mode came from different numerical runs. We therefore
[bounded the cost of projecting the third mode](BRESSLOFF_TRANSLATION_ALIGNMENT.md)
off the earlier pair. With an assumed input error allowance of
5 × 10⁻¹², the resulting bounds stayed below 7.08 × 10⁻¹² and
1.59 × 10⁻⁹ respectively across the three grids. These estimates
depend on the earlier spectral and numerical assumptions.

We also [measured damping directly](BRESSLOFF_TRANSLATION_EDGE.md)
at radii 0.0105 and 0.015 on the 21- and 33-site grids. All three
directions tested on each grid gave positive damping at both radii.
At 0.015 the smallest value among these checks was 8.77 × 10⁻⁷.
The direct measurements check individual directions. The estimate
above covers the intervening directions under its stated assumptions.

### Does the more accurate field change this conclusion?

We [bounded the effect of the Newton correction](BRESSLOFF_TRANSLATION_TRANSFER.md)
on the 33-site grid. Across radii 0.0105 to 0.016 the original
lower estimate for the full damping operator was 3.86 × 10⁻⁸.
Allowing for the change in the field left **1.96 × 10⁻⁸**.
Splitting the interval into four parts raised the smallest lower
estimate to 5.98 × 10⁻⁸. The result remains conditional on the
finite-grid spectral estimates and numerical allowances. It gives
no conclusion for shifts arbitrarily close to zero.

We [repeated the transfer on four smaller intervals](BRESSLOFF_TRANSLATION_INNER_TRANSFER.md).
They extend the conditional estimate for the corrected 33-site field
inward to radius 0.0023. The smallest lower estimate was 7.98 × 10⁻¹⁰.
At radius 0.002 the allowance for the field correction exceeded
the estimated margin. The sign there remains open.

## What changes closer to zero?

At very small shifts, a numerical offset at zero can hide the
change in damping. We therefore compared the same two-mode damping
matrix at each shift with its value at zero. The calculation
accounts for coupling to the remaining modes in both matrices.

The [quadrature check](BRESSLOFF_TRANSLATION_CUTOFF.md) found
changes in which terms the calculation retains, including one
near radius 1.25 × 10⁻⁶ at 33 sites. We expanded the smooth sum
with all terms present and bounded the effect of the omitted terms
at both shifts.

On all three grids the [estimated increase](BRESSLOFF_TRANSLATION_INCREMENT.md)
was positive in every direction from radius 10⁻⁸ to 0.000037,
conditional on the stated errors in the expansion coefficients.
With a 5 × 10⁻¹² allowance on those coefficients, the smallest
lower estimate at the inner radius was only 3.17 × 10⁻¹⁹.
The earlier absolute error allowance of 5 × 10⁻¹² would hide a
change this small. A positive increase leaves the absolute sign
unresolved when the starting value is uncertain.

## What changed on the 495-site grid?

At 96 orientations, the stationary field changed by **0.005765%**
in relative norm from 459 to 495 sites. The [Fourier comparison](BRESSLOFF_SPATIAL_FIELD_SHELL.md)
shows that 77.11% of the squared change came from newly represented
frequencies. The previous step from 423 to 459 gave a similar
share of 77.44%.

The changes in the frequencies shared by all three grids also
matter. They point only 15.83° apart, so successive refinements
partly reinforce each other. The full 423-to-495 change was
0.010763%. This measures the field at three finite resolutions.
We cannot infer the error in the slow decay rates from it.

Before measuring either rate at 495 sites we [recorded seven
forecasts for each mode](BRESSLOFF_SPATIAL_FORECAST_495.md).
The inverse-width fit predicts changes below 0.1% from 459 to
495 sites for both modes. The distances from the predicted values
to their fitted limits exceed 0.5%. These are extrapolations.

The [comparison with the measurements](BRESSLOFF_SPATIAL_SCORE_495.md)
gave relative errors of **0.01034% and 0.01126%** for the inverse-width
fit. Twelve of the fourteen forecasts were within 0.1% of the measured
rates. Only the two constant forecasts missed that threshold.

All fourteen errors exceeded the combined numerical allowances from
the fit inputs and measured rates. Even the best fits leave a discrepancy
that these allowances do not explain. Predicting the next grid to
within 0.1% gives us no such bound on the continuum limit.
