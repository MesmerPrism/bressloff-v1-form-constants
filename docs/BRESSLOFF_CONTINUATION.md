# Where the unequal patterns meet rolls and hexagons

The [extension to larger gain](BRESSLOFF_BEYOND.md) follows the two positive
arms beyond this study's cutoff. A [separate roll calculation](BRESSLOFF_ROLL_LIMIT.md)
checks which rate crossings persist when the sampling changes.

The contoured roll's smaller transverse eigenvalue crosses zero where an unequal pattern with **negative** triad product approaches the roll. A different transverse disturbance is still growing. The **positive** unequal pattern meets the equal hexagon and turns in gain close to that meeting. The scalar control follows a different route, meeting the roll at its largest transverse eigenvalue and passing through two equal-hexagon junctions.

These are numerical connections on a single periodic cell for the [shifted logistic model](BRESSLOFF_EXCHANGE.md) with finite angular kernel and bias 0.01. The [continuation report](../reports/bressloff-continuation.json) follows full fields at fixed critical wavenumber. It extends the [fixed-ratio calculations](BRESSLOFF_RECTANGLE.md).

## What the sign means

The three critical wavevectors add to zero. A spatial translation changes each Fourier phase but leaves the product of the three coefficients unchanged. In a spatially inversion-even field those coefficients are real. We call the distinct coefficient X and take the other two positive, with their mean denoted by Y. The sign of X then distinguishes the two triad products. At a roll Y vanishes and this sign distinction disappears. The sign labels refer to the approaching patterns.

## Connections at the same parameters

| Field | Junction | Excess gain | What crosses zero |
|---|---|---:|---|
| Even contoured | Negative triad and roll | 0.000249125 | Second transverse rate of the roll |
| Even contoured | Positive triad and hexagon | 0.000709729 | Hexagon amplitude differences grow above the crossing |
| Scalar | Positive triad and roll | 0.000379384 | Leading transverse rate of the roll |
| Scalar | First hexagon | 0.002232965 | Hexagon amplitude differences grow above the crossing |
| Scalar | Second hexagon | 0.010329764 | Hexagon amplitude differences decay above the crossing |

Excess gain is μ/μc − 1. At the contoured roll crossing, the largest transverse rate is still +1.67 × 10⁻⁵ per decay time. The scalar crossing instead has a second rate of −7.41 × 10⁻⁴. The second scalar hexagon junction lies outside the near-onset scan. Its appearance at this larger gain depends on the full nonlinear response.

## Why fixed ratios miss part of the curve

The positive contoured curve reaches a local gain minimum near X/Y = 0.679739 and excess 0.000640494. The leading shape rate is −9.78 × 10⁻⁹ at a ratio 0.0005 below that estimate and +9.74 × 10⁻⁹ at a ratio 0.0005 above. These results support a fold with two nearby unequal shapes at the same gain. The [earlier matched-gain tests](BRESSLOFF_RECTANGLE.md) also found simultaneous local shape stability of the hexagon and one unequal shape.

Farther from the hexagon, X/Y reaches about 1.969 at excess 0.00820 and then falls on the side with X larger than Y. In the opposite direction the smallest sampled X is about 0.00107 at excess 0.00896 and X then increases again. This explains why trying a ratio of 2 or assuming the small wave disappears can mislead. The scalar X/Y reaches about 0.856 at excess 0.00495 before increasing toward the second hexagon. These are sampled extrema. The calculations do not exclude other solutions at these ratios.

We followed each open direction up to the first step reaching at least 0.012 excess. This is a numerical cutoff. No contoured positive-triad connection to a roll, a vanishing third wave or the negative-triad branch appeared in that range. The fate of those curves beyond it remains open. The scalar calculation follows the positive branch only.

## Checks on the connections

The [solver](../tools/bressloff_continuation.py) predicts the next field and gain from two corrected solutions. For a step of length *s* in projected amplitude coordinates it requires the displacement along their unit secant in (X, Y) to equal *s*. Newton iteration with GMRES then corrects all spatial and angular components together with the gain. This permits turns in gain and in the ratio. Around selected landmarks we replace that one equation by a prescribed Y or X/Y. The field is inversion-even during correction. We independently evaluate the complete stationary equation and monitor the difference of the two nominally equal coefficients.

At a roll, averaging with a half-period translation along the second coordinate removes terms odd in Y. We extrapolate the averaged fields and gains from Y = 0.0001 and 0.0002 to zero linearly in Y². A separate one-dimensional stationary calculation and transverse spectrum give the reference roll. The comparison uses the full field, including its noncritical harmonics, without amplitude fitting.

At a hexagon, prescribing X/Y = 1 cannot distinguish the unequal branch from the equal branch. We extrapolate the two-sided field and gain averages from ratios 1 ± 0.0025 and 1 ± 0.005 linearly in the squared offset. We then solve for the equal hexagon at gains bracketing the extrapolated value by ±2 × 10⁻⁷. The leading shape eigenvectors project predominantly onto amplitude differences. We interpolate the sign change and solve the equal hexagon at that gain to compare fields. This avoids assigning an eigenvector at the crossing itself, where translations and amplitude differences can mix.

For the gain minimum we fit a local quartic to five corrected gains at ratios 0.678 through 0.682 in steps of 0.001. After correcting the predicted minimum in the full equations, we check the gain and unrestricted leading shape rates 0.0005 to either side in ratio. The report includes spectra at representative additional points. The signs at these samples cannot certify stability over an entire curve or against longer-period perturbations.

## Numerical accuracy

We repeated the contoured calculation on 17 × 17 sites with 24 orientations and 19 × 19 sites with 48 orientations. The scalar control used 41 × 41 and 49 × 49 sites. Both contoured resolutions gave growing disturbances at the two sampled negative-branch spectra, near excesses 0.000275 and 0.002474. The unequal states with X/Y of 0.98 and 1.02 also had growing disturbances on either side of all three hexagon junctions.

| Check across both resolutions | Largest discrepancy |
|---|---:|
| Absolute equation residual, 286 corrected points | < 2.7 × 10⁻¹⁴ |
| Difference between the two nominally equal coefficients | < 6.0 × 10⁻⁹ |
| Relative field distance from extrapolated limit to independent roll | < 6.5 × 10⁻⁹ |
| Relative field distance from extrapolated limit to independent hexagon | < 7.1 × 10⁻⁸ |
| Absolute gain shift under refinement at a junction or fold | < 3.5 × 10⁻¹¹ |

The two distances divide by the independent solution norm. The extrapolated fields are numerical estimates. Their maximum absolute equation residual is below 1.5 × 10⁻¹¹, larger than the residual at the directly corrected points.

## Reproduce the report

Use the [Python dependencies](BRESSLOFF_REPRODUCTION.md#reproduction-instructions) from the repository root.

```powershell
python tools/bressloff_continuation.py --out "$env:TEMP\bressloff-continuation.json"
Get-FileHash "$env:TEMP\bressloff-continuation.json", reports/bressloff-continuation.json
python -m unittest discover -s tools -p test_bressloff_continuation.py
```
