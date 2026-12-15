# Figure 38 · A quantitative comparison with the published diagram

**Follow-up in 1.10.** [Corrected continuation](BRESSLOFF_CONNECTION.md)
traces the pattern to a hexagon. The roll-side family reaches a
crossing where another mode is growing. The full RA connection is open.

**The diagram cannot be read as a to-scale plot of the cubic equations.**
Its two marked stability changes sit at almost the same horizontal
distance from onset. For a cubic system in which the roll gains stability,
the hexagon must lose stability more than three times farther from onset.
This discrepancy survives separate linear rescaling of both axes.

[Figure 38 and §6(c) of Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769)
show amplitude against gain for rolls, zero-phase hexagons and π-phase
hexagons at positive triad coefficient η. A secondary rectangular branch
joins the marked transitions. Its stability is left to higher order.
The [author manuscript, §6.3](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf)
has the same drawing to measurement precision. Neither edition provides
numbered axes, an abscissa for 10% excess gain or a unique parameter set
for this diagram. Its qualitative content and its geometry require
separate tests.

## How far from onset?

Call the onset O, the subcritical fold F, the roll transition R and
the upper zero-phase hexagon transition H. Use R as the unit distance
on each axis, taking O as origin. Horizontal values are excess gains
relative to the excess gain at R. Vertical values are per-wave amplitudes
relative to the amplitude at R.

| Quantity | Printed centers | Marker-size range | Scalar cubic limit | Full scalar control |
|---|---:|---:|---:|---:|
| H horizontal | 1.017 | 0.904 to 1.144 | 4 | 5.886 |
| H vertical | 0.814 | 0.760 to 0.872 | 1 | 1.223 |
| F horizontal | −0.123 | −0.194 to −0.060 | −0.050 | −0.053 |
| F vertical | 0.165 | 0.131 to 0.202 | 0.100 | 0.102 |

The ranges let each difference vary by the sum of the half-widths or
half-heights of the relevant markers and allow the numerator and
denominator to vary independently. These conservative geometric ranges
include drawing imprecision due to marker size. They are not statistical
confidence intervals. The horizontal range includes 1, so even the
ordering of nearby events cannot be established from their centers alone.

### Why there is a lower bound

Write a = γ₀ > 0, d = 2γ₂π/₃ − γ₀, r = d/a and T = 3a + 2d.
With the gain variable Λ of Eq. 59, a roll obeys Λ = a C².
The zero-phase hexagon obeys Λ = T C² − η C and the π-phase
hexagon Λ = T C² + η C. The larger transverse rate of the roll
is −d C² + η C. The rate for unequal changes of hexagon amplitudes
is 2C(d C − η). Thus roll stabilization requires d > 0. Both
events then occur at the same per-wave amplitude C = η/d and

    Λ_H / Λ_R = (T − d) / a = 3 + r
    C_H / C_R = 1
    Λ_F / Λ_R = −r² / [4(3 + 2r)]
    C_F / C_R = r / [2(3 + 2r)].

The roll threshold derived directly from Eq. 59 is a(η/d)².
The threshold in Eq. 62 is written as (η/d)², which coincides
when a = 1. We use the self-consistent Eq. 59 normalization throughout.
The bound assumes a common linear gain scale, the same amplitude
convention for all three waves and a cubic truncation. It has no
force as a bound for the full nonlinear field.

## Do the curves have the predicted shapes?

The [comparison](../reports/bressloff-figure38.json) measures horizontal
displacement at twelve common normalized amplitudes from 0.10 to 0.65
in steps of 0.05. Each curve has equal weight. The lower seven heights
through 0.40 define a fit region, the upper five a check region. Values
below are root mean square horizontal errors on the upper five heights
in units of the onset-to-roll interval. They compare geometry within one
illustration, with no independent experimental observations.

| Calculation | Fixed cubic | Cubic with fitted axis scales | Fixed full field |
|---|---:|---:|---:|
| Scalar limit, r = 1 | 0.631 | 0.132 | — |
| Scalar with logistic feedback | 0.633 | 0.132 | 0.598 |
| Orientation model using its secondary roll crossing | 0.423 | 0.116 | 0.423 |

The scalar limit fixes both axes by the predicted R. For each numerical
model we normalize both its full and cubic results by the full-field
roll crossing. To test sensitivity to axis choices we also fit positive
p and t jointly to the three lower curve segments. For normalized
amplitude c the trial gains are p c² for rolls and
p(3 + 2r)c² ∓ t c for zero and π phases. No branch receives a separate
scale or origin. Allowing r to vary as well gives r ≈ −0.204 from
these lower segments. Requiring r ≥ 0 puts the least-squares solution
at zero, where no finite roll stabilization is possible. A visually
similar shape after rescaling can therefore miss the stability exchange.

The measurement uses the underlying vector strokes, including the
paths of dashed lines. Increasing interpolation from 1,024 to 4,096
subdivisions per segment changes normalized gain by less than
4.1 × 10⁻⁷. The two editions differ by less than 2.5 × 10⁻⁵ across
the marker ratios and common curve samples. They share the artwork,
so agreement is a check on measurement consistency only.

## Which transitions occur in the numerical fields?

We use the [shifted logistic model](BRESSLOFF_EXCHANGE.md) with
bias 0.01 and one periodic cell with 120° reciprocal basis. The
scalar control keeps only the orientation average. The contoured
calculation uses the finite angular kernel. These parameter choices
are assumptions. For each curve we prescribe the critical projections
(C, 0, 0), (C, C, C) or (−C, −C, −C), the last giving a negative
triad product. We solve the remaining stationary equation and gain
together, then check the full equation. The subcritical turning point
comes from minimizing gain on the zero-phase branch near its cubic fold.

We recomputed 36 stationary samples per model on each of two grids.
The scalar calculation uses 17 then 25 sites per side. The orientation
model uses 17 sites and 24 orientations, then 19 and 48. All 144
maximum equation residuals are below 2 × 10⁻¹³. The largest change
in normalized gain under refinement is below 2.1 × 10⁻⁹. Solving
at the previously measured crossing amplitudes recovers the gains
to within 8 × 10⁻¹¹ relative error. The stability labels themselves
come from the earlier [roll](BRESSLOFF_EXCHANGE.md) and
[hexagon spectra](BRESSLOFF_HEXAGON.md).

* In the scalar control the roll gains stability at excess 0.00037938.
  The hexagon loses stability at 0.00223296. The two events occur in
  the proposed sequence, with a much larger separation than drawn.
* In the orientation model d/a ≈ −0.0190. At excess 0.00024913 the
  second transverse roll rate crosses zero while the leading rate
  remains **positive**, about 1.67 × 10⁻⁵. The hexagon loses stability
  at 0.00070972. Their horizontal ratio of 2.849 compares a different
  pair of events. It cannot count as a successful exchange. The
  [continuation](BRESSLOFF_CONTINUATION.md) also finds opposite triad
  signs near the two junctions.

## What does the corrected 10% solution resemble?

The published figure has no corresponding field image. We instead
compare the full orientation field to the ideal critical modes named
in the diagram and to a two-wave control. We independently verify
stationarity of the [corrected fields](BRESSLOFF_BANDWIDTH.md), then
project on the three critical Fourier pairs with unit RMS angular
profiles. The positive triad product permits translation to align
all three phases. For each template we choose its best amplitude and,
for rolls or two waves, the best subset of the three directions.

| Modes per axis | Small wave / mean larger wave | Best roll error | Equal hexagon error | Two equal waves error | Three free amplitudes error |
|---:|---:|---:|---:|---:|---:|
| 99 | 1.723% | 74.09% | 62.30% | 31.28% | 31.26% |
| 135 | 1.729% | 74.09% | 62.30% | 31.28% | 31.26% |
| 171 | 1.731% | 74.09% | 62.30% | 31.28% | 31.26% |

Errors are relative L² norms over space and orientation, including
everything outside the critical modes. At 171 modes the three critical
amplitudes are 0.003651, 0.210891 and 0.210892, accounting together
for 90.227% of squared field norm. The two dominant coefficients
are almost equal. The third is small and resolved. This structure is
consistent with an unequal triad. It does not establish an exact
two-wave solution, a connection to the line labelled RA or a particular
location on the printed horizontal axis. [Stability of this field](BRESSLOFF_LONGWAVE.md)
is a separate result.

## Reproduce

The [script](../tools/bressloff_figure38.py) reads the archived aggregate
report for the plot. The tests use synthetic curves and public data.

```powershell
python tools/bressloff_figure38.py --plot replay/Figure38-comparison.png
python -m unittest discover -s tools -p "test_bressloff_figure38.py"
```

Recomputing the source comparison requires authorized copies of the
published vector PDF and the author manuscript plus the corrected fields
from Figure38-bandwidth-fields.zip. A directory containing the same
arrays works too. Use NumPy, SciPy and PyMuPDF. The plot needs Matplotlib.
Other PDF editions, including scans, can require a different measurement
method. Compare aggregate values across numerical libraries.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_figure38.py --published published.pdf --manuscript author.pdf --states Figure38-bandwidth-fields.zip --out replay/figure38.json
Get-FileHash replay/figure38.json, reports/bressloff-figure38.json
```
