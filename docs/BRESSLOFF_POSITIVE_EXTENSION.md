# Figure 38 · Positive path beyond the zero-phase hexagon

This note records a bounded endpoint check for the positive stationary
unequal path with `X/Y > 1.2`. Existing connection and beyond reports already
covered the path through ratio 1.2 and higher-gain samples, but did not record
the requested paired 3N/5N residuals, translation-quotiented odd rates, or
complex-amplitude alignment at a beyond-hexagon endpoint. This study therefore
rebuilds the near-19 anchors with `bressloff_connection.near`, follows only the
positive product path at prescribed ratios 1.20, 1.25, 1.35, 1.50, and 1.80,
then prescribes increasing X in small steps from 0.035 through 0.10. Any
interior ratio turn is midpoint-refined, and the first/last higher-X points,
both turn neighbors, and the refined midpoint are checked independently at
N=25.

The JSON report stores gain excess, real magnitudes, genuine complex Fourier
amplitudes, product magnitude and phase, secant tangent, 3N and 5N residuals,
and the two odd rates after the existing translation quotient. It does not
solve the roll-side family or any switched-phase branch. A converged endpoint
classifies the sampled path only; it is not evidence of a global connection,
fold, roll, or continuum limit without a separate endpoint bracket.

## Reproduction

From the repository root, with the numerical dependencies installed:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_positive_extension.py --out reports/bressloff-positive-extension.json
python -m unittest tools/test_bressloff_positive_extension.py
```

The script uses one temporary directory and only tracked project reports and
generated solver code as inputs. `calibration_claim_allowed` is false.

## Evidence and limits

Interpret the endpoint from the report fields, not from the ratio alone:
nonzero complex amplitudes and product phase test whether the positive
translation-invariant product persists; the odd rates are quotient diagnostics;
the 5N residual is an independent oversampling check. A failed Newton step is
inconclusive. A ratio extremum is not a gain fold: compare the gain excess and
its secant tangent on both sides. If the refined ratio turn is genuine, the next
discriminating check is a shorter pseudo-arclength bracket at N=25 followed by
an N=31 endpoint check; no roll-side solve is required for that test.

## First-pass result

The X-prescribed path is continuous at all ten requested points. The ratio
increases from 1.860800 at X=0.035 to 1.968744 at X=0.060; midpoint refinement
at X=0.0625 gives 1.969379, then the ratio decreases to 1.940318 at X=0.10.
The gain excess nevertheless increases monotonically from 0.00272594 to
0.0192105, so the observed event is a ratio extremum, not a gain fold.

The translation-quotiented leading odd rate remains negative, from
−2.21×10⁻⁴ at X=0.035 to −5.05×10⁻³ at X=0.10. The second reported odd rate
also remains negative. The three complex wave magnitudes remain nonzero and
the product remains positive; at the refined turn its magnitude is
6.29×10⁻⁵. The N25 bracket checks at X=0.035, 0.055, 0.0625, 0.070, and 0.10 retain
negative odd rates and 5N residuals below 4×10⁻¹⁶. The reported alignment
error is the relative L2 difference of the retained three-wave magnitudes
after phase alignment, not a full-field distance; it ranges from
4.3×10⁻¹² to 2.0×10⁻⁶. The midpoint and neighbors bracket the observed
ratio turn, but do not establish an exact maximum.

The next discriminating step is to repeat this refined-turn bracket at N=31,
including X=0.0625 and both neighbors, then use a shorter pseudo-arclength
bracket before making any extremum claim.
