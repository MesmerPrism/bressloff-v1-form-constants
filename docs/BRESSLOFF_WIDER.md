# Figure 38 · Testing the same disturbance with more spatial modes

The [earlier comparison](BRESSLOFF_JOINT.md) missed the 0.1% growth-rate
tolerance between 207 and 225 modes per spatial direction. Here we retain
the same increment of 18 modes and also measure changes over 36 modes.
All three new stationary solutions start independently from the corrected
225-mode field. The [report](../reports/bressloff-wider.json) records
the actual fields' hashes, numerical settings and comparison intervals.

**The weak modulation continues to decay.** All three new 18-mode steps
meet the 0.1% rate tolerance. All three 36-mode steps exceed it. The
longer comparison measures accumulated drift even when individual
steps pass. No estimated error to infinite resolution follows from these
differences.

| Modes per axis | Aperture nodes | Rate × 10⁷ | Independent probe residual |
|---:|---:|---:|---:|
| 207 | 1930 | -3.89238482 | 9.89e-12 |
| 225 | 2101 | -3.88806897 | 1.08e-11 |
| 243 | 2273 | -3.88469865 | 1.31e-11 |
| 261 | 2445 | -3.88159958 | 3.9e-12 |
| 279 | 2617 | -3.87908332 | 3.08e-12 |

| Coarse → fine | Relative field change | Relative rate change | Conditional rate interval | 0.1% rate test |
|---|---:|---:|---:|---|
| 207 → 243 | 0.03478% | 0.19786% | 0.19052–0.20520% | above |
| 225 → 243 | 0.01899% | 0.08676% | 0.07912–0.09440% | below |
| 225 → 261 | 0.02909% | 0.16667% | 0.16201–0.17133% | above |
| 243 → 261 | 0.01597% | 0.07984% | 0.07447–0.08521% | below |
| 243 → 279 | 0.02469% | 0.14476% | 0.13967–0.14985% | above |
| 261 → 279 | 0.01368% | 0.06487% | 0.06277–0.06697% | below |

The interval endpoints are rounded outwards in percent. The denominator
is the magnitude of the finer-grid rate. The [residual calculation](BRESSLOFF_SPATIAL_RATES.md)
bounds changes between nearby eigenvalues given the measured slopes and
eigenpair defects. It cannot certify that no larger eigenvalue was missed,
or include all field, quadrature or rounding errors. The full-field
criterion is 0.1%. Weak wave and projection criteria are 1% each.
Every reported pair meets the three field criteria.

## Method and scope

The test holds gain 10% above onset, bias at 0.01, the finite even
orientation kernel, 48 preferred orientations and the 120° cell fixed.
The critical wave number is 1.0036017574. The Bloch vector has magnitude
1/128 of this wave number and angle 26.44665676°. The aperture half-width
is 60°. We evaluate the response on a 3N by 3N grid. All three fields
required three Newton corrections. The final stationary residuals were
below 5 × 10⁻¹⁴. These residuals concern the retained equations.

The [solver](../tools/bressloff_wider.py) uses the [same quadrature budget](BRESSLOFF_CONTINUUM.md)
as the preceding study. It locates the angular windows within which
the absolute projection on a ray is at most 10. Normalized positive
weights bound the additional discarded tail by 0.2 exp(−50). Regression
tests compare this windowed sum to a dense sum at signed and shifted
frequencies. A separate [real-space nonlinear check](../tools/bressloff_sector_probe.py)
takes 128 extra nodes with a different projection implementation, three
phase pairs and Richardson elimination of the leading difference error.

These are measurements at one longer period and direction. The
[all-direction analysis](BRESSLOFF_CLOSURE.md) retains its original
99-mode assumptions. The current runs leave angular refinement,
spectral coverage at larger cutoffs and continuum stability open.

## Reproduction

Use single-threaded BLAS. Extract Figure38-joint-fields.zip into
`replay/joint`. Recompute the three stationary fields and their rates
with the first command. To use the saved results instead, extract
Figure38-wider-fields.zip into `replay/wider` and run the second command.
Both use the same hash-checked input. The source archive omits the arrays.

```powershell
python tools/bressloff_wider.py --states replay/joint --work replay/wider --out replay/new.json
python tools/bressloff_wider.py --states replay/joint --work replay/wider --group assemble --out replay/check.json
python -m unittest discover -s tools -p test_bressloff_wider.py
```

To run one case, use `--n 243`, `--n 261` or `--n 279` and omit
`--out`. The `--group field` and `--group rate` options separate
the solves. Budget several GB per active case. Numerical library changes
can change the last digits and hashes of recomputed arrays.
