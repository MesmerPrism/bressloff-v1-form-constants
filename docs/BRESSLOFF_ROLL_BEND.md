# Figure 38 · Which way does the branch leave the roll?

We followed a family of stationary solutions with three real wave
amplitudes near the [paired roll crossing](BRESSLOFF_CONNECTION.md).
At the crossing, the distinct amplitude is X₀ ≈ −0.012830417434
and the other two amplitudes vanish. The excess gain is 0.000249125107,
or about 0.0249% above onset. We write Y for the mean of the other
two amplitudes.

**The three-wave solutions we found bend toward more negative X.**
Moving from the roll toward X = 0 would require a change of direction
along this real branch or a different path.

## Holding Y fixed

We solved the full stationary equation at Y = 0.0002 and four successive
halvings of Y. Each solve began from the stationary roll with a small
three-wave perturbation. We fit X − X₀ to a constant plus a multiple
of Y², using only accepted states.

| Sites per axis | Fitted slope | Intercept | Largest fit error |
|---:|---:|---:|---:|
| 19 | −90.58441 | 9.37 × 10⁻¹² | 1.91 × 10⁻¹¹ |
| 25 | −90.58466 | 2.16 × 10⁻¹¹ | 2.08 × 10⁻¹¹ |

Restricting the fit to the three smallest Y values gives slopes of
−90.576 and −90.582. The fit depends more on the sample range than
on the difference between the two full-grid estimates. A fitted
slope over this range does not determine the exact limiting derivative.

## Holding X fixed

At both resolutions we took five steps toward X₀, starting at
X − X₀ = −0.000002 and halving the distance each time. All five
solutions retained both small waves. At the final step Y was about
0.00003717. The largest relative change in Y across grids was
0.000874%, using the 25-site result as denominator.

Two probes just across the crossing, at X − X₀ = +0.0000005 and
+0.000001, converged close to a roll. The two small amplitudes
were each below 5 × 10⁻⁹. We excluded all four results from the
three-wave family using the 10⁻⁵ amplitude threshold. The probes
tested small offsets around a negative X₀. They never reached X = 0.

## Scope and reproduction

The calculation uses 48 orientations and one periodic cell. It
preserves inversion symmetry, so it leaves open a connection through
the [complex phase branch](BRESSLOFF_ODD_SWITCH.md), a later turn,
or another spatial period. No stability inference follows from the
stationary corrections.

The [report](../reports/bressloff-roll-bend.json) gives the signed
amplitudes, norms, gauge and overlap checks. Fivefold sampling of
the nonlinear response was used in the solve. The largest independent
sevenfold residual among the 24 probes was below 5 × 10⁻¹⁵.

```powershell
python tools/bressloff_roll_bend.py --repo-tools tools `
  --out reports/bressloff-roll-bend.json --grids 19 25 `
  --pause Figure38-123/PAUSE --pause Figure38-124/PAUSE --pause Figure38-125/PAUSE
```
