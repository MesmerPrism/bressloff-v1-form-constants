# Figure 38 · A growing shape mode survives spatial refinement

The leading inversion-even mode grows at all three sampled gains on
both the 63-site and 81-site grids. The comparison uses 48 orientations,
a response grid five times the retained width and an independent check
at seven times that width. The stationary field is the same one used
for the [odd modes](BRESSLOFF_POSITIVE_ODD_BANDWIDTH.md) at each gain.

| Gain above onset | Leading rate at 63 | Leading rate at 81 | Relative change |
|---|---:|---:|---:|
| 9% | +0.00344458 | +0.00343148 | 0.382% |
| 9.5% | +0.00341065 | +0.00339283 | 0.525% |
| 10% | +0.00337861 | +0.00335588 | 0.677% |

Each difference exceeds the 0.1% threshold when divided by the
magnitude of the finer-grid rate. The positive sign persists, but
the precise growth rate remains sensitive to spatial resolution.

## How we matched the modes

We compared the four leading modes by the absolute overlap of
their normalized vectors on the Fourier frequencies shared by
both grids. We chose the one-to-one assignment with the highest
sum of overlaps. At 9% the second and third modes change rank
between grids. At 9.5% and 10% all four match in rank order.
The [earlier study](BRESSLOFF_EVEN_CLUSTER.md) found a change
of order between 9% and 9.5% on the 63-site grid. We see no
such change between the same samples at 81 sites. Neither
measurement locates an exact crossing.

All six fields pass the 10⁻¹² stationary residual threshold. The
full retained 5N and independent 7N mode residuals are below 10⁻¹⁰.
The [report](../reports/bressloff-even-bandwidth.json) includes
the full overlap matrices, signs under approximate wave exchange
and principal angles for the pair of decaying modes.

## Reproduction

Run from the package root with the generated Figure38-123 and
Figure38-124 data directories in place.

```powershell
python tools/bressloff_even_bandwidth.py --study-root . --project-tools tools --work-dir Figure38-124/even_bandwidth --status Figure38-124/even_bandwidth/status.txt --out reports/bressloff-even-bandwidth.json --pause-marker Figure38-123/PAUSE --pause-marker Figure38-124/PAUSE
```
