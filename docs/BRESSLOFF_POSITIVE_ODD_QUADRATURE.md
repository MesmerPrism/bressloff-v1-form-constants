# Figure 38 · Resampling the nonlinear response on the positive arm

At 10% above onset the [63-site calculation](BRESSLOFF_POSITIVE_ODD_REFINED.md)
failed the stationary residual check when the response was sampled
more densely. We kept the same spatial Fourier cutoff, 48 orientations
and positive X > Y arm. We changed the response grid in the Newton
solve from three to five times the retained width and checked the
result on a sevenfold grid.

| Gain above onset | 3N residual | 5N residual | 7N residual | First odd rate | Second odd rate |
|---|---:|---:|---:|---:|---:|
| 9% | 7.79 × 10⁻¹³ | 5.21 × 10⁻¹⁵ | 5.21 × 10⁻¹⁵ | −0.00676101 | −0.00442440 |
| 9.5% | 2.62 × 10⁻¹² | 4.45 × 10⁻¹⁵ | 4.40 × 10⁻¹⁵ | −0.00650789 | −0.00423936 |
| 10% | 7.66 × 10⁻¹² | 5.02 × 10⁻¹⁵ | 5.00 × 10⁻¹⁵ | −0.00627146 | −0.00406997 |

The 10% solution meets the 10⁻¹² tolerance on both finer response
grids. Sampling the same solution at 3N reproduces the discrepancy.
This identifies insufficient response sampling as a cause of the
earlier rejection at fixed bandwidth. The effect of further spatial
refinement remains a separate question.

## Which modes were followed?

We removed both translation directions and matched the two
inversion-odd modes to their identities at 9% using rates and
exchange signs. The rate discrepancies at the anchor were below
2.08 × 10⁻¹². Matched overlaps at the next two gains exceeded
0.999. The largest projected eigenmode residual at 7N was below
4.47 × 10⁻¹³. Both modes decay at all three gains. This leaves
other modes and the connection to the switched family open.

## Reproduction

The [report](../reports/bressloff-positive-odd-quadrature.json)
includes all three stationary controls and the overlap matrices.
From the package root with the generated 9% seed in place, run

```powershell
python tools/bressloff_positive_odd_quadrature.py --study-root . --work-dir Figure38-123/positive_odd_quadrature --out reports/bressloff-positive-odd-quadrature.json --pause-marker Figure38-122/PAUSE --pause-marker Figure38-123/PAUSE
```

Append `--from-checkpoints` to recheck the three saved fields
and assemble the rank-ordered checkpoint data without solving again.
