# Figure 38 · How the two odd decay rates change with spatial resolution

We follow the positive `X > Y` stationary arm at
9%, 9.5%, and 10% above onset on an 81-site retained grid with 48 orientations.
It starts from the verified +9% N81 positive-odd-endpoint field and applies the
1.23 fivefold response-quadrature correction. Each accepted state has 5N
stationary and independent controls, 7N independent checks, phase and
inversion-even controls, translation pinning, projected quotient residuals, and
exchange-sign checks.

At 9%, we identify the two modes by matching the [earlier endpoint](BRESSLOFF_POSITIVE_ODD_ENDPOINT.md)
on the 81-site grid. Each mode must keep its exchange sign and differ
by less than 1% in rate. At later gains we require a one-to-one match
with overlaps of at least 0.9. We compare these modes with their
[63-site counterparts](BRESSLOFF_POSITIVE_ODD_QUADRATURE.md) at the same gains.

Both rates remain negative at all three gains. Every change exceeds 0.1%
of the corresponding rate magnitude on the finer grid.

| Gain above onset | First matched mode | Second matched mode |
|---:|---:|---:|
| 9% | 1.417% | 1.235% |
| 9.5% | 1.928% | 1.698% |
| 10% | 2.479% | 2.192% |

All three records pass the 5N stationary and independent residual checks and
the 7N independent checks under the existing `1e-12` residual acceptance
limit. Exchange signs match the N63 evidence at every gain, and the N81
continuation overlaps are above 0.9 after the endpoint anchor.

## Reproduction

From the package root, the complete reproduction CLI generates raw N81 arrays
and checkpoints before assembling the report.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_positive_odd_bandwidth.py --study-root . --project-root . --work-dir Figure38-124/positive_odd_bandwidth --out reports/bressloff-positive-odd-bandwidth.json --pause-marker Figure38-123/PAUSE --pause-marker Figure38-124/PAUSE
```

The saved `checkpoint-01.json` through `checkpoint-03.json` and N81 arrays can
instead be replayed without solving.

```powershell
python tools/bressloff_positive_odd_bandwidth.py --study-root . --project-root . --from-checkpoints --work-dir Figure38-124/positive_odd_bandwidth --out reports/bressloff-positive-odd-bandwidth.json --pause-marker Figure38-123/PAUSE --pause-marker Figure38-124/PAUSE
```

The regression tests run independently of the full solve.

```powershell
python -m unittest tools/test_bressloff_positive_odd_bandwidth.py
```

These comparisons concern two odd modes on finite grids. The same fields have
a [growing inversion-even mode](BRESSLOFF_EVEN_BANDWIDTH.md).
