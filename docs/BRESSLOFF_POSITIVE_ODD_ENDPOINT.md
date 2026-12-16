# Figure 38 · Increasing the positive arm to 81 sites

We padded the Fourier coefficients of the [63-site field](BRESSLOFF_POSITIVE_ODD_REFINED.md)
at 9% above onset to 81 sites and corrected the field at the same
gain. The amplitudes remained positive with X > Y. After removing
translations, the two tracked odd modes still decayed.

| Mode by identity | N63 rate | N81 rate | Difference relative to N81 |
|---|---:|---:|---:|
| First | −0.00676101 | −0.00666657 | 1.417% |
| Second | −0.00442440 | −0.00437045 | 1.235% |

The exchange signs agree. To check the identity assignment we
also required both rates to be within 2% of their N63 values.
This check passed. The differences exceed the separate 0.1%
benchmark for numerical convergence.

At 9.5% the 3N stationary residual was 3.04 × 10⁻¹⁴. The 5N
residual reached 1.11 × 10⁻¹², above the 10⁻¹² tolerance.
The [report](../reports/bressloff-positive-odd-endpoint.json)
records this failed check without assigning rates at 9.5%.
We stopped before 10%. The result leaves the branch connection
open.

## Reproduction

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_positive_odd_endpoint.py --project-root . --study-root . --work-dir Figure38-123/positive_odd_endpoint --out reports/bressloff-positive-odd-endpoint.json --pause-marker Figure38-122/PAUSE --pause-marker Figure38-123/PAUSE
```
