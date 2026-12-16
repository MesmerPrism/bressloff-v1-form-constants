# Figure 38 · The N45 residual limit on the positive arm

We continued the [two odd modes](BRESSLOFF_POSITIVE_ODD_EXTENSION.md)
from 6% above onset in steps of one percentage point. At 6%, the
rates and reflection signs match the previous identities in reverse
rank order. Both modes decay at the three accepted gains.

| Gain above onset | First identity | Second identity |
|---:|---:|---:|
| 6% | −0.008424 | −0.005796 |
| 7% | −0.007919 | −0.005325 |
| 8% | −0.007405 | −0.004896 |

At 8%, the maximum stationary residual was 5.10 × 10⁻¹³ or less
on both response grids. At 9%, the 3N residual was 8.85 × 10⁻¹⁴,
but the 5N residual reached 5.07 × 10⁻¹². This exceeded our
10⁻¹² tolerance. We excluded that state and stopped before 10%.
The failed check leaves the existence of the arm at 9% open on
this grid.

The [report](../reports/bressloff-positive-odd-high.json) gives
the two-by-two overlaps, translation diagnostics and residuals.
The largest projected eigenmode residual on 5N was 1.56 × 10⁻¹¹.
These tests cover two modes at N45 with 48 orientations.

## Reproduction

Run from the package root with the generated 6% field in place.

```powershell
python tools/bressloff_positive_odd_high.py --study-root . --work-dir Figure38-123/positive_odd_high --out reports/bressloff-positive-odd-high.json --pause-marker Figure38-122/PAUSE --pause-marker Figure38-123/PAUSE
```
