# Figure 38 · Tracking a growing shape perturbation from 1.72% to 9%

We followed the fastest growing inversion-even mode on the positive
X > Y arm at ten sampled states. It grows throughout the samples.
Its rate reaches a broad maximum around 5% to 6% and decreases
toward 9%. These samples fill the gap between the
[low-gain study](BRESSLOFF_POSITIVE_EVEN.md) and the
[high-gain measurements](BRESSLOFF_POSITIVE_EVEN_HIGH.md).

| grid | excess gain | leading rate | 5N observed rate |
|---|---:|---:|---:|
| N45 | 1.7199456% | +0.00265821 | +0.00265821 |
| N45 | 2% | +0.00287641 | +0.00287641 |
| N45 | 3% | +0.00334607 | +0.00334607 |
| N45 | 4% | +0.00354701 | +0.00354701 |
| N45 | 5% | +0.00361746 | +0.00361746 |
| N45 | 6% | +0.00361846 | +0.00361846 |
| N63 | 6% | +0.00361730 | +0.00361730 |
| N63 | 7% | +0.00357673 | +0.00357673 |
| N63 | 8% | +0.00351423 | +0.00351423 |
| N63 | 9% | +0.00344458 | +0.00344458 |

At 6%, centered Fourier transfer from N45 to N63 differs from the saved N63
field by relative norm 6.65035e-4. This is a resolution comparison only. At
9%, the bridge leading 5N rate differs from the installed positive-even-high
quadrature control by -2.44717e-14.

## Measured mode overlaps

We matched normalized physical vectors by maximizing the sum of
absolute overlaps across the two assignments. At 6% we interpolated
the 45-site vectors onto 63 sites before comparing them. At 9% we
compared the original 3N field and modes against the separately
corrected 5N field and modes.

| comparison | leading overlap | leading assignment margin |
|---|---:|---:|
| adjacent N45 samples | 0.996979396115161 | 0.9914502392415566 |
| adjacent N63 samples | 0.998282222363620 | 0.991811000810016 |
| N45 → N63 at 6% Fourier transfer | 0.999945122553103 | 0.997863664599167 |
| N63 3N to independent 5N at 9% | 1.00000 | 0.99556 |

In this two-mode calculation only the leading mode can be followed across all samples. For
the second mode the assigned overlap between 2% and 3% is below
10⁻⁶. Its rank gives little information about its identity there.
The [full report](../reports/bressloff-positive-even-bridge.json)
retains the two-by-two overlaps, including the weak match.
The [four-mode calculation](BRESSLOFF_EVEN_LOW_CLUSTER.md) matches
the second mode at 2% to the third at 3% with overlap 0.97905.

The leading mode approximately reverses sign when the two similar
waves exchange places. Its positive rate and high overlap agree
across the matched grids. This leaves the behavior between samples
and a global connection to the roll family open.

## Reproduction

The first field's filename rounds the excess gain to 0.017199.
We use the full value 0.017199455747998037 recorded in the
[original numerical report](../reports/bressloff-positive-odd-extension.json).
The stationary tolerance is 10⁻¹² on both response grids. The mode
residual tolerance is 10⁻¹⁰. The leading mode must have an overlap
of at least 0.9 and a positive assignment margin.

Run from the package root with the generated Figure38-123 data
directory alongside tools and reports.

```powershell
python tools/bressloff_positive_even_bridge.py --study-root . --project-tools tools --work-dir scratch --status scratch/status.txt --out reports/bressloff-positive-even-bridge.json --pause-marker Figure38-123/PAUSE --pause-marker Figure38-124/PAUSE
```
