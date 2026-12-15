# Figure 38 · A different pair meets at the turn on 99 sites

**Sampling update, 13 December 2026.** The turn below belongs to the
original 99-site equations. [With denser response sampling](BRESSLOFF_OVERSAMPLE.md)
both matched fields correct to the same pattern and we can continue
below this gain. Other local turns remain possible.

**The restart connects to the corrected reflection on the shifted 99 × 99
grid.** Gain falls from 10% above onset to about **9.9239%**, then rises
to 10% again. At that end the first-wave ratio is 0.016912. The field
transferred from the original return solution has ratio 0.016983 and
lies on a different local segment.

This changes the interpretation of the earlier result. On [81 and 85
sites](BRESSLOFF_ARC.md) the restart and return were connected by a turn.
All three earlier starting fields yielded [solutions on finer grids](BRESSLOFF_ARC_REFINEMENT.md).
That observation alone did not settle their connections. The [reflection
test](BRESSLOFF_ARC_MIRROR.md) supplied the other endpoint on 99 sites.

## Two ways around the same turn

We used the full 99 × 99 × 48 field on the same periodic cell, with the
finite angular kernel and logistic bias 0.01. All three starting fields
share the shifted sampling position. The model comes from our implementation
of [Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).
The curves here are numerical results for this discretization.

We repeated the [pseudo-arclength calculation](../tools/bressloff_arc.py)
independently from the restart and the corrected reflection. Each path
started toward decreasing gain. Both crossed a minimum.

| Path from 10% | Smallest sampled excess | Gain derivative before | Gain derivative after |
|---|---:|---:|---:|
| Restart | 9.923880% | −0.02652 | +0.13129 |
| Corrected reflection | 9.923893% | −0.06342 | +0.11425 |

We used the last tangent from the restart as the normal to a plane through
its last point. Starting from the other side, we corrected the second path
onto that plane. The relative field discrepancy was 7.33 × 10⁻¹³ and
the absolute gain discrepancy was 1.24 × 10⁻¹³ or less. The tangents had
dot product −0.999999999998, consistent with arrival from opposite
directions. The ordered curve uses 20 samples. The reverse check retains
the overlap separately. These values locate a numerical turn without
estimating an exact critical gain. A longer exploratory step near the
turn exhausted the iterative linear solver. We used smaller steps and
checked the orientation of successive tangents.

## The other return field at the same gain

The field from the [original return path](BRESSLOFF_ARC.md) was transferred
to this grid separately. We followed it down to 9.903279% above onset.
Gain remained decreasing throughout those samples. We interpolated across
the gain of the first path's final sample, then corrected at exactly
that gain, 9.923955% above onset.

| At that gain | X/Y |
|---|---:|
| Just past the turn from the restart | 0.01695438 |
| From the original return | 0.01696123 |

The full fields differ by 0.0942% relative to the first row. Their
Fourier magnitudes give a lower bound of 0.0916% after any translation.
The whole first-wave vectors differ by 1.70%. The ratios nearly agree
because they retain only one angular projection of that wave.

For a signed measure of the asymmetry, form the unit vector in the
direction of u − Ru at the original return's 10% endpoint, where R is
the reflection in the [mirror study](BRESSLOFF_ARC_MIRROR.md). For
each field v we project v − Rv onto this vector and divide by the norm
of v. The sign is negative along the connected restart and reflection
samples and positive along the original return samples. This diagnostic
uses the same orientation and sampling position throughout. It helps
distinguish the plotted paths when X/Y is nearly identical.

## Limits

The [one-cell stability tests](BRESSLOFF_ARC_STABILITY.md) apply at 10%
above onset. They do not locate stability boundaries along this curve.
The calculation does not establish a global disconnection, the mechanism
of any change between grids or a continuum bifurcation. Spatial resolution
and the starting position relative to the sampled lattice have both
changed from the earlier test. Solving with oversampling of the nonlinear
response would help distinguish sensitivity to sampling from behavior
that persists in the continuum.

## Reproduce

The [generator](../tools/bressloff_arc_turn99.py) can use the extracted
Figure38-refinement.zip directory. It recomputes the corrected reflection
and checks it against its archived measurements. Omit `--states` to rebuild
the inputs from the model. The plot uses the [archived report](../reports/bressloff-arc-turn99.json).
The CSV stores excess gain and signed reflection differences as fractions.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_arc_turn99.py --states "$env:TEMP/figure38-fields" --out "$env:TEMP/bressloff-arc-turn99.json"
python -m unittest discover -s tools -p test_bressloff_arc_turn99.py
python tools/bressloff_turn99_plot.py --out "$env:TEMP/figure38"
```
