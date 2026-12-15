# Figure 38 · Reflection reveals another stationary solution

The [refinement study](BRESSLOFF_ARC_REFINEMENT.md) recovered three
fields by transferring the earlier solutions to 99 × 99 sites. A direct
transfer from 81 sites had already found a fourth. **Reflecting the
third field and correcting the equation gave a fifth distinct field.**
The same test gave an additional solution on 85 sites.

All five on 99 sites are [unstable on that sampled cell](BRESSLOFF_ARC_STABILITY.md).
No count here is exhaustive. Reflection and translation of a pattern in
a continuous model may identify solutions that the sampled equations
distinguish.

## Why test reflection?

The first two critical waves of the hexagonal basis have reciprocal
coordinates (1, 0) and (0, 1). The third has coordinates (−1, −1).
The reflection R acts on spatial and orientation indices as
(i, j, k) → (i, −i−j, −k), with indices taken modulo their respective
grid sizes. It leaves the first critical wave unchanged and exchanges
the last two. The operation reverses itself when applied twice.

To compare deviations from reflection symmetry we take the cosine of
the angle between the two full vectors u − Ru. For the restart and return
solutions this cosine is +0.900 on 85 sites and −0.796 on 99 sites. On
the latter grid their deviations point in roughly opposite directions.
This motivated the check of another orientation of the return pattern.

## What was corrected?

We used the reflected values as a predictor and solved the original
stationary equation with no reflection constraint. All parameters match
the refinement test, including the native shifted position on 99 sites.
The model uses one periodic cell, the finite angular kernel, logistic bias
0.01, 48 orientations and 10% excess gain. See the [model description](BRESSLOFF_REPRODUCTION.md)
and [Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).

| Grid | Residual before | Residual after | Relative field correction | Return X/Y | Corrected reflection X/Y |
|---:|---:|---:|---:|---:|---:|
| 85 | 8.17 × 10⁻⁵ | 6.15 × 10⁻¹⁵ | 0.0129% | 0.020174 | 0.020212 |
| 99 | 6.13 × 10⁻⁵ | 2.16 × 10⁻¹⁴ | 0.0109% | 0.016983 | 0.016912 |

The reflected values are already close, but they fail the equation
tolerance. The 99-site correction changes the magnitude spectrum by
0.0108% relative to the corrected field. Even after an arbitrary spatial
translation there is a nonzero difference between the corrected solution
and the reflection used as its predictor.

## Are the corrected fields distinct?

The table gives lower bounds on the distance to the corrected reflection
after any spatial translation. Each denominator is the norm of the
comparison field named in the column. We use the magnitudes of all spatial
Fourier coefficients in every angular channel. The direct 99-site field
uses a different sampling position. The translation bound is independent
of the choice of alignment.

| Grid | First | Restart | Return | Direct from 81 |
|---:|---:|---:|---:|---:|
| 85 | 0.858% | 0.196% | 0.298% | — |
| 99 | 0.324% | 0.131% | 0.256% | 0.407% |

The corrected reflection on 99 sites has a reflection deviation cosine of
+0.813 with the restart field. This observation motivated the
[99-site continuation](BRESSLOFF_ARC_TURN99.md), which connected
those two fields through a turn in gain.

## Reproduce

Use the [solver](../tools/bressloff_arc_mirror.py) to generate the
[summary](../reports/bressloff-arc-mirror.json). The optional input is the
directory containing the extracted Figure38-refinement.zip arrays. Omit
`--states` to rebuild from the earlier continuation. The two corrected
fields are available separately in Figure38-mirror.zip.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_arc_mirror.py --states "$env:TEMP/figure38-fields" --out "$env:TEMP/bressloff-arc-mirror.json" --save "$env:TEMP/figure38-mirrors"
python -m unittest discover -s tools -p test_bressloff_arc_mirror.py
```
