# A second decay mode at 96 orientations

At the same oblique shift as the [tight solves](BRESSLOFF_ANGULAR_POLISH.md),
we projected out the saved 1.15 vector in the positive response-slope
metric and restarted ARPACK from a projected translation combination.
Each accepted result was checked against the original unprojected
operator and independently in physical space. D in this report denotes
the retained slope metric, called S in the Schur studies.

| Report | Rate | Unprojected Euclidean residual | Slope-metric residual |
|---|---:|---:|---:|
| [243](../reports/bressloff-angular-neighbor.json) | −2.133990 × 10⁻⁶ | 2.64 × 10⁻⁸ | 2.51 × 10⁻⁸ |
| [279](../reports/bressloff-angular-neighbor-fine.json) | −2.130046 × 10⁻⁶ | 2.84 × 10⁻⁸ | 2.71 × 10⁻⁸ |

For each finite, sampled operator, self-adjointness in that metric places
an eigenvalue within the metric residual of each rate. These intervals
are disjoint from the polished intervals around −3.88 × 10⁻⁷. The two
observations are distinct, but other eigenvalues might lie between them
or closer to zero. The two neighboring estimates have too much uncertainty
for a 0.1% spatial convergence test.

```powershell
foreach ($n in 243,279) {
  python tools/bressloff_angular_neighbor.py --input Figure38-115/m96-$n.npy --saved Figure38-115/krylov-$n.npy --out replay/neighbor-$n.npy --report replay/neighbor-$n.json --max-seconds 1500
}
```
