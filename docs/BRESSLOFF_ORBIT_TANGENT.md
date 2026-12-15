# Does the aligned distance turn around?

Yes, locally in the sampled M48 calculations. The distance between the
positive and switched branches is decreasing at 1.032% above onset
and increasing by 1.034%. Derivatives below are per unit fractional
gain excess, using centered differences of step 0.000005.

| Grid | 1.030% | 1.032% | 1.034% |
|---|---:|---:|---:|
| N31 | −0.009949 | −0.001016 | +0.007846 |
| N37 | −0.009949 | −0.001016 | +0.007846 |
| N45 | −0.009949 | −0.001016 | +0.007846 |

The [calculation](../reports/bressloff-orbit-tangent.json) differentiates
both full norms, the transformed correlation at each optimizing translation
and the positive RMS denominator. The 12 lattice symmetries can produce ties.
For alignments within 1e-10 of the best distance, derivative ranges were
below 1e-8. Direct centered differences of optimized distances agree in sign.
The N37 and N45 calculations restarted from interpolated N31 seeds. At the
three centers their optimized distances differ by less than 5e-12 from the
[adaptive upper estimates](BRESSLOFF_ORBIT_BOUNDS.md).

The N31 calculation also used step 0.00001. Linear interpolation of its
two outer slopes suggested 1.032236615% above onset. Evaluating N45 near
that proposal gave a distance of 0.42816650555 and a **positive** slope
of 3.59e-5. Direct differencing gave 3.56e-5. The N45 evaluation used
fractional gain rounded to 12 decimal places. The proposal therefore
lands slightly beyond the apparent turn. The measurements give evidence
for a shallow local minimum with a substantial gap between solutions.
They leave uniqueness, continuous gain coverage and other connections open.

Run the following commands in order after the [branch computation](BRESSLOFF_BRANCH_MINIMUM.md).
The two follow-ups extend the same output file. Use the checked-in
branch and orbit reports and matching stored fields.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$options = @('--positive-dir','Figure38-117/positive_match',
             '--positive-report','reports/bressloff-positive-match.json',
             '--out-dir','Figure38-118/orbit_tangent',
             '--out','Figure38-118/orbit_tangent/result.json',
             '--pause-marker','Figure38-118/pause')
python tools/bressloff_orbit_tangent.py @options
python tools/bressloff_orbit_tangent.py @options --refinement-only
python tools/bressloff_orbit_tangent.py @options --root-only
python -m unittest tools/test_bressloff_orbit_tangent.py
```
