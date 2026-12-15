# Low-gain positive-match branch minimum

This bounded study independently corrects the verified N31 positive and
switched fields from the 1.17 positive-match report at N37 and N45, M48. It
uses the lower midpoint gain, the alpha-6/alpha-8 arithmetic quarter gain,
and the upper midpoint gain as two flanks and a central sample. Each pair is
checked with complex product phase, nonzero amplitudes, unequal ratio, phase
continuity, and independent 3N/5N residuals. `orbit_distance` uses the
positive field as reference, the existing D6 convention, and a 1024 grid.

The N37 samples are fit by a local quadratic only to propose a follow-up
gain. The report distinguishes that proposal and the sampled minimum from a
continuous or global minimum. N45 fields for all three rows are retained
with SHA-256 descriptors for independent reuse. No branch connection follows.

Five additional gains test the quadratic proposal, the original alpha-8 gain,
and three closer values. Each N37 and N45 solve restarts directly from
the same hash-checked N31 pair for that row. The [eight comparisons](../reports/bressloff-branch-minimum.json)
include both field norms. Across all 32 fields the largest independent 5N
residual was below 1.3e-14. See the [adaptive translation intervals](BRESSLOFF_ORBIT_BOUNDS.md)
for the ordering of the close samples.

From the repository root, extract the 1.17 positive-match fields into
`Figure38-117/positive_match`. Use a fresh output directory and run both
commands in order. The second extends the three-row file with five rows.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$options = @('--prior-report','reports/bressloff-positive-match.json',
             '--positive-dir','Figure38-117/positive_match',
             '--out-dir','Figure38-118/branch_minimum',
             '--out','replay/branch-minimum.json',
             '--status','Figure38-118/branch_minimum/status.txt')
python tools/bressloff_branch_minimum.py @options
python tools/bressloff_branch_minimum.py @options --refinement-only
python -m unittest tools/test_bressloff_branch_minimum.py
```
