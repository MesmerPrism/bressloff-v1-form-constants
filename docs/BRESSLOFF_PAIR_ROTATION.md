# Figure 38 pair rotation (1.19)

This is a bounded N45, M48 diagnostic of the rank-5/rank-6 exchange reported
by `reports/bressloff-branch-crossing.json`. It starts from the verified
`Figure38-119/branch_crossing/midpoint-switched.npy` at gain
`0.16593051289743665`. The midpoint 5N spectrum was recomputed and its eight
stored rates matched to absolute tolerance `2e-8`.

Each forward state was fixed-gain corrected from the preceding state on 5N,
accepted with 5N corrector and independent 7N residuals below `1.5e-12`, and
then analyzed with one deterministic 5N eigensolve. The report stores hashes,
relative field names, rates, residuals, incremental absolute Euclidean
cosines, midpoint-relative cosines, and principal angles for the rank-5/6
two-dimensional span.

| excess | gain | rank-5 rate | rank-6 rate | absolute gap | midpoint span angles (rad) |
|---:|---:|---:|---:|---:|---:|
| 0.0007 | 0.166630512897437 | -0.001307695932 | -0.001329644246 | 0.000021948314 | 0.00307801, 0.00598811 |
| 0.0014 | 0.167330512897437 | -0.001306224128 | -0.001332448321 | 0.000026224192 | 0.00615072, 0.01196096 |
| 0.0028 | 0.168730512897437 | -0.001300037451 | -0.001341328720 | 0.000041291269 | 0.01228024, 0.02385869 |
| 0.0050 | 0.170930512897437 | -0.001288225821 | -0.001357465064 | 0.000069239242 | 0.02186918, 0.04241697 |

The midpoint-relative rank-5/6 cosine matrices are in the JSON report. Their
diagonal magnitudes decrease from approximately `(0.9718, 0.9719)` at excess
0.0007 to `(0.7325, 0.7316)` at excess 0.0050, while off-diagonal terms grow.
That combination is evidence of rapid eigendirection rotation in the sampled
window. Both rates remain below −0.001. The ranking sorts by rate at each gain, so the ranks by themselves cannot resolve a crossing. The [measured gaps](../reports/bressloff-pair-rotation.json) exclude a coincidence at the sampled gains. Their behavior between samples remains open.

Reproduce from the archived midpoint with one CPU thread.

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_pair_rotation.py `
  --midpoint Figure38-119/branch_crossing/midpoint-switched.npy `
  --branch-report reports/bressloff-branch-crossing.json `
  --out replay/pair-rotation.json `
  --work-dir replay/pair_rotation `
  --status replay/pair_rotation/status.txt `
  --pause-marker Figure38-119/PAUSE
```

The source report hash uses LF line endings. Archive checks use the original array bytes.
