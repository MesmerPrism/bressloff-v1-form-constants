# Figure 38 · positive odd-onset arm

This bounded diagnostic independently corrects eight unequal positive-product
N25/M48 fields on the `X>Y` arm between the estimated symmetric-hexagon
junction (`excess≈0.0007097291`) and the alpha-4 matched control
(`gain=0.003703196929453915`). Each run hydrates fresh N19 anchors with
`bressloff_connection.near(temp, 19)`, then follows the existing
`bressloff_connection.through` and `bressloff_positive_extension` path. The
three closest targets are X=0.013, 0.014, and 0.016; the junction estimate has
X≈0.01272895.

The closest tracked odd rate stays negative at all nine samples.
The last row repeats the first [matched state](BRESSLOFF_POSITIVE_ODD.md)
on its original N31 grid. Gains below are percentages above onset.

| Spatial N | Gain (%) | X | Odd rate |
|---:|---:|---:|---:|
| 25 | 0.07193404 | 0.013000 | −4.033484e−5 |
| 25 | 0.07591392 | 0.014000 | −4.270039e−5 |
| 25 | 0.08574263 | 0.016000 | −4.867835e−5 |
| 25 | 0.11188281 | 0.020000 | −6.568166e−5 |
| 25 | 0.15511734 | 0.025000 | −9.834057e−5 |
| 25 | 0.20891434 | 0.030000 | −1.481627e−4 |
| 25 | 0.27259365 | 0.035000 | −2.212906e−4 |
| 25 | 0.34574496 | 0.040000 | −3.246937e−4 |
| 31 | 0.37031969 | 0.041551 | −3.640575e−4 |

This leaves an interval between the junction estimate and the first
sample. The calculation also leaves open crossings between samples and
changes in inversion-even modes.

The spectral calculation uses periodic inversion explicitly. Translation
directions are formed once, `st` and `dual` are cached outside the eigensolver
matvec, and the two translation null residuals are checked. Eigenvalue
imaginary parts are guarded before taking real parts. For each returned mode,
the report verifies the full unprojected, unshifted residual
`||Jv − rate v|| < 1e-9` after subtracting the artificial `+2` shift, alongside
independent 3N and 5N stationary residuals. Every saved field has a hash and
shape; the alpha-4 `--control` input is hash-checked against the positive-match
report.

Run from the repository root:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_odd_onset.py --control Figure38-117/positive_match/positive-match-alpha-4.npy --work-dir Figure38-120/odd_onset --status Figure38-120/odd_onset/status.txt --out reports/bressloff-odd-onset.json --pause-marker Figure38-120/PAUSE
python -m unittest tools/test_bressloff_odd_onset.py tools/test_bressloff_positive_match.py tools/test_bressloff_positive_odd.py
```

The report is finite-grid sampled evidence only. It does not claim a
continuous onset, calibration, completeness, global stability, or a Figure 38
identification. Generated arrays and the ten-minute status file belong in the
external Figure38-120/odd_onset directory and are not public source material.
