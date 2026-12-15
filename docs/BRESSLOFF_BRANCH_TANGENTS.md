# Figure 38 branch tangents · research snapshot 1.17

This is a finite-grid diagnostic continuing the verified Figure 38 1.16
switched N45 branch from steps 45 and 46.  It does not establish a global
connection, a continuum result, or a calibration claim.

## Result

Five paired steps were accepted with the 5N corrector and independent 7N
check.  The switched tangent gain remained positive and the invariant phase
changed from the 1.16 value near `-1.5847` to `-1.5878`.  At every accepted
gain, the reverse field was continued to the exact same gain with a secant
predictor before comparison.  The 1024-grid `orbit_distance` used the reverse
field as the reference denominator.

| gain | orbit lower | orbit upper |
| ---: | ---: | ---: |
| 0.1559368508554477 | 0.6378673795690469 | 0.6378838597404287 |
| 0.16093338086890166 | 0.6397167985497463 | 0.639732911705729 |
| 0.1659301240172489 | 0.6414916809325932 | 0.6415073795009687 |
| 0.17092706093246784 | 0.6431973531485937 | 0.6432126929778198 |
| 0.17592417493942564 | 0.6448375402329719 | 0.6448536737612952 |

The requested target was approximately 17.5%; the fifth accepted step passed
it slightly because the bounded pseudo-arclength step was retained.  No
narrowing or turn was observed in this round.  This is evidence for the
sampled finite-grid continuation only.

## Reproduction

From the repository root, with the Figure 38 generated inputs available:

```text
python tools/bressloff_branch_tangents.py --switched-45 Figure38-116/switched_forward/switched-forward-penultimate.npy --switched-46 Figure38-116/switched_forward/switched-forward-endpoint.npy --reverse-last Figure38-116/matched_forward/reverse-45-last.npy --reverse-endpoint Figure38-116/matched_extension/reverse-45-endpoint.npy --out Figure38-117/branch_tangents --status Figure38-117/branch_tangents/status.txt --expected-switched-hash 845f2c7c0e227561719443f35e2b0785724075ac2e9655cee4d94ee00ea4a1c8 --expected-reverse-hash cd21db1e06be6148c98e643bd4b67a5b1943dc3520e12557eecca21c9c37931e
```

The command refuses a pause marker, rejects non-finite or wrong-shaped
inputs, verifies all four 1.16 restart hashes, uses one BLAS/OpenMP/MKL thread,
and writes only generated arrays, logs, status, and the report under the
requested output directory.  The report retains both fields at every accepted
gain.  Unresolved rows are never passed to `orbit_distance`.

Focused tests:

```text
python -m unittest tools/test_bressloff_branch_tangents.py -v
python -m compileall -q tools/bressloff_branch_tangents.py tools/test_bressloff_branch_tangents.py
git diff --check
```

## Limits and next discriminating step

The 3N residual is informational, while 5N and 7N are the hard finite-grid
checks.  The orbit brackets are not a proof of separation or connection, and
the monotone increase here does not locate a minimum outside the sampled
interval.  The next discriminating step is an independent restart at the
nearest candidate with `ds=0.125`, retaining both pairs and recomputing the
same 1024-grid bracket before interpreting any turn.
