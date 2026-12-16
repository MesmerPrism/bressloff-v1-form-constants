# Figure 38 branch-zero diagnostic

This study tests the Figure38-119 unequal positive-product family on the
N45/M72 grid. It uses only the generated positive and switched fields from
`Figure38-119/branch_angular` as seeds, and verifies all six input SHA256
values against the N45/M72 rows in tracked
`reports/bressloff-branch-angular.json` before loading them. It then restarts
matched-parameter correctors at gains 0.01030, 0.01031, 0.01032, 0.01033, and
0.01034. The interleaved gains are independent restarts from the nearest saved
seed.

## Result

The most promising candidate is a shallow minimum of the optimized upper
estimate from the same D6/translation quotient used by `branch_angular`:

| gain | orbit-gap bracket | invariant phase gap |
|---:|---:|---:|
| 0.01030 | 0.428166609991–0.428166610007 | −1.611686 |
| 0.01031 | 0.428166532894–0.428166532909 | −1.611623 |
| 0.01032 | 0.428166500457–0.428166500473 | −1.611560 |
| 0.01033 | 0.428166512514–0.428166512529 | −1.611497 |
| 0.01034 | 0.428166568886–0.428166568897 | −1.611434 |

The left and right slopes of the optimized upper estimates are respectively
−3.24364×10⁻³ and +1.20563×10⁻³, so this is a valid local bracket under the
required opposite-slope rule. A quadratic fit estimates the minimum at gain
0.0103222903 with fitted upper estimate 0.428166499306. The fitted gain is
only a local estimate; it is not a Jacobian zero or a branch connection.

The quadratic correction of both branches at that gain gives an upper estimate
0.428166499312 and lower estimate 0.428166499297. Its narrow interval is
disjoint from the central sample's narrow interval by 1.14474×10⁻⁹. The
largest D6 bracket width among the five sampled gains is 1.58308×10⁻¹¹; the
center upper estimate is 1.16057×10⁻⁹ above the quadratic-refined upper
estimate. These quantify the numerical scale of the local improvement, not a
global-minimum error bound.

All continuation and quadratic-refined states passed independent 5N and 7N
residual checks; the largest continuation residual is 3.58×10⁻¹⁵. The three
reused gains (0.01030, 0.01032, 0.01034) have D6/translation-quotient
intervals overlapping the older coarser estimates in the tracked angular
report. This agreement is separate from the disjoint new central and
quadratic narrow bounds. Endpoint differences are retained in the JSON rather
than treated as equality. The
invariant phase remains separated from the positive-product phase by about
−1.612 radians, and the saved fields retain nonzero unequal triads.

## Branch-switch attempt

At gain 0.01032, a midpoint of the independently corrected positive and
switched fields was sent through the fixed-gain two-translation-gauge corrector.
It returned `inconclusive_failure` after 12 iterations. The final 5N/7N
residual was 1.72041×10⁻⁸, while the translation-gauge residual was
3.20824×10⁻¹⁴. This is a midpoint seed trial only, not a corrected branch
switch or connection. The failed seed was discarded.

## Interpretation and limits

Translation directions are handled as a two-dimensional gauge subspace and
the orbit gap uses all 12 D6 actions with translation optimization. The tighter intervals separate our refined sample from the five original
samples. At each reused gain the interval remains compatible with the
earlier, wider one. Unsampled gains may do better. The distance comparison
does not measure an eigenvalue or establish a branch connection.

See [bressloff-branch-zero.json](../reports/bressloff-branch-zero.json).
To reproduce the calculation, run

```text
python tools/bressloff_branch_zero.py --input-dir Figure38-119/branch_angular --validated-report reports/bressloff-branch-angular.json --out reports/bressloff-branch-zero.json --work-dir Figure38-120/branch_zero/fresh --status Figure38-120/branch_zero/status.txt --pause-marker Figure38-120/PAUSE
```
