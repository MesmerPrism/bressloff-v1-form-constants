# Figure 38 · An all-direction damping interval on the 27-site grid

On the corrected 10% field, one check concerns the two slow modes
associated with translations. At zero Bloch shift, their computed
values lie within the assumed numerical allowance. At nonzero
shift, we tested how the entire pair interacts with the other modes.

The [27-site calculation](../reports/bressloff-translation-27.json)
with 96 orientations gives a positive lower bound on the damping
form in every direction for shift radii from **0.000037 to
0.009859479091980988**. This repeats the interval found on the
[smaller grids](BRESSLOFF_TRANSLATION_INNER.md). The sign relies
on a 5 × 10⁻¹² arithmetic allowance. The calculation does not
resolve smaller radii, arbitrary shifts or the continuum.

## Checks on the bound

We used the [zero-shift Schur reduction](BRESSLOFF_SCHUR_27.md)
to bound the ordinary symmetric form H on the complement of the
two modes. Before accounting for the projection error, the lower
bound was 0.00175518525. The measured projection error was
1.03 × 10⁻¹⁵ or less. The largest eigenvalue of the projected
two-mode block was below 7 × 10⁻¹⁴. This ordering separates the
two modes from the complement.

The [weighted calculation](BRESSLOFF_TRANSLATION_WEIGHTED.md)
accounts for the cost of exciting other directions. It gave a
positive normalized lower coefficient in the inner interval
[0.000037, 0.000070], the four overlapping test intervals and
the twenty adjacent intervals up to the outer radius. The inner
coefficient was 0.00019781. The small inner margin makes the
choice of arithmetic allowance important.

Six direct shifted eigensolves checked the ordinary form in two
directions at three radii. All six had positive smallest eigenvalues
and residuals below 1.4 × 10⁻¹⁴. The all-direction conclusion
uses the angular bound. The six checks alone cover only six points.

## Reproduction

Run from the package root with the generated 27-site field
and Schur report in place.

```powershell
python tools/bressloff_translation_27.py --field Figure38-121/gap_scan/corrected-n27-5n.npy --schur-report reports/bressloff-schur-27.json --repo-tools tools --work Figure38-123/translation_27 --out reports/bressloff-translation-27.json --pause Figure38-123/PAUSE
```
