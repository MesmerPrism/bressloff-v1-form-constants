# Bressloff midpoint match

This test independently seeds the N45/M48 terminal point of the
corrected +10% path, transfers it to M72 using the generated
`bressloff_branch_angular.angular_hexagon` convention, applies the square-root
gain predictor from excess `0.012701731547346086` to `0.01032`, and runs
`bressloff_odd_compare.fixed_gain_correct` for at most 12 Newton steps.

The target is not read until after the independent correction finishes.
The three Figure38 PAUSE markers are checked before and after the solve, and
BLAS/OMP/MKL thread counts are set to one.

## Source identity

The source is the generated field:

```text
Figure38-connection/reverse-45-13.npy
SHA-256 6319CE011319DC0D64B7B64A550D35DE75198D7FD0A9CB0A4D19BBEC5DD62505
shape (45,45,48), dtype float64
```

At the report row with excess `0.012701731547346086`, the source reproduces
the connection report's N45 reverse endpoint: `X=.0011159010563`,
`Y=Z=.0714315032082`, RMS `.145604682868`, with residuals below
`2.5e-15`. The report records the signed `yz_sign=-1` convention.

## Independent result

The four correction merits were:

```text
3.468388359445518e-4
3.632245900692110e-6
2.203778437515069e-9
6.439293542825908e-15
```

The corrected N45/M72 field has amplitudes
`[.001081432555292, .064021526350687, .064021526350688]`, invariant phase
`2.34e-14`, RMS `.130158537410934`, 3N/5N/7N residuals and independent
residuals `6.44e-15`, and translation-gauge residual `5.95e-16`.

The generated angular constructors have critical wavenumbers
`q(M48)=1.0036017573926368` and `q(M72)=1.0036018145617858`.
After the square-root prediction the solver made three Newton updates
and evaluated the residual four times. We checked the corrected field
at threefold, fivefold and sevenfold sampling.

The tool requires both the source and corrected fields to pass original and
independent residual checks at 3N, 5N, and 7N below `1e-13`; corrected-field
translation gauge is also required below `1e-13`.

## Match result

The target was the hash-verified generated field
`Figure38-125/midpoint_extension/unaligned-24.npy`, SHA-256
`013ccb60008f768dbb519749cfd1f6fd279e258b45177514ff0f3a51bebb66c3`.
Its reported amplitudes are `[.001081432555460, .064021526350664,
.064021526350667]`, invariant phase `-1.51e-13`, and RMS `.130158537410886`.

Fourier phase initialization followed by translation residual minimization
gave shift `[.618103298743, 2.832541002933]` and relative L2 distance
`1.933252818738e-12`, below the required `1e-10`. The wrapped invariant-phase
difference was `1.740025759011e-13`. This establishes numerical agreement of
the two finite-grid stationary fields; it does not establish a continuous or
global branch connection.

Matching after one direct predictor and correction does not itself trace a
connecting segment.

## Reproduction

From this directory, with the generated repository tools available:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_midpoint_match.py `
  --study-root . `
  --repo-root . `
  --target Figure38-125/midpoint_extension/unaligned-24.npy `
  --out reports/bressloff-midpoint-match.json `
  --field-out Figure38-125/midpoint_match/reverse-match.npy `
  --pause Figure38-123/PAUSE Figure38-124/PAUSE Figure38-125/PAUSE
```

The saved independent field is `Figure38-125/midpoint_match/reverse-match.npy`; its SHA-256 is
`5188e3c1f38440f32695d749dab9126ffd6ecdb1b88cde53e63c040dbe083a73`.
