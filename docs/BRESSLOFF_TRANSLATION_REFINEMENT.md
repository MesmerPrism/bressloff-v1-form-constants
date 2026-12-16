# Bressloff Figure 38 translation refinement

This report is an independent N21/M96 translation-congruence check on the
archived corrected field. It reuses only N-independent formulas from the N15
translation-window analysis and computes the N21 ordinary low plane and
complementary CG solves afresh.

## Result

The original N15-radius trials were tested first. With the corrected operator
derivative, the broad trial `[7e-5, 4.5e-4]` has normalized lower bound
`3.927205957327055e-05`, while the primary `[1e-4, 5e-4]` bound is
`0.00024326088403624256`. An objective geometric grid with eight adjacent
intervals over `[7e-5, 5e-4]` is positive on every interval. Their connected
union is therefore `[7e-5, 5e-4]` for this finite
sampled certificate, and its intersection with the positive N15 ranges is the
same interval.

This is not an exact-neutrality, continuum, calibration, or stability claim.
It is a conditional finite sampled sign backed by the recorded angular
enclosure, radial interval bounds, and four independent endpoint direction
checks.

## Controls

- Field: N21/M96, archived Figure38-120 corrected field; SHA-256
  `6e07fe178c6fac89faf689cf6b87624a2e9a9a60b086a9d2b0a1847a77b66b63`.
- Aperture schedule: 188 nodes; dimension `[21, 21, 96]`.
- Ordinary low-plane basis defect: `9.304801693164373e-16`.
- True zero-Schur third lower input: `0.0011841294208037123`; high-block lower
  input: `0.07340679155284795`; coupling sigma upper: `0.0421156182075793`.
- Full complement lower after Weyl ordering and the `5e-12` floating margin:
  `0.0010903535960893054`.
- Native angular chain factor: `1.857039442325652`; sharp Gaussian maximum and
  l1/l2/l3 are recorded in the JSON control block.
- Wider cutoff tail: `7.680992548847616e-23`.
- Maximum measured complementary solve residual: `9.815299825207563e-11`.
- Maximum direct eigsh residual over four directions and both primary
  endpoints: `1.6485304310648182e-15`.

## Evidence and reproduction

The report records raw and LF-normalized hashes for the N21 Schur spectrum,
Schur gap, and window-refinement evidence. It also checks the declared field
hashes before solving. Run from the repository root with one BLAS thread:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_translation_refinement.py `
  --field Figure38-120/schur_refinement/corrected-n21-5n.npy `
  --spectrum reports/bressloff-schur-refinement.json `
  --gap reports/bressloff-schur-gap.json `
  --window reports/bressloff-window-refinement.json `
  --work Figure38-122/translation_refinement `
  --out reports/bressloff-translation-refinement.json `
  --pause Figure38-122/PAUSE
```

The work directory status file records PID, iteration, and result state. No
private source material is included in the tracked report.

## Metadata and limits

`calibration_claim_allowed=false` and `stability_claim_allowed=false`.
The angular circle enclosure and radial interval bounds are rigorous in form
for the supplied finite inputs, but are not interval arithmetic. The report
does not claim positivity outside the listed connected finite intervals or
transfer to a continuum model.
