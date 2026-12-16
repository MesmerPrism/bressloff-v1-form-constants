# Weighted Schur translation annuli

This is an independent N21/M96 study using the verified translation-refinement
module and generated Figure38-120 field/evidence only. The conclusion concerns the finite field and assumes the stated 5e-12
numerical allowance. Zero shift, radii below 7e-5, larger radii and the
continuum remain open.

The calculation keeps `V = U - rW` and the existing `A0`. It forms analytic
zero-shift `H1`, `H2`, `H3`, and `H4`, with the full ordered tensors

```text
T3[i,j,k] = U' H3_ijk U / 6 - (X + X') / 2 + Wi' H1_k Wj
X = Wi' H2_jk U
E2[i,j] = P(.5 H2_ij U - H1_i Wj)
E3[i,j,k] = P(H3_ijk U/6 - H2_ij Wk/2).
```

Tensor bounds use the square root of the sum of squared ordered matrix
spectral norms. For each projected E2 block, conjugate gradients gives an
approximate solution X to C0 X = E2. With gap g, the squared weighted norm
is bounded by ||E2' X|| + ||E2|| ||E2 - C0 X|| / g. This retains the
different costs of excitation along the complement modes. The complementary
loss uses

```text
Delta = tau + b*l1 + b^2*l2/2 + b^3*l3/6
C(r) >= (1 - Delta/g) C0.
```

Every row uses the same trial cost

```text
trial_loss = tau*v^2/a^2 + b*t3
  + b^2*(l2*w^2/2 + l3*w/3 + l4*v^2/24) + b^3*l3*w^2/6
base = (min(0, projected)-5e-12)/a^2 - linear_norm/a + k - trial_loss
old = base - old_E^2/(g-Delta)
new = base - weighted_E^2/(1-Delta/g).
```

Rows include `g`, `k`, `projected`, `linear_norm`, `e0`, `e1`, `w`, `tau`,
`l1`--`l4`, `t3`, `e2`, `e3`, and `weighted_e2`, so each coefficient can be
reconstructed from the report. Rows are valid only when Weyl ordering and
`g-Delta > 0` hold; otherwise coefficient fields are null.

The old unweighted Schur penalty and the weighted penalty are both reported for
every prior annulus and for 20 adjoining logarithmic bins from `0.0005` to the
weak radius `0.009859479`. Failed complements remain null/negative and are not
converted into positive claims.

## Result

The generated report records a contiguous positive conditional union through
the exact generated radius `norm(SHIFT) = 0.009859479`. The primary row is
`old = 0.0034913273320916305` and `new = 0.0034935976950063426`. At the final
bin, the old coefficient is negative (`-0.019133885`) while the
weighted coefficient is positive (`0.002216817`). The final
complement lower bound is `8.27716e-5`. In the last band, starting at `0.00849395`, weighting reduces
the penalty from `0.02151761` to `0.00016691` against a trial value of `0.00238373`.

The measured bounds are `weighted_e2 = 0.26944507426246816`,
`e2 = 0.09574956514382478`, and `e3 = 0.21607076577639342`. The maximum relative solve residuals were below 9.2e-13.
The off-axis finite difference check of the H3 chain gave a relative error
of 1.94e-9. Direct endpoint checks along the first coordinate and the
worst sampled angle (0.458085 radians) had residuals below 2.63e-13.
Only the coefficient bounds enter the all-angle conclusion.

## Reproduction

Run from the source repository root with BLAS threads set to one:

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
python tools/bressloff_translation_weighted.py `
  --repo-tools tools `
  --field Figure38-120/schur_refinement/corrected-n21-5n.npy `
  --spectrum reports/bressloff-schur-refinement.json `
  --gap reports/bressloff-schur-gap.json `
  --window reports/bressloff-window-refinement.json `
  --work Figure38-123/translation_weighted `
  --out reports/bressloff-translation-weighted.json `
  --pause Figure38-123/PAUSE
```

The report contains generated summary metrics only and makes no rights or
source-reproduction claim.
