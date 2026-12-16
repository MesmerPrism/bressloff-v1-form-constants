# Figure 38 · A cubic expansion on the 21-site grid

The [earlier calculation](BRESSLOFF_TRANSLATION_REFINEMENT.md)
gave conditional damping for every shift direction between radii
0.00007 and 0.0005. Here we retain the cubic coefficient in the
two-dimensional block and the quadratic coefficient in its coupling
to the other modes. The normalized lower bound on [0.0001, 0.0005]
rises from 0.00024326 to 0.00349133.

The bound stays positive over 18 of the 20 adjoining logarithmic
intervals starting at 0.0005. The last positive interval ends at
**0.00731755**. On the next interval the estimate becomes negative.
This leaves the sign unresolved by this calculation. A loose estimate
of the cost of the other modes can exhaust the margin even if they
are all damped.

## What changed in the calculation?

Write the trial columns as V = U − rW, where U contains the two
lowest ordinary eigenvectors at zero shift. W accounts for the linear
response of the complement. Let H₁, H₂ and H₃ be derivatives in
a unit direction and P the orthogonal projection off U. In that
direction the relevant coefficients are

```text
T₃ = UᵀH₃U/6 − (WᵀH₂U + UᵀH₂W)/2 + WᵀH₁W
E₂ = P(H₂U/2 − H₁W).
```

All ordered coordinate entries are evaluated. The square root of the
sum of squared matrix norms bounds each contraction over unit directions.
This keeps any measured cubic term. We check the third derivative by
differencing the second derivative at displaced shifts in two oblique
directions. The scalar Gaussian fourth derivative has absolute maximum
3. The second Gaussian has triple scale and contributes a factor of
81, so the common fourth derivative envelope uses 3 × (1 + 81)
before the angular chain and operator factors.

For each interval [a,b] the lower bound on the complementary block
uses the same uniform third derivative estimate as the earlier study.
The fourth derivative controls the remainder of the trial block.
The calculation retains the measured nonzero intercept, the cutoff
tail, the angular interpolation loss and the assumed 5 × 10⁻¹² arithmetic
allowance. Independent eigenvalue checks along one axis test individual
shifts only. These finite N21/M96 bounds are conditional on the supplied
numerical inputs. Continuum stability remains open.

## Reproduction

Run at the repository root with the archived generated fields extracted.

```powershell
python tools/bressloff_translation_cubic.py `
  --field Figure38-120/schur_refinement/corrected-n21-5n.npy `
  --spectrum reports/bressloff-schur-refinement.json `
  --gap reports/bressloff-schur-gap.json `
  --window reports/bressloff-window-refinement.json `
  --work Figure38-123/translation_cubic `
  --out reports/bressloff-translation-cubic.json `
  --pause Figure38-123/PAUSE
```
