# Figure 38 · Does the damping estimate survive a more accurate stationary solve?

For the 33-site field with 96 orientations at 10% above onset,
[one Newton correction](BRESSLOFF_TRANSLATION_POLISH.md) reduced the
stationary residual to about 1.2 × 10⁻¹⁵. We asked whether this change
could reverse the [conditional damping estimate](BRESSLOFF_TRANSLATION_RELATIVE.md)
for Bloch shifts of radius 0.0105 to 0.016.

**The estimated margin remains positive in every direction in that interval.**
The table gives lower estimates for the ordinary Euclidean quadratic form,
including the squared radius factor. These are values for the finite
damping operator H. They do not give decay rates directly.

| Radius range | Original field | After allowing for the correction |
|---|---:|---:|
| 0.0105 to 0.016 | 3.86 × 10⁻⁸ | 1.96 × 10⁻⁸ |
| 0.0105 to 0.012 | 2.11 × 10⁻⁷ | 1.92 × 10⁻⁷ |
| 0.012 to 0.014 | 1.76 × 10⁻⁷ | 1.57 × 10⁻⁷ |
| 0.014 to 0.015 | 1.60 × 10⁻⁷ | 1.41 × 10⁻⁷ |
| 0.015 to 0.016 | 7.88 × 10⁻⁸ | 5.98 × 10⁻⁸ |

Values are rounded. The four narrower intervals cover the full range.
They improve the estimate because each uses its own minimum radius
and maximum coupling loss.

## From the two-mode estimate to the full operator

For a radius r in [a,b], let U span the two translation modes, P
project onto their orthogonal complement and C be the restriction of H
to that complement. The earlier calculation uses trial vectors
V = U − rW. It bounds the Schur complement below by r² times a positive
coefficient c. Write R = P H V. For the zero-shift complement C₀ we have

```text
C ≥ (1 − ρ) C₀,    C₀ ≥ g I,    ||C₀^(-1/2) R|| ≤ b weighted_E.
```

Completing the square changes the trial vectors to V − C⁻¹R.
Their displacement from U has norm at most

```text
h = b w + b weighted_E / ((1 − ρ) sqrt(g)).
```

Here w bounds the norm of W. The first term accounts for the shift
already present in V. The second follows by factoring C through C₀
and using the weighted residual estimate. In these coordinates
the quadratic form splits into the Schur complement and C. The
map back to the original coordinates has norm at most 1 + h, so
the ordinary lower estimate is

```text
min(a² c, (1 − ρ) g) / (1 + h)².
```

At b = 0.016 with a = 0.0105 we get h = 0.04691. The earlier lift
used to estimate g has already been included in that input.

### Combining the directional bounds

For a unit shift direction z and translation coefficients q, the
[weighted calculation](BRESSLOFF_TRANSLATION_WEIGHTED.md) uses
w² = Σᵢ ‖Wᵢ‖₂². Each term is the square of a matrix spectral norm.
The triangle inequality followed by Cauchy–Schwarz gives
‖Σᵢ zᵢ Wᵢ q‖ ≤ w ‖q‖. The second derivative uses both orders of
each pair of indices. Its weights obey Σᵢⱼ |zᵢ zⱼ|² = 1, so the
same argument applies to the weighted residuals without an extra
factor for the mixed terms.

For each projected second-order block B and approximate solution
X of C₀ X = B, the residual B − C₀ X contributes at most
‖B‖₂ ‖B − C₀ X‖₂ / g to the bound on ‖B* C₀⁻¹ B‖₂.
The estimate for that block is the square root of this allowance
plus ‖B* X‖₂ under the same square root. These estimates combine
by the sum of their squares as above.

The argument assumes that the real symmetric Fourier matrices
act on complex coefficients by Hermitian extension. Real and
complex matrix spectral norms then coincide. A common Fourier
normalization cancels between the input and output of an operator.

## Cost of changing the field

The saved field is exactly inversion-even. Averaging the corrected
field with its inversion partner cannot increase the maximum absolute
change, which is at most 6.224 × 10⁻¹⁰ before rounding the field.
Odd-grid Fourier interpolation to five times the spatial width uses
the real cardinal weights sin(Nx/2)/(N sin(x/2)), with the continuous
value at zero. Among the five distinct offsets, the largest sum of
absolute weights is 3.08543 rounded up. Squaring this bound covers
both spatial axes. The resulting maximum change is below 5.925 × 10⁻⁹.

The response slope is sech²(u − atanh(bias))/(1 − bias²).
Its derivative has magnitude at most 4/(3√3 (1 − bias²)).
The projected multiplier S inherits the maximum slope bound because
Fourier lifting preserves the normalized norm and truncation contracts
it. Thus the change in S is below 4.562 × 10⁻⁹.

For the kernel K we use the maximum absolute row sum of the symmetric
local matrix plus 0.2. The latter follows from positive aperture weights
summing to two, a factor 0.1 and a difference of exponentials in [0,1].
This assumes each angular node contributes at most once to the periodic
window. The cutoff can drop contributions. For H = S − μ S K S,

```text
||ΔH|| ≤ ||ΔS|| (1 + μ ||K|| (||S_original|| + ||S_corrected||)).
```

The cost is below 1.897 × 10⁻⁸. Subtracting it gives the last column.

## Assumptions and reproduction

Both fields use the same discretization and kernel. The estimate inherits
the [projection allowances](BRESSLOFF_TRANSLATION_ALIGNMENT.md), spectral
gaps and finite aperture assumptions of the original calculation. It
assumes negligible additional rounding error in this transfer. The
calculation leaves zero shift, other radii and the continuum open.

The [report](../reports/bressloff-translation-transfer.json) includes
the command and input digests. Run from the repository root with the
generated stationary field in the indicated study folder.

```text
python tools/bressloff_translation_transfer.py --study-root . --repo-tools tools --relative-tools tools --field Figure38-121/gap_scan/corrected-n33-5n.npy --translation-report reports/bressloff-translation-33.json --relative-report reports/bressloff-translation-relative.json --alignment-report reports/bressloff-translation-alignment.json --polished-report reports/bressloff-translation-polish.json --out reports/bressloff-translation-transfer.json
```
