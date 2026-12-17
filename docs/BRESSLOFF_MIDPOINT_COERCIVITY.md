# Figure 38 · A lower estimate for the inverse calculation

For the [centered segment](BRESSLOFF_MIDPOINT_VALIDATION.md), let L
lift a retained field to the response grid and let P project back.
In RMS norms L is an isometry and P is its adjoint. The compressed
response slope S = P diag(f′) L is positive definite, with s I ≤ S ≤ d I
where d = 1/(1 − b²) and s is a lower estimate for the local slope.
The kernel K is symmetric and inversion preserves this subspace.

For the Jacobian J = μKS − I set T = S⁻¹ − μK. Then J = −TS.
For each eigenvalue x of S the difference between 1/x and its
tangent line at d is (d − x)²/(xd²). This gives

    T ≥ D + V,    D = I/d − μK,    V = (dI − S)/d² ≥ 0.

For an entire interval, replace S in V by the compressed
[upper envelope](BRESSLOFF_MIDPOINT_INTERVAL.md) of the slope.
For each eigenvalue λ of a Fourier block of K use the larger of
the two endpoint products μλ. Both changes preserve the lower
inequality, including for negative λ.

## Eliminating the complementary directions

Use one real cosine per pair of opposite spatial frequencies. Its
amplitude is √2 except at zero frequency, where it is one.
Diagonalize the angular block at each frequency. The directions
with D below 0.010 form the set C. Write Q for the others and
choose τ below every entry of D on Q.

    B = D_Q − τI + V_QQ,    Y = V_QC
    A = D_C − τI + V_CC − Yᵀ B⁻¹ Y

Since B ≥ D_Q − τI > 0, positivity of A implies T > τI.
We obtain a lower estimate for A by subtracting an upper estimate
of the last term. For any approximate solution X of BX = Y with
residual R = Y − BX,

    Yᵀ B⁻¹ Y = Xᵀ B X + Rᵀ X + Xᵀ R + Rᵀ B⁻¹ R
             ≤ Xᵀ B X + Rᵀ X + Xᵀ R + Rᵀ (D_Q − τI)⁻¹ R.

The initial estimate uses X = 0. At each step add
(D_Q − τI + 0.015 I)⁻¹ R to X. Retain the largest lower estimate
for the smallest eigenvalue of A. The inequality does not require
the iteration to converge. Fourier transforms apply B without
storing a matrix over all pairs of complementary directions.

The production calculation uses two updates. Tests also compare
the estimate against an independently assembled dense matrix
on a small grid. A failed estimate leaves the sign open. Numerical
roundoff remains outside the analytical bound.
