# Figure 38 · A wider range of perturbations with conditional damping

For the corrected pattern at 10% above onset, the finite-grid estimate
remains positive in every direction of the two-dimensional Bloch shift
from radius **0.0105 to 0.016**. This overlaps the
[earlier interval](BRESSLOFF_TRANSLATION_OUTER.md). All three grids
use 96 orientations. We measure the radius in native lattice coordinates.

Separating the third mode from the higher modes extends the common
radius to 0.014913554. Averaging the derivative estimates over the
aperture extends it further to 0.016181853. At radius 0.016 the two
calculations give the following lower estimates for the coefficient
of the squared shift radius.

| Sites per axis | Third mode separated | With aperture averaging |
|---:|---:|---:|
| 21 | −9.13 × 10⁻⁴ | +1.86 × 10⁻⁴ |
| 27 | −4.79 × 10⁻⁴ | +5.51 × 10⁻⁴ |
| 33 | −6.59 × 10⁻⁴ | +3.84 × 10⁻⁴ |

A negative entry means the sufficient test is inconclusive. The last
passing radius describes the reach of the calculation. It cannot
locate an instability.

## Separating the third mode

Use the ordinary symmetric damping operator H₀ in the Euclidean inner
product. For complex perturbations use its Hermitian extension. Write
T for the two translation modes, Z for the normalized third mode
orthogonal to T, and V for their joint span. We assume the measured
T spans the subspace used in the earlier weighted calculation. The
argument is invariant under rotations of its two basis vectors.

From the complete ordered Schur spectrum, let λⱼ denote entry j
counting from one. The conversion from a Schur eigenvalue to a lower
estimate for the full operator uses the earlier action error, high
block estimate and lift norm σ.

```text
gⱼ = min(λⱼ − action_error − 10⁻¹⁰, high_block) / (1 + σ)² − 5 × 10⁻¹²
g  = g₃ − e₀
```

Here e₀ is the residual of the two-dimensional space T. We check that
the stored lower estimate g for H₀ on the complement of T includes
this deduction exactly once.

Let E bound the norm of the coupling of V to its orthogonal complement.
Dropping that coupling changes the operator norm by at most E. Weyl's
inequality then bounds the fourth eigenvalue of the decoupled operator
below by g₄ − E. The three Ritz values on V all lie strictly below
that threshold. Consequently the complementary block has lower bound
g₄ − E. Restoring the coupling between Z and the complement costs at
most E times the squared vector norm. For v = z Z + y, with y
orthogonal to V, set u = |z| and t = ‖y‖. We obtain

```text
v* H₀ v ≥ A u² + B t²,    A = g − E,    B = g₄ − 2E,    B ≥ A > 0.
```

## Bounding a shift in any direction

Write D for a unit directional derivative of H at zero. The earlier
estimate bounds ‖D‖ by l₁. The [rank measurements](BRESSLOFF_TRANSLATION_RANK.md)
also give a small estimate d for |Z* D Z| uniformly in direction.

* If t ≥ u, use |v* D v| ≤ l₁(u² + t²). The ordering B ≥ A gives
  A u² + B t² ≥ √(AB)(u² + t²).
* If u ≥ t, subtract (u² − t²)ZZ* from vv*. The remaining Hermitian
  matrix on the span of Z and y has trace norm 2ut. Thus
  |v* D v| ≤ 2l₁ut + d u². Apply 2√(AB)ut ≤ A u² + B t².

Combining both cases gives a relative coefficient L. For any outer
radius b the [weighted calculation](BRESSLOFF_TRANSLATION_WEIGHTED.md)
uses

```text
L = l₁ / √(AB) + d / A
ρ = b L + (τ + b² l₂/2 + b³ l₃/6) / g.
```

We require ρ < 1 and divide the squared weighted coupling estimate by
1 − ρ. The trial loss and Taylor remainder retain all their terms.
The [aperture average](BRESSLOFF_TRANSLATION_MOMENT.md) multiplies
l₃ and l₄ by 0.71 wherever they occur. The separate cutoff tail τ
remains unchanged.

## Assumptions and reproduction

We use conditional ceilings E = d = 10⁻⁸ and the numerical allowances
in the input reports. Here Z must be orthogonal to the translation
pair used to form the earlier weighted estimate. The two numerical
runs may represent that pair differently. A separate
[projection check](BRESSLOFF_TRANSLATION_ALIGNMENT.md) bounds the
effect of using the earlier pair with the newly measured third
mode, assuming the same self-adjoint operator in both runs and
orthonormal bases within the stated error allowances.
The calculation depends on the accuracy of the
stationary fields, spectral estimates and derivatives. It covers finite
grids and finite aperture quadrature. Stability at zero shift, beyond
the tested interval and in the continuum remains open.

The [report](../reports/bressloff-translation-relative.json) gives the
complete command under `reproducible_cli`. It reads eight generated
reports whose SHA-256 digests are checked after normalizing line endings
to LF. Original CRLF source digests in the rank report are checked
against the equivalent text. Field hashes refer to exact binary data.
For each variant we bisect the common passing interval, round down
to a multiple of 10⁻⁹ and check that the next multiple fails.
