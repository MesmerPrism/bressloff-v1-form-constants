# Figure 38 · How precisely do the two weak rates agree?

At the same oblique shift, separate the [eigensolver residual](BRESSLOFF_ANGULAR_POLISH.md)
from the [integration allowance](BRESSLOFF_MODE_TRANSFER.md).
Each calculation holds its own 96-orientation field fixed, including
the stationary solution's truncation error.

| N | Decay rate | Total radius | Schur lower bound |
|---|---:|---:|---:|
| 243 | −3.88474117 × 10⁻⁷ | 4.05 × 10⁻¹² | 3.8847001 × 10⁻⁷ |
| 279 | −3.87912575 × 10⁻⁷ | 3.39 × 10⁻¹² | 3.8790908 × 10⁻⁷ |

The [report](../reports/bressloff-rate-budget.json) places the relative
drift between **0.14284% and 0.14668%** after integration allowances.
Both ends exceed the 0.1% benchmark. At fixed spatial resolution the
sampled 48-to-96 change lies below 0.00532% for N=243 and below 0.00208%
for N=279. Neither comparison proves a limiting rate.

## Moving the integration bound to a new vector

The 1.15 vector v and the refined vector w are real, in the same Fourier
order, and have Euclidean norm one. Choose their relative sign to minimize
d = ‖w−v‖. Write ε for the compressed slope operator error, e for the
largest aperture error, s for the slope ceiling, and g for the measured
3N slope norm squared of v. Then

* The slope action error on w is at most that on v plus εd.
* The aperture error applied to the sampled slope action on w is bounded
  by the corresponding estimate on v plus esd.
* The sampled slope norm of w is at least √g − √s d, by the reverse
  triangle inequality. The squared norm after integration decreases by
  at most ε from the sampled squared norm.

These quantities go into the metric transfer calculation. If eigenpair
residual bounds in the slope metric are R₁ and R₂, each places an
eigenvalue within the corresponding radius by self-adjointness. For rates
x and y the relative distance between the nearby eigenvalues lies in

    [max(0, |x−y|−R₁−R₂) / (|y|+R₂), (|x−y|+R₁+R₂) / (|y|−R₂)].

The reference rate y must have magnitude above R₂. The 48-to-96
comparison uses the same grid at each N and the sampled equations only.
The [48-channel reference](BRESSLOFF_WIDER.md) supplies a Euclidean
residual converted by the square root of the sampled slope ratio.

## A frequency-dependent check on one low projection

Here S is the **compressed** positive response derivative after exact
integration on the retained Fourier square, K is the Hermitian connectivity
matrix, and J = μKS − I. For z = S w the response form
C = S⁻¹ − μK satisfies Cz = −Jw. This identity avoids numerically inverting
the slope. Split the square into the low indices |i|, |j| ≤ 99 and the
remaining high indices H. Only the modes inside this square are tested.

For each high radius r the continuous aperture estimate in the
[joint study](BRESSLOFF_JOINT.md) bounds the lateral diagonal by

    τ(r) = 0.2 √(2/π) / √(r² − 64) + 0.3 exp(−32).

We use an upper local eigenvalue of 1.00000001 consistent with the
[96-channel check](BRESSLOFF_ANGULAR_ENVELOPE.md). Since S ≤ s I,
C_HH ≥ Γ with Γ(k) = 1/s − μ (1.00000001 + τ(rₖ)). Completing the
square gives the exact Schur form on the low projection of z as

    z* C z − (Cz)_H* C_HH⁻¹ (Cz)_H.

The vector z already contains a high component. Using only its low
component in the first term would invalidate this formula. Dividing by
w*Sw, the first term differs from −λ by at most the transferred residual
R. Bound the square root of the subtracted term in the same units by

    |λ| ‖Γ⁻¹ᐟ² w_H‖ / √(w*Sw) + R / √(a min Γ),

where a is the slope floor. The first term retains each high mode's
individual weight. The second covers the unknown direction of the residual.
The report compares this correction with using only the worst high margin.

A positive lower bound excludes negative energy for **all high completions
of this particular low vector**. Other low vectors can have different signs.
The test assumes the floating-point inputs and estimates, without interval
verification. It cannot certify the full spectrum, an exact stationary
solution, or stability in the continuum.

## Replay

Extract the 1.15 and 1.16 arrays into their corresponding directories.
The input reports and vectors must describe the same solves.

```powershell
python tools/bressloff_rate_budget.py --fields Figure38-115 --polished Figure38-116/angular_polish --out replay/rate-budget.json
python -m unittest discover -s tools -p test_bressloff_rate_budget.py
```
