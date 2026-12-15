# Which roll gains stability in Figure 38?

See the [higher-gain roll tests](BRESSLOFF_ROLL_LIMIT.md) for additional
instability boundaries and a sampling-dependent change of sign.

The scalar roll gains stability in this calculation. The even contoured
roll keeps a growing transverse mode at every sampled gain. Its **second**
transverse rate crosses zero in the opposite direction. A change in the
sign of one eigenvalue can therefore be misleading.

[Bressloff et al. (2001), §6(c)](https://doi.org/10.1098/rstb.2000.0769)
give one schematic for both even cases. Figure 38 assumes a positive triad
coefficient η. It gives no numerical threshold or sigmoid parameters.
The [author manuscript, §6.3](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf)
infers a positive contoured cubic gap from the positive even third harmonic
in Figure 37. Substitution in Eq. 6.9 gives the [opposite sign](BRESSLOFF_SELECTION.md).
The [previous check](BRESSLOFF_AUDIT.md) tested the direct cubic term.
Here we include the shifted logistic response and the modes driven by its
quadratic term. Neither restores the contoured prediction at the tested
settings.

## What the paper specifies

Figure 37 refers back to Figures 17 and 16a. We use lateral widths 1 and
3, relative inhibition 1, angular half-width π/3, β/W₁ = 0.4 and
α/(σ₁ W₁) = 1. We use the half-line transform in manuscript Eqs. 3.18–20.
The local widths 20° and 60° with equal nominal strength come from Figure
14. Combining these illustrations is an assumption. We compare integration
over one axial interval with periodized Gaussians. The scalar control keeps
only p = 0 with the orientation-averaged lateral kernel and Figure 18
strength β/W₀ = 0.4. This omits the higher angular harmonics of the
non-contoured branch.

Subtract the resting value of the logistic in manuscript Eq. 2.2, divide
out its initial slope and set z = γa/2, b = tanh(γζ/2). In decay time
units the unforced field is

    z' = −z + (1+e) K F(z),     e = μ/μc − 1
    F(z) = tanh(z)/(1−b tanh(z)) = z + b z² + (b²−1/3) z³ + …

K has critical eigenvalue 1. We use unit-RMS angular eigenvectors and
complex Fourier amplitudes of z. Rates and amplitudes in this normalization
cannot be read as coordinates from the printed diagram. In particular e
is a relative excess. The manuscript uses Λ = μ − μc.

## Cubic feedback

Let u, v, w denote the eigenvectors for the three critical wave vectors
k₁, k₂ and k₃ at 120°. Write brackets for an axial mean. For each wave
vector s let T(s) = (I−K(s))⁻¹ K(s) on the orthogonal complement of
critical modes and zero on those modes. At k₁+k₂ = −k₃ this removes w,
whose projection already drives the quadratic resonance. Solving for the
second-order field and feeding it back through the quadratic response gives

    A = 2 ⟨u² [2 T(0)u² + T(2k₁)u²]⟩
    B = 4 ⟨u² T(0)v² + uv [T(k₁+k₂)uv + T(k₁−k₂)uv]⟩
    a = (1−3b²) ⟨u⁴⟩ − b² A
    d = (1−3b²) [2⟨u²v²⟩ − ⟨u⁴⟩] + b²(A−B)
    η = 2b ⟨uvw⟩

For a supercritical roll, R² = e/a and the two transverse rates at cubic
order are −d R² ± |η| R. Manuscript §6.1 takes σ₂ of order √(μ−μc).
Under that scaling the b² feedback is higher order. The calculation here
retains it for fixed b and uses the full field to test the truncation.

| Branch | a | d | η/b |
|---|---:|---:|---:|
| Finite contoured | 1.51668 − 11.65939 b² | −0.028721 − 1.35879 b² | 0.06558 |
| Wrapped contoured | 1.51358 − 8.31552 b² | −0.024442 − 0.84785 b² | 0.04967 |
| Scalar | 1 − 104.93268 b² | 1 − 123.70604 b² | 2 |

For the finite case A = 7.10934 and B = 8.55430. Both contoured gaps
stay negative throughout the supercritical cubic regime. The first
coefficient in each gap differs in magnitude from the [unit-fundamental
overlap](BRESSLOFF_SELECTION.md) by the fourth power of the normalization.
At 24, 48 and 96 angles the two gap coefficients agree within 10⁻⁶.

Both coefficients of d also stay negative in 18 separate contoured
checks. We vary one setting at a time about the finite case, plus one
combined preset control.

- β/W₁ takes 0.001, 0.01, 0.05, 0.1, 0.2, 0.6 and 0.8. The last doubles
  the two-ray weight as discussed in the [concordance](BRESSLOFF_SOURCE_CONCORDANCE.md).
- Relative inhibition takes 0.12, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75 and
  0.9 within the Figure 16b sweep, keeping the Figure 17 spread.
- Fixed q takes 1 and 1.013, close to the rounded and first-order critical
  values. Each fixed cell uses its own linear threshold.
- The wrapped preset uses widths 1 and 1.5 with absolute β = 0.35.

## Full field and the smaller crossing

The [solver](../tools/bressloff_exchange.py) finds an even stationary
roll by Newton iteration. The derivative F′ is positive. Multiplying
the perturbation by √F′ gives a symmetric linearization. Each transverse
Fourier index j is independent because the roll depends only on the first
spatial phase. We retain all harmonics on one periodic cell. At j = 0
we identify the translation by its overlap with the phase derivative.
At j = 1 we compute the top two rates separately, including their
degeneracy at b = 0. For higher j a bound using max F′ times the top
kernel eigenvalue skips blocks that cannot raise the remaining maximum.
Negative j follows by complex conjugation.

For b = 0.01 the [report](../reports/bressloff-exchange.json) gives
these zero crossings on the finer grid.

| Branch | Excess e | Rate crossing zero | Other rate in the pair |
|---|---:|---|---:|
| Finite contoured | 0.0002491251 | smaller, upward | +0.000016660 |
| Wrapped contoured | 0.0002031872 | smaller, upward | +0.000011428 |
| Scalar | 0.0003793841 | larger, downward | −0.000741248 |

The scalar leading rate falls from +0.00003901 at e = 0.0003 to
−0.00006706 at e = 0.0005. The remaining nontranslation rates are
negative there. In contrast, the finite contoured leading rate at
e = 0.001 is +0.00008797. The cubic estimate with feedback is +0.00003589.
The sign survives even when the magnitude has become unreliable.

We sampled b = 0, 0.01 and 0.1 and e = 10⁻⁶, 10⁻⁵, 10⁻⁴, 0.001,
0.005 and 0.01 for each contoured kernel. All 72 leading transverse
rates are positive across the two grids. Raising the cell from 17²
to 33² spatial samples and angles from 24 to 48 changes these rates by
at most 1.14 × 10⁻⁸ and the three crossing locations by less than 10⁻¹¹.
The scalar control uses one angular bin. The maximum stationary residual
is below 3 × 10⁻¹⁴. On the finer grid the translation rate has magnitude
below 2 × 10⁻¹² and the normalized differentiated mode has residual below
6 × 10⁻⁷.

The negative gap rules out the stated contoured exchange at cubic order
for these conventions. The finite-amplitude samples do not exclude an
intervening or later bifurcation. This test does not continue the
rectangular branch, prove hexagon stability, or address larger domains.
The scalar crossing confirms only the roll side of the schematic.

## Reproduce

Use Python with NumPy and SciPy. No private inputs are needed.

```powershell
python tools/test_bressloff_exchange.py
python tools/bressloff_exchange.py --out "$env:TEMP/bressloff-exchange.json"
Get-FileHash "$env:TEMP/bressloff-exchange.json", reports/bressloff-exchange.json
```
