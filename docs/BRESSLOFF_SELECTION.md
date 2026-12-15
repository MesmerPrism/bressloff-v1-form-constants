# Stability of the illustrated contoured branches

The [independent calculation](../tools/bressloff_selection.py) and
[local report](../reports/bressloff-selection.json) distinguish the
existence of a pattern in [Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769)
from its stability on a fixed lattice near onset. The numerical results
support the square-lattice roll selection and the odd cubic stability
test. The even contoured roll exchange in Section 6(c) conflicts with the
sign obtained from Equation 54. A coefficient scale inferred from Figure
37 explains most of the magnitude discrepancy in Figure 39 without
changing this conclusion.

| Figures | What the equations support |
|---|---|
| 31, 32 | Both square solutions exist. Each has one growing amplitude direction. A single roll on the same square lattice is stable modulo translation, as in Section 6(b). |
| 35 | The even π planform exists. The positive normalized sigmoid factor selects the zero phase. Reversing the quadratic factor exchanges the favored phase. |
| 36 | The odd triangle and hexagon share a cubic amplitude. A centered tanh response selects the zero hexagon conditionally. The triangle requires a different higher-order sign in this regime. |
| 37, 39 | The signs of the third angular harmonics agree. A shared local spectral gap close to 0.1 accounts for the panel scales. |
| 38 | The contoured cubic overlap yields no positive roll exchange. A non-contoured constant angular profile does exhibit the exchange. |
| 40 | The odd cubic equations predict unstable rolls and patchwork quilts near onset. The source leaves the hexagon versus triangle choice dependent on higher-order terms. |

In the [full field calculation](BRESSLOFF_TWOMODE.md), a third wave
grows on the odd two-wave branch very close to onset. At 1.2% above
onset it decays on the same periodic cell. This change limits how far
the cubic stability result can be extrapolated.

These are statements about the specified amplitude equations. The
[retinal comparison](BRESSLOFF_REFINEMENT.md) addresses a different
question about the geometry of the illustrated states. No acceptance
criterion or preset in the Rust report has changed.

## Sign of the hexagonal cubic gap

Fix the coefficient of cos(2φ) or sin(2φ) at one as in Equations 30–32.
For a real angular profile u, write γ(θ) for the mean of
u(φ)² u(φ−θ)² over one axial period, absorbing the common positive
cubic prefactor. Define d = 2γ(120°) − γ(0). To first order, only the
third harmonic correction contributes to this difference. The constant
and fourth angular harmonics of the squared profile determine the
overlap at this order.

```text
even   γ(θ) = [2 + cos(4θ) + 4β u₃⁺ cos(4θ)]/8 + O(β²)
odd    γ(θ) = [2 + cos(4θ) − 4β u₃⁻ cos(4θ)]/8 + O(β²)
even   d = −β u₃⁺ + O(β²)
odd    d = +β u₃⁻ + O(β²)
```

In particular, cos(480°) = −1/2. Equations 49, 54 and 56 therefore
give **negative gaps in both cases** when u₃⁺ > 0 and u₃⁻ < 0. This
agrees with Equation 63 for the odd case. Section 6(c) instead concludes
that the even gap is positive. We cannot reconcile that conclusion with
the preceding overlap formula. Multiplying u by any real nonzero c
scales d by c⁴ and preserves its sign.

Using the finite angular kernel described below, direct centered
differences of the overlap at β = 0 give slopes −0.05824 and −0.27041.
The numerical and algebraic slopes agree to within 10⁻⁹. Equation 53
also predicts a positive even triple-overlap slope of 0.14996. Odd
reflection symmetry eliminates the quadratic term.

## Independent angular solution

The solver diagonalizes the finite Fourier form of Equation 26 in
separate reflection sectors. It uses the orthonormal constant and
√2-scaled cosine or sine basis, with the corresponding constant-mode
matrix factors. The stationary wavenumber solves the derivative of the
leading eigenvalue using the Bessel-transform derivative. Both parity
maxima are compared at the same spread. Direct trigonometric quadrature
evaluates Equations 49 and 52. The retained harmonics are 4, 8, 16 and
32. Raising the cutoff from 16 to 32 changes q and the reported overlaps
by less than 10⁻¹².

The finite kernel integrates Equations 14–15 on [−π/2, π/2] with
measure dφ/π, 256 Gauss–Legendre nodes and the illustrative local widths
20° and 60° of Figure 14. Figures 16 and 17 specify lateral widths 1
and 3, β/W₁ = 0.4 and spread zero for odd or π/3 for even. The wrapped
control uses the repository's normalized periodic Gaussian coefficients
at those same lateral settings. The preset control uses the wrapped kernel
with lateral widths 1 and 1.5 and absolute β = 0.35. This combination
of Figure 14 local widths and the later lateral panels is a stated
model choice. The panels do not establish a unique joint parameter set.

| Kernel | Parity | q | 2γ(90°) − γ(0) | 2γ(120°) − γ(0) | Triple overlap |
|---|---|---:|---:|---:|---:|
| Finite | Even | 1.00360 | 0.37308 | −0.007196 | 0.011612 |
| Finite | Odd | 1.04581 | 0.38258 | −0.019575 | 0 |
| Wrapped | Even | 1.00585 | 0.37481 | −0.006118 | 0.008788 |
| Wrapped | Odd | 1.05044 | 0.38382 | −0.019777 | 0 |
| Preset | Even | 1.46774 | 0.37536 | −0.003156 | 0.005410 |
| Preset | Odd | 1.56047 | 0.38070 | −0.012572 | 0 |

The signs persist across β/W₁ = 0.001, 0.01, 0.1, 0.2, 0.4 and 0.6
for each kernel and parity. The [existing calibration](../reports/paper-calibration.json)
has preset gaps −0.003053 and −0.013222. Higher angular harmonics and
the updated q move the values without reversing the predictions.

### Why the coefficient plots differ

Equation 32 gives u₃ = (Ŵ₂ ± Ŵ₄)/(W₁ − W₃). With numerator x and
panel ordinates y, least squares for the inverse gap gives
W₁ − W₃ = (x·x)/(x·y). Figure 37 yields 0.1000002 from 95 samples.
Applying that same gap to 105 Figure 39 samples gives RMS error 0.0000444.
Estimating it separately on Figure 39 gives 0.100011. The rounded value
0.1 performs similarly. By comparison the finite kernel gives gap
0.159477 with Figure 39 RMS 0.12686 and the wrapped kernel gives gap
0.560619 with RMS 0.27952.

This is a descriptive scale estimate after inspection of both panels.
The gap alone cannot identify the local kernel. If all Wₘ and β are
rescaled together, Equation 26 keeps the same eigenvectors and the
products βuₘ are invariant. The inferred gap does not enter the spectral
or amplitude calculations.

## Amplitude and phase checks

Real-coordinate finite differences of the two- and three-complex-mode
systems test growth parameters 0.0005, 0.001 and 0.002. The report
records residuals, eigenvalues and counts above and within 10⁻⁹ of zero.
With a = γ(0) and e the magnitude of the quadratic coefficient, the
largest transverse eigenvalue at roll amplitude R is −dR² + eR. For
d < 0 it stays positive. For the control u = 1, a = γ(120°) = 1
and e = 0.01, rolls gain stability at growth 0.0001 and hexagons lose
stability at 0.0004. The Jacobian calculation resolves both changes.
The schematic diagram supplies no calibrated growth axis.

For odd modes the solver independently enumerates the 30 permutations
of the resonance conjugate to z₁ z₂² z₃². It solves the cubic forcing
at each intermediate wave vector on the noncritical subspace and adds
the direct fifth-order projection. With unit-RMS critical vectors and
the tanh coefficients −1/3 and 2/15, the resonant coefficient is
95.57606 for the finite kernel, 92.32385 for the wrapped kernel and
107.93249 for the preset. The last differs from the earlier
[spatial projection](../reports/bressloff-refinement.json) by 0.000019
or less. Moving from 16 to 32 harmonics changes the estimates by less
than 10⁻⁹. This normalization differs from the unit fundamental used
in the overlap table.

The odd Jacobian uses the cubic terms and this one phase-sensitive
quintic term. Other higher orders, spatial sidebands and secondary
bifurcations are outside the calculation. The positive sign favors the
zero hexagon under the convention in
[Nonlinearity 14, Table 21](https://case.edu/artsci/math/thomas/BressloffCowanGolubitskyThomas2001Nonlinearity.pdf).
The [previous response sensitivity check](BRESSLOFF_REFINEMENT.md)
demonstrates that the sign can change while lower orders stay fixed.

## Reproduce locally

Run from the implementation repository with NumPy and SciPy installed.
The script reads the calibration and refinement reports. The optional
numeric targets used by the [stability diagnostics](stability.md) enable
the Figure 37 to 39 comparison. Without them the scale comparison is
marked unavailable and the remaining calculations still run. The report
stays local.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_selection.py --out "$env:TEMP\bressloff-selection.json"
Get-FileHash "$env:TEMP\bressloff-selection.json", reports/bressloff-selection.json
python -m unittest discover -s tools -p "test_bressloff_selection.py"
```
