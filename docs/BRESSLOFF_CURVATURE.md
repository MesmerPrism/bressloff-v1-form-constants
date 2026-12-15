# Which long waves disrupt unequal triads?

The [multicell test](BRESSLOFF_MULTICELL.md) found a growing disturbance
with Fourier residue (2,1) for both unequal patterns. This direction lies
close to the maximum long-wave growth rate for each pattern. The second
pattern is vulnerable over a much wider range of directions.

We measure the angle θ of the perturbation wavevector from the first wave
of the triad. Opposite directions are equivalent, so we use angles from
−90° through +90°. If the wavevector has length ε times the critical
wavenumber, the leading growth rate at small ε is approximately C₊ ε² per
model decay time. The table gives C₊ on the 19 × 19 grid with 48 orientations.

| X/Y | Growing directions | Fastest directions | Maximum C₊ | C₊ at 30° |
|---:|---|---:|---:|---:|
| 0.25 | 24.774° < abs(θ) < 37.829° | ±31.301° | 0.00114127 | 0.00109574 |
| 0.50 | abs(θ) < 66.720° | ±34.441° | 0.02994026 | 0.02933455 |

The reciprocal lattice vectors in units of the critical wavenumber are
(1, 0) and (−1/2, √3/2). On a D × D repetition the residue (2,1) therefore
has θ = 30° and ε = √3/D. It reaches 96.0% and 98.0% of the respective
maxima in the long-wave approximation. Its mirror (1,−1) points at −30°.
The second translation mode decays in every direction in this calculation.
The comparison holds at equal wavevector length. At a finite repetition
count the allowed directions and lengths are linked. The quadratic term
alone cannot predict the first unstable repetition count or the final
pattern after growth.

## Translation modes

The [calculation](../tools/bressloff_curvature.py) uses the same positive
unequal stationary solutions, shifted logistic bias 0.01 and finite
contoured kernel as the multicell test. At zero Bloch shift a small
displacement of the pattern along either Cartesian axis gives a nearly
neutral mode. These two modes are separated from the damped shape modes.
Let T contain orthonormal versions of the two translations, weighted
by the square root of the logistic slope. We identify them by projecting
the weighted spatial derivatives into the leading two-dimensional
eigenspace. Their odd parity under joint spatial inversion fixes the
phase convention.

For a fixed direction, expand the symmetric Bloch operator as
H₀ + ε H₁ + ε² H₂. Only the diagonal lateral multiplier depends on the
shift. We differentiate the two Gaussian profiles under the same angular
quadrature used to build the kernel. H₁ maps the odd translations into
even modes, so the first-order matrix Tᵀ H₁ T vanishes. The quadratic
growth coefficients C₊ and C₋ are the two eigenvalues of

    Tᵀ H₂ T + (H₁ T)ᵀ W,
    where −H₀ W = H₁ T on the complement of the translations.

The second term measures the response of the damped modes. Four linear
solves, one per coordinate direction and translation, give this term for
every angle. The [report](../reports/bressloff-curvature.json) stores
both terms and their sum as coefficients of cos² θ, cos θ sin θ and
sin² θ.

## Continuous range of directions

Reflection about the first wave interchanges the two equal waves. Up to
numerical error, the diagonal entries of the quadratic matrix are affine
in u = sin² θ and its off-diagonal entry is g cos θ sin θ. We record an
upper bound on the eigenvalue change from dropping the residual entries
that violate this reflection.

The trace is negative at u = 0 and u = 1. Its linearity makes it negative
throughout, so C₋ is negative and C₊ is positive precisely where the
determinant is negative. The determinant is a quadratic in u. Its roots
give the endpoints in the table. The squared eigenvalue separation is
the squared difference of the two diagonal entries plus 4g²u(1 − u).
This quadratic is strictly concave for all four computed matrices. Hence
C₊ is concave in u and its maximum can be located by solving a single
derivative equation.

## Numerical scope

We repeated the calculation on a 17 × 17 grid with 24 orientations and
the 19 × 19 grid with 48 orientations. The largest change in the peak
angle was below 0.00003°. The boundaries of the growing intervals moved
by less than 0.0002°, and the peak coefficients changed by less than
4 × 10⁻⁷. Across both grids, the reflection residual bound was below
2.2 × 10⁻¹³ and the linear solve residuals below 4.2 × 10⁻¹³.

As an independent check of the derivatives and the elimination of damped
modes, we evaluated the original lateral multiplier at shifted wavevectors
and solved each Bloch eigenproblem directly. We used 30°, the predicted
peak angle, and 90° for each pattern on both grids. At ε = 1/1024,
1/2048 and 1/4096, the largest errors over both scaled eigenvalues and
all 12 cases were 5.46 × 10⁻⁴, 1.39 × 10⁻⁴ and 3.49 × 10⁻⁵ respectively.
For each scaled eigenvalue, taking four times the finest estimate minus
the middle estimate and dividing by three cancels the leading quadratic
step error. This extrapolation agreed with the calculated coefficients
within 3 × 10⁻⁷.

Finite grids give the translation modes tiny nonzero rates even at zero
shift, here below 1.1 × 10⁻¹⁴ in magnitude. We treat them as neutral for
the quadratic calculation. The results
estimate long-wave behavior in a translation-invariant field. On a fixed
grid the residual rate will eventually dominate as ε approaches zero.

## Reproduce

Run with NumPy and SciPy installed.

```powershell
python tools/bressloff_curvature.py --out "$env:TEMP/bressloff-curvature.json"
Get-FileHash "$env:TEMP/bressloff-curvature.json", reports/bressloff-curvature.json
python -m unittest discover -s tools -p test_bressloff_curvature.py
```
