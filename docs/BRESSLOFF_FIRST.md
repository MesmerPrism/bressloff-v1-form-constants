# First unstable square repetition of two unequal fields

The [earlier measurements](BRESSLOFF_MULTICELL.md) followed a promising direction beyond eight cells. This study tests all nonzero directions up to the first positive rate on the sampled periodic grids. It concerns a pair of finite-kernel, even orientation solutions of the [shifted logistic model](BRESSLOFF_RECTANGLE.md) with offset 0.01.

## Reading the result

The first growing sectors occur at **91 × 91** repetitions for X/Y = 0.25 and **63 × 63** for X/Y = 0.50. Both are the earliest sizes within the full discrete search. At each transition the growing representatives are (2,1) and (1,D − 1), with their complex conjugates. These correspond to perturbations at +30° and −30° relative to the first wave. The fastest directions in the long-wave limit are slightly different.

| X/Y | Last size with decay | First with growth | Rate just below | Rate at first growth |
|---:|---:|---:|---:|---:|
| 0.25 | 90 | 91 | −2.62 × 10⁻¹⁰ | +4.00 × 10⁻⁹ |
| 0.50 | 62 | 63 | −3.94 × 10⁻⁸ | +3.34 × 10⁻¹⁰ |

Rates in the table are the repeated checks of (2,1) on 19 × 19 sites with 48 orientations. The other representative has the same sign in all four cases. Full enumeration applies to the coarser grid only. At the first positive rates the estimated growth times are hundreds of millions to billions of decay time units. Initial growth is a statement about stability, with little implication for the appearance over a short simulation.

| X/Y | Total sectors | Angular bound | First shell | Second shell | Direct decay | Growing |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 255,255 | 227,381 | 26,314 | 1,540 | 16 | 4 |
| 0.50 | 85,281 | 81,185 | 3,876 | 216 | 0 | 4 |

Reducing common factors and conjugates leaves 106,441 and 35,557 distinct shifts. We also independently checked the full 4,056-dimensional matrix at each of the eight near-crossing probes. Factorization succeeded below each crossing and failed above it, matching the signs from the direct eigensolver.

Here D is the number of copies along **each** lattice direction, with equal counts on both axes. The base lattice has a 120° reciprocal angle. The search holds the spatial discretization of each copy at 13 × 13 and uses 24 orientations. Each larger field admits new disturbances whose phase advances by 2πi/D and 2πj/D per cell. The pair (i,j) identifies a Fourier sector. Only (0,0) belongs to the single-cell problem, which already has two nearly neutral translations. Larger D values need not admit the same disturbances unless one divides the other.

The [report](../reports/bressloff-first.json) records the number of sectors settled at each stage. The five multiplicities in each row include conjugate sectors and sum to D² − 1. Growing representatives are listed once per conjugate pair. The [long-wave calculation](BRESSLOFF_CURVATURE.md) describes the continuous angular limit. A direction maximizing a continuous coefficient need not be allowed on a particular finite domain.

## How to check every direction

The [implementation](../tools/bressloff_first.py) uses a definiteness test. The negative of the symmetric growth operator is I − μ R K R with R the square root of the response slope. Congruence by the invertible diagonal R⁻¹ preserves the number of negative eigenvalues. Hence decay follows from positive definiteness of

    A = D₀ + V
    D₀ = (1 − b²) I − μ K
    V = (cosh z − b sinh z)² − (1 − b²) = (sinh z − b cosh z)² ≥ 0.

K is the unnormalized spatial and angular operator. D₀ splits by spatial frequency, while V acts pointwise in the cell. The eigenvalues of A itself are not the growth rates. For the latter we return to the original symmetric operator. A common factor in D, i and j leaves the phase advances unchanged, so the script solves each reduced fraction once. The parity of the larger FFT grid only matters at a Nyquist line. With 13 sites per cell this line requires a half-integer shift, which always has an even reduced denominator.

### Outer frequencies

In centered residue coordinates both offsets lie between −½ and ½. The maximum possible physical wave number on the grid is below 12. Outside radius 1.8 we bound D₀ below by 0.020, and outside 2.55 by 0.040. To check these constants, sample the angular matrix at 341 radii and 41 directions within a single orientation bin. A bin shift permutes the channels. Test the larger of the two gains. At a Nyquist line the averaged kernel obeys the same bound by convexity.

For the Gaussian difference in the lateral multiplier, the norm of the wavevector gradient is at most 0.2(1 + 3)/√e < 0.5. The second directional derivative has magnitude at most 0.2(1 + 9) = 2. Thus the corresponding angular second derivative is bounded by 2r² + 0.5r. Bilinear interpolation of the matrices has operator error at most

    [2 Δr² + (2 × 12² + 0.5 × 12) Δθ²] / 8.

The maximum eigenvalue of the interpolant cannot exceed the largest vertex eigenvalue. The angular quadrature has positive weights summing to one, so the same derivative estimates apply to the implemented finite sum.

### First projection

Take the 14 nearest frequencies and the two leading angular eigenvectors per frequency. Verify the omitted spatial radii and third angular eigenvalues. Write the trial vector as p + q, with p in this 28-dimensional space and q orthogonal to it. On q, D₀ exceeds 0.020. Reserve 0.00001 of this bound and call the remainder a. Minimizing

    a ‖q‖² + ⟨p + q, V(p + q)⟩

over unrestricted q gives the lower bound ⟨p, aV/(a + V) p⟩. When the resulting small matrix is positive with the numerical guard, every perturbation in the sector decays.

### Fourier shells and direct checks

For each remaining sector, keep every angular component at spatial indices with i² − ij + j² ≤ 7, then ≤ 9 if necessary. After adding the centered fractional shift the omitted radii exceed 1.8 and 2.55 respectively. Denote the retained space by P. With exterior lower bound g and V nonnegative, the Schur complement on P is bounded below by

    P A P − [P V² P − (P V P)²] / g.

The term in brackets is the exact product of the two off-diagonal blocks. It is independent of the sector shift. The program checks the lower matrix by Cholesky factorization with a 10⁻¹¹ guard. Failure to clear a bound triggers another check. A growing direction requires a positive Rayleigh rate on the original symmetric operator. For unresolved negative rates the program factors the full 4,056-dimensional congruent matrix. Direct sector solves repeat near the crossing on 19 × 19 sites with 48 orientations.

The bounds use ordinary double-precision arithmetic. They provide a numerical check on these discrete fields. They do not prove a continuum threshold, address every rectangular aspect ratio or establish a perceptual effect.

## Reproduction

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python tools/bressloff_first.py --out "$env:TEMP/bressloff-first.json"
Get-FileHash "$env:TEMP/bressloff-first.json", reports/bressloff-first.json
python -m unittest discover -s tools -p test_bressloff_first.py
```
