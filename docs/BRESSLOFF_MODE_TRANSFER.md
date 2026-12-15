# Figure 38 · Separating integration error from spectral error

The two [saved 96-orientation modes](BRESSLOFF_ANGULAR_KRYLOV.md) have
small negative rates. How much does their residual increase if we replace
both the sampled response and the angular aperture rule by integrals?
The field, orientation channels, spatial Fourier square and Bloch shift
stay fixed. The [report](../reports/bressloff-mode-transfer.json) estimates
this increase for each vector separately.

| N | Slope error on the mode | Aperture error on the weighted mode | Integration allowance | Total residual bound |
|---|---:|---:|---:|---:|
| 243 | 1.33 × 10⁻¹² | 2.12 × 10⁻¹² | 3.82 × 10⁻¹² | 2.37 × 10⁻⁸ |
| 279 | 7.53 × 10⁻¹³ | 2.08 × 10⁻¹² | 3.07 × 10⁻¹² | 2.32 × 10⁻⁸ |

The added allowances are much smaller than the original eigenpair
residuals. Each slope entry shows the measured 3N to 10N difference.
The integration allowance also includes the analytic alias tail.

## Spatial response

Let S denote multiplication by the response derivative followed by Fourier
projection. The finite matrix uses the derivative's Fourier coefficients
only at differences |i|, |j| ≤ N−1. For a trigonometric field u with
coefficients c, choose h > 0 so that

    B = sum |c(i,j)| sinh(h (|i| + |j|)) < 1.4.

This bounds |Im u| in the complex product strip, separately for each
orientation. For bias b, the derivative equals
sech²(u − atanh b) / (1 − b²), so its magnitude there is bounded by
L = 1 / ((1 − b²) cos² B). Its Fourier coefficients are bounded by
L exp(−h (|i| + |j|)) by shifting each integration contour.

On a p × p response grid, p > 2(N−1), each omitted coefficient can
alias into at most one difference index. At least one of its coordinates
has magnitude ≥ p−N+1. Summing over the union of the two tails gives

    4 L exp(−h (p−N+1)) coth(h/2) / (1 − exp(−h)).

This bounds the convolution norm by the sum of absolute coefficients.
Use p = 10N. We compute the difference between 3N and 10N twice, once
by summing absolute coefficients for a uniform bound ε after adding
the tail, and once by applying that signed difference to the unit vector v
to get a smaller action bound d after adding the same tail.

## Aperture integration

At each actual shifted radius r choose an ellipse with parameter exp(h).
On it the imaginary part of the projected wave number is bounded by
t = r sinh(π sinh(h)/3). Truncating the Chebyshev expansion after degree
2m−1, exactness and positivity of the m-node Gauss rule give a diagonal
error at most

    1.6 exp(4.5 t² − 2mh) / (1 − exp(−h)).

The real integral and quadrature sum are both in [0, 0.2], so we cap
this estimate at 0.2. Add 0.2 exp(−50) for the discarded Gaussian window.
Call this diagonal E. The action bound uses ‖E S₃ v‖, where S₃ denotes
the 3N projection. It retains the small weight of the mode at large radii.

## Combined residual

Write J = μ K S − I and use subscript 3 for the computed system.
The unweighted change in Jv is at most
A = μ (‖E S₃ v‖ + (‖local‖ + 0.2) d). Let a be the slope floor from
the largest sum of absolute field coefficients, s the slope ceiling and
g = ⟨v,S₃v⟩. The S-metric residual divided by the S-norm of v is at most

    sqrt((a+ε)/(a−ε)) × original metric residual + sqrt(s/(g−ε)) × A.

Indeed the two metrics differ by at most ε in operator norm, and both
have lower bound a. The second term alone is the integration allowance.
Since K is Hermitian and S positive, the changed Jacobian is self-adjoint
in the changed metric. For exact arithmetic the total residual bounds
distance to *some* eigenvalue. The computations use floating point and
no interval arithmetic. The bound leaves the stationary root, omitted
spatial modes, continuous orientation limit and spectral ordering open.

## Replay

Extract the seven arrays into `Figure38-115/`. Run from the project root.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_mode_transfer.py --fields Figure38-115 --out replay/mode-transfer.json
python -m unittest discover -s tools -p 'test_bressloff_mode_transfer.py'
```
