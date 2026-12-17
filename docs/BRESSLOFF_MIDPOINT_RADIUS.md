# Figure 38 · One fixed-point radius across all gains

We want to know how far the [centered approximate path](BRESSLOFF_MIDPOINT_EVEN_PATH.md)
could lie from a continuous family of exact solutions on the same
grid. The following argument is conditional on the estimates holding
uniformly. The numerical report does not enclose roundoff errors.

## Estimating the change of the Jacobian

All field norms below are root mean square norms. Write N for the
number of sites per axis, M for the orientation count, L for Fourier
lifting, P for its adjoint and K for the convolution. The response
has second derivative bounded in magnitude by

    D₂ = 4 / (3√3 (1 − b²)).

For fields u and w, the difference between the two Jacobians
applied to a vector v is μKP acting on the pointwise product
(f′(Lu) − f′(Lw)) Lv. Each spatial Fourier coefficient of this
product has angular ℓ¹ norm at most M D₂ ‖u − w‖ ‖v‖ by the
triangle and Cauchy–Schwarz inequalities. L preserves RMS norms.

Let a be the largest Euclidean column norm of any angular Fourier
block of K. Multiplication by a block converts the angular ℓ¹
estimate to an ℓ² estimate with factor a. Parseval over the N²
retained frequencies and division by √M for the angular RMS norm
give the Lipschitz estimate

    C = μ_max N √M a D₂.

## Uniform contraction

Let p(t) denote the approximate field, Fₜ the stationary equation,
and Jₜ its derivative at p(t). In the even subspace the
[inverse estimate](BRESSLOFF_MIDPOINT_COERCIVITY.md) gives
‖Jₜ⁻¹‖ ≤ 1/q with q = sτ. Take the smallest q and largest C and
residual estimate η over the entire interval. Use a single radius
r = 2η/q and the centered map

    Gₜ(z) = z − Jₜ⁻¹ Fₜ(p(t) + z).

Taylor's inequality gives ‖Gₜ(z)‖ ≤ (η + Cr²/2)/q for ‖z‖ ≤ r.
The Lipschitz factor there is at most Cr/q. Both inequalities
are strict at the required thresholds when η > 0 and
q > √(2Cη). The implementation checks each inequality separately.

Under these assumptions the iterates from z = 0 are continuous
in t and converge uniformly. Their limit therefore gives a
continuous correction to p(t), unique inside each ball. This
argument applies only to the fixed inversion center and the
specified finite discretization. It gives no global uniqueness
or continuum conclusion.

## Checks

The calculation requires complete closed-interval coverage.
Tests reject gaps down to a single floating-point increment
and include a case where separate intervals pass but their
combined uniform radius fails.
