# Figure 38 · An independent search for missed modes

The [long-wave estimate](BRESSLOFF_ANNULUS.md) requires a negative
upper bound on rates after projecting out the two sampled translations.
**None of the three shifted tests detected a rate ≥ −0.0015.**
The earlier [one-cell test](BRESSLOFF_FILTER.md) covers zero shift.

The stronger assumption that the largest rates are within 10⁻⁸ of
the measured ones also suffices for the long-wave calculation.
Only the common threshold −0.0015 enters the bound. This check targets
that threshold directly. It does not test the leading rates of the
294 uncompressed vertices in the [outer estimate](BRESSLOFF_CLOSURE.md).

## Polynomial experiment

Use the sampled 99 × 99 Fourier band, 297 × 297 response grid, 48
orientations and 96 aperture nodes at 10% above onset. The kernel and
corrected root are those of the [sampling study](BRESSLOFF_OVERSAMPLE.md)
of [Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).
For each shift build the same compression Q of the Jacobian J to the
orthogonal complement of the sampled translations in the response
slope metric S. The restricted operator is self-adjoint in that metric.

Use a separate Gaussian start per shift with seeds recorded in the
[report](../reports/bressloff-guard.json). Apply Q, then a Chebyshev
polynomial of degree 1,728 to QJQ rescaled from [−1.02, −0.00162]
to [−1, 1]. The lower endpoint follows from the one-cell local kernel
bound and nonnegative lateral term at every shift. The upper endpoint
is just above the largest measured compressed rate, −0.001632540.

| Phase advance in turns | Start norm before projection | Final norm | Final S norm |
|---|---:|---:|---:|
| (0.07, 0) | 686.78 | 471.72 | 428.23 |
| (0.07, 0.07) | 686.14 | 471.90 | 428.39 |
| (0, 0.07) | 686.80 | 472.04 | 428.53 |

Final translation overlaps were below 5.5 × 10⁻¹⁴. Use a conservative
acceptance ceiling of 10,000 for both final norms.

## Conditional sensitivity

At the threshold the polynomial argument is 1 + δ with
δ = 2(0.00162 − 0.0015)/(1.02 − 0.00162). The amplification
A = cosh(1728 arcosh(1 + δ)) exceeds 9.80 × 10¹⁵.
With S ≥ 0.60 I and ideal independent standard normal coordinates,
the initial coefficient on any fixed S-unit outlier has variance
at least 0.60. Using the [recurrence defect estimate](BRESSLOFF_FILTER.md)
and a union bound, the chance of missing any such outlier in these
three tests is at most

    3 √(2/(0.60π)) (10000/A + ε (1 + 1/δ)).

This gives 3.16 × 10⁻¹² rounded up in exact arithmetic. Assuming
absolute S-norm error ≤ 10⁻⁹ in the initial projection and at each
recurrence step gives **1.312 × 10⁻⁵** rounded up. That error
assumption is unverified. These are sampling bounds under an ideal
random model. They give no posterior probability for the spectrum,
no protection against a common implementation error and no
deterministic certificate.

## Replay

Use the same fields directory as for [the outer calculation](BRESSLOFF_CLOSURE.md)
and single-threaded BLAS.

    python tools/bressloff_guard.py --states fields --work replay/guard --out replay/guard.json
    python -m unittest discover -s tools -p test_bressloff_guard.py

To run the tests concurrently use --index 0, --index 1 and --index 2 in
separate processes without --out. Combine the measurement files with
--assemble --work replay/guard --out replay/guard.json.
