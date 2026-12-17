# Figure 38 · How closely does a curve through the five patterns solve the field equation?

At 45 spatial sites per axis and 72 orientations, the same
[five patterns](BRESSLOFF_MIDPOINT_SEGMENT.md) appeared in two
continuation runs. We used the five fields from the ascending run
to construct one continuous curve with no further corrections.
Across 1.032% to 1.270173% above onset, the estimated root mean
square (RMS) residual stays below **5.16 × 10⁻⁹**. This conditional
estimate uses threefold spatial sampling of the response.

The residual measures how far the equation is from balance. Converting
it to a distance from an exact solution requires further control of
the linearized operator. A curve of approximate solutions could still
pass near a fold or between distinct branches.

## Four checks between the original samples

We evaluated the stationary equation directly halfway between each
pair of consecutive gains. The calculations used the interpolated
fields as given, with no translation or Newton step.

| Gain above onset | RMS residual | Largest absolute residual |
|---:|---:|---:|
| 1.061772% | 1.19 × 10⁻¹⁰ | 5.16 × 10⁻¹⁰ |
| 1.121315% | 5.15 × 10⁻¹¹ | 2.21 × 10⁻¹⁰ |
| 1.180858% | 5.19 × 10⁻¹¹ | 2.20 × 10⁻¹⁰ |
| 1.240401% | 1.22 × 10⁻¹⁰ | 5.12 × 10⁻¹⁰ |

## Estimating the residual between all samples

Write t for a parameter from −2 to 2 with gain affine in t. The
quartic u(t) interpolates the stored fields at the five integers.
Let F(t) denote the stationary residual at u(t). For any unit vector
in the RMS inner product, apply the scalar Lagrange remainder formula
to the projection of F onto that vector. Taking the supremum over
directions gives

```text
sup ||F|| ≤ (21/8) max_i ||F(t_i)|| + (24/5) sup ||F⁽⁵⁾|| / 5!
```

On each of the four unit intervals we write the five cardinal
polynomials in the degree-four Bernstein basis. The basis functions
are nonnegative and sum to one. The maximum absolute column sum of
the coefficient matrix bounds the sum of absolute cardinal values
by 21/8. Using the degree-five basis for the nodal product similarly
gives 24/5.

The pointwise response has derivatives
f⁽ᵏ⁾(x) = (1 − y²) Pₖ(y)/(1 − bias²) with
y = tanh(x − atanh(bias)). Starting from P₁ = 1, use
Pₖ₊₁ = (1 − y²) Pₖ′ − 2y Pₖ. Absolute coefficient sums of
1, 2, 8, 40 and 256 bound the first five polynomials on [−1,1].

For each component on the 135 × 135 response grid, Bernstein
coefficients bound the derivatives of the lifted quartic. We
combine those bounds with the response derivatives using the
partial Bell polynomials. We take the RMS only after forming the
products and sums at each component. The fifth derivative of u
itself vanishes. The affine gain multiplier contributes two terms,
the maximum gain multiplier times the fifth response derivative
and five times the magnitude of its slope times the fourth.

Fourier lifting preserves the normalized norm and truncation
contracts it. We bound the convolution by the sum of the local
spectral norm and the largest absolute diagonal multiplier.
The resulting fifth derivative estimate is 1.288 × 10⁻⁷ rounded up.
The calculation assumes ordinary floating-point errors are negligible.
It leaves convergence of the discretization and existence of an exact
connecting branch open.

## Reproduction

The [report](../reports/bressloff-midpoint-tube.json) records the
input hashes, half-step checks and derivative estimates. The tool
verifies the segment report after normalizing line endings, matches
the five sidecars and checks each binary field digest. Run from
the repository root with the generated study folders alongside it.

```text
python tools/bressloff_midpoint_tube.py --repo-root . --study-root . --segment-report reports/bressloff-midpoint-segment.json --out reports/bressloff-midpoint-tube.json --pause Figure38-123/PAUSE Figure38-124/PAUSE Figure38-125/PAUSE
```
