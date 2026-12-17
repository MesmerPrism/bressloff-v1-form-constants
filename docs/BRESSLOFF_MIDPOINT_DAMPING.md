# Figure 38 · Comparing three patterns at the same gain

At 1.032% above onset the positive and switched patterns share a
gain with the [midpoint solution](BRESSLOFF_MIDPOINT_EXTENSION.md).
We tested all three on the same 45 × 45 grid with 72 orientations,
evaluating the response on 135 × 135 sites. We allowed perturbations
with the same spatial period as the pattern.

| Pattern | Negative values | Near zero | Positive values |
|---|---:|---:|---:|
| Positive | −0.00182716 | 2 | 0.00207508, 0.00252602 |
| Switched | −0.00299252, −0.00177859 | 2 | 0.00240920 |
| Midpoint | None found | 2 | 0.00177859, 0.00238440, 0.00377637 |

The entries are eigenvalues of a symmetric quadratic form. Their
signs distinguish growth from damping. Measuring growth or decay
rates would require a generalized eigenvalue calculation.

## How to read the signs

Let S be the slope of the response acting on the retained field.
We lift the field to the finer grid, multiply by the local slope
and project back. For kernel K and gain μ, the linearization is
J = μKS − I. We work with the symmetric matrix H = −SJ = S − μSKS.
Since S is positive definite, a negative direction of H implies a
growing direction of J. We use ARPACK to seek the five lowest
eigenvalues of H, with a Krylov space of dimension 36.

All fifteen eigenpair residual norms were below 1.4 × 10⁻¹⁵.
We checked the identity H + SJ on independent vectors as well as
on the computed modes. For each pattern, two modes had eigenvalues
within 10⁻⁸ of zero. The norm of their projection onto the span
of the two translation derivatives differed from one by less than
10⁻¹². The other modes had projection norms below 10⁻¹².

The sample gives evidence for growing perturbations at the
positive and switched patterns. It leaves open whether the
midpoint has any growing directions outside the computed sample,
how the translation modes behave under changes of resolution and
what happens for longer spatial periods.

## Reproduction

Use the generated 1.19 and 1.25 fields and a fresh output path.
The script sets the numerical libraries to one thread. The three
initial vectors use seeds 125, 126 and 127 in table order.

```powershell
python tools/bressloff_midpoint_damping.py --branch-tools tools --branch-dir Figure38-119/branch_angular --midpoint Figure38-125/midpoint_extension/unaligned-24.npy --report reports/bressloff-midpoint-damping.json --pause Figure38-123/PAUSE --pause Figure38-124/PAUSE --pause Figure38-125/PAUSE --k 5 --ncv 36 --max-seconds 280 --seed 125
```

The recorded calculation resumed after the switched case. It
preserved the first two results and checked the digest of that
prefix. The final case required 4.125 GiB available at launch,
3.25 GiB during iteration and a peak process working set below
512 MiB. A fresh run uses the default 4.6 GiB launch threshold.
Those resource settings and elapsed times may differ on replay.
Compare eigenvalues and translation subspaces. The two nearly
neutral vectors can rotate within their common subspace.
