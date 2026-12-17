# Figure 38 · Separating a third mode from the translation pair

At 10% above onset, the two modes closest to zero correspond closely to
translations. The third mode decays more slowly than the rest of the
complement. Measuring it separately makes it possible to distinguish
its contribution to the [damping estimate](BRESSLOFF_TRANSLATION_RELATIVE.md).

We used 96 orientations throughout. The largest Ritz value in the table
is the largest eigenvalue of the symmetric three-dimensional compression
of the zero-shift operator. All three values are below the corresponding
lower estimates for the fourth eigenvalue used in the damping calculation.

| Sites per axis | Largest Ritz value | Residual E | Directional derivative d | Relative derivative check error |
|---:|---:|---:|---:|---:|
| 21 | 0.00118298 | 8.64 × 10⁻¹⁶ | 2.80 × 10⁻¹⁷ | 1.28 × 10⁻⁹ |
| 27 | 0.00190417 | 1.04 × 10⁻¹⁵ | 4.01 × 10⁻¹⁷ | 1.27 × 10⁻⁹ |
| 33 | 0.00141742 | 1.26 × 10⁻¹⁵ | 5.71 × 10⁻¹⁷ | 1.27 × 10⁻⁹ |

## What the measurements mean

We repeated the ordinary symmetric eigensolve for H₀ in the Euclidean
inner product. We sorted the four Ritz values, took the first two
vectors together as T, and projected the third off T before normalizing
it to give Z. Write V = [T, Z]. Rotations of the two columns in T leave
the two-dimensional subspace unchanged.

```text
e0 = ||(I - T T*) H₀ T||₂
E  = ||(I - V V*) H₀ V||₂
d  = sqrt(sum_i |Z* H′ᵢ Z|²)
```

The first residual checks the two-mode space used in the earlier weighted
calculation. E measures how strongly the three-mode space couples to its
orthogonal complement. The two components used for d come from the smooth
aperture derivative. We checked the action of the first component on Z
against a centered difference with step 2 × 10⁻⁵. This checks a nonzero
vector even when its projection onto Z is nearly zero.

The measured d and E are close to roundoff. We use 10⁻⁸ as a conditional
ceiling for each in the damping estimate. The finite-difference comparison
checks the derivative implementation. It supplies no rigorous error
bound for those ceilings or for the signs at zero shift.

## Reproduction

Use the generated fields named in the [measurement report](../reports/bressloff-translation-rank.json)
and run from the project root. Choose a fresh output file for a new solve.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_translation_rank.py --execute --study-root . --repo-root . `
  --pause Figure38-124/PAUSE --out reports/bressloff-translation-rank-executed.json `
  --timeout-seconds 300
```

The solver uses the normalized vector `linspace(1,2,size)` and
`eigsh(k=4, which="SA", ncv=48, tol=ref.EIGEN_TOL, maxiter=1200)`.
The initial free-memory threshold is 4.5 GiB and the runtime floor is
3 GiB. Each case has a 300-second limit within a 900-second total.
The output retains completed cases in order. Resuming checks source
hashes, the projected block, orthogonality and derivative diagnostics.
Field hashes cover the original bytes. Source JSON hashes allow LF or
CRLF line endings.
