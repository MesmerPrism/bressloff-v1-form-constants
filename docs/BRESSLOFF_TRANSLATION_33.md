# Figure 38 · N33/M96 all-direction damping interval

This generated study evaluates the finite N33/M96 translation form for the
corrected field. It uses the zero-shift ordinary Schur evidence, the weighted
translation calculation, Weyl ordering, and direct shifted endpoint checks.

## Inputs and checks

We used the [corrected field](BRESSLOFF_GAP_SCAN.md) in
`Figure38-121/gap_scan/corrected-n33-5n.npy`. The [report](../reports/bressloff-translation-33.json)
records its SHA-256 digest and the digest of the [Schur calculation](BRESSLOFF_SCHUR_33.md).
We checked all 2,178 ordinary Schur eigenvalues. The calculation uses
165 response samples per spatial axis, 297 aperture nodes and an
assumed numerical allowance of 5 × 10⁻¹². The measured response slope
ranges from 0.643044 to 1.000101, rounded outwards.

The ordinary third Schur eigenvalue is 0.0014187693389297448. After the
action-error and inertia allowance, the ordinary complement lower bound is
0.001306467979422526. The generalized H-vs-S spectrum is retained only as a
diagnostic and is not used as this ordinary lower bound.

The Schur combined error budget is the action error plus diagonalization
residual. The lift upper bound is the measured C⁻¹B singular value plus its
residual uncertainty. We checked both identities before the translation run.

## Measured interval checks

The weighted calculation returned a positive conditional coefficient on all
four principal bands, one inner band and one outer band. All 20
subdivisions of the outer band passed separately. The intervals
cover the following range of shift radii in lattice coordinates.

```text
[0.000037, 0.009859479091980988]
```

The six direct shifted eigensolve checks cover the two independent test
directions at radii 0.0001, 0.0005, and 0.009859479091980988. The largest
reported eigensolve residual was 6.502272065586939 × 10⁻¹⁵. The weighted
complement and weighted-E2 solve relative residuals were
8.944897604836733 × 10⁻¹³ and 9.604283750422422 × 10⁻¹³, respectively.

The Weyl ordering test passed. The largest eigenvalue of the projected
two-mode block was 2.753249679629249 × 10⁻¹³, below the complement after the
measured basis defect, 0.0013064679794212782.

## Reproduction

Run from the package root with one BLAS thread:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_translation_33.py --field Figure38-121/gap_scan/corrected-n33-5n.npy --schur-report reports/bressloff-schur-33.json --repo-tools tools --work Figure38-124/translation_33 --out reports/bressloff-translation-33.json --pause Figure38-124/PAUSE
```

The process checks Figure38-123, Figure38-124, and Figure38-125 PAUSE markers
before and during analysis.

## Limits

The weighted bound covers all directions within this interval on the
fixed grid, conditional on the assumed numerical allowance. The direct
checks sample two directions. The signs at zero, smaller and larger
nonzero radii, and the continuum limit remain open.
