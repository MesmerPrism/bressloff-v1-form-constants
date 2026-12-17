# Bressloff constrained harmonics: Figure 38-125

This is a generated-data-only diagnostic for the 1.25 study. It measures what
remains of the full spatial `(1,0)` wave as the constrained path drives `X` to
zero at `+6%`. It does not solve a constrained branch, continue the roll
connection, or make a stability claim.

## Reproduction

Using the repository-style relative paths from the project root, with NumPy
already available:

```text
python tools/bressloff_constrained_harmonics.py --root <visualizations-parent> --output reports/bressloff-constrained-harmonics.json
python -m unittest discover -s tools -p "test_bressloff_constrained_harmonics.py"
```

The tool reads only the seven paths listed in the JSON report. Each array is
opened with `numpy.load(..., mmap_mode="r")`; no backend solve or large
allocation is used. It checks the Figure38-123, Figure38-124, and Figure38-125
`PAUSE` sentinels before and during the run, fixes BLAS/OMP/MKL thread counts
to one, and records SHA-256 hashes.

## Definition and normalization

For each grid, `z_(1,0)` is the spatial FFT coefficient of the field, with the
FFT divided by `n²`. The critical orientation vector `v` is the unit-norm,
reflection-even leading eigenvector of the finite difference-of-Gaussians
orientation symbol at `q = 1.0036017452`. Its sign is chosen so its overlap
with the first cosine harmonic is positive. This is the critical vector, not
an individual angular Fourier harmonic.

The complex projection is `c = <v, z_(1,0)>`, and the actual real critical
wave is

```text
2 Re(c exp(2π i x/n) v).
```

The report's `x` uses the project convention `Re(c)/sqrt(48)`. The conjugate
`(-1,0)` coefficient is included by the real reconstruction. Parseval is
checked by splitting every complex orientation vector into `c v` and its
orthogonal complement. The reported angular spectrum is computed only from
that complex perpendicular vector, not from all spatial frequencies of the
field. It folds `+k` and `-k` over the period-π orientation coordinate and
retains the Nyquist bin.

Whole-wave energy is `2 <z_(1,0), z_(1,0)> / 48`, including the conjugate
spatial coefficient. Projected and perpendicular wave energies use the same
formula on `c v` and `z_(1,0)-c v`; all three RMS values are reported. These
are pair RMS values: `pair_RMS = sqrt(2) * orientation_vector_RMS`, because
the real field contains both the `(1,0)` coefficient and its conjugate. The
wave-absent distance therefore removes the full complex-vector wave, rather
than only its critical projection.

## Measured interpretation

The N45 and N99 forward endpoints have about 96.3% of their `(1,0)`
orientation-vector power in the critical projection. Their measured baseline
`X` relative difference, using N99 as denominator, is `0.00169964457823`
(0.169964%). The four N45 constrained values are exactly the measured fractions
`0.75`, `0.50`, `0.25`, and `0.00` of the N45 forward `X`, within the replay
tolerance. At the final N45 step the whole-wave RMS is `0.000699704`, all of
which is perpendicular; the perpendicular folded spectrum has `k=2` fraction
`0.998845`. The projected N99 endpoint independently has whole-wave RMS
`0.0006997379064016834` (the N45 endpoint is exactly
`0.0006997038327409266`), zero critical projection within numerical tolerance, and
`k=2` fraction `0.998845`.

The perpendicular-vector overlap between the final N45 and projected N99
endpoints is `0.9999999996`; their relative difference with the N99 endpoint
as denominator is `5.59e-5`. The forward N45-to-N99 perpendicular-vector
relative difference with N99 denominator is `2.21e-4`. These are measured
endpoint comparisons only; all branch, stability, and calibration claim flags
are false.

The relative distance to the wave-absent field is computed from the norm of the
removed full conjugate pair divided by the full field norm. A real one-cell
translation was applied to every input during replay; it changed the complex
phase but preserved projection norm to numerical precision. The report stores
the phase-invariant projection norm and translation error.
