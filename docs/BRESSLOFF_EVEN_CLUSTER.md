# Figure38-123 inversion-even cluster check

This is a finite, generated-data diagnostic at zero shift on the supplied N63/M48 positive arm fields at gains 0.09, 0.095, and 0.10. It finds four leading inversion-even eigenpairs at each gain using the 5N response. Each mode is independently checked with the analytic 7N derivative after projection back to the retained Jacobian, and with an independent full retained 5N action.

The largest analytic 7N projected-retained residual is `1.79e-11`; the largest full retained 5N residual is also `1.79e-11`, below the `1e-10` requirement. The report retains all four rates, adjacent gaps, signed exchange correlations, the complete 4x4 overlap matrix for each gain pair, assignment margins, and principal-angle singular values for the rank-2/rank-3 cluster only. Before SVD, each pair of physical retained vectors is thin-QR orthonormalized. Rank deficiency is rejected, and singular values above `1 + 1e-12` are rejected without clipping.

## Finding

Ranks 2 and 3 form the near-neighbor decaying cluster. Between 9% and 9.5%, full physical overlap gives the confident assignment `[0, 2, 1, 3]`, with overlaps `0.999771, 0.996473, 0.995523, 0.997759` and all row margins above `0.91`. Thus two distinct decaying modes trade rate order. The rank-2/rank-3 gaps are `8.281e-05`, `1.243e-04`, and `3.199e-04` at the three sampled gains. The corrected paired-subspace singular values are principal-angle cosines and are bounded by one.

The raw rank-wise exchange correlations appear to change sign because the rank labels exchange. After overlap tracking, one identity remains negative (`-0.996191`, `-0.996252`, `-0.998333`) and the other remains positive (`+0.988062`, `+0.984254`, `+0.981712`). There is therefore no confident physical sign change. The corrected paired-subspace singular values are principal-angle cosines computed only from ranks `[1,2]` after thin QR; they are below one and do not locate an intervening exact crossing.

This does not assume exact symmetry, exact crossing, or a phase convention. It is not a stability, branch-continuation, or continuum claim; the three samples cannot classify what happens between 9% and 9.5% as exact, avoided, or unresolved beyond the observed order trade.

## Reproduction

From the visualization study root, with the project tools available:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_even_cluster.py `
  --study-root . --project-tools tools `
  --work-dir Figure38-123/even_cluster `
  --status Figure38-123/even_cluster/status.txt `
  --out reports/bressloff-even-cluster.json `
  --pause-marker Figure38-122/PAUSE --pause-marker Figure38-123/PAUSE
```

The tool verifies the three supplied SHA256 hashes, checks both Figure38-122 and Figure38-123 pause markers before each state and before assembly, and writes a checkpoint before assembling the report. Unit tests are in `tools/test_bressloff_even_cluster.py` and use only the Python standard library plus NumPy.
