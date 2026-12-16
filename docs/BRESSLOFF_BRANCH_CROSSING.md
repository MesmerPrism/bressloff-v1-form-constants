# Figure 38 branch-crossing midpoint diagnostic

This bounded 1.19 test uses only the five retained N45,M48 switched fields and
paired reverse fields in `Figure38-117/branch_tangents`. It brackets the first
and last retained switched fields, averages each pair, corrects both fields
independently at the equal arithmetic-midpoint gain, and records the midpoint
field hashes in `reports/bressloff-branch-crossing.json`.

The endpoint and midpoint spectra return eight modes on 3N and 5N response
grids. The two translation derivatives are treated as one slope-metric
translation subspace; individual translation identities are not inferred.
Nontranslation modes use subspace-overlap squared below `1e-8`. The 5N mode
tracks use absolute normalized Euclidean cosines and a linear-sum bijection.
Rank-5/rank-6 track switches are reported as ordering diagnostics only. The 5N
corrector and independent 7N residuals are acceptance guards. The 3N result is retained
as an underresolved fixed-field diagnostic.

Eigenvectors use a deterministic field-and-grid-derived `v0` seed for SciPy
`eigs`. A replay compares midpoint array hashes and 5N eigenvalues with the
tracked report. The midpoint reverse/switched distance is recovered with the
D6 `bressloff_orbit_bounds.distances(reverse, switched)` lower/upper bounds.

Reproduce from the Figure38-117 ZIP with one CPU thread and a fresh output directory.

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_branch_crossing.py `
  --branch-zip Figure38-117.zip `
  --branch-report reports/bressloff-branch-tangents.json `
  --out replay/branch-crossing.json `
  --work-dir replay/branch_crossing `
  --status replay/branch_crossing/status.txt
```

The [midpoint comparison](../reports/bressloff-branch-crossing.json) gives a relative RMS distance of 64.15% after lattice symmetries and translations, using the reverse field as reference. Two growing modes and two translations appear in each sampled 5N spectrum. This is a finite-grid candidate diagnostic. It does not establish a crossing,
mode completeness, absence of crossings, a continuous branch, or a global
connection. `calibration_claim_allowed` is false. A PAUSE marker supplied with
`--pause-marker` blocks launch and is checked between correction stages.
