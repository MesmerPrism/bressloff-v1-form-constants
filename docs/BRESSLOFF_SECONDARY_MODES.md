# Secondary-mode screening on the switched N45 branch

This report screens the three previously verified N45,M48 fields—the 1.15
10% baseline and the 1.16 switched-branch steps 26 and 46
(15.0940557686%)—and the final accepted branch-tangents field, step 5
(17.5924174939%). The first three spectra are resumed without recomputation;
their hashes and 5N/7N guards are revalidated. Each row returns eight
one-cell modes by largest real part on 3N and 5N response grids. Translation
derivatives are removed by a slope-weighted overlap threshold. The report
keeps both the largest-real mode and the closest-to-zero returned
nontranslation mode, so those orderings are not conflated.

Every reported mode has the original, unprojected `Jv - lambda v` residuals
in Euclidean and slope metrics. The saved fields have independent stationary
and nonlinear residual guards at 5N and 7N. These are finite-grid candidate
diagnostics. Four samples do not establish a secondary bifurcation,
mode completeness, or a continuous branch crossing.

| State | Gain | Largest real (3N) | Closest nontranslation (3N) | Closest nontranslation (5N) |
| --- | ---: | ---: | ---: | ---: |
| 1.15 baseline | 0.1000000000 | 0.00791696975 | -0.000239136996 | -0.000239137007 |
| 1.16 step 26 | 0.1309580627 | 0.00615513140 | -0.000934203667 | -0.000934204779 |
| 1.16 step 46 | 0.1509405577 | 0.00541315246 | -0.001174331000 | -0.001174335977 |
| branch-tangents step 5 | 0.1759241749 | 0.00471990966 | -0.001262179945 | -0.001262197582 |

The final row was populated after the branch-tangents report passed its own
accepted-row, field-hash, 5N, and 7N guards. No row is evidence of mode
completeness or a secondary bifurcation by itself.

Reproduce from the repository root with one CPU thread:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_secondary_modes.py `
  --resume-report reports/bressloff-secondary-modes.json `
  --branch-dir Figure38-117/branch_tangents `
  --data-dir Figure38-117/secondary_modes `
  --out reports/bressloff-secondary-modes.json
python -m unittest tools/test_bressloff_secondary_modes.py
```

For a from-scratch replay of the approved baseline, step-26, and step-46
arrays, omit `--resume-report` and use:

```powershell
python tools/bressloff_secondary_modes.py `
  --from-scratch `
  --input-root . `
  --branch-dir Figure38-117/branch_tangents `
  --data-dir Figure38-117/secondary_modes `
  --out reports/bressloff-secondary-modes.json
```

The repository branch provenance is read from
`reports/bressloff-branch-tangents.json`. The retained final field remains in
the generated-data directory. Resume mode requires the first three rows to
match their approved order, fixed gains, portable paths, hashes, and guards.

The next discriminating step is to add a midpoint field around the smallest
closest-to-zero rate, track overlaps explicitly, and repeat the independent
5N residual checks. A solver failure or an unresolved guard is evidence of a
missing result, not evidence of mode loss.
