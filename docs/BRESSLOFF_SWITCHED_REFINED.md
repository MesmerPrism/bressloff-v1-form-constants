# Refined switched N45 continuation

This bounded diagnostic continues the generated switched N45 field beyond
excess gain .10 using an independent pseudo-arclength corrector. The bordered
Newton operator is assembled at the 5N response grid. Its gain column is exact:
`dF/de = (F + u)/(1 + e)`. The field part of the hyperplane uses the last accepted
solution RMS, held fixed throughout each step. The gain scale is `.01`. Two predictor-referenced spectral
translation gauges are included.

Each attained point is checked independently at 3N, 5N, and 7N. The report
records phase, minimum wave magnitude, tangent gain signs, Newton and GMRES
histories, hyperplane/gauge defects, and all physical residuals. These are
finite-grid diagnostics only; no continuity or global branch claim is made.

Run with one CPU thread:

```powershell
$env:PYTHONPATH = "tools"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python tools/bressloff_switched_refined.py `
  --endpoint Figure38-115\switched-45-10.npy `
  --previous Figure38-115\switched-45-prev.npy `
  --out replay/switched-refined.json `
  --save-path Figure38-115\switched-45-refined.npy
```

The generated inputs are the exact `.10` endpoint and predecessor;
the predecessor gain is `0.09905394566997487`. A verified last field is saved
only under the designated Figure38-115 folder and its attained gain and SHA256
are included in the report. A failed correction or physical check remains
unresolved and does not imply continuity.

Focused verification:

```powershell
$env:PYTHONPATH = "tools"
python -m unittest -v tools/test_bressloff_switched_refined.py
git diff --check -- tools/bressloff_switched_refined.py tools/test_bressloff_switched_refined.py reports/bressloff-switched-refined.json docs/BRESSLOFF_SWITCHED_REFINED.md
```
