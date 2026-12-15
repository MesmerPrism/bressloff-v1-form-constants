# Positive-product gain matches

This bounded diagnostic solves the positive unequal N25, M48 stationary field
at gains copied exactly from saved N25 switched fields in Figure38-116. The
N25 guesses are interpolated from the existing positive-extension N19 path. The fixed-gain corrector is then checked independently on 3N and 5N response
grids. Rows are retained only when the complex product phase is near zero,
the product is positive, and X/Y > 1.2. The switched report is read from the
tracked repository report, while its fields remain in the generated archive.

All four alpha 4, 6, 8, and 10 rows are also corrected independently at N31,
M48 at the exact same gains. Positive fields use
`bressloff_connection.Corrector`. Switched fields use
`bressloff_odd_compare.fixed_gain_correct`. Both sides are checked on 3N and
5N and compared with `orbit_distance` on a 512 grid. The alpha 8 pair is
re-measured at 1024. Two additional N31 pairs in `midpoints` use the
arithmetic gains between alpha 6/8 and 8/10, seeded independently from their
nearest retained N31 endpoint. Switched phase continuity, unequal amplitudes,
and nonzero amplitudes are explicit guards against symmetric-branch capture.

Run from the repository root with single-thread settings:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_positive_match.py `
  --switched-dir Figure38-116/switched_modes `
  --switched-report reports/bressloff-switched-modes.json `
  --out-dir Figure38-117/positive_match `
  --out reports/bressloff-positive-match.json
python -m unittest tools/test_bressloff_positive_match.py
```

After the full replay, the single quarter follow-up can reuse only the
verified alpha-8 N31 disk seeds and merge `quarter` without new arrays:

```powershell
python tools/bressloff_positive_match.py `
  --quarter-only `
  --out-dir Figure38-117/positive_match `
  --out reports/bressloff-positive-match.json
```

The four saved gains give N25 upper distances of 0.466497, 0.432312,
0.428456 and 0.433381 in order of increasing gain. The N31 estimates agree
within 3 × 10⁻⁸. The N31 midpoint between the gains at alpha 6 and 8 gives
a 1,024-grid interval of [0.428434, 0.428448], which overlaps the alpha 8
interval [0.428441, 0.428456]. Their upper values alone cannot order them.

The extra gain `(gain_alpha6 + 3*gain_alpha8)/4 = 0.01041485976963693`
uses the alpha 8 seeds. Its outward-rounded interval [0.428153, 0.428169]
lies strictly below both preceding intervals. The midpoint between alpha 8
and 10 gives [0.430476, 0.430488]. These comparisons locate the closest
tested gain. Whether the distance has a local minimum there and whether
the branches connect elsewhere remain open.
