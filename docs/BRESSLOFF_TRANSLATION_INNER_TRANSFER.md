# N33 conditional inner-radius transfer

This calculation extends the [transfer estimate](BRESSLOFF_TRANSLATION_TRANSFER.md) to
smaller radius pairs. It uses only the pinned generated transfer report,
generated N33 translation-33 and Schur-33 reports, and the existing scalar
`graph_lift_h`, `full_lower_bound`, `coefficient`, and `load_inputs` helpers.

The calculation keeps `d = E = 1e-8`, moment scale `0.71`, and the same
absolute operator-change bound. It performs no array work, solves, or
eigensolves. Every row requires finite positive `g`, finite positive relative
sufficient coefficient, and `0 <= rho < 1`; failures retain explicit metadata.

The fixed pair `[0.0023, 0.0105]` is compared with adjacent bins formed by
`[0.0023, 0.003, 0.004, 0.006, 0.0105]`. The `[0.002, 0.002]` row is a
negative control. The `[0.0105, 0.016]` row recomputes the previously verified
outer join and is compared with its pinned transfer row.

Any bracket in the report is a pointwise threshold for positivity of this
sufficient test only. It is not a physical, continuum, calibration, or
stability threshold.

## Reproduction

Run from a release containing the generated input reports, with the two
approved sibling tool folders on `PYTHONPATH` for the external run:

```powershell
$env:PYTHONPATH = "..\polishBound125\tools;..\relativeOuter125\tools"
python tools/bressloff_translation_inner_transfer.py --study-root . `
  --transfer-report reports\bressloff-translation-transfer.json `
  --translation-report reports\bressloff-translation-33.json `
  --schur-report reports\bressloff-schur-33.json `
  --out reports\bressloff-translation-inner-transfer.json
```

The report deliberately sets calibration, stability, continuum, and release
claim flags to false.
