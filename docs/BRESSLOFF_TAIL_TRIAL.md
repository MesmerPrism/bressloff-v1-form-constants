# Figure 38 · Direct tail translation trial

This is an independent quadratic-form cross-check at the actual shift
`(0.009003755154396532, 0.004017676080134898)`, whose magnitude is `1/128` of
the critical wave number. It uses the hash-checked corrected WIDER fields at
`N=243,p=729` and `N=279,p=837`, the measured response slope on the full `3N`
grid, and 48 orientations.

## Criterion and trial

Write the response-variable selfadjoint form as

```text
C = M^(-1) - μD.
```

For each field, the two trial vectors are the lifted spatial translation
derivatives `t_x,t_y`, with `z_a=M t_a`. Therefore the first term is evaluated
without an inverse matrix:

```text
<z_a,M^(-1)z_b> = <t_a,M t_b>.
```

The actual finite multiplier uses the high-order WIDER lateral symbol on
`|i|,|j|<=99` and sets omitted spatial modes to zero. The requested full
majorant uses the true high-order lateral diagonal on that retained block and
`max(τ,diagonal)=τ` outside it. Here

```text
τ = tail_multiplier(86.9066361545) + WIDER schedule error.
```

The `2×2` generalized eigenproblem minimizes the quadratic form over both
translation combinations. A separate conservative lower-bound form keeps
`local+τI` everywhere and retains `max(diagonal−τ,0)` only through shell 4;
discarding the remaining positive diagonal terms is safe when testing for
rejection.

## Results

| N | τ | actual finite minimum | full majorant minimum | shell-4 lower bound | low-symbol check |
|---:|---:|---:|---:|---:|---:|
| 243 | 0.00184402731772436 | −8.48020e−7 | −7.27518e−5 | +1.89319e−3 | 2.35e−14 |
| 279 | 0.00184402734018230 | +9.43234e−7 | −7.31106e−5 | +1.89036e−3 | 9.60e−15 |

The full lifted majorant has a negative translation trial at both cutoffs.
That rejects positivity of this proposed sufficient comparison; it does not
disprove physical stability, and the actual finite forms are reported only as
measured quadratic diagnostics. The positive shell-truncated lower bound does
not rescue the full majorant because it discards precisely the remaining
positive diagonal terms; it is not a proof of positivity of `C`.

The high-order WIDER symbols use orders 2401 and 2745, respectively, versus
the native WIDER orders 2273 and 2617. The retained low-mode symbol differences
are at the `10^-14` level. Generalized eigenvalue residuals are below
`4e-17` for the 99-cutoff and full majorant trials and below `1.6e-15`
for the shell-4 comparison.

## Scope and limits

This is a fixed-direction, finite-field, finite-orientation calculation at the
WIDER measured shift. It does not establish continuum stability, a complete
low-block bound, a resolvent bound, or a physical instability. The translation
derivatives are trial vectors, not a claim that the nonzero-shift operator has
neutral modes. No private or third-party source material is used.

## Replay

Extract the project-generated `Figure38-wider-fields.zip` into a temporary
directory and run:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_tail_trial.py `
  --states replay/wider `
  --out replay/bressloff-tail-trial.json
python -m unittest discover -s tools -p 'test_bressloff_tail_trial.py'
git diff --check -- tools/bressloff_tail_trial.py `
  tools/test_bressloff_tail_trial.py reports/bressloff-tail-trial.json `
  docs/BRESSLOFF_TAIL_TRIAL.md
```

The script verifies the two WIDER field hashes, computes the true lateral
symbol with `bressloff_wider.symbol`, and records all matrices and witnesses in
`reports/bressloff-tail-trial.json`.
