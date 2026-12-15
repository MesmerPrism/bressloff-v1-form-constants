# Frozen translation-trial shift increment

This report consumes only `reports/bressloff-translation-form.json`; it does
not recompute fields, FFTs, or translation forms. For each hash-checked
corrected field, it evaluates the same two-real-translation trial at the
verbatim WIDER shift

    [0.009003755154396532, 0.004017676080134898]

minus the zero-shift trial. The shift is in native WIDER coordinates and is
never rescaled. Forms and remainder matrices are symmetrized 2x2 real
matrices. Small imaginary components are treated as roundoff only and are
reported; material components are rejected.

## Interpretation

The compressed and lifted nominal increments agree for both N=243 and N=279.
The whole two-real-translation span stiffens in the generalized Loewner sense:
the generalized eigenvalues of the increment are positive, and the interval
lower bounds remain positive after subtracting the zero-shift upper remainder
from the shifted lower remainder. This concerns the frozen-field
translation trial only. It is not the sign of the full spectrum and does not
establish automatic translation neutrality.

The lifted nominal forms themselves can be negative, with measured lower and
upper intervals retained in the source translation report. A negative lifted
trial value does not imply a negative full-spectrum eigenvalue, instability,
or a failure of the form-increment statement.

The remainder is checked at both shifts. The zero-shift high-radius is computed
from stored grid geometry and is not smaller than the nonzero-shift radius;
its resulting tau is therefore no larger. The source tau remains the
conservative stored bound at both shifts. High-z Gram and low-part quadrature
accounting are inherited from the completed translation report.

Units are finite-cell translation-form units; generalized values are form
units per Gram unit. A 0.1% (`1e-3`) comparison is included only as a coarse,
non-equivalent scale reference, not as a stability threshold or calibration.

## Reproducible verification

```text
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
python tools\bressloff_shift_increment.py --input reports\bressloff-translation-form.json --out reports\bressloff-shift-increment.json
python tools\test_bressloff_shift_increment.py
python -m py_compile tools\bressloff_shift_increment.py tools\test_bressloff_shift_increment.py
git diff --check
```

Metadata: `source_key=bressloff-2001`, `calibration_claim_allowed=false`,
`public_claim_level=conditional numerical diagnostic`. The exact next
discriminating step is an aperture-resolved lifted residual together with an
independently assembled full-Jacobian spectral test.
