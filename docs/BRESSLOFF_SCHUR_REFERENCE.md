# Figure 38 · Independent finite-band Schur reference

`tools/bressloff_schur_reference.py` is a small, callable dense control for the
finite-band WIDER operator. It builds the matrices independently and then compares them to the action in
`bressloff_schur_action.py`.

Use the following call to inspect an N3 control field.

```python
from bressloff_schur_reference import reference
audit = reference(field, shift)
```

`field` must be a finite real `(3, 3, 48)` or `(3, 3, 96)` array; the dense
reference deliberately rejects other N to prevent unsafe allocations. The
returned object contains explicit physical-variable `slope` (`S`), `connectivity` (`D`),
`hessian` (`H = S - MU*S*D*S`), the orthonormal retained matrix, its orthogonal
complement, and the dense Schur matrix. The retained space is pointwise
`cos(2 theta), sin(2 theta)`.

The spatial Fourier and native/3N interpolation matrices are built directly
from exponentials with the `fft2(..., norm="forward")` normalization. The
response slope is evaluated on the 3N grid and compressed back to physical
variables. The WIDER diagonal is the actual shifted triangular finite-band
symbol from `bressloff_angular_rate.make_diagonal`, with the production
schedule for the requested N. For M96, the report also compares `H`'s implied
`J = MU*D*S-I` action with an independent `StreamedOperator` replay.

## Reproduce

From the repository root:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_schur_reference.py --out reports/bressloff-schur-reference.json
python -m unittest tools/test_bressloff_schur_reference.py -v
```

The bounded report covers deterministic nonzero, nonconstant N3 controls at
M48 and M96, both the weak shift and zero shift, plus the zero-field analytic
case. The recorded zero-shift Hermitian and zero-field identity errors are
compared with `2e-11`; the M96 streamed-J replay threshold is `2e-10`.

For each M and shift, two seeded complex retained-space vectors are also
cross-checked against the active `ActualFiniteBand`/`SchurComplement` action,
with a relative-error threshold of `3e-8`. This is an audit-only import; it is
not used to construct the reference. At both shifts, the report computes the
inertia of the Hermitian full H, the eliminated high-complement block, and the
dense Schur matrix using tolerance `1e-10`, and records their minimum absolute
eigenvalues. The inertia counts partition under the dense block congruence.
At nonzero shift the physical-space matrix can have complex entries.
The connectivity remains Hermitian because its Fourier blocks are real
symmetric. The compressed response slope is also Hermitian, so
`H = S − μ S D S` is Hermitian. Before computing eigenvalue counts, we
check each block against its conjugate transpose to relative tolerance
`2e-12`.

This is a finite N3 operator verification only. It makes no stationary,
continuum, calibration, or stability claim; both claim flags are false.
