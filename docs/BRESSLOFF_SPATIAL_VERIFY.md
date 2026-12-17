# Independent physical-space M96 verification

`tools/bressloff_spatial_verify.py` provides the front door
`verify_vector(field, vector, rate, order, guard=None)`. It accepts a finite
real `(N,N,96)` field and a finite real centered coefficient vector. The vector
is transformed to physical space, while the retained-band slope is evaluated
with the original complex operations `spatial_lift` and `retained_fft`, one
orientation at a time on the actual `3N` response grid. The resulting band is
retained once as the only full complex slope stack.

The implementation does not call `bressloff_angular_krylov`, a Toeplitz/FFT
operator, Newton, a mode solver, streamed kernels, or a full-field `3N` stack.
The WIDER diagonal is obtained independently in signed FFT order exactly once.
Its Gauss nodes, angular arrays, and periodic lookup table are also created
once; the direct formula is evaluated in at most four retained-coordinate
points per batch, adaptively splitting before `np.repeat`. Local mixing and
the diagonal are then combined in one tiled pass over the retained band. A
caller-supplied `guard` is called before every orientation, diagonal point
batch, and action tile. It may implement wall-clock, PAUSE-sentinel, or memory
callbacks and may stop by raising.

All three reported quantities use Parseval with scipy's `norm="forward"`:
`physical_residual`, `metric_residual`, and `metric_quotient` (real and
imaginary parts). Inputs, controls, intermediate actions, denominators, and
outputs are strictly checked for shape, finiteness, positivity, and nonzero
norms. The real coefficient vector need not be inversion symmetric; tests use
non-inversion-symmetric perturbations, the actual weak shift, odd widths 7 and
9, and multiple quadrature orders against the original angular verifier.

## Memory contract

`memory_budget()` reports a conservative extra-allocation bound, excluding the
caller-owned field and vector. At N495 it counts the simultaneously live
real centered coefficient copy, one retained complex band, one real full WIDER
diagonal, one complex action/remainder buffer, orientation-sized complex `3N`
lift/product scratch, action tiles, and selected-node temporaries capped before
`np.repeat`. The original physical vector is released before diagonal/action
allocation. It keeps no `96 x 3N x 3N` stack or disk scratch. The reported
bound is below 1.65 GiB.

Run the generated-data-only tests with the ordinary project tools on
`PYTHONPATH`:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -m unittest tools/test_bressloff_spatial_verify.py
```

No N495 input is loaded by the tests and no solve is launched. Production
callers should have their `guard` check Figure38-123, Figure38-124, and
Figure38-125 `PAUSE` sentinels before and during a run, and should return
promptly by raising when any appears.
