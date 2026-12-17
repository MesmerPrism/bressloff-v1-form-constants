# Bressloff spatial stream kernel

This document describes the complementary low-memory numerical kernel for the
Figure 38-124 spatial operator.

## API

```python
from bressloff_spatial_stream import StreamedKrylov

op = StreamedKrylov(field, guard=guard)
assert op.shape == (len(op._ix), len(op._iy), 96)
s = op.multiply(value)             # S value
k = op.kernel(value)                # mu K value, including local mixing
op.kernel(value, out=value)         # true in-place result
```

`field` and `value` are finite, C-contiguous-compatible `float64` arrays with
shape `(n, n, 96)`. The returned arrays are C-contiguous `float64`. A supplied
`out` must already have the exact operator shape, dtype, and C layout. The
`kernel` method implements only `mu*K` on an already slope-weighted input. It
does no FFT or response weighting. Call `multiply` first for an unweighted
trial vector. Partial input/output overlaps are rejected, while identical
views are supported in place. The constructor checks the shifted inversion
defect, positive response slopes, and
the maximum imaginary component of both the slope Fourier coefficients and the
Toeplitz symbol before retaining only real values. `guard()` is called at the
start and between build/application chunks, so a caller can stop a bounded run.

## Construction

The operator follows `AngularKrylov`'s retained signed indices, `SHIFT`, bias,
`Q`, `MU`, 96 orientations, and the scheduled N495 order of 4698 nodes. One
orientation at a time
is lifted to the 3N response grid, differentiated through the existing response
function, and placed into the same real Toeplitz embedding. The FFT symbol is
stored as a real `rfft2` half-spectrum. Only four orientation slices of FFT
scratch are live during construction or application.

The wider diagonal is precomputed in one-row spatial slices with at most 4
columns near the center, 10 in the middle, and 64 at large radius. Quadrature
nodes and weights are computed once. If a tile would select more than
`4 * orientations * order` nodes, its flattened points are recursively split
before selected-node arrays are allocated. This preserves the quadrature order
and bounds center, middle, and far tile temporaries. No full dynamic `x,y` node
array is retained. The caller field is not stored after construction.

## Memory estimate

`memory_estimate()` takes the maximum of disjoint symbol-build, diagonal-build,
and matvec phases. It counts retained arrays, FFT scratch, one-orientation
build scratch, diagonal storage, FFT overlap, shared quadrature arrays, and a
bounded tile allocation with at least ten 8-byte arrays per selected node. It
excludes the caller field, input/output vectors, Python interpreter, and
allocator overhead. For N495/M96 the tested estimate is approximately 695 MiB,
below 750 MiB and the requested 0.8 GiB operator budget.
The 2273-node value remains available only when explicitly passed for small
reference comparisons.

## Validation

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -m unittest discover -s tools
```

The tests use small odd synthetic fields and nonsymmetric trial vectors. They
compare against both existing `AngularKrylov` and `StreamedOperator`, including
the nonzero shifted index mapping, sign/in-place semantics, guard rejection,
and machine-precision output parity.
