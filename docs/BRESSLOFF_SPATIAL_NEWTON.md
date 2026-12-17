# Low-storage spatial Newton core

This is an independent, matrix-free correction core rather than a full adapter.

## Contract

`solve(warm, multiply_S, apply_K, mu, verified_first=...)` solves

\[
Jx = (\mu K S-I)x = -\lambda x,
\qquad Hx=\lambda Sx,
\qquad H=S-\mu SKS.
\]

`multiply_S` must apply the real SPD slope multiply and `apply_K` must apply
the symmetric spatial kernel. Both callbacks may fill a supplied `out` array.
That form avoids a second full vector in large solves. `local` and `diagonal`
are optional descriptive fields on
`SpatialNewtonOperator`, allowing a caller to retain symbol/diagonal provenance
without coupling this core to a sibling adapter.

`lean=True` requires `take_ownership=True` and a contiguous float64 warm array.
It aliases `ap`, `work1`, and `work2` as one vector and requires both callbacks
to support identical in-place input and output buffers. Nonlean mode remains the
default and preserves the ordinary workspace and arithmetic path.

`initial_decay_cap` is optional and must be finite and nonnegative. On the first
Newton iteration only, the projected CG operator uses
`S((1-capped_decay)*p - mu*K*S*p)` with
`capped_decay=min(actual_decay, initial_decay_cap)`. The Newton RHS still uses
the actual Rayleigh decay, and subsequent iterations use the actual decay
without the cap. Physical residual validation always uses the original J. A
curvature exit is reported as `cg_breakdown`; exhausting `max_cg` without a
curvature breakdown is reported as `cg_iteration_cap`.

Lean solves may request a bounded restart journal with the keyword-only
arguments `checkpoint_dir=Path(...)`, `checkpoint_identity={...}`,
`checkpoint_every=32`, and `resume=False`. Set `resume=True` to load a
previous checkpoint. Journaling is rejected in nonlean
mode. The identity dictionary must contain only portable JSON primitives and
is bound together with the solver version, all solver parameters and
tolerances, shape, dtype, lean mode, and initial decay cap. A new journal must
be empty. Resume fails closed on a missing, occupied, corrupt, nonfinite, or
mismatched state.

The journal atomically publishes a named generation containing the latest
completed-Newton base `x`, or that base plus the current accumulated CG
correction `delta`. Only the latest generation and the generation owning the
referenced base are retained. Each array is written once per publication with
an `npy` payload and SHA-256 hash. The solver resumes by recomputing the
projected right-hand side and exact shifted operator residual from the saved
base and delta. The original initial residual scale, inner/outer budgets,
deflation, independent physical residual gate, and first-Newton-only decay cap
remain in force. The journal records intermediate work only. Restarting CG changes its
search directions. Compare the resulting physical residuals and rates
when checking a fresh solve against a resumed one.

Each inner checkpoint writes the correction and hashes it. At a new CG
solve the journal writes both the base and the initial correction. Loading
maps one saved vector at a time into memory and copies it into an existing
solver array. Each vector occupies 188,179,200 bytes before the file header
at N495 with 96 orientations. Two published generations suffice for a base
and its latest correction. A new generation temporarily uses extra space.
Incomplete writes can leave unpublished files, which the reader ignores.

The solver retires only previously recorded, fully hash-validated
generation files. Unknown files, malformed generation names,
foreign folders, traversal paths, and reparse points are preserved or rejected.
The returned `NewtonResult.restarted` flag is true only when a valid journal
state was successfully loaded.

The warm vector is Euclidean-normalized. Each Newton step solves on the
Euclidean orthogonal complement of `span(S*x, S*verified_first)` using
modified Gram-Schmidt normals: normalized `S*verified_first` first, then `S*x`
made perpendicular to it. The updated vector is S-deflated exactly as
`x -= first*(x dot Sfirst)/(first dot Sfirst)`; neither caller input is mutated
unless `take_ownership=True` is explicitly used for a contiguous float64 warm
array. CG stops on its inner work tolerance only. The outer solve accepts
convergence only after recomputing the original full physical residual
`||mu*K*S*x + (lambda-1)*x|| / max(||x||,1)` and Euclidean norm error. Negative
or non-finite curvature is a fail-closed `cg_breakdown`.

Pause paths and/or a pause callback are checked before every operator action,
CG iteration, and Newton iteration. `PauseRequested` is intentionally exposed
so a runner can serialize state and exit cleanly.

## Storage budget

For a retained vector with `N` entries, one float64 vector costs `N*8` bytes.
With ownership enabled, nonlean mode has 6 full vectors without a saved first
mode and 10 with one. Lean mode aliases `ap`, `work1`, and `work2`, giving 6
full vectors without a saved first mode and 8 with one, including the owned
warm seed and caller first. The physical residual output and RHS reuse existing
buffers. Without ownership, the defensive warm copy adds one vector by design.
At the requested 4698-order, 3N aperture, one vector is about 179.5 MiB.
The corresponding scoped array estimates are 1.08 GiB for 6 vectors, 1.43 GiB
for 8 vectors, and 1.79 GiB for 10 vectors. These estimates exclude operator
symbol and diagonal storage.

All arithmetic is float64 and flat contiguous. The implementation uses BLAS
dot/axpy-style operations and avoids vector stacks and high-expression matrix
temporaries. The module sets BLAS/OMP/MKL thread counts to one.

## Evidence

`tools/test_bressloff_spatial_newton.py` provides portable deterministic tests:

* nonscalar SPD `S` with noncommuting symmetric `K`, two near-degenerate modes,
  dense generalized-eigensystem comparison, overlap, and S-deflation.
* negative-curvature and false-projected-convergence guards.
* an odd-size shifted periodic Fourier operator, compared to dense `eigh`.
* pause polling during the solve.
* paired lean and nonlean adjacent-mode solves with callback aliasing and input
  invariants.
* an intentionally indefinite first tangent where the optional decay cap
  repairs the first CG solve without changing physical validation.
* first-mode and S-deflated restart journals across an interrupted CG,
  occupied/corrupt/mismatched state checks, and argument/budget validation.

Run with the tools directory on `PYTHONPATH`:

```text
python -m unittest discover -s tools
```

The test suite uses small synthetic operators. An additional N21 field
check interrupted each solve after four CG iterations and resumed from
disk. Independent physical residuals were below 7 × 10⁻¹⁴ for both modes.
This exercise checks the restart procedure on a small grid.
