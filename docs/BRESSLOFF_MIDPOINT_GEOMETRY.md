# Figure 38 1.25 midpoint segment geometry

`tools/bressloff_midpoint_geometry.py` is a read-only, no-solve post-hoc check
of the ten generated `Figure38-125/midpoint_segment` fields. It validates each
adjacent metadata record, SHA-256 hash, `45x45x72` float64 shape, direction,
index, and paired gain before starting array analysis. It binds all ten field
hashes and gain rows to the segment report, and checks
all three pause markers before loading and between loads. The pre-array gate is 3600 MiB and
the retained-memory floor is 3072 MiB; BLAS/OMP/MKL thread counts are forced to
one.

Every field is aligned to `ascending-02` only; no unaligned central fields are
averaged. The orthonormal spatial FFT produces `u`, `v`, and
`w=sum(conj(u)*v, axis=2)`. The integer-cell seed is followed by the exact
phase-gradient Newton update using positive-definite
`H=(K.T*y.real)@K`, with gradient/convergence and sign checks. This avoids a
quantized `1/64`-cell optimum. Secants are computed after alignment, projected
off the two translation tangents at the ascending-02 template, and also
reported after removing scalar growth. The descending trace is reversed so its
secants increase in gain. The report gives normalized secant agreement,
adjacent turning angles, tangent agreement between traces, fine (`i-1` to
`i+1`) and coarse (`0` to `4`) center differences, and the corresponding
shape-only norms.

The tangent comparison is not independent confirmation: both directions use
the same five agreeing samples. Translation gauge choices affect derivatives,
especially when the template has weak translation modes; scalar-growth removal
is a separate projection and can suppress genuine amplitude change. These are
finite-sample diagnostics only. They do not establish continuity, stability,
branch uniqueness, or a solve result.

Run from this folder with:

```text
python tools/bressloff_midpoint_geometry.py --study-root <study-root> --segment-report reports/bressloff-midpoint-segment.json --out reports/bressloff-midpoint-geometry.json
```

`--pause` is optional; defaults are `<study-root>/Figure38-123/PAUSE`,
`Figure38-124/PAUSE`, and `Figure38-125/PAUSE`. The segment report binding uses
an LF-normalized SHA-256 digest, so LF and CRLF representations bind equally;
changed report content fails with a distinct digest-mismatch error. Inputs are
read-only and the output is confined to the release folder.
