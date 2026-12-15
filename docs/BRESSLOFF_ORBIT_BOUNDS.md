# Resolving nearby translations in the low-gain comparison

At N37 and N45 with M48, the smallest of the eight measured distances
occurs at 1.032% excess gain. The [translation intervals](../reports/bressloff-orbit-bounds.json)
there lie within 0.42816650669 to 0.42816650671 on both grids. Distance
is RMS difference divided by positive-branch RMS at equal gain. Even after
alignment the two solutions differ by about 42.82% of that reference.
Their triad product phases are near zero and −1.612 radians respectively.

The gap in distance to every other sampled gain exceeds 6.84e-8 on each
grid. In particular, this resolves the ordering at 1.030%, 1.032% and
1.034%. Only the translations of the stored fields are bounded here.
Field error, angular truncation and the intervals between gains remain
outside the calculation. See the [tangent check](BRESSLOFF_ORBIT_TANGENT.md)
for local slope estimates.

## How the bound works

For each of the 12 lattice symmetries, the cross-correlation is
`C(t) = Re sum_k c[k] exp(i k·t)`. The inverse lattice action gathers only
overlapping coefficients. Both original norms enter the squared distance,
including energy rotated outside the reference band.

A global maximum on the translation torus has zero gradient. Taylor
expansion from this maximum toward its cell center gives an upper bound
for any cell containing a global maximum,

```text
Cmax <= C(center) + (h²/2) sum_k |c[k]| (|kx| + |ky|)².
```

Here h is the cell half-width, initially π/128. Any evaluated center gives
a lower bound on the global maximum. Split surviving cells into four,
retaining the largest lower and smallest upper bounds across levels,
to depth 13. After maximizing across symmetries, larger correlations give
smaller distances. The floating-point allowance is 512 machine epsilons
times the sum of absolute coefficients. This calculation uses ordinary
floating point without directed rounding.

## Replay

Use the [branch fields](BRESSLOFF_BRANCH_MINIMUM.md) matching the hashes
in the checked-in report. Each new bracket must intersect its original
1024-grid bracket to within 1e-12.

```text
python tools/bressloff_orbit_bounds.py --fields Figure38-118/branch_minimum --out replay/orbit-bounds.json
python -m unittest tools/test_bressloff_orbit_bounds.py
```
