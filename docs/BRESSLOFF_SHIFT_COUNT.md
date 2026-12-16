# Figure 38 · Joint shift-uniform lattice count

The 1.17 ideal-continuum rank-reduction argument has a coupled,
shift-dependent finite-dimensional remainder. This note tightens only its
dimension budget. It does not assume uncoupled spatial modes and it does not
make a sign claim for the remaining Schur complement.

## Result

For the 120-degree triangular lattice, with wave-radius convention

```text
q sqrt((i+u)^2 - (i+u)(j+v) + (j+v)^2),   q >= 1.0036,
```

the dyadic branch-and-bound cover of the complete fundamental shift domain
`(u,v) in [0,1)^2` reaches depth 16. At q = 1.0036 a single shift gives the following counts.

| disk radius | count at the common witness |
|---:|---:|
| 20 | 1,443 |
| 29 | 3,037 |
| joint budget (29 once, 20 once) | **4,480** |

The common shift is `(119297/131072, 99859/131072)`. The closed-disk cell
upper is also 4,480, so the strict joint maximum is proved to be exactly 4,480
at the reported shift. This improves the former 4,676 area/Voronoi bound by
196 directions. The report is
[bressloff-shift-count.json](../reports/bressloff-shift-count.json).

## Exact dyadic cell argument

Let `Q(x,y)=x^2-xy+y^2`. The shift domain is recursively covered by closed
dyadic cells. Opposite edges are identified, so every boundary shift is
included. Each node keeps only lattice points whose disk membership straddles
the node. points outside are discarded and points inside at all four corners
are counted as a constant. For a straddling point, the minimum of the convex
quadratic on a cell is attained at a corner, an edge stationary point, or the
interior stationary point. The maximum is attained at a corner. These tests
are evaluated with integer arithmetic after multiplying by `4 n^2`.

Writing `m_cell = 4 n^2 min_cell Q`, the closed-disk test is the exact integer
comparison

```text
m_cell * 2509^2 <= 4 n^2 R^2 * 2500^2,
```

after cross multiplication. `1.0036=2509/2500` exactly. The joint upper is
the sum of the two closed-disk counts in the same cell. The witness uses strict
disk interiors. Therefore a terminal cell whose closed upper equals the
incumbent cannot contain a larger strict count. This proves the exact strict
maximum even though seven terminal cells remain in the conservative cover.
The signs in `Q` correspond to the 120-degree basis vectors and are tested
directly in the unit tests.

## Independent calculation at the model wavenumber

A second integer calculation gives the same maximum, **4,480**, both at
q = 2509/2500 and at the exact binary value of q used in the solver
(approximately 1.0036017573926368). The shift **(19/128, 109/128)** gives
1,443 and 3,037 strict interior points at both values. For larger q the
same upper bound holds by monotonicity. Attainment need not persist.

This independent cover uses the triangle inequality. The greatest
lattice-norm displacement from the center of a cell of side 1/d is
√3/(2d), less than 7/(8d). Compare the center norm with R/q plus or minus
this displacement allowance. Only points in the resulting annulus need
further checks. The code uses squared integer comparisons, visits cells
breadth first and evaluates both radii at each common center. It suffices
to test integer indices from −36 to 36 since the quadratic form dominates
3/4 of each squared coordinate and the shift adds at most one.

The dimension budget uses one direction from the radius-29 disk and a second
direction from the radius-20 disk, as in the coupled rank-reduction setup. It
does not split the operator into independent modes. The angular side of the
proof still requires the ideal continuum (or the stated degree-truncated
continuation) and `M` divisible by three; the run records `M=48,96` as proof
guards, but the spatial count itself is independent of `M`.

## Reproducibility and independent checks

From the repository root, with one BLAS thread:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_shift_count.py --max-depth 16 --m 48 96 --out Figure38-119/shift_count/report.json
python -m unittest tools/test_bressloff_shift_count.py
```

The tests cover invalid radii, depth bounds, non-multiple-of-three `M`, exact
boundary inclusion, strict witness semantics, the signed quadratic form,
deterministic output, and exhaustive small dyadic grids. Independent direct
enumeration at the reported rational shift and sampled boundary/interior
shifts was used only as a cross-check; it is not part of the proof.

## Limits

- 4,480 is a finite-dimensional spatial count bound, not an instability claim.
- The exact statement concerns strict disk membership; the conservative closed
  cell cover is the proof device.
- The result counts spatial directions available to the coupled remainder; it
  does not prove a positive Schur complement or spectral stability.
- No calibration claim is made: `calibration_claim_allowed=false`.
- No solver, uncoupled-mode assumption, private source, or paper figure is used.
