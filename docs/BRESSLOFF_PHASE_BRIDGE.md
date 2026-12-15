# Figure 38 · Stationary phase bridge follow-up

This bounded diagnostic continues the generated N=19 inversion-even stationary
triad path between the prior ratio samples. It preserves the earlier
[triad](BRESSLOFF_TRIAD.md) and [connection](BRESSLOFF_CONNECTION.md) evidence;
the implementation is [bressloff_phase_bridge.py](../tools/bressloff_phase_bridge.py)
and the generated measurements are in
[bressloff-phase-bridge.json](../reports/bressloff-phase-bridge.json).

The model target is the orientation-hypercolumn analysis of Bressloff et al.
(2001), Figure 38 and section 6(c), DOI
[10.1098/rstb.2000.0769](https://doi.org/10.1098/rstb.2000.0769). The DOI is
source provenance only; the numerical rows here are project-generated.

## Result

One interior point was added to each prior ratio interval: 49 N=19 states,
with maximum stationary residual `5.75e-15` and maximum independent odd-mode
finite-difference residual `1.46e-13`. The leading and second inversion-odd
rates stay negative over the sampled mesh: `-4.67e-5` to `-3.61e-5` and
`-7.39e-3` to `-7.29e-3`, respectively. All sampled triad products are
positive. This is sampled finite-grid evidence, not a continuum or global
branch result.

## Phase and restart method

Phase extraction uses the actual complex projection
`h.waves.conj() @ u.ravel() / u.size`. The reciprocal indices are recovered
from the retained wave patterns (`(1,0)`, `(0,1)`, `(-1,-1)` here), rather than
from their real parts. A Fourier translation changes these coefficient phases
by `k·shift`; a manufactured arbitrary translation test verifies both the
sign and reciprocal indexing. Candidate and base are separately Fourier-gauged
to the same phase convention before invariant phase, inversion-odd content,
and distances are compared.

The unrestricted restart is physical-space Newton using the current
`Padded.derivative`, solves `J delta = -rhs`, and imposes two translation
constraints with a bordered system. The existing Fourier preconditioner is
used with the Jacobian sign corrected; damped steps require a decreasing actual
unbordered residual. The independent fixed-gain constrained correction starts
from the gauged candidate itself; the even projection is retained only as a
comparison solve. The signed restart pair is invariant in classification.

## The two X/Y = 0.675 candidates

At fixed excess gain `0.0006405110231`, the two signed candidates have
pre-gauge phases approximately

```text
candidate −: (+4.49431e-5, −1.77435e-4, +1.32491e-4)
candidate +: (−4.49431e-5, +1.77435e-4, −1.32491e-4)
```

After the actual complex Fourier gauge, both have phases
`(±9.8e-12, 0, 0)`; the base has phases below `1.3e-16`. The invariant triad
phase is the same to about `1e-11` rad, the product is
`1.61298278e-6 + O(1e-17)i`, and the amplitude ratio remains `0.6749999`.
The aligned candidate/base distance is `5.47e-8` and the aligned odd-part
norm divided by field norm is `4.1e-12` and `4.3e-12`. Candidate native and
oversampled residuals are `2.93e-12` and `1.97e-12`.

The independent constrained corrections reach native residuals `1.66e-12`
and oversampled residuals about `2.4e-15`; their distances to the candidate
are `5.41e-8` and `5.44e-8`. The even comparison roots have the same
approximately `5.5e-8` distance to the base. Together with the `4e-12`
inversion distance and invariant phase agreement, this identifies both
objects as the adjacent inversion-even stationary return at the examined
gain, with the apparent separation set by the near-fold solve precision—not
as a demonstrated noneven solution. This conclusion is limited to these two
states and this finite grid.

At N=25 with response grid 75, candidate-seeded constrained corrections also
converge: native residuals are about `1.48e-14`, oversampled residuals below
`9e-16`, and distances to the interpolated N=19 candidates are about
`5.3e-8`. Three independent N=25 representatives (ratios 0.5, 0.679739, and
1.2) have stationary residuals below `3.4e-14`. The N=25 check supports the
finite-grid interpretation but is not a continuation proof.

## Limits and replay

The report does not exclude an unsampled branch, establish global existence,
or cover the roll endpoint where phase rank is lost. The prior negative-product
roll-side family remains a separate unresolved study. No website or private
source material is changed by this pass.

The first command below regenerates the N=19 [connection fields](BRESSLOFF_CONNECTION.md)
from the checked-in model and reports. If you already have the `near-19-*.npz`
files, skip that step and point `--states` to their directory.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$tmp = Join-Path $env:TEMP 'bressloff-phase-bridge-replay'
python tools/bressloff_connection.py --group near --work "$tmp\fields"
python tools/bressloff_phase_bridge.py `
  --states "$tmp\fields" `
  --work "$tmp\measurements" --out "$tmp\phase-bridge.json" --points 1
```

Run the tests from the repository root.

```powershell
$env:PYTHONPATH = 'tools'
python -m unittest tools/test_bressloff_phase_bridge.py
```

`--no-attempts` provides a faster mesh-only replay but intentionally omits
signed restarts and N=25 checks.
