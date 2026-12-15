# Does the contoured roll stabilize farther above onset?

**No grid-independent stabilization appeared.** The leading transverse
rate stayed positive at every sampled gain on the original angular grid.
An angular grid shifted by half a bin did give a crossing. Its location
moved from 3.07 to 6.84 to 10.03 in relative excess gain as the angular
resolution increased. Two additional disturbances instead start growing
much closer to onset, near 1.15% and 6.05% above it.

The [calculation](../tools/bressloff_roll_limit.py) extends the
[earlier roll test](BRESSLOFF_EXCHANGE.md). It uses the centered and
slope-normalized logistic with offset b = 0.01, the finite local angular
kernel and the even-mode settings linked to Figure 17. See
[Bressloff et al. (2001), §6(c)](https://doi.org/10.1098/rstb.2000.0769)
and the [author manuscript, Eqs. 2.2 and 6.14–17](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf).
The choice of offset and the high gains are probes. Figure 38 gives
no numerical gain axis. Its argument concerns the vicinity of onset.

## Additional growing directions

The roll varies in the first of two spatial phases on a single periodic
cell. Its linearization separates by the Fourier index j of the second
phase. The two other critical waves of the hexagonal lattice contribute
to the j = 1 block, counting conjugate waves together. The
[negative triad](BRESSLOFF_CONTINUATION.md) meets the roll where the
smaller rate of that pair crosses upward at e ≈ 0.0002491.
Here e = μ/μc − 1 and rates are per decay time.

| Block | Excess at an upward crossing | Leading j = 1 rate there |
|---|---:|---:|
| j = 0, odd in roll phase and orientation angle | 0.01147437 | +0.0032205 |
| j = 2, largest rate | 0.06045603 | +0.0230291 |

These are results on the 81-site roll grid with 48 orientations.
The first crossing is distinct from a spatial translation because
the translation is even in orientation angle. To separate them near
zero we project onto perturbations odd under each reflection. The
second crossing joins another growing block. Neither crossing
stabilizes the roll.

Repeating with 41 or 129 sites and 24 orientations, and reversing
the sign of the initial wave on the 81-site grid, gives j = 0 crossings
within 2 × 10⁻⁹ of each other and j = 2 crossings between 0.06045 and
0.06050. On the 81-site grid the leading j = 1 rates at e = 0.02,
0.06 and 0.2 are approximately +0.00658, +0.02286 and +0.03944.

## An apparent crossing caused by the grid

Let m denote the number of orientations and sample
φ = π(l + δ)/m for l = 0,…,m−1. The usual δ = 0 grid includes 45°
and 135°. With δ = 1/2 these directions lie between samples. We
recompute the linear threshold and critical wave number at the
new angles. The sites column below gives the number along each
periodic spatial phase.

| Sites | Angles | Excess at second j = 1 zero | Excess at leading j = 1 zero | Second rate at leading zero |
|---:|---:|---:|---:|---:|
| 41 | 24 | 3.07143 | 3.07208 | −0.0000560 |
| 81 | 24 | 3.20304 | 3.20347 | −0.0000360 |
| 41 | 48 | 6.84012 | 6.84139 | −0.0000778 |
| 41 | 72 | 10.02799 | 10.02888 | −0.0000438 |

All four rows use δ = 1/2. The second-largest rate crosses downward
first. At the later zero every other independent block has negative top rate,
including the whole j = 0 block. The entries of `all_other_rates` in
the [report](../reports/bressloff-roll-limit.json) follow increasing j,
with the second rate at j = 1. Conjugate negative j duplicate the
same rates. This check is for the finite discretization.

The ordering of the two transverse directions matters. Near e = 0.01
the largest rate belongs to a perturbation with equal changes of the
two transverse critical amplitudes. By each shifted-grid crossing the
largest rate projects onto opposite changes, and the second rate projects
onto equal changes. Those projection shares are only 16–27% by then.
An ordering by rate alone does not identify a connection to a particular
three-wave branch.

At e = 4 on 41 sites the half-bin shift gives a leading rate of
−0.0990 for 24 angles and +0.1079 for 48 angles. The unshifted
24-angle grid still has a growing disturbance. At these gains the
logistic response saturates over much of the field. Stability depends
on the local slopes at the remaining active samples. Inclusion of
near-zero activity channels matters even when the roll amplitude is
similar. This sensitivity makes the shifted-grid crossings unsuitable
as evidence for the continuum exchange.

| Angles at e = 4 | Maximum slope, δ = 0 | Maximum slope, δ = 1/2 | Leading j = 1 rate, δ = 0 | Leading j = 1 rate, δ = 1/2 |
|---|---:|---:|---:|---:|
| 24 | 1.0001 | 0.4678 | +0.44001 | −0.09900 |
| 48 | 1.0001 | 0.8060 | +0.17692 | +0.10787 |
| 72 | 1.0001 | 0.9064 | +0.14555 | +0.13339 |

These six samples use 41 spatial sites. The critical roll amplitude
ranges only from 2.838 to 2.852. The two angular placements become
closer in rate as the bin count rises, while the 24-angle predictions
even differ in sign.

## Computation and limits

We continue the stationary equation by Newton corrections at increasing
gain, restricting only the base roll to reflection symmetry in its
spatial phase and angle. For odd spatial size, starting from the
negative cosine places the crest half a grid interval away modulo
whole-site translations. This tests spatial sampling separately from
the angular shift. Each stationary solution is checked against the
full equation. At larger gains steep transitions can prevent a grid
from resolving translations. The report gives the translation-like
rate only when the squared overlap of one of the six largest j = 0
eigenvectors with the weighted phase derivative exceeds 0.99.
Otherwise the reported axial maximum includes all modes.

Both j = 1 rates are positive at all 56 unshifted samples. The gain
range depends on resolution. For example, on 81 sites with 48 angles
we follow the positive initial cosine from e = 0.01 through e = 2.
The translation overlap falls from 0.99952 at e = 0.06 to 0.95512 at
e = 0.08. By e = 0.12 the six largest j = 0 eigenvectors carry
negligible translation overlap. This limits conclusions about smooth
continuum solutions at large gain. On 41 sites and 24 angles we
repeat the unshifted continuation up to e = 4 with half the gain
increments. The relative field discrepancy is below 10⁻¹² at all 23
paired checkpoints. This checks the step sequence on that specific grid.
Across the 86 sampled rows the maximum absolute stationary residual
is below 4 × 10⁻¹⁴ and the maximum eigenpair residual is below 3 × 10⁻¹².

With D the pointwise slope, the symmetric representation is
μ √D K √D − I. We use a real Fourier representation in the first
phase because the base field is reflection-even. To recover a
field direction from an eigenvector p we use K √D p up to a common
factor. This avoids dividing by very small slopes. The two critical-wave
projection shares describe alignment with equal or opposite changes of
the two transverse amplitudes after accounting for the roll sign. At
large gain these waves need not describe most of the eigenvector.

The calculation samples one path of stationary rolls at one wave
number per grid. It cannot exclude disconnected branches, narrow
intervals between samples or effects of larger domains. No asymptotic
claim at arbitrarily large gain follows from the sampled signs.

Run with NumPy and SciPy. The script needs no private inputs.

```powershell
python tools/test_bressloff_roll_limit.py
python tools/bressloff_roll_limit.py --out "$env:TEMP/bressloff-roll-limit.json"
Get-FileHash "$env:TEMP/bressloff-roll-limit.json", reports/bressloff-roll-limit.json
```
