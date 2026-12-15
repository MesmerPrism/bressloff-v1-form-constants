# How the size of the periodic domain changes pattern selection

At the original period, all four spontaneous fields came within 0.4% of a particular stationary solution. At 95% of that period, all four selected a different pair of wave directions. In both cases the original stationary solution resisted small changes in shape. A successful stability test around one pattern cannot tell us which pattern will grow from a noisy, nearly uniform field.

Open [Grid & period](../viewer/reproduction.html#sensitivity) in the running atlas. Compare odd seed 11 at the original and shorter periods. Each pair of pictures holds the physical domain fixed while changing its resolution.

## Full-field distance at time 12,000

Each entry gives **27 × 27 → 39 × 39** grid results, in percent. The reference is the two-wave solution at the corresponding length. Its wave axes meet at 60°. The reciprocal lattice basis has a directed angle of 120°.

| Period | Odd 11 | Odd 23 | Even 11 | Even 23 |
|---|---:|---:|---:|---:|
| Original | 0.186 → 0.178 | 0.373 → 0.369 | 0.0692 → 0.0085 | 0.0699 → 0.0084 |
| 5% shorter | 98.20 → 98.20 | 98.21 → 98.21 | 99.81 → 99.80 | 99.01 → 99.00 |
| 5% longer | 54.81 → 54.81 | 2.156 → 2.159 | 0.0789 → 0.0089 | 0.0775 → 0.0089 |

The finer grid reduces the original even-field error roughly eightfold. Changing the stationary reference itself from 16 to 20 points per cell changes those aligned references by about 0.0066–0.0068%. Both resolutions matter at this precision. For the odd fields the third wave still decays slowly at the original length.

At the shorter length the reference alignment uses a weak second component and can be sensitive to phase. A separate lower bound removes that ambiguity. Average the nine translated cells at each within-cell location and measure the norm of the remainder relative to the field. This residual is orthogonal to every exactly repeated cell. In all four shorter fine-grid runs it lies between 70.7% and 71.9%. No phase or amplitude choice for the repeated cell can eliminate it.

## Local stability of the original pattern

The [linearized calculation](../reports/bressloff-detuning.json) uses the [Bloch decomposition](BRESSLOFF_SIDEBANDS.md) on the tripled domain. These are the largest rates per model time unit at 16 sites per cell, excluding the two translations. Within-cell perturbations repeat in every cell. Across-cell perturbations cover the remaining eight residues in four conjugate pairs.

| Period | Odd within | Odd across | Even within | Even across |
|---|---:|---:|---:|---:|
| Original | −0.000488 | −0.001704 | −0.002007 | −0.001724 |
| 5% shorter | −0.000601 | −0.000666 | −0.002189 | −0.001080 |
| 5% longer | −0.000311 | −0.001823 | −0.001725 | −0.001687 |

All signs agree at 12 and 16 sites per cell. For each of the 12 cases we added opposite small perturbations along the leading across-cell eigenmode and evolved both fields for 64 time units. The measured rates differed from the predictions by less than 1.1 × 10⁻⁹. These tests cover the chosen finite periodic domains and the centered response.

## A competing pattern at the shorter period

The [second stationary solve](../reports/bressloff-oblique.json) starts with modes (3, 3) and (3, 1) on the full tripled domain. We chose the pair after inspecting the shorter-period runs. Their magnitudes are 1.053 and 0.928 times the critical wavenumber. Their axes meet at 40.893°. We solved the nonlinear field equations with inversion symmetry to fix position, then checked the full residual and the leading eigenvalues without that symmetry restriction.

On both grids, the maximum absolute equation residual was below 4 × 10⁻¹⁵. The top shape rates were about −0.000553 for odd and −0.000223 for even. The two translation-like rates had magnitudes below 2.8 × 10⁻⁷ on the coarse grid and 5 × 10⁻¹⁰ on the fine grid. One even translation rate was slightly positive. Finite sampling breaks continuous translation symmetry, so the evidence supports decay of shape disturbances and leaves very slow phase drift open.

## Longer runs

In the [extended fine-grid runs](../reports/bressloff-competition.json), all four shorter-domain starts had a 40.893° pair by time 6,000 and kept it at the sampled times through 36,000. The two largest waves carried 99.018% of spatial power for odd and 98.395% for even. Each of the two ranked power fractions agreed with the independent stationary calculation to within 0.00006 percentage points. The [full-field comparison](BRESSLOFF_ALIGNMENT.md) also finds agreement within 0.026% after alignment.

With the 5% longer period, both even runs and odd seed 23 had two waves carrying over 99% of the spatial power by time 36,000. Odd seed 11 still had three substantial waves carrying 54.73%, 20.69% and 18.09%. Its relative equation residual rate was about 1.04 × 10⁻⁷. The [extension to 72,000](BRESSLOFF_THIRD.md) finds a persistent shape with possible positional drift.

## How to reproduce it

The [period report](../reports/bressloff-period.json) holds the centered tanh response, wrapped kernel, 24 orientations, unit midpoint step and gain at 1.2% above the original onset. The allowed wavevectors scale inversely with the physical period. We resample the same band-limited noise in fractional coordinates and solve the stationary reference independently for each period. We follow the [alignment procedure](BRESSLOFF_MATCH.md) and divide the full difference norm by the spontaneous field norm, with no amplitude fitting. All 20 baseline checkpoints agree with the archived comparison within the numerical tolerances in the generator.

The [square episode test](BRESSLOFF_EPISODE_GRID.md) uses a different geometry, sampling schedule and criterion. Its 384 runs include the original 96. The tripled-domain comparison uses only two seeds per angular field. The different grids and later observations reuse these starts. They cannot establish selection probabilities, exhaust the possible solutions or validate a human percept.

See [reproduction instructions](BRESSLOFF_REPRODUCTION.md#reproduction-instructions) for dependencies and commands. The period and competition scripts accept `--jobs 1` through `--jobs 4`. The latter checks the stored orientation preview and full-field relative residual rate at 12,000 before extending to 36,000.
