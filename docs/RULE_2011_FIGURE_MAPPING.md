# Rule 2011 Figure Mapping

Updated 2026-12-12

This ledger maps Rule, Stoffregen, and Ermentrout 2011 source figures onto the
current `rule_flicker_ei` implementation track. It keeps Rule's scalar E/I
flicker model separate from the Bressloff orientation-hypercolumn registry.

## Figure Targets

| Source target | Current implementation level | Report surface | Remaining work |
| --- | --- | --- | --- |
| Figures 1 and 2, mapping and space–time response | Generic mapping and reduced 1D probes | `validation.figures3_6` | Compare complete 1D space–time arrays at the source periods. |
| Figure 3, 1D phase diagram | Reduced 1D time-step and seed probes | `validation.figures3_6` | Compare time-averaged spatial contrast relative to the source reference site on the full grid. |
| Figure 4, 2D multistability | Random initial conditions at 55 and 60 ms on a 40 × 40 grid | [Seed comparison](../tools/rule_seeds.py) | Check long-run persistence and distinguish mixed modes from stable single stripes. |
| Figure 5 period examples | Seeded high-frequency stripe and low-frequency hexagonal examples | `reports/rule-2011-regimes.json`, `reports/rule-2011-sweep.json` | Tighten exact periods/amplitudes and initial-condition sensitivity. |
| Figure 6 frequency-amplitude map | Dense first-pass sweep grid with spatial and temporal classifiers | `reports/rule-2011-sweep-dense.json` | Increase resolution, tune thresholds, and compare to published map. |
| Figure 7, four-variable reduction | Separate model still missing | No report | Compare the bifurcation branches, pattern depth and time traces. |
| Figure 8 Floquet boundaries | Periodic shooting, branch tracking and 39 trials. The 61-period Figure 8C slice meets all seven diagnostic thresholds. The coarser map misses three checks. | `reports/rule-2011-figure8.json`, `reports/rule-2011-floquet.json`, `reports/rule-2011-fit-search.json`, `reports/source-curves/rule-2011-fig8-source-curves.json` | Review the beta scale and reference coordinates independently. |
| Figure 9 feed-forward inhibition | Three inhibitory fractions with peak spectral radii | `validation.figure9` | Compare independently with published boundaries. |
| Figure 10 hexagonal-lattice normal form | Stripe and equal-amplitude triad eigenvalues | `validation.figure10` | Estimate coefficients for the E/I model. |
| Figure 11 two-hemifield coupling | Paired fields with and without excitatory coupling | `validation.figure11` | Check longer horizons and time-step sensitivity. |

Use the [documented Floquet command](RULE_2011_IMPLEMENTATION_STATUS.md) with
`--validation` for these sections and the reduced Figure 3 and 6 seed and
time-step probes in `validation.figures3_6`.

## Current Classifiers

The sweep reports use `classification_version:
rule-spatial-temporal-diagnostics-v2`.

- Spatial diagnostics score stripe axes, square pairs, and hexagonal triplets.
- The report exports top spatial modes, mode entropy, dominant cycles, and a
  spatial confidence value.
- Temporal diagnostics export `C(T)`, `C(2T)`, and `C(3T)` plus a one-to-one,
  period-doubled, or mixed response estimate.
- Weak spatial contrast is explicitly marked in `classification_note` so a
  strong temporal repeat is not overstated as a strong visible pattern.
- The Floquet report exports the 2x2 monodromy trace, determinant, +1, -1, and
  determinant threshold conditions. Boundary candidates marked `sign_change`
  are adjacent beta, period, or amplitude grid edges where one of those
  conditions changes sign; candidates marked `nearest_margin` show the closest
  coarse-grid approach to a threshold.
- The v5 Floquet report also exports `boundary_curves`: beta-axis roots refined
  by bisection inside adjacent mode brackets and grouped as wave-number versus
  forcing-period curves. Each curve carries a `branch_label`,
  `branch_periodicity`, residual/bracket/continuity quality fields, and a
  polynomial fit in source-style axes.
- When the derived source-curve JSON is available, each Floquet boundary curve
  also carries a `source_comparison` block. The source curves are public-safe
  numeric coordinates digitized from the private Figure 8C page render; source
  crops and the QA overlay stay under `private/`.
- The v5 Floquet report carries a report-level `fit_objective`, the explicit
  zero-offset source-beta/domain normalization, and beta-axis mapping
  diagnostics for amplitude 0.6 and zero inhibitory input. The separate v2
  `rule-fit` report ranks individual and paired perturbations around
  `rule_fig8_source_like` without changing the preset.

These diagnostics are implementation tools. They should not be read as a final
reproduction of the paper's stability boundaries until the figure-level
calibration pass is complete.
