# Figure 38 positive-product hexagon junction

This note records a bounded finite-cell diagnostic for the positive-product family near the equal-hexagon meeting point. It uses the 1.21 conventions already used by the corrected continuation tools: the finite kernel, inversion-even kind, 120-degree cell, 48 orientations, bias 0.01, 96 response-aperture nodes, and excess gain `mu / mu_c - 1`.

## Numerical evidence

The reference junction excess is `0.0007097290827631816`. Equal hexagons were corrected with the 3N collocation operator at N19 and N25 on the M48 cell. Their 3N defects are `6.18e-15` and `9.41e-15`; the independent 5N defects are `6.20e-15` and `9.44e-15`. The two leading inversion-even difference modes have difference shares about 0.996118 and rate splits of `6.48e-17` at N19 and `2.35e-16` at N25. Their full Jacobian residuals are below `5.3e-16`.

The full-sector rates show the near-zero shape pair separately from the other rates. Full-mode parity is classified in centered Fourier coordinates, and difference share is omitted for non-even modes. Translation directions were checked with physical Fourier derivatives. Their normalized derivative residuals are `2.85e-13` at N19 and `7.76e-13` at N25, with physical inversion-even leakage zero at N19 and below `6.7e-16` at N25.

Four corrected unequal states were compared on each grid at ratios 0.995, 0.9975, 1.0025, and 1.005. Each unequal field was compared with an equal hexagon corrected at the same gain. All eight triad products are positive. The N25 products range from `2.05314449e-6` to `2.07179739e-6`. The 3N and independently resampled 5N stationary defects are at most `5.81e-15` on N25 and `5.78e-15` on N19 for these selected states. Ordinary and true lifted slope-weighted projections onto an orthonormal physical critical pair are recorded in the JSON report. The rotation- and sign-invariant critical-subspace shares exceed 0.9999993 for every unequal state.

Normalized gain-matched differences on opposite sides give paired dots `-0.99999741908` for the outer pair and `-0.99999935477` for the inner pair. Applying the reference-center 3N Jacobian to the normalized centered differences gives residuals `1.18e-8` and `2.96e-9` at both N19 and N25. These values use the collocated equal control at the reference excess and are sensitive to the archived junction reference. The reference is therefore treated as a diagnostic center, not an exact root.

These observations support a local identity statement. The two positive unequal sides approach the same two-dimensional inversion-even shape subspace of the corrected equal hexagon, with consistent positive-product phase and convergent stationary defects. They do not establish that the globally missing roll or switched connection exists. The comparison is local, finite-grid, and sampled at four unequal ratios on two spatial resolutions.

## Reproduction

From the repository root, with the generated Figure38-122 directory available, run:

```text
python tools/bressloff_hexagon_junction.py --out reports/bressloff-hexagon-junction.json --work Figure38-122/hexagon_junction
```

The command uses NumPy and SciPy only. Representative equal and unequal fields are archived externally under `Figure38-122/hexagon_junction`; their relative paths, shapes, and SHA-256 hashes are in the report. The reused near-track cache is identified by its relative directory, source report, generator, and state count. It is regenerated from the repository continuation reference when absent.

## Limits and metadata

This is a generated summary of model diagnostics, not a calibration claim or a stability claim. It does not assert an exact junction, a continuum limit, a unique global branch, or a connection to the roll or switched family. The report sets `calibration_claim_allowed` and `stability_claim_allowed` to false.
