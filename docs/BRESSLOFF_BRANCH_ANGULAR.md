# Figure 38 · 1.19 angular branch check

This is a bounded numerical diagnostic of the low-gain branch approach from
1.18. It independently corrects the positive and switched fields from the
verified 1.18 N37 and N45 M48 branch-minimum seeds at equal excess gains
0.01030, 0.01032, and 0.01034. Each case is evaluated at M48, M60, and M72.
M60 is supported here by a guarded constructor because older shared setup code
requires multiples of 24. The finite-kernel critical calculation and operator
construction are otherwise unchanged. M48 and M72 also match the standard constructor.

## Replay

From the repository root, with NumPy/SciPy available, the no-argument command
replays all 18 varying rows and three fixed controls into `replay/`.

```text
python tools/bressloff_branch_angular.py
```

This second command checks the 42 generated fields without repeating the corrector.

```text
python tools/bressloff_branch_angular.py --verify-only
```

For a fresh replay the equivalent explicit command is

```text
python tools/bressloff_branch_angular.py --seed-dir Figure38-118/branch_minimum --seed-report reports/bressloff-branch-minimum.json --out-dir replay/branch_angular --report replay/branch-angular.json --status replay/branch_angular/status.txt
```

Fresh mode refuses an existing report or field output. The fixed control sets
M72 q to the corresponding M48 q and sets
the effective critical gain so the corrector convention
`critical_mu * (1 + excess)` equals the M48 row's absolute mu. The report's
`fixed_parameters` section records the matched quantities and descriptors for
the six new arrays.

When configured, the pause marker is checked before launch and between cases. The report stores each output descriptor as filename, SHA-256 and shape. The input descriptors record the verified hashes of the 1.18 seed
files. No source-paper material is used.

The axial transfer is periodic Fourier interpolation with the real source
Nyquist coefficient split equally between the target positive and negative
Nyquist bins. M48 is run through the same transfer path as a regression check.
The positive corrector and switched fixed-gain corrector are independent. Each
row records 3N and 5N response residuals plus independently assembled residuals,
orbit-bound distances from `bressloff_orbit_bounds.distances`, amplitudes, and
invariant product phase.
Seed files are SHA-256 checked against `reports/bressloff-branch-minimum.json`
before loading. Saved-output verification checks nonzero triads, unequal
amplitudes, the positive near-zero phase, and the switched phase gap. For M48
and M72, the guarded constructor is compared with stock `Hexagon` for critical
q and mu, local matrix, diagonal, and wave arrays. M60 is explicitly outside
the stock setup guard.

## Result

All 18 original cases completed, followed by three fixed-parameter controls.
The maximum independent 5N residual over both branches
was below `4.1e-15` in the generated report. The M-dependent critical wave
numbers were approximately 1.0036017574 (M48), 1.0036017929 (M60), and
1.0036018146 (M72). The critical gain was 0.9049027317 to the reported
precision, with only floating-point-level variation across M. Each row also
records the absolute corrector gain `mu = critical_mu * (1 + excess)`.

The positive product phase stayed at numerical zero. The switched product
phase was approximately -1.611686, -1.611560, and -1.611434 at the three
equal gains, with no phase-gap collapse under angular refinement. Switched
amplitudes at the central gain were approximately
`[0.075196, 0.031517, 0.031517]` for all three M values. The relative orbit
distance bracket remained approximately 0.42816649–0.42816651 at the central
gain and changed by less than 2e-7 across the three sampled gains and both
spatial grids. Thus the shallow local approach persists at M60/M72.
At all six N/M resolutions, the center upper distance bound is below both
flank lower bounds, so the center interval is disjoint from each flank under
the stored finite-grid bounds. These samples do not show a dip shift requiring
a targeted bracket.

In the fixed-q/fixed-absolute-mu control, the three M72 distance intervals
were 0.428166601161–0.428166616841, 0.428166491639–0.428166507320, and
0.428166560090–0.428166575772 for gains 0.01030, 0.01032, and 0.01034.
The report also gives phase and amplitude deltas against the corresponding
N45/M48 rows. This isolates angular sampling at matched q and mu. It does not
alter the interpretation of the original M-dependent rows.

## Limits

These are three gain samples, two odd spatial grids, and three angular
resolutions. The distance is a finite translation/symmetry bracket. Persistence of a shallow local approach and a nonzero
phase gap does not establish a global branch connection, disconnection,
continuation through an unsampled fold, or a stability theorem.

Metadata in the report declares `calibration_claim_allowed=false` and uses the
model family `bressloff_orientation_hypercolumn` with source key
`bressloff-2001`.
