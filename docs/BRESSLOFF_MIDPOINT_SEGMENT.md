# Figure 38 1.25 midpoint segment

`tools/bressloff_midpoint_segment.py` implements the five-point consistency study for fixed `N45 M72`, from `e=0.01032` to `e0=0.012701731547346086`. Importing it loads no study array and starts no solve; the unittest uses only tiny synthetic data.

The two ends are traced at five equally spaced gains. End A starts from `Figure38-125/midpoint_extension/unaligned-24.npy`. End B starts from `Figure38-connection/reverse-45-13.npy`, is resampled M48→M72, and is corrected at unchanged `e0` before the reverse trace. Predictors use square-root gain scaling; correction is `odd_compare.fixed_gain_correct` with at most ten Newton updates.

Each match records 3N/5N/7N residual and independent-residual checks, gauge, amplitudes, invariant phase, predictor correction, step norms, and translation-optimized assignment-aligned relative L2 distance. Every distance must be `<1e-10`.

Pause markers are checked before input loads, after source correction, and between gains. A present marker aborts. Field checkpoints are exclusive-created under `--checkpoint-dir`, which must be inside `--study-root`. A fresh directory runs all five gains; `--resume` requires a contiguous, hash- and provenance-validated prefix, recomputes the transferred-source gauge and metrics, and rejects tampering or missing checkpoint pairs. Reports use POSIX-relative names and hashes only.

This establishes consistency of finite samples only—not rigorous continuity, a branch connection, crossing/no-crossing, stability, or calibration. The memory gates are 4608 MiB at startup, 4096 MiB at step and match boundaries, and 3072 MiB during residual evaluation.

## Completed run

The five-gain run completed in 121 seconds. Both directions produced five
validated steps and five matched comparisons at gains
`0.01032`, `0.01091543288683652`, `0.011510865773673043`,
`0.012106298660509565`, and `0.012701731547346086`. Translation-aligned
relative L2 distances ranged from `8.300743683377298e-14` to
`1.3569775337959476e-13`, below the `1e-10` guard.

The initial corrected high-gain M48→M72 seed had residuals
`[4.71844785465692e-16, 4.44089209850063e-16, 4.44089209850063e-16]`
and independent residuals
`[4.44089209850063e-16, 4.9960036108132e-16, 4.16333634234434e-16]`
for 3N/5N/7N, respectively. Its true translation-gauge residual was
`1.87874948765095e-17`; RMS was `0.145604682480012`.

The report records `stability_claim_allowed: false` and
`calibration_claim_allowed: false`. These samples support finite consistency
only and do not prove a continuous path or crossing/stability property.

```text
python tools/bressloff_midpoint_segment.py --repo-root . --study-root . --out reports/bressloff-midpoint-segment.json --checkpoint-dir Figure38-125/midpoint_segment --pause Figure38-123/PAUSE Figure38-124/PAUSE Figure38-125/PAUSE
```
