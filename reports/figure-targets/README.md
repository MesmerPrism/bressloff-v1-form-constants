# Figure targets

[The v3 report](bressloff-generated-stills.json) covers the 16 visual-field
panels in Figures 29–36. Each row contains a generated 192 × 192 image,
the preset, baseline and fitted renderer parameters, scores, residuals and
six diagnostic checks. Source masks, crops, page renders, digitized stability
curves and extraction settings stay under the ignored `private/` directory.

## Reproduce the comparison

Run from the repository root with the release executable, Python, PyMuPDF,
Pillow and NumPy. Rebuilding the private inputs requires the authorized local
2001 PDF specified in [stability_targets.py](../../tools/stability_targets.py),
the existing 160 dpi renders and `private/figure-targets/source-mask-config.json`
with panel identities and approximate locations. The vector path and panel
registration checks are specific to this edition. Inspect the panel boundaries
again if the layout or rendering scale changes.

```powershell
cargo build --release --manifest-path rust-v1-sim/Cargo.toml
python tools/stability_targets.py
python tools/stability_crops.py
python tools/extract_bressloff_source_profiles.py --config private/figure-targets/source-mask-v2.json
python tools/regenerate.py paper-calibration figure-targets/bressloff-generated-stills
python tools/geometry_audit.py
```

The extraction step pads to a square, resamples, thresholds and writes
aligned masks and profiles to `private/figure-targets/derived-v2/`.
The regeneration command compares temporary outputs. Use `--update` only
after reviewing differences. A checkout without these inputs can display
the tracked report and run the synthetic tests.

## How to read the scores

The single-map renderer evaluates scalar planforms at inverse-mapped retinal
coordinates. The double-map renderer draws oriented line elements. Foreground
Dice measures overlap of active pixels. Edge Dice matches horizontal and
vertical transitions at identical positions and orientations, with zero
spatial tolerance. Empty edge sets provide no evidence of agreement.

`--fit-geometry` maximizes the mean of both Dice scores using the same masks
used for evaluation. The search varies phase, scale and rotation, with
threshold and center adjustments for scalar images and stride for glyphs.
The square extension evaluates the analytic field beyond the circular
viewport. Each row records this choice. These in-sample fits leave the
interactive presets unchanged.

As of 2026-12-12, all 16 panels have comparisons and none pass all six
checks. Figure 29b improves from 0.264 to 0.880 on the search objective.
Its fitted roll gives 36 rays and passes five checks. The remaining
30° discrepancy comes from the dominant bin of a 24-bin angular profile,
which cannot resolve 36 cycles. The supplementary audit samples 720 angles
at radii 24–47, 48–71 and 72–91 pixels. Both images have dominant order
36 in all three annuli, with phase discrepancies of 0.014°, 0.006° and
0.028° modulo one ray spacing. This comparison shares the fitting data.
It leaves the original gate unchanged. Review registration, threshold
sensitivity and orientation measurements independently before making a
calibration claim.
