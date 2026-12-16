# Figure 38 N459/M96 spatial modes

This records the verified paired N459 weak-shift mode run. The tracked report
is `reports/bressloff-spatial-modes-459.json`; vectors and sidecars remain in
the generated Figure38-122 work directory.

The adapter in `tools/bressloff_spatial_modes_459.py` isolates the reusable
N351 Krylov/deflation core and restores its globals after every configured
call. The target is N=459, M=96, P=1377, with `schedule(Q, 459)` requiring
4349 aperture nodes. The stationary field is unshifted; its adjacent
`result.json` may omit `shift` or contain `[0.0, 0.0]`. The modes must carry
the verified nonzero weak shift. Field checks use both 3N and 5N evidence with
maximum residuals no greater than `1e-12`; mode solver, independent physical,
metric, projected, and original full residuals are strict `<1e-11` checks.

Warm vectors are accepted only from the verified N423 report and are checked
by shape, dtype, finiteness, and SHA-256. The N459 field sidecar must identify
the N423 field report output SHA as its `input_sha256`, and its own output SHA
must match the field file. Neighbor validation additionally requires the first
mode SHA and D-weighted deflation check. Assembly rejects changed Q, MU, bias,
target tolerance, non-finite rates, swapped first/neighbor sidecars, and any
vector shape, dtype, finiteness, or hash mismatch. Neighbor launch validation
binds both the supplied saved vector and the input field to the verified first
sidecar before entering the solver.

## Measured result

The accepted external field has SHA-256
`6dfe90ff6f97613deb3012dccc2f3e7c71f9770a9bc7082f0a1efa4d0de58e2a`, with
4349 scheduled nodes and independent 3N/5N maximum residual evidence below
`1e-12`. The first mode rate is `-3.865233288991021e-07`; its eigen residual,
physical residual, and metric residual are respectively
`3.140334747041004e-12`, `3.1403292084499e-12`, and
`3.0747872405644102e-12`. The neighbor rate is `-2.1201060302900032e-06`;
its projected, original-full, physical, and metric residuals are
`2.9480925504410784e-12`, `2.9481064042080277e-12`,
`2.9481041367562668e-12`, and `2.8697519474673263e-12`. The assembled report
also records the verified D-weighted deflation check and sampled N423-to-N459
relative-rate comparisons of `0.00043911797555889706` and
`0.0005816050233817572` for first and neighbor.

These are finite-grid numerical diagnostics only. Calibration and stability
claims remain disabled, and solver residuals remain separate from integration
uncertainty in `cross_budget`.

## Reproducible commands

The completed run used the following relative commands from the repository
root, with one CPU thread and after checking the Figure38-122 `PAUSE` marker.
The field and independent field validation preceded both modes:

```text
python tools/bressloff_spatial_modes_459.py --first --input Figure38-122/spatial_459/m96-459.npy --warm Figure38-120/spatial_modes_423/first-423.npy --out Figure38-122/spatial_modes_459/first-459.npy --report Figure38-122/spatial_modes_459/first-459.json --max-seconds 7200
python tools/bressloff_spatial_modes_459.py --neighbor --input Figure38-122/spatial_459/m96-459.npy --saved Figure38-122/spatial_modes_459/first-459.npy --warm Figure38-120/spatial_modes_423/neighbor-423.npy --out Figure38-122/spatial_modes_459/neighbor-459.npy --report Figure38-122/spatial_modes_459/neighbor-459.json --max-seconds 7200
python tools/bressloff_spatial_modes_459.py --assemble Figure38-122/spatial_modes_459 --report reports/bressloff-spatial-modes-459.json
```

The explicit 7200-second bound is part of the future run metadata. The
conservative memory allowance is about 6.5 GB (12 double real Arnoldi columns
alone are approximately 1.6 GB, plus field, workspace, and temporaries); no
production allocation was made for this preparation. Solver residuals remain
separate from integration uncertainty in `cross_budget`, and the adapter makes
no calibration or stability claim.

The first and neighbor sidecars and vectors were independently revalidated
before assembly. Future reruns must use a fresh output directory and the same
fail-closed provenance checks; no duplicate or interrupted solve is implied by
this report.
