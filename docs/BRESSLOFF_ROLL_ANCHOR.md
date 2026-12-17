# Figure 38 roll-anchor uncertainty diagnostic

This bounded study refines the negative-product paired crossing of the
stationary one-dimensional roll in the generated `bressloff_exchange` model.
It uses the finite kernel, bias `0.01`, and `(N,M)=(19,48),(25,48),(19,96)`.
The last case is an angular-resolution control. `x0_abs` is the model's
positive roll-amplitude projection at the paired-rate zero. `x0_signed` is
explicitly `-x0_abs` in the negative-product phase gauge; it is not the
absolute amplitude. `e0` is `mu/mu_c - 1`.

The source implementation's crossing uses `brentq` with `xtol=2e-12`. The
anchor reruns it, records actual opposite-sign broad, tight, and narrow
brackets (the last centered on the refined root at a 1e-12 scale), and
uses `xtol=5e-15` for a comparison estimate. It also records signed and
absolute x0 changes and slopes, the stationary
residual, translation residual, paired rate at the returned root, the other
rates, local rate and amplitude sensitivities, and roots obtained at several
requested tolerances.

The report stores raw estimates and deltas from the original crossing. It
separates the original-to-refined scale from the empirical tight-root spread
and from rate/eigensolver scales divided by local sensitivity. These are
defensible floating-point diagnostics for these finite calculations, not
rigorous error bounds or a proof of an exact root,
global branch property, stability, calibration, or a prediction. No three-wave
solution is continued. Both claim flags are false.

From the project directory, run the following command.

```powershell
python tools/bressloff_roll_anchor.py --repo-tools tools --pause Figure38-123/PAUSE --pause Figure38-124/PAUSE --pause Figure38-125/PAUSE --out reports/bressloff-roll-anchor.json
```

The executable CLI takes `--repo-tools`, repeatable `--pause` paths for all
three sentinels, and `--out`. It does not infer a repository or visualization
path. Run it from any directory with one numerical thread. The test file uses
the same explicit arguments and two fresh temporary outputs to check
byte-for-byte determinism, sign conventions, provenance flags, finite
validation, and path handling.
