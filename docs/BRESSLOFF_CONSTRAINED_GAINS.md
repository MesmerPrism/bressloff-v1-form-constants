# Bressloff constrained-gains study

This is a local, replayable comparison of the signed residual required to
hold the critical X projection at zero on the same positive X<Y branch at
gains 0.025 and 0.10. It uses only N45/M48 generated fields, bias 0.01, and
the finite kernel. The completed gain-0.06 pilot is a sibling diagnostic
reference; none of these measurements establish a global connection.

## CLI

`--root` is the visualizations directory containing `Figure38-connection`.
The default data directory is `ROOT/Figure38-125/constrained_gains`. For
scratch-only work, pass `--data-root`; generated arrays are written below
the supplied data directory at `Figure38-125/constrained_gains`, while raw source paths still
resolve from `--root` and reported generated paths remain canonical
`Figure38-125/constrained_gains/...` paths.

From a study root containing `Figure38-connection` and
`Figure38-125/constrained_gains`, replay with portable relative paths:

```text
python tools/bressloff_constrained_gains.py --root . --output reports/bressloff-constrained-gains.json --replay
```

Without `--replay`, the CLI corrects the 10% anchor on 5N, performs one
projected X=0 solve per gain, and refuses to overwrite existing arrays.
Replay performs no nonlinear solve. It validates raw SHA-256 provenance,
float64 shape `(45,45,48)`, finite values, gain identity, signs, X/Y/Z,
centered inversion, [1,0] orientation RMS, registered/corrected motion, and
unforced and forced 5N/7N residuals. The stored fields are the 10% baseline
after 5N correction and the X=0 fields at both gains. The multiplier uses
`F=lambda*q`; the applied external input is `-lambda*q`, with
`lambda_X=lambda/sqrt(2*u.size)`. The Newton action projects through the
inversion-even field and normalized-X complement, while retaining identity
action on the complement. Correction motion is guarded below `1e-5` and
forced motion below `0.025`.

The production online and replay reports matched byte-for-byte. GMRES uses
the explicit `callback_type="pr_norm"`, so `maxiter=10` retains
the intended restart-cycle budget rather than being interpreted as ten inner
iterations.

Measured rows were:

- Gain 0.025: `lambda=0.0019798983532022035`,
  `lambda_X=4.49050065548343e-06`, full-X RMS
  `0.00024497680250350505`, unforced 5N/7N residual
  `1.33e-05`, forced 5N/7N residual below `6.2e-16`.
- Gain 0.10: `lambda=0.006004240441372995`,
  `lambda_X=1.3617893865136198e-05`, full-X RMS
  `0.0007095003498925882`, unforced 5N/7N residual
  `4.02e-05`, forced 5N/7N residual below `9.5e-16`.

## Limits

The comparison tests persistence of a signed local forcing residual at two
sampled gains. It does not test stability, exclude an unforced X=0 state,
remove the full X wave, or establish a global obstruction or roll-family
connection.
