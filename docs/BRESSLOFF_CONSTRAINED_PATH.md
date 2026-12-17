# Bressloff constrained path

This exploratory round-1.25 study replays the verified fixed-gain positive,
small-X arm at gain 0.06 and bias 0.01 on retained N45/M48 fields. The
constraint is the signed critical X projection. The multiplier convention is
`F(u) = lambda*q`, where `q` is the normalized real X basis; the reported
`lambda_X` is `lambda*X(q)`. The replay evaluates the same response assembly
at 5N and independently at 7N.

## CLI

The generated-project tools must be importable normally (for example through
the caller's `PYTHONPATH`). The CLI does not modify `sys.path` or use a local
tool-path environment override. Run:

```text
python tools/bressloff_constrained_path.py --study-root STUDY_ROOT --out reports/bressloff-constrained-path.json --replay
```

`STUDY_ROOT` is the directory containing both `Figure38-connection` and
`Figure38-125`; every input, output, and report path is resolved from it.
Without `--replay`, the CLI uses the same augmented Newton assembly to solve
the four prescribed fractions `.75, .5, .25, 0` after validating the anchor.
It refuses to overwrite an existing canonical step. Replay is the
reproducibility check for the staged arrays and performs no solve.

The five prescribed states are checked at fractions `1, .75, .5, .25, 0`.
The baseline must have the verified digest, float64 shape `(45,45,48)`, finite
values, positive small-arm X, Y/Z above `.15`, and unforced 5N/7N residuals at
most `1e-12`. Each step must match its target X to `1e-12`; a repeated
baseline at the zero-X step is rejected. PAUSE sentinels in Figures 38-123,
38-124, or 38-125 stop processing.

Each row records the relative input file, SHA-256 digest, shape, X/Y/Z,
phase, continuity, first-wave RMS, projected multiplier, and unforced and
forced residuals on both response grids. Physical centered inversion is used.

## Interpretation and limits

This is a local forced feasibility diagnostic. Zero critical X projection does
not remove the whole X wave: the full spatial [1,0] orientation RMS remains a
separate diagnostic. The constrained states have a nonzero unforced residual;
their small forced residual means only that the reported multiplier closes the
specified equation. The study makes no global obstruction, branch, stability,
or calibration claim and does not establish a connection to the roll-born
family.
