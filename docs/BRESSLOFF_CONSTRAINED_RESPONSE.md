# Figure 38 1.25 constrained response

This package provides one shared numerical pipeline for an online run and a
replay. `--online` reads the original Figure38-connection fields, computes the
N45/N99 signed linear susceptibilities and the N99 projected nonlinear state,
and writes the three arrays below `Figure38-125/constrained_response`.
`--replay` reads those arrays and recomputes the same actions and controls; it
does not solve.

Reproducible replay command from the study root:

```text
python tools/bressloff_constrained_response.py --study-root . --repo-tools tools --out reports/bressloff-constrained-response.json --replay
```

The study root is the directory containing `Figure38-connection`. `--out` is
only the report destination. Array paths are always resolved below the study
root, never below the report or script location.

The convention is `F(u) = lambda q`, where `F` is `Padded.rhs`, `J = DF` is
`Padded.derivative`, and an externally added input is `-lambda q`. The forcing
mode `q` has unit Euclidean norm. Because that norm depends on retained grid
size, the cross-grid quantity is `lambda_X = lambda X(q)`.

The N99 projected state enforces the periodic-even subspace and `X=0`, with
`Y,Z > 0`. Its reported unforced residual is intentionally nonzero because it
is a forced state. The forced residual is checked at 5N and independently at
7N. `--replay` is an independent action check.

The verified controls are `d(lambda_X)/dX = -0.00368359324545` at N45 and
`-0.00368978719569` at N99. Their linear forecasts at `X=0` are
`9.2604222e-6` and `9.2602544e-6`; the verified N99 nonlinear projected value
is `9.2451747e-6`. These values are reference controls for review, not CLI
constants: online and replay measure and write current values and digests.

The earlier archived calculation used an earlier N45 restart and different
tolerance, preconditioner, and projection variants. Those arrays remain
unchanged. The repeat retains GMRES `rtol=2e-9`, `atol=1e-12`, `restart=110`,
and `maxiter=10`; finite-difference diagnostics retain normalized steps
`1e-6` and `5e-7`. Post-solve diagnostics now use the same normalized raw
`h.waves.real[0]` q in solve and replay; the linear solve's even-projected q is
unchanged.

On the newly generated comparison reports, the previous online/replay
roundoff differences were at most `1.19e-18` in the N45 relative action
residual and `9.26e-20` at N99; finite-difference discrepancies were below
`4.0e-19`. With the raw-q diagnostic path, both modes use identical measured
quantities. All commands above are portable and use only study-root-relative
array paths.

No continuation, stability claim, completeness claim, or global branch claim
is made. Source and solution SHA256, shape, dtype, and finiteness records are
written from the current run. Production modes require `--repo-tools`; the
lightweight unit tests use only synthetic arrays and do not load study data.
