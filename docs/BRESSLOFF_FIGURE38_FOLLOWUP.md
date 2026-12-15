# Figure 38 follow-up · research snapshot 1.13

Can the generated roll and unequal-wave states be connected while their
stability changes as suggested by [Figure 38](BRESSLOFF_CONNECTION.md)?
The six tests below use the finite model. The published schematic leaves
the gain scale undetermined.

## Completed standalone studies

- [Phase bridge](BRESSLOFF_PHASE_BRIDGE.md): 49 sampled N=19 states. The two
  X/Y=0.675 candidates become the same inversion-even near-fold return after
  proper complex Fourier gauge; their aligned odd parts are about 4.1–4.3×10⁻¹²
  of field norm and the invariant phase agrees to about 10⁻¹¹ rad. This is not
  a non-even branch or a continuation proof.
- [Roll bridge](BRESSLOFF_ROLL_BRIDGE.md): 15 negative-product stationary states
  from Y=0.004 to 0.1. The translation-free odd rate crosses in
  Y=[0.0114437500, 0.0114875000], with linear estimate 0.0114556535; the
  product remains negative. This is a finite one-cell branch diagnostic.
- [Odd switch](BRESSLOFF_ODD_SWITCH.md): the leading odd zero is reproduced at
  N=19, 25 and 31, with zero estimates spread below 1.4×10⁻¹³. Signed local
  switch candidates converge, but no remote endpoint, fold, or intersection is
  established.
- [Tail control](BRESSLOFF_TAIL_CONTROL.md): the response-variable
  selfadjoint Schur calculation gives high gaps 2.6714632×10⁻³ and midpoint
  couplings 0.27540264/0.27540285 on the 243/279 fields. The resulting Schur
  remainders are 28.3914130/28.3914569, with no positive low-block margin;
  `certified=false` therefore remains required.
- [Resolvent](BRESSLOFF_RESOLVENT.md): the corrected padded-grid variational
  trial returns lower quotients 0.9996451950 and 0.9991387246. Both are below
  one, so the trial is inconclusive rather than a stability or instability
  result.
- [Tail trial](BRESSLOFF_TAIL_TRIAL.md): the lifted translation trial gives
  actual finite-form minima −8.48020×10⁻⁷ and +9.43234×10⁻⁷, while the full
  lifted majorant is negative (−7.27518×10⁻⁵ and −7.31106×10⁻⁵). The negative
  majorant invalidates that sufficient comparison only; it does not disprove
  physical stability. “Actual” here means the 99-cutoff lateral truncation on
  the lifted field, not the whole-domain continuum operator.

## Open questions

Does the local symmetry-breaking branch reach the hexagon family?
Following the phase of the product of the three complex wave amplitudes
would distinguish a change of pattern from a translation. A connection
requires a continuous path of stationary fields and a matching endpoint.

Does the weak decay persist as the spatial and angular resolutions increase?
The next check is to compare translation perturbations on the retained and
oversampled grids at the same wave vector, with a bound on omitted modes.

## Scope and reproducibility

The 0.1% benchmark remains a finite-field, fixed-direction rate-sensitivity
comparison. It is not a Schur-remainder tolerance. The wider fields use 2273
and 2617 angular nodes; they are not the 96-node baseline. Tail-control uses
the continuous `tail_multiplier` bound at the minimum radius beyond
`|i|,|j|<=99`, plus the wider schedule error for finite comparison. The
calculation is still finite in space, fixed in direction, and finite in angular
sampling. Translation modes are not claimed merely because a trial or mode
count is present.

Replay each completed study with the command in its linked document, from the
repository root, using one-thread BLAS settings:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONPATH = 'tools'
python -m unittest tools/test_bressloff_phase_bridge.py tools/test_bressloff_roll_bridge.py
python -m unittest tools/test_bressloff_odd_switch.py tools/test_bressloff_tail_control.py
python -m unittest tools/test_bressloff_resolvent.py tools/test_bressloff_tail_trial.py
```

The negative trial rules out proving positivity using this particular
majorant. A sharper estimate must retain enough of the coupling between low
and high modes to resolve the weak decay rate. Spatial and angular
convergence would still need independent checks.
