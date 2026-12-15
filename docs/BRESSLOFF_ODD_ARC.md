# Figure 38 · Finite-amplitude translation-free odd arc

This diagnostic continues the verified odd-trace direction using its bordered
GMRES stationary solver. It starts at normalized signed amplitudes 0.04 and
0.08, then advances through 0.16, 0.32, 0.50, 0.75, 1, 1.5, 2, 2.5, and
3, 4, 5, 6, 8, 10, and 12 where convergence permits, stopping at the first
10% excess-gain limit. Each row retains the two translation gauges and
the signed odd-direction gauge, and records the unwrapped invariant product
phase, complex amplitudes, gain excess, 3N/5N residuals, and an independent
3N nonlinear residual. If a target fails, one midpoint is attempted using the
last converged secant state.

## Reproduction

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_odd_arc.py --out reports/bressloff-odd-arc.json
python -m unittest discover -s tools -p 'test_bressloff_odd_arc.py'
```

The run uses one temporary directory and only project reports and generated
solver code. The report has `calibration_claim_allowed: false` and does not
modify the earlier odd-trace or phase-path tools.

## Interpretation

Converged rows with continuous unwrapped phase and nonzero amplitudes establish
only a finite-cell stationary arc. A gain turn, phase turn, roll approach, or
real-branch meeting must be distinguished from a solver failure using the
reported gain, magnitudes, residuals, and matched N25/N31 endpoint checks. A
failed target is inconclusive. The next discriminating step for a resolved turn
is a shorter pseudo-arclength bracket on both sides at N25, followed by an
independent N31 endpoint check.

## Extended result

All N19 targets through normalized alpha 12 converged. Gain excess rises
monotonically from 0.00127428 at alpha 0.04 to 0.0237567 at alpha 12, well
below the 10% stop. The unwrapped translation-invariant product phase advances
from −3.1204 radians, initially near the real negative phase −π, to −1.5808
radians, moving away toward −π/2 rather than returning to a real-product
phase. At alpha 12 the complex amplitude magnitudes are approximately
(0.11643, 0.04938, 0.04938), so neither the weak pair nor the strong wave
approaches a roll zero. No gain fold or phase turn was sampled.

All physical 3N/5N and independent residuals remain below 7×10⁻¹⁵ on N19;
the translation/gauge residual reaches 7.66×10⁻¹⁵. The matched normalized-alpha endpoint also converges at N25
(gain 0.0237567, 5N residual 3.3×10⁻¹⁶) and N31 (gain 0.0237567, 5N residual
3.9×10⁻¹⁶). This is evidence for a resolved finite-cell odd arc through alpha
12, not evidence of a real stationary branch or a roll connection.

The next discriminating step is adaptive continuation from the N25 alpha-12
endpoint toward the 10% gain limit, with N31 repeated at the matched endpoint;
phase convergence toward zero or a gain/phase tangent change should be
bracketed rather than inferred from the current trend.
