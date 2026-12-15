# From the N25 switched state to the 10% endpoint

The [N25 growing mode](BRESSLOFF_SWITCHED_MODES.md) persists at all four
sampled N45 gains. We interpolated the α = 28 field and its mode from N25.
At each new gain, a bordered Newton solve used a 3N response grid and
fixed the two translations. Both the stationary equation and an independent
implementation were checked at 3N, 5N and 7N. We required residuals below
10⁻¹⁰ and checked the three amplitudes and product phase.

A first trial using the preceding field directly at 9.625% left a residual
of 7.35 × 10⁻⁴. That field was rejected. Using a secant predictor from
the two preceding fields resolved this step. The [report](../reports/bressloff-mode-bridge.json)
uses the secant sequence after the first step.

| Gain above onset | 5N quotient | 5N metric residual | Cosine to prior mode |
|---|---:|---:|---:|
| 8.75% | 0.00900907 | 2.94 × 10⁻¹¹ | 0.99426 |
| 9.25% | 0.00853631 | 4.57 × 10⁻¹¹ | 0.99917 |
| 9.625% | 0.00821398 | 6.64 × 10⁻¹¹ | 0.99944 |
| 10% | 0.00791697 | 1.29 × 10⁻¹⁰ | 0.99961 |

Cosines use the current 3N slope metric for both vectors, after lifting
the coarse starting mode. The 5N test applies the finer Jacobian directly
to the normalized 3N vector and evaluates its Rayleigh quotient and residual.
The endpoint differs from the original 10% switched field by 4.65 × 10⁻⁶
RMS before registration and less than 5.1 × 10⁻¹³ relative RMS after
translation. This supports tracking the same growing mode on the sampled
states. It leaves eigenvalue crossings between samples and a connection
to the hexagon family unresolved.

```powershell
python tools/bressloff_mode_bridge.py --n25 Figure38-116/switched_modes/n25-alpha-28.npy --n45 Figure38-115/switched-45-10.npy --out-dir replay/mode_bridge --out replay/bridge.json --status replay/mode_bridge/status.txt
python -m unittest discover -s tools -p test_bressloff_mode_bridge.py
```
