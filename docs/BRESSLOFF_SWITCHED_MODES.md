# Tracking the growing mode along the switched branch

The [24 regenerated N25 states](../reports/bressloff-switched-modes.json)
span normalized α from 0 to 28. Each has a positive one-cell eigenvalue
on the 3N response grid. The leading observed rate ranges from 0.0001187
to 0.01388. It reaches 0.009424 at α = 28. Independent stationary
residuals on 3N, 5N and 7N stay below 4.01 × 10⁻¹¹.

The minimum absolute cosine between neighboring leading vectors is
0.99105 or higher, with the smallest value between α = 2 and 3.
We normalize both vectors in the later state's slope metric. Each
leading eigenpair has a metric residual below 10⁻¹⁴. Its squared
projection on the two translation derivatives stays below 10⁻¹⁹.
The smallest observed separation from the next returned rate is about
0.000119. The sample supports continuity of the observed growing mode.
An exchange between samples remains possible.

The separate N45 comparison uses the 10% endpoint. See the
[intermediate gains](BRESSLOFF_MODE_BRIDGE.md) for the change in resolution.

```powershell
python tools/bressloff_switched_modes.py --endpoint Figure38-115/switched-45-10.npy --data-dir replay/switched_modes --out replay/switched-modes.json
python -m unittest discover -s tools -p test_bressloff_switched_modes.py
```
