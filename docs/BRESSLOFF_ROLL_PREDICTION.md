# Bressloff near-roll prediction check

This bounded diagnostic corrects the full stationary fields at N19 M48 and N25
M48 for signed `Y=(A2+A3)/2` controls ±0.001, ±0.0005, ±0.00025, and
±0.000125. The anchor comes from `bressloff_continuation.from_roll`; each field
is corrected with `bressloff_connection.constrained` on 3N and independently
checked on 5N and 7N. Negative controls are obtained by translating coordinate
two by half a period and then solving again. The translated solution is also
checked directly, including its residual and its recovered signed Y.

The parent coefficients `-90.57849694` for X and `6.442379342` for excess are
rounded analytic predictions supplied in advance. They are recorded as
predictions, not fits, with the companion report named
`BRESSLOFF_ROLL_CURVATURE.md`. The report compares them with the fully corrected
X and gain values, records paired and signed triad products, anchor overlap,
target-Y error, A2/A3 symmetry, and the behavior under halving |Y|.

The report does not infer an observation order from the smallest controls. Any
reported ratio is a direct ratio of prediction errors, and the report labels
these ratios as positive-sign controls only. No convergence, stability,
calibration, continuum, or trivial-roll claim is made. Stability and calibration
flags are false.

The stricter table applies two additional fixed-signed-Y Newton corrections per
point, with GMRES `rtol=1e-12` and `atol=1e-16`. It is kept separate from the
original table. In the completed run, independent 5N/7N residuals decreased
from about `4.3e-15` to about `4.2e-17`, while the first halving error ratios
remained about `15.884` for X and `15.986` for excess. Later strict ratios were
X `16.29` then `24.58--24.81`, and excess `16.11` then `18.18--18.22` across
N19/N25. Thus the tolerance sensitivity is real for residuals but does not
explain away the coordinate-error pattern. The report records pointwise strict
minus original changes; at the two smallest positive controls, |dX| was about
`9.7e-11` and `1.6--2.5e-12`, and |d excess| about `3.7e-12` and
`0.6--1.0e-13`. Field residual size is not used as a coordinate-error proxy.
All report values are required to be finite; a failed strict solve raises an
error rather than silently accepting a noisy result. The report gives the
independent actual maximum residual separately for 5N and 7N for each table;
these residuals are not treated as coordinate-error estimates. The CLI always
recomputes both tables and never reads an existing output report.

Run from the project repository with one CPU thread:

```text
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_roll_prediction.py --source-root tools --out reports/bressloff-roll-prediction.json --pause Figure38-123/PAUSE --pause Figure38-124/PAUSE --pause Figure38-125/PAUSE
```
