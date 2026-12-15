# Figure 38 from 6% to 10% above onset

The [follow-up continuation](BRESSLOFF_ARC.md) traced the second solution
through a turn to a third solution at the same gain. This note preserves
the two original paths and the failed fixed-gain step that motivated that test.

**At 10% above onset, two ways of solving the same 81 × 81 equations give different small-wave states.** Continuing the matched 6% solution gives X/Y = 0.012935. Restarting at 10% from the coarser grid gives 0.020208. Both have a nonzero first wave and a maximum equation residual below 5 × 10⁻¹⁴. Their full fields differ by 0.919% and their first-wave vectors differ by 35.50%, relative to the restart. Thus the original 10% result depends on how the state was reached as well as the spatial resolution.

The large-wave states agree between the two paths at 8% and 10% on all three grids. Full-field differences there are below 1.1 × 10⁻¹³. At 8% both routes to the small-wave state agree to within 1.8 × 10⁻¹³. The 10% small-wave discrepancy appears only at 81 sites among the grids tested.

## What survives spatial refinement?

The table compares the two finest grids along the 0.25 percentage point continuation paths. The two columns for each arm give the difference in the full field, then in X alone. The arm names refer to the strength of the first wave relative to each of the other two.

| Above onset | Small arm, field | Small arm, X | Large arm, field | Large arm, X |
|---:|---:|---:|---:|---:|
| 6% | 0.0347% | 0.0420% | 0.0280% | 0.00015% |
| 7% | 0.1027% | 0.5554% | 0.0899% | 0.00104% |
| 8% | 0.2426% | 3.7012% | 0.2130% | 0.00351% |
| 9% | 0.4820% | 9.2144% | 0.3855% | 0.00713% |
| 10% | 0.7793% | 2.3234% | 0.5642% | 0.01021% |

With the working tolerances below, the 63-to-81 comparison first misses a check at 7% on the small arm and 7.25% on the large arm. The last preceding samples to pass all three checks are 6.75% and 7% respectively. Both first misses concern the full field. The small arm's first-wave vector and projection each first exceed 1% at 7.5%. On the large arm those two quantities stay within 1% through 10%, even as the overall field changes. Doubling all three tolerances moves the first misses to 7.75% and 8%. The coarser 45-to-63 comparison already misses the full-field threshold on the small arm at 6%.

The observed maximum of the small arm's X/Y shifts from 6.5% to 7.5% to 8.25% above onset on 45, 63 and 81 sites respectively. The improved agreement in X/Y near the upper end therefore cannot by itself show spatial convergence. At 10% only 0.067% of the squared field change from 63 to 81 sites is in the first wave and its conjugate. For the large arm this share is 0.019%.

## Does a smaller step resolve the discrepancy?

The [independent path check](../reports/bressloff-paths.json) reconstructs the 8% and 10% fixed-gain states again. From the 8% state we repeat the forward calculation on 81 sites with both 0.25 and 0.125 percentage point increments. At the nine common gains the largest relative field difference is 2.89 × 10⁻¹³ or less. The projected ratios at the original step agree with the 6% start within 9.1 × 10⁻¹⁴. The finer steps return X/Y = 0.012935 at 10%. The forward result is reproducible with both choices of step.

| Route at 10% above onset | X/Y | X | Whole (1,0) wave RMS |
|---|---:|---:|---:|
| Increase gain on 81 sites | 0.012935 | 0.002728 | 0.002818 |
| Increase spatial resolution at fixed gain | 0.020208 | 0.004262 | 0.004320 |

For these two fields we also compare the magnitudes of every spatial Fourier coefficient in every angular channel. Translation preserves those magnitudes. By the reverse triangle inequality and Parseval's identity their relative difference bounds the field mismatch from below for any translation. This bound is **0.8825%**, close to the observed 0.9191%. A spatial shift therefore cannot make the solutions coincide. The first wave and its conjugate account for 28.24% of the squared difference **between paths** on the 81-site grid. This quantity is distinct from the 0.067% share **between grids** on the forward path.

The [reverse calculation](../tools/bressloff_paths.py) tries to step from the 10% fixed-gain solution back to 9.875%. The first corrector did not converge within 12 Newton steps. The report retains the failure and the last confirmed state at 10%. There is no inferred endpoint at 9.875%.

## What remains open

No vanishing first wave, equal hexagon or roll was observed in this interval. A small residual certifies only the accuracy of the discrete equation solve. These calculations do not determine which solutions persist in the continuum, which are stable, or which might be selected from noise. An exact diagram of the branches would require a continuation parameter that can follow turns in gain together with additional spatial convergence tests.

## What the test compares

The [previous calculation](BRESSLOFF_BEYOND.md) found that one wave in a positive unequal pattern looked very small at 10% excess gain. A coarser spatial grid made that wave appear smaller. This follow-up holds the gain fixed when comparing grids, and takes smaller steps in gain on each grid separately. It concerns one periodic cell in the even orientation model with a finite angular kernel, logistic bias 0.01 and 48 orientations. The excess e is μ/μc − 1. X is the signed projection of the first spatial wave onto its critical angular vector. Y is the mean of the other two critical projections.

## Method and controls

1. Reconstruct the two original arms at 45 × 45 spatial sites from their archived continuation anchors. Recover the 6%, 8% and 10% solutions using the original gain steps.
2. At each of those three gains separately, interpolate the entire stationary field from 45 to 63 sites per side, correct it with Newton iteration at that gain, then repeat from 63 to 81. These fixed-gain restarts provide an alternative path to 8% and 10%. They also reproduce the matched starts at 6%.
3. Starting from the corrected 6% state on each grid, take 16 steps of 0.25 percentage points to 10%. This halves the previous step. The first step starts at the 6% field. Subsequent predictors use the last two fields on that grid. Correct every step with the original nonlinear field equation. Both arms together give 102 fields across the three grids.
4. Check the original amplitudes and wave norms wherever they were archived. Compare the 8% and 10% fields from the two paths at identical resolutions. Agreement between paths is a check on continuation. Agreement between resolutions is a separate check on the discretization.

## Measuring a difference

The [script](../tools/bressloff_endpoint.py) uses periodic Fourier interpolation on both spatial axes. It preserves angular samples, phase convention and amplitude. No shifts, rotations or scale factors are fitted. Each difference is relative to the finer grid.

| Measurement | Definition | Working tolerance |
|---|---|---:|
| Full field | Euclidean norm of the difference over all spatial and angular samples divided by the finer field norm | 0.1% |
| Whole wave | Norm of the difference between the two complex (1,0) Fourier coefficients across 48 orientations divided by the finer coefficient norm | 1% |
| Projection X | Absolute change in X divided by the finer absolute X | 1% |

These are numerical reporting thresholds selected for this comparison. They have no status as tolerances in the paper. We report the last sampled gain in the uninterrupted sequence satisfying all three checks, and the next tested gain. These intervals depend on the thresholds and do not locate bifurcations.

The [report](../reports/bressloff-endpoint.json) also stores the fraction of total squared field change carried by the (1,0) wave and its conjugate. For a difference field Δ and its normalized Fourier coefficient c, this is 2 mean(|c|²) / mean(Δ²). A small wave can change substantially relative to its own amplitude yet account for little of the overall change. A projection near zero is especially sensitive to its denominator.

## Reproduction

Use the [numerical environment](BRESSLOFF_REPRODUCTION.md) with the archived continuation and higher-gain reports. Two processes run the two arms independently. One process gives a lower-memory option. The optional plot and CSV export uses Matplotlib and the saved endpoint report.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python tools/bressloff_endpoint.py --jobs 2 --out "$env:TEMP/bressloff-endpoint.json"
Get-FileHash "$env:TEMP/bressloff-endpoint.json", reports/bressloff-endpoint.json
python tools/bressloff_paths.py --jobs 2 --out "$env:TEMP/bressloff-paths.json"
python -m unittest discover -s tools -p test_bressloff_endpoint.py
python tools/bressloff_endpoint_plot.py --out "$env:TEMP/figure38"
```
