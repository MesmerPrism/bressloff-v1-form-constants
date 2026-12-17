# Bressloff translation edge spot check

This finite-grid diagnostic reports the four smallest ordinary damping
eigenvalues of the coupled operator `H` for N21/M96 and N33/M96. It samples
the coordinate axis, the stored off-axis direction, and the physical weak
shift direction at radii `0.0105` and `0.015`.

The physical shift is

`SHIFT=(0.009003755154396532, 0.004017676080134898)`

with coordinate angle `0.419707927114631`. Coordinate angle zero is an axis
of the chosen coordinates and is not the physical angle under the hexagonal
basis. The stored off-axis direction retains its small N-dependent angle
difference.

## Measured minima

The table gives the smallest of the four ordinary damping eigenvalues and the
range of the four independently computed `eigsh` residuals. The complete four
eigenvalue spectra, orthogonality diagnostics, norms, and signed diagnostics
are in the [generated report](../reports/bressloff-translation-edge.json).

| grid | radius | direction | minimum | residual range |
| --- | --- | --- | --- | --- |
| N21/M96 | 0.0105 | coordinate axis | 1.4624239951939528e-6 | 7.040283836171482e-16 to 2.6773534302881787e-13 |
| N21/M96 | 0.0105 | stored off-axis | 4.446004165303723e-7 | 7.66692374208772e-16 to 2.4970060221861385e-14 |
| N21/M96 | 0.0105 | true weak shift | 4.538006358158801e-7 | 6.750877883746313e-16 to 1.0173308822843686e-13 |
| N21/M96 | 0.015 | coordinate axis | 2.9841904895367117e-6 | 6.847319950552053e-16 to 3.6401394727557587e-14 |
| N21/M96 | 0.015 | stored off-axis | 9.076614929072378e-7 | 7.332799667584224e-16 to 6.73523427726283e-14 |
| N21/M96 | 0.015 | true weak shift | 9.26440209127835e-7 | 6.518742790649635e-16 to 5.829486401565931e-14 |
| N33/M96 | 0.0105 | coordinate axis | 1.4119149167598022e-6 | 7.728384651141602e-16 to 3.317896799886158e-13 |
| N33/M96 | 0.0105 | stored off-axis | 4.2956259528279855e-7 | 7.431091299980798e-16 to 8.742162405633341e-14 |
| N33/M96 | 0.0105 | true weak shift | 4.384391552609111e-7 | 8.032148881218061e-16 to 4.4598306671880655e-14 |
| N33/M96 | 0.015 | coordinate axis | 2.8811518347586637e-6 | 8.280877568719019e-16 to 2.618740542867325e-13 |
| N33/M96 | 0.015 | stored off-axis | 8.769646140436208e-7 | 8.473978730015364e-16 to 1.646966195785831e-14 |
| N33/M96 | 0.015 | true weak shift | 8.950833018384691e-7 | 8.961753869926563e-16 to 1.1082843587509923e-13 |

All listed minima are positive on these sampled directions. The smaller
radius checks and the larger positive spot checks still leave angular gaps
between the three directions. They therefore do not extend the parent
conditional sufficient radius into an all-direction statement beyond its
reported bound.

The values are ordinary damping eigenvalues of `H`. They are not negatives of
dynamical growth rates and they do not supply an exact, continuum, global,
calibration, or all-angle claim.

## Portable command

From the generated study checkout root, use

```text
python tools/bressloff_translation_edge.py --repo-root . --study-root . --pause Figure38-124/PAUSE --out reports/bressloff-translation-edge.json
```

The relative inputs are the generated `Figure38-120` and `Figure38-121`
archives together with the repository reports. No private source material is
part of this diagnostic.
