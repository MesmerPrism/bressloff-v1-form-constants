# Odd versus reverse-45 same-gain comparison

This standalone study compares the signed odd family against the previously
connected unequal reverse-45 family at exactly the same gain and retained
resolution (`N=45`). It does not read concurrent `odd_endpoint` output.

The odd seeds are reconstructed once by calling the stable
`bressloff_odd_endpoint.continue_n25()` loop and retaining its stored N25
fields at α=22, 26, and 28; no dominant-harmonic seed is used. They are
transferred to N45 by Fourier resampling and corrected through gain steps no
larger than .001 with a full-field fixed-gain Newton solve and two translation
gauges. The reverse fields are loaded only through
`bressloff_connection.load_high(None, folder, 45, i, "reverse")` and checked
against `reports/bressloff-connection.json`, using `LEVELS.index(target)` (the
requested .10/.08/.06 archive positions are 0/3/5) and an excess assertion.

## Replay

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_odd_compare.py `
  --connection-folder replay/connection `
  --out replay/odd-compare.json
```

Wave coefficients use the explicit normalization
`h.waves.conj() @ u.ravel() / u.size`. The sorted coefficient-magnitude lower
bound is exactly
`sqrt(2) * ||sorted(|a_odd|)-sorted(|a_reverse|)|| / reverse_rms`, allowing
triad permutations. The optimized continuous-torus distance is an attained
numerical upper comparison; neither metric is a continuum distance proof.

The report keeps separate odd 3N, odd 5N, independent, and translation-gauge
residuals, as well as the corresponding reverse-field archive checks. The
endpoint seed check uses the established 1e-10 physical tolerance; a relaxed
5N value is not hidden behind the 3N result. Failed fixed-gain solves are
recorded as unresolved numerical boundaries, never as exclusion of a later
connection or evidence of a different family. In the reported run all three
requested gains were reached at N = 45. The endpoint path's
later α=30 failure remains recorded as a limit. Each intermediate N45 step
records minimum coefficient magnitude and invariant phase; a minimum below
.05 or phase farther than .35 radians from -1.578 fails closed as a branch
identity failure and is never presented as a successful roll comparison.
For the rerun, the .10 row remained on this guarded branch (final minimum
magnitude 0.13, phase about -1.58) with a relaxed 5N residual of 5.23e-11;
that residual is retained in the report rather than silently promoted to the
tight 1.5e-12 tier. The sorted-magnitude projector lower bounds are also
reported for every matched gain in the [summary](BRESSLOFF_FIGURE38_114.md).

Metadata marks `calibration_claim_allowed=false`. The exact next discriminating
step, if needed, is gain continuation of saved N45 odd fields through the
nearest admissible fold with matched phase and gain; this bounded comparison
does not make a global branch claim.
