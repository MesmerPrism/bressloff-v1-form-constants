# Positive-product inversion-even diagnostic

This report closes the inversion-even counterpart of the Figure 38 positive
`X>Y` arm investigated by `BRESSLOFF_ODD_ONSET` and
`BRESSLOFF_POSITIVE_ODD`. It uses eight measured N25/M48 fields from the
Figure38-120 odd-onset run and four measured N31/M48 matched fields documented
by the Figure38-120 positive-odd run. The original source reports are used only
for provenance, gains, and SHA-256 guards; the source arrays are not modified.

Each field is checked before spectral work for its original hash, finite shape,
`X>Y` amplitude ordering, positive product, near-zero product phase, inversion
parity, stationary 3N residual, and independently assembled 5N residual. The
even Fourier compression returns four leading rates on 3N. Each rate is
independently probed in physical space on 5N. Adjacent shapes are matched with
the maximum-sum one-to-one permutation over all four modes, using
phase-invariant normalized overlaps; the N25/N31 comparison uses centered
Fourier padding before normalization. Ambiguous pairs are explicitly flagged.
This avoids assigning a mode by eigenvalue order alone.

## Result

The first two N25 rates at the closest sample are `+1.2520694e-6` and
`-4.3998887e-7`; the next two are `-1.4269066e-3` and `-7.2222495e-3`.
Thus the two near-junction shapes are numerically distinct from the separated
third/fourth rates at that sample. Across the measured arm, the first tracked
shape remains positive and the second remains negative. No adjacent,
overlap-gated sign bracket was observed, so no bracket refinement was feasible.
The third/fourth ranks swap after the first N31 sample: the alpha-6 pair is
matched as rank 3 -> rank 4 and rank 4 -> rank 3. Their direct overlaps are
`0.6474` and `0.9991`, respectively, and the rank-3 pair is flagged ambiguous.
The later tracked overlaps are `0.9454` and `0.9990` at alpha 8, then `0.9840`
and `0.9992` at alpha 10. This is evidence against identifying these modes by
rank alone.

For every field, production code independently runs `cn.shape` on the 3N
response pad. Its rate agrees with the measured first tracked rate to at most
`1.04361e-14`; its eigen and physical probe residuals are recorded and
validated in the JSON. The measured first tracked rate is positive at all 12
states, ranging from `+1.2520694e-6` at gain `0.0007193404319843489` to
`+2.6582057e-3` at gain `0.017199455747998037`. This supports amplification on
these measured samples only; it is not a full stability claim.

Each of the four physical modes also records
`2 sum((amps-mean)^2)/(delta.size * sum(delta**2))`, with
`amps=h.waves.real @ delta.ravel()`. The share is retained as a compact scalar,
not as a saved mode vector.

All 12 input hashes matched their source reports. The stationary and
independent residuals are at most `7.74e-15` on 3N/5N for N31 and
`2.78e-16` for N25. The independent `cn.shape` eigen/probe residuals are below
`1.69e-11`, and every physical 5N probe passed the `5e-9` residual guard.
These are finite numerical assertions, not a global branch or stability claim.

## Reproduction

Run from the repository root with `$FIGURE38_BASE` set to the external
Figure38 working-data root:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_positive_even.py --input-base $FIGURE38_BASE --odd-report reports/bressloff-odd-onset.json --positive-report reports/bressloff-positive-match.json --work-dir $FIGURE38_BASE/Figure38-122/positive_even --status $FIGURE38_BASE/Figure38-122/positive_even/status.txt --out reports/bressloff-positive-even.json --pause-marker $FIGURE38_BASE/Figure38-122/PAUSE
```

The generated report is `reports/bressloff-positive-even.json`; the external
status file records PID, phase, iteration count, and final result. No generated
arrays or private source material are tracked here. The JSON is compact and
contains no mode vectors.

## Limits

The sample is finite and does not establish a continuous arm, an exact
junction, a global branch connection, calibration, or stability. Four leading
compressed rates are not a complete spectrum. The 3N/5N residual and physical
probe checks test the retained finite model only. The report therefore sets
`calibration_claim_allowed=false` and `stability_claim_allowed=false`.
