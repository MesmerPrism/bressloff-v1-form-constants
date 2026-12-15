# Bressloff angular sampling · Figure 38 N243

This report is a fixed-field diagnostic for the actually saved
`Figure38-115/m96-243.npy` field. It checks response aliasing at 3N and 5N
spatial response grids using the same q, gain, bias, and WIDER aperture (2273
nodes). It also applies the streamed linearized operator to the zero-shift
translation tangent `Jt`, the periodic x+y derivative of the frozen field.

The evaluator never performs an angular solve or Bloch trial. It streams the
96 orientation planes and retains only projected N×N×96 operator arrays; the
5N response plane is released after each orientation. The residual is
`mu*K(response(u))-u`. RMS and maximum values are normalized by the RMS of the
frozen field. The input is accepted only when its NPY bytes are stable during
two SHA-256 passes, shape is exactly `(243,243,96)`, and values are real and
finite.

Run from the repository root:

```text
python tools/bressloff_angular_sampling.py --field Figure38-115/m96-243.npy --out replay/angular-sampling.json
python -m unittest discover -s tools -p 'test_bressloff_angular_sampling.py'
```

The report records the field SHA-256 and exact numerical constants. It is a
conditional numerical diagnostic only: `calibration_claim_allowed` is false,
no stability or continuum claim follows, and the 3N/5N comparison does not
replace a separate nonzero-shift check. The discriminating follow-up is to
repeat this streamed check on an independently hash-checked corrected field or
evaluate nonzero-shift linear defects.
