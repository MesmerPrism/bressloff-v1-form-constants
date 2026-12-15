# Figure 38 · Which pattern grows, and which errors remain?

**15 December 2026 · Research snapshot 1.15**

The pattern that branches from the roll has a growing perturbation at
10% above onset in the 45-mode calculation. The separate pattern connected
to the hexagon passes the spatial field comparison at 96 orientations.
The [earlier study](BRESSLOFF_FIGURE38_114.md) explains how the two
patterns were distinguished. The [original schematic](BRESSLOFF_FIGURE38.md)
has no calibrated gain axis. The percentages here belong to the reconstructed
model.

## Following the roll-derived branch

At 10% above onset the three principal waves are nonzero and the phase of
their product is about −1.57836 radians. This phase is unchanged by a spatial
translation. Two calculations continue this same pattern at 48 orientations
with N = 45 retained modes along each spatial direction. Response sampling
at 5N evaluates the nonlinearity on a grid five times as wide as the retained
field before projecting it back.

| Corrector | Steps | Final excess gain | Smallest wave at end | Final phase |
|---|---:|---:|---:|---:|
| [3N](BRESSLOFF_SWITCHED_ARC.md) | 1 | 10.079857% | 0.13350 | −1.57846 |
| [5N](BRESSLOFF_SWITCHED_REFINED.md) | 5 | 10.499143% | 0.13730 | −1.57900 |

The runs use different step lengths and end at different gains. All five
5N steps increased gain. The final field has a maximum residual below
9 × 10⁻¹⁵ at both 5N and 7N. At 3N the same field gives 8.86 × 10⁻¹¹,
close to the 10⁻¹⁰ threshold. Future steps should keep the 5N corrector and
7N check and track changes in the phase and tangent. This segment does
not establish a meeting with the hexagon family or exclude a later turn.

## A growing perturbation at the shared starting gain

The [variational test](BRESSLOFF_SWITCHED_GROWTH.md) found a positive
quotient of 0.00791695 after projecting away spatial translations.
An [independent eigenpair calculation](BRESSLOFF_SWITCHED_EIGENPAIR.md)
on the same field gave +0.00791697 at both 3N and 5N. The full residuals
were below 5.3 × 10⁻¹¹. A centered finite difference of the nonlinear
equation reproduced the quotient to within 1.2 × 10⁻¹⁰.

One growing perturbation suffices to show linear instability of this
finite one-cell solution. We have not followed the perturbation back to
the initial branch switch or established that it grows fastest. The rate
applies at 10%, not at the last continuation point.

## Hexagon-side solution at 96 orientations

At 10% above onset the [two corrected fields](BRESSLOFF_ANGULAR_FIELDS.md)
differ by **0.0246944%** in relative RMS between N = 243 and 279. This
falls within the earlier triangle bounds and the 0.1% field criterion.
The [Fourier comparison](BRESSLOFF_ANGULAR_WAVES.md) independently
recovers this difference and shows a 0.000997% change in the weak wave.
The aperture quadrature also increases with N. At N = 243 the
[response sampling check](BRESSLOFF_ANGULAR_SAMPLING.md) gives stationary
residuals below 8.3 × 10⁻¹³ at 3N and 5N.

The [translation trial](BRESSLOFF_ANGULAR_RATE.md) leaves a residual far
larger than its apparent decay rate at the weak oblique shift. The
[full eigenpair calculation](BRESSLOFF_ANGULAR_KRYLOV.md) instead allows
all retained directions in that shift sector and independently applies the
unshifted Jacobian in physical space. The rates are −3.8848 × 10⁻⁷ and
−3.8792 × 10⁻⁷. They differ by **0.14455%** relative to the finer value.
The 0.1% rate criterion remains unmet. The slope-weighted residuals are
about 6% of the rate magnitudes, so the grid effect alone cannot be
isolated to 0.1%. A negative rate for one mode leaves the rest of the
spectrum and the gaps between sampled shifts open.

## Why the continuum question remains open

For the continuous aperture with **96 fixed orientations**, the
[high-frequency bound](BRESSLOFF_ANGULAR_ENVELOPE.md) gives a positive
margin of at least 0.00301969 outside the square of Fourier indices
|i|, |j| ≤ 99 for every shift. A stability proof also needs the low
frequencies and the coupling across the boundary.

For the **48-orientation fields** at the weak oblique shift, a
[low-frequency test](BRESSLOFF_SCHUR_SCREEN.md) and a
[direct coupling measurement](BRESSLOFF_COUPLING_WITNESS.md) identify
a limitation of the proposed proof. With the current high-frequency
margin the scalar test needs a coupling norm below about 0.0255.
One unit input already produces at least 0.135. An exact global norm
cannot close that test with this margin. The next calculation should
retain the frequency dependence of the coupling in the Schur complement.
Failure of the sufficient test says nothing about the sign of a physical
growth rate.

## Replay

Run the commands in the linked studies from the repository root with
Python, NumPy and SciPy. Limit BLAS and OpenMP to one thread. Use a fresh
`replay` directory for output. No array files are needed to inspect the
reports or run the focused tests.

* Extract `Figure38-115.zip` into `Figure38-115/` to use the saved states
  and vectors. The field and eigenpair reports record their SHA-256 hashes.
* To regenerate the switched fields, run the 3N continuation without
  `--resume`. Use the 5N continuation for the final field.
* To regenerate the 96-orientation fields or compare them to the
  48-orientation fields, use `Figure38-wider-fields.zip` as described in
  the [earlier replay notes](BRESSLOFF_FIGURE38_114.md#reproducibility-and-limits).
  Fresh solves may vary at roundoff level. The Krylov replay checks exact
  input bytes before running.
* Run `python -m unittest discover -s tools -p test_bressloff_atlas.py`
  for the report consistency and packaging checks.
