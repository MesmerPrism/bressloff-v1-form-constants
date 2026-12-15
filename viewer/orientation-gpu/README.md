# Orientation field laboratory

Open `index.html` in a browser. The static files use local scripts and styles.
Initial display is paused. No external code, network connection or camera is
required. Start with **Step** for one explicit midpoint step. **Run** advances
at most once every 70 ms. Switching tab pauses the simulation. Changing any
model setting resets the trajectory so both apertures can use the same seed.
Changing the displayed quantity leaves the trajectory untouched.

This independent implementation targets the orientation field in
[Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769) using
the finite angular kernel and normalized sigmoid from our research tools.
It is an exploratory initial-value experiment on a square torus. It makes
no claim about a steady solution, continuum stability or threshold in Figure 38.

## Equations and choices

* The square has side 8π in units of the narrow lateral Gaussian width,
  32 sites per axis and 16 axial channels θₖ = kπ/16. Periodic frequency
  spacing is Δq = 0.25. Noise uses a 32-bit seeded linear congruential
  sequence. The mixed-wave and roll initial conditions impose patterns
  explicitly. Use noise to study growth without a prescribed planform.
* In decay-time units the model is

      dU/dt = −U + μ [W S(U) + L S(U)] + I
      S(v)  = tanh(v) / (1 − 0.01 tanh(v)).

  Gain μ is absolute, with no rescaling by a fitted critical gain.
  The optional fixed input I is the slider amplitude times
  exp(−r²/12) cos²θₖ, with r in grid sites from the center. It is an
  illustrative localized drive.
* W is circulant across orientations. Its Fourier eigenvalues are
  proportional to cosine moments of the difference of two Gaussians
  with angular standard deviations 20° and 60°, each divided by its
  own standard deviation. Integrate over [−π/2,π/2] with 192 Gauss
  nodes and normalize the first angular harmonic to one.
* L is diagonal in spatial Fourier space for each channel. Its multiplier
  is the mean of 0.2 [exp(−t²/2) − exp(−9t²/2)] for t equal to the wave
  vector projected onto (cos(θₖ+δ), sin(θₖ+δ)). The line setting takes
  δ = 0. The cone setting uses 96 Gauss nodes for the uniform mean over
  [−π/3,π/3]. Changing this width alone imposes no parity constraint.
* Explicit midpoint integration samples S at the original 32 × 32 sites.
  No oversampling or alias correction is applied. The multiplier follows
  the Python real FFT convention at Nyquist, with signed x and the
  nonnegative y half-plane, symmetrizing the y Nyquist column.
* The GPU uses WebGL2 RGBA32F textures with four neighboring texels at
  each site. A real, orthonormal two-dimensional Hartley transform takes
  two passes using cas(a+b) = cas(a) cos(b) + cas(−a) sin(b), where
  cas(t) = cos(t) + sin(t). The real even multiplier permits the same
  transform on the return pass. This direct transform favors a small
  auditable implementation over large-grid throughput. Each complete
  step reads back the field for display and numerical checks.

## Reading the displays

Orientation hue represents half the argument of the first axial Fourier
component Σ Uₖ exp(2iθₖ), modulo π. Brightness tracks its magnitude relative
to the field RMS. A negative change of sign rotates this axis by 90°.
Low amplitudes and isotropic fields can make the axis poorly determined.
The visual-field view maps cortical x to log radius and y to azimuth on
the annulus 0.04 ≤ r ≤ 0.98 (relative to panel half-width). Hue rotates
with azimuth in that view. Interpolation blends the complex components
before measuring the axis. This simple map does not model two hemifields.

The recorded RMS includes all sites and channels. The trace autoscales
from zero to its maximum over the last 160 samples. Growth is the
one-step difference of log RMS divided by the time step. A driven field
can increase in RMS even if its homogeneous linearization is damped.
The spatial chart shows the sum of Fourier powers across orientations,
centered at zero, with the origin suppressed and a 60 dB range.
The reported peak is a grid-bin magnitude, not an interpolated critical
frequency. Exported JSON contains model settings, full history of
RMS and peak frequencies, the final field, the last solver comparison
and any fallback message. The array order is y, x, orientation.

## Numerical checks

Run these commands from the repository root with Node.js and Python
with NumPy and SciPy installed.

    node --test viewer/orientation-gpu/model.test.cjs viewer/orientation-gpu/app.test.cjs
    python viewer/orientation-gpu/check_reference.py

The Node tests cover the original finite kernel, analytic limits, Nyquist
convention, transform inversion, energy, seed repeatability, leak, drive
and one-step oblique-wave fixtures. Controller tests with a simulated DOM
also check initialization, restart, pause, CPU fallback and rejection of
deliberately faulty readback. The Python check uses one identical
unstructured initial condition at seed 93, gain 1.027 and dt 0.33.
It compares eight full JavaScript CPU steps with the Python FFT in
`tools/bressloff_emergence.py`. The latter uses array order x, y,
orientation. The Python test uses the line and cone choices directly
in the low-level operator because the research lattice setup ordinarily
restricts the orientation count to multiples of 24. Acceptance requires
relative L² below 10⁻⁵ and maximum absolute error below 10⁻⁸. Observed
relative errors were 5.91 × 10⁻⁸ for the line and 6.05 × 10⁻⁸ for the
cone, rounded up.

Browser checks are separate. At each reset the app tests one GPU step
against the CPU reference on the same initial field without advancing
the experiment. It repeats every 24 steps from the immediately preceding
field. Maximum absolute difference above 2 × 10⁻⁵, a nonfinite result,
missing float framebuffer support or a WebGL error switches the app to
CPU mode. The comparison only checks local step accuracy and does not
bound error accumulation. A CPU fallback does not verify a GPU run.
For browser verification inspect the processor label and solver check
for each aperture, advance at least 24 steps and inspect the exported
trajectory. Display brightness is normalized, so use exported amplitudes
for numerical comparisons.
