# Four exploratory V1 field comparisons

The `exploratory-fields` command implements the reduced examples ranked 9–12
in the [driven-field plan](DRIVEN_NEURAL_FIELDS_IMPLEMENTATION_PLAN.md).
The four model families have independent constructions and controls. The
images illustrate computations and carry no claim of perceptual prediction
or paper-figure calibration.

```powershell
cargo run --manifest-path rust-v1-sim/Cargo.toml --release -- exploratory-fields --out reports/exploratory-fields.json
cargo test --manifest-path rust-v1-sim/Cargo.toml models::extensions
```

In `v1-extensions-v1`, each entry in `examples` contains a 128 by 128
image encoded in `data_base64` as row-major, interleaved unsigned RGB bytes.
Each `control_id` identifies the companion field. Coordinates increase right
and down. Parameters and numeric metrics refer to the unquantized field.

## Contrast direction

[Carroll and Bressloff](https://doi.org/10.1137/16M1076125) motivate the
comparison between a contrast pattern and the direction encoded at each
location. Here the contrast is `sin(2qx + 1.5 sin(qy))` with `q = 2π/128`.
Centered differences estimate the gradient. Arrows mark the gradient or
its 90-degree rotation every twelve pixels, excluding weak gradients.
`gradient_alignment` averages the dot product with the normalized numerical
gradient. `analytic_direction_error` separately measures one minus the cosine
between numerical and exact gradients. The laminar field remains outside
this geometric example.

## Grouping

The eigenmode approach follows the idea of grouping by connectivity in
[Sarti and Citti](https://doi.org/10.1007/s10827-014-0540-6). Twenty
tangential fragments form a circle among distractors. For each distinct
pair, let `d` be the separation and `a,b` the fragment angles relative to
the joining segment. The symmetric affinity is
`exp(-d²/(2×15²) - k(sin²(a) + sin²(b)))`. The two fields use `k=4` and
`k=0` on identical inputs. The diagonal is zero.

Power iteration estimates the leading unit eigenvector. The algorithm uses
the known circle membership only when measuring the fraction of squared
eigenvector weight on the target. Brightness scales with weight relative to
the largest entry in each field. The residual is the Euclidean norm of
`Av − λv`. The simple affinity approximates directional association and
omits the full stochastic connectivity model.

## Pinwheel architecture

[Veltz, Chossat and Faugeras](https://doi.org/10.1186/s13408-015-0023-8)
motivate a periodic orientation map. The doubled orientation is the phase
of `sin(qx) + i sin(qy)`, with two cycles across each side. The control
uses `exp(iqx)`. Hue displays doubled orientation, and magnitude modulates
brightness. Signed winding around each periodic pixel plaquette counts
orientation defects. The square lattice yields eight positive and eight
negative half-defects. The parallel bands have none. This is a geometric
architecture check without long-range dynamics.

## Opponent colors

The mixed spatial and chromatic patterns studied by
[Faugeras, Song and Veltz](https://doi.org/10.5802/crmath.289) motivate
a pair of illustrative analytic planforms. For phases `u,v` spanning
three cycles each, both fields share `L = 0.5 + 0.14(cos u + cos v)`.
Opponent coefficients `a = 0.2 sin u` and `b = 0.2 sin v` modulate
the display channels as `(L+a−b/2, L−a−b/2, L+b)`. Both coefficients
vanish in the control. This keeps the arithmetic channel mean fixed
before quantization. It does not impose perceptual isoluminance.
`opponent_rms` is the root mean square of the opponent vector length.
Continuation of the original spatio-chromatic field remains separate.
