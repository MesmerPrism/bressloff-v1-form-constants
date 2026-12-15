//! Independent numeric checks and reduced examples for Rule et al. (2011).
//! Fixed source-like parameters make this section independent of CLI overrides.
use super::dynamics::{rule_floquet_mode, rule_floquet_orbit_steps, RuleOrbitStep};
use crate::models::rule::{
    convolve_periodic_separable, initialize_rule_state, rule_gaussian_kernel, rule_sigmoid,
    rule_stimulus, RuleGaussianKernel,
};
use crate::*;
use serde_json::{json, Value};

pub(super) fn rule_validation(full: bool) -> Value {
    let mut raw = HashMap::new();
    apply_rule_parameter_set(&mut raw, "rule_fig8_source_like");
    let base = FrameParams {
        n: 32,
        rule_stim_amplitude: 0.6,
        rule_stim_i_fraction: 0.,
        rule_seed_strength: 0.025,
        preview_step: 0.1,
        ..coerce_params(&raw)
    };
    let mut report = json!({
        "model_family":MODEL_FAMILY_RULE,"source_key":"rule-2011",
        "implementation_status":"generated-numerical-diagnostics",
        "public_claim_level":"diagnostic","rights_status":"generated values only",
        "calibration_claim_allowed":false,
        "parameter_set":"rule_fig8_source_like, independent of CLI overrides",
        "convergence":[convergence(base,60.),convergence(base,110.)],
        "figure9":inhibition_slices(base,full),
        "figure10":normal_form()
    });
    if full {
        report["figures3_6"] = spatial_sensitivity(base);
        report["figure11"] = coupled_hemifields(base);
    }
    report
}

// Independent differentiation of the nonlinear, periodic 1D field. No Fourier
// kernel gains or sigmoid derivatives from the variational solver are used.
fn ring_convolution(kernel: &RuleGaussianKernel, field: &[f64], out: &mut [f64]) {
    for (x, y) in out.iter_mut().enumerate() {
        *y = kernel
            .weights
            .iter()
            .enumerate()
            .map(|(i, w)| w * field[(x + i + field.len() - kernel.radius) % field.len()])
            .sum();
    }
}

fn update(p: FrameParams, drive: f64, e: &mut f64, i: &mut f64, ce: f64, ci: f64, dt: f64) {
    let target_e = rule_sigmoid(p.rule_aee * ce - p.rule_aie * ci - p.rule_theta_e + drive);
    let target_i = rule_sigmoid(
        p.rule_aei * ce - p.rule_aii * ci - p.rule_theta_i + p.rule_stim_i_fraction * drive,
    );
    *e += dt / p.rule_tau_e_ms * (target_e - *e);
    *i += dt / p.rule_tau_i_ms * (target_i - *i);
}

fn nonlinear_difference(p: FrameParams, steps: &[RuleOrbitStep], mode: f64) -> (f64, f64) {
    let ke = rule_gaussian_kernel(p.rule_sigma_e);
    let ki = rule_gaussian_kernel(p.rule_sigma_i);
    let shape = (0..p.n)
        .map(|x| (2. * PI * mode * x as f64 / p.n as f64).cos())
        .collect::<Vec<_>>();
    let norm = shape.iter().map(|x| x * x).sum::<f64>();
    let run = |de: f64, di: f64| {
        let mut e = shape
            .iter()
            .map(|x| steps[0].ue + de * x)
            .collect::<Vec<_>>();
        let mut i = shape
            .iter()
            .map(|x| steps[0].ui + di * x)
            .collect::<Vec<_>>();
        let (mut ce, mut ci) = (vec![0.; p.n], vec![0.; p.n]);
        let mut time = 14. * p.rule_stim_period_ms;
        for step in steps {
            ring_convolution(&ke, &e, &mut ce);
            ring_convolution(&ki, &i, &mut ci);
            let drive = p.rule_stim_amplitude * rule_stimulus(p, time);
            for j in 0..p.n {
                update(p, drive, &mut e[j], &mut i[j], ce[j], ci[j], step.dt);
            }
            time += step.dt;
        }
        let project =
            |state: &[f64]| state.iter().zip(&shape).map(|(u, v)| u * v).sum::<f64>() / norm;
        (project(&e), project(&i))
    };
    let h = 1e-6;
    let column = |x, y| {
        let (a, b) = run(x, y);
        let (c, d) = run(-x, -y);
        ((a - c) / (2. * h), (b - d) / (2. * h))
    };
    let (a, c) = column(h, 0.);
    let (b, d) = column(0., h);
    (a + d, a * d - b * c)
}

fn convergence(base: FrameParams, period: f64) -> Value {
    let p = FrameParams {
        rule_stim_period_ms: period,
        ..base
    };
    let (_, _, steps) = rule_floquet_orbit_steps(p);
    let mode = 1.;
    let primary = rule_floquet_mode(p, &steps, mode);
    let (trace, det) = nonlinear_difference(p, &steps, mode);
    let mut rows = Vec::new();
    for dt in [0.1, 0.05, 0.025] {
        for scale in [1, 2] {
            let param = FrameParams {
                preview_step: dt,
                n: p.n * scale,
                rule_sigma_e: p.rule_sigma_e * scale as f64,
                rule_sigma_i: p.rule_sigma_i * scale as f64,
                ..p
            };
            let (_, _, steps) = rule_floquet_orbit_steps(param);
            let m = rule_floquet_mode(param, &steps, mode);
            let first = steps[0];
            let last = steps.last().unwrap();
            let (mut e, mut i) = (last.ue, last.ui);
            let drive = p.rule_stim_amplitude * rule_stimulus(p, period - last.dt);
            update(p, drive, &mut e, &mut i, last.ue, last.ui, last.dt);
            rows.push(json!({"dt_ms":dt,"n":param.n,"sigma_e_cells":param.rule_sigma_e,"sigma_i_cells":param.rule_sigma_i,
                "orbit_closure_linf":(e-first.ue).abs().max((i-first.ui).abs()),
                "spectral_radius":m.max_abs_multiplier,"classification":m.crossing_hint,
                "radius_change_from_base":m.max_abs_multiplier-primary.max_abs_multiplier}));
        }
    }
    json!({"period_ms":period,"amplitude":p.rule_stim_amplitude,"mode_cycles":mode,
        "warmup_periods":14,"finite_difference_step":1e-6,"finite_difference_grid_n":p.n,
        "finite_difference_trace_error":(trace-primary.monodromy_trace).abs(),
        "finite_difference_determinant_error":(det-primary.monodromy_determinant).abs(),
        "fixed_domain_grid_and_time_steps":rows})
}

fn inhibition_slices(base: FrameParams, full: bool) -> Value {
    let periods = if full {
        linspace_values(30., 150., 25)
    } else {
        vec![60.]
    };
    let amplitudes = if full {
        linspace_values(0.4, 1.6, 7)
    } else {
        vec![0.6]
    };
    let modes = linspace_values(0.125, 4., 32);
    let mut slices = vec![];
    for fraction in [0., 0.3, 0.6] {
        let mut unstable = 0;
        let mut rows = vec![];
        for &amplitude in &amplitudes {
            let mut cells = vec![];
            for &period in &periods {
                let p = FrameParams {
                    rule_stim_i_fraction: fraction,
                    rule_stim_amplitude: amplitude,
                    rule_stim_period_ms: period,
                    ..base
                };
                let (_, orbit, steps) = rule_floquet_orbit_steps(p);
                if !orbit.closed {
                    cells.push(Value::Null);
                    continue;
                }
                let peak = modes
                    .iter()
                    .map(|m| rule_floquet_mode(p, &steps, *m))
                    .max_by(|a, b| a.max_abs_multiplier.total_cmp(&b.max_abs_multiplier))
                    .unwrap();
                unstable += usize::from(peak.max_abs_multiplier > 1.);
                cells.push(json!([peak.max_abs_multiplier, peak.beta_cycles]));
            }
            rows.push(cells);
        }
        slices.push(json!({"stim_i_fraction":fraction,"unstable_samples":unstable,"cells":rows}));
    }
    json!({"n":base.n,"dt_ms":base.preview_step,"periods_ms":periods,"amplitudes":amplitudes,
        "mode_cycles":modes,"layout":"rows amplitude, columns period, cells [peak spectral radius, cycles] or null for an unclosed orbit",
        "slices":slices})
}

// Equation 8 restricted to stripes and real equal-amplitude triads. Remove
// neutral translations before testing eigenvalues. Coefficients illustrate
// the two symmetry classes and are not fitted to the E/I simulation.
fn normal_form() -> Value {
    let (b, c) = (1., 2.);
    let mut branches = vec![];
    for a in [0.5_f64, 0.] {
        let d = b + 2. * c;
        for mu in [-0.02_f64, -0.01, 0.01, 0.1, 0.3, 0.8, 1.1] {
            let mut hex = vec![];
            let disc = a * a + 4. * d * mu;
            if disc >= 0. {
                for r in [(a + disc.sqrt()) / (2. * d), (a - disc.sqrt()) / (2. * d)] {
                    let radial = mu - 3. * d * r * r + 2. * a * r;
                    let transverse = mu - 3. * b * r * r - a * r;
                    let phase = -3. * a * r;
                    hex.push(
                        json!({"amplitude":r,"radial":radial,"transverse":transverse,"phase":phase,
                        "stable_modulo_neutral_phases":radial<0. && transverse<0. && phase<=0.,
                        "residual":(mu*r+a*r*r-d*r*r*r).abs()}),
                    );
                }
            }
            let stripe=(mu>0.).then(||{
                let r=(mu/b).sqrt();
                let transverse=mu-c*r*r+a.abs()*r;
                json!({"amplitude":r,"max_transverse":transverse,"stable_modulo_translation":transverse<0.})
            });
            branches.push(json!({"a":a,"mu":mu,"stripe":stripe,"hexagons":hex}));
        }
    }
    json!({"b":b,"c":c,"status":"illustrative equation 8 coefficients","branches":branches})
}

struct Field {
    e: Vec<f64>,
    i: Vec<f64>,
    ce: Vec<f64>,
    ci: Vec<f64>,
}

impl Field {
    fn new(p: FrameParams, dim: usize) -> Self {
        let (mut e, mut i) = initialize_rule_state(p);
        let len = p.n.pow(dim as u32);
        e.truncate(len);
        i.truncate(len);
        Self {
            e,
            i,
            ce: vec![0.; len],
            ci: vec![0.; len],
        }
    }

    fn convolve(
        &mut self,
        n: usize,
        ke: &RuleGaussianKernel,
        ki: &RuleGaussianKernel,
        scratch: &mut [f64],
    ) {
        if self.e.len() == n {
            ring_convolution(ke, &self.e, &mut self.ce);
            ring_convolution(ki, &self.i, &mut self.ci);
        } else {
            convolve_periodic_separable(&self.e, n, ke, scratch, &mut self.ce);
            convolve_periodic_separable(&self.i, n, ki, scratch, &mut self.ci);
        }
    }
}

// Each side sees the same convex mixture of the two excitatory inputs in
// both rate equations. Both convolutions precede either side's update.
fn spatial_run(p: FrameParams, dim: usize, coupling: Option<f64>, cycles: usize) -> Value {
    let mut left = Field::new(p, dim);
    let len = left.e.len();
    let mut right = coupling.map(|_| {
        let mut field = Field::new(
            FrameParams {
                seed: p.seed + 1,
                ..p
            },
            dim,
        );
        for y in 0..p.n {
            for x in 0..y {
                field.e.swap(y * p.n + x, x * p.n + y);
                field.i.swap(y * p.n + x, x * p.n + y);
            }
        }
        field
    });
    let ke = rule_gaussian_kernel(p.rule_sigma_e);
    let ki = rule_gaussian_kernel(p.rule_sigma_i);
    let mut scratch = vec![0.; len];
    let steps = (p.rule_stim_period_ms / p.preview_step).ceil() as usize;
    let dt = p.rule_stim_period_ms / steps as f64;
    let mut contrast = 0.;
    let mut mismatch = 0.;
    let c = coupling.unwrap_or(0.);
    for step in 0..cycles * steps {
        let drive = p.rule_stim_amplitude * rule_stimulus(p, step as f64 * dt);
        left.convolve(p.n, &ke, &ki, &mut scratch);
        if let Some(other) = right.as_mut() {
            other.convolve(p.n, &ke, &ki, &mut scratch);
            for (a, b) in left.ce.iter_mut().zip(&mut other.ce) {
                let delta = c * (*b - *a);
                *a += delta;
                *b -= delta;
            }
            for j in 0..len {
                update(
                    p,
                    drive,
                    &mut other.e[j],
                    &mut other.i[j],
                    other.ce[j],
                    other.ci[j],
                    dt,
                );
            }
        }
        for j in 0..len {
            update(
                p,
                drive,
                &mut left.e[j],
                &mut left.i[j],
                left.ce[j],
                left.ci[j],
                dt,
            );
        }
        if step >= (cycles - 4) * steps {
            contrast += left.e.iter().map(|u| (u - left.e[0]).abs()).sum::<f64>();
            if let Some(other) = right.as_ref() {
                mismatch += left
                    .e
                    .iter()
                    .zip(&other.e)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>();
            }
        }
    }
    let norm = (len * 4 * steps) as f64;
    json!({"dimension":dim,"n":p.n,"dt_ms":dt,"period_ms":p.rule_stim_period_ms,
        "amplitude":p.rule_stim_amplitude,"cycles":cycles,"seed":p.seed,"pattern":p.rule_seed_pattern.as_str(),
        "initial_strength":p.rule_seed_strength,"mean_absolute_reference_contrast":contrast/norm,
        "coupling":coupling,"rms_hemifield_difference":coupling.map(|_|(mismatch/norm).sqrt())})
}

fn spatial_sensitivity(base: FrameParams) -> Value {
    let mut rows = vec![];
    for period in [55., 120.] {
        for dim in [1, 2] {
            for (seed, dt) in [(1, 0.5), (2, 0.5), (1, 0.25)] {
                let p = FrameParams {
                    seed,
                    preview_step: dt,
                    rule_stim_period_ms: period,
                    rule_stim_amplitude: 0.8,
                    rule_seed_pattern: RuleSeedPattern::Random,
                    ..base
                };
                rows.push(spatial_run(p, dim, None, 12));
            }
        }
    }
    json!({"status":"reduced sensitivity probes, mean contrast relative to cell zero over final four periods","rows":rows})
}

fn coupled_hemifields(base: FrameParams) -> Value {
    let mut rows = vec![];
    for (period, pattern) in [
        (55., RuleSeedPattern::Stripes),
        (120., RuleSeedPattern::Hexagonal),
    ] {
        for c in [0., 0.02] {
            let p = FrameParams {
                seed: 1,
                n: 64,
                preview_step: 0.5,
                rule_stim_period_ms: period,
                rule_stim_amplitude: 0.8,
                rule_seed_pattern: pattern,
                ..base
            };
            rows.push(spatial_run(p, 2, Some(c), 16));
        }
    }
    json!({"status":"finite-time paired fields, transposed second initial pattern, final four periods","rows":rows})
}
