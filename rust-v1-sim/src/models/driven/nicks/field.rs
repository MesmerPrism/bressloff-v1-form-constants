//! Independent, finite-time integrations of the Nicks field equations.
//! The amplitude solver supplies neither the initial data nor the dynamics.
use super::{
    nicks_field_thumbnail, source_kernel_hat, source_sigmoid_value,
    source_static_turing_wavenumber, NicksFieldThumbnail, PI, SOURCE_FIGURE8_DETUNINGS,
    SOURCE_FIGURE8_EPSILON2_DELTA, SOURCE_FIGURE8_GAMMAS, SOURCE_FIGURE8_SIGMA,
};
use rayon::prelude::*;
use rustfft::{num_complex::Complex64, Fft, FftPlanner};
use serde::Serialize;
use std::sync::Arc;

const AMPLITUDE_FLOOR: f64 = 1.0e-9;
const LARGE_RESPONSE_RMS: f64 = 100.0;

#[derive(Serialize)]
pub(crate) struct FullFieldDiagnostics {
    format: &'static str,
    method: &'static str,
    scope: &'static str,
    grid_note: &'static str,
    amplitude_floor: f64,
    large_response_rms: f64,
    implementation_status: &'static str,
    public_claim_level: &'static str,
    pub(super) calibration_claim_allowed: bool,
    pub(super) global: Vec<FieldRow>,
    pub(super) half_space: Vec<FieldRow>,
}

#[derive(Clone, Copy, Serialize)]
pub(super) struct Experiment {
    panel: &'static str,
    n: usize,
    extent: [f64; 2],
    dt: f64,
    steps: usize,
    sigma: f64,
    mu: f64,
    h: f64,
    gamma: f64,
    pub(super) adaptation_gain: f64,
    adaptation_tau: f64,
    forcing_axis: &'static str,
    forced_half: Option<&'static str>,
    requested_forcing_wavenumber: f64,
    detuning_fraction: Option<f64>,
    expected_abs_wavevector: Option<[f64; 2]>,
}

#[derive(Serialize)]
pub(super) struct FieldRow {
    #[serde(flatten)]
    pub(super) experiment: Experiment,
    realized_forcing_wavenumber: f64,
    pub(super) final_rms: f64,
    pub(super) rhs_linf: f64,
    pub(super) refinement: TimeRefinement,
    peak_abs_wavevector: Option<[f64; 2]>,
    wavevector_error: Option<f64>,
    unforced_gradient_energy_xy: Option<[f64; 2]>,
    final_field: Option<NicksFieldThumbnail>,
    status: &'static str,
}

#[derive(Serialize)]
pub(super) struct TimeRefinement {
    dt: f64,
    steps: usize,
    pub(super) field_rms_difference: f64,
    relative_rms_difference: Option<f64>,
    peak_wavevector_shift: Option<f64>,
}

pub(super) fn diagnostics() -> FullFieldDiagnostics {
    let k0 = source_static_turing_wavenumber(SOURCE_FIGURE8_SIGMA);
    let beta_c = 1.0 / source_kernel_hat(SOURCE_FIGURE8_SIGMA, k0);
    let mut experiments = Vec::new();
    for gamma in SOURCE_FIGURE8_GAMMAS {
        for v in SOURCE_FIGURE8_DETUNINGS {
            let kx = k0 * (1.0 - v);
            experiments.push(Experiment {
                panel: "Figure 8",
                n: 32,
                extent: [10.0 * PI; 2],
                dt: 0.25,
                steps: 192,
                sigma: SOURCE_FIGURE8_SIGMA,
                h: 0.0,
                mu: 4.0 * (beta_c + SOURCE_FIGURE8_EPSILON2_DELTA),
                gamma,
                adaptation_gain: 0.0,
                adaptation_tau: 10.0,
                forcing_axis: "x",
                forced_half: None,
                requested_forcing_wavenumber: 2.0 * kx,
                detuning_fraction: Some(v),
                expected_abs_wavevector: Some([kx, (k0 * k0 - kx * kx).max(0.0).sqrt()]),
            });
        }
    }
    let global = experiments.par_iter().copied().map(integrate).collect();
    let cases = [
        ("Figure 10a", "left", "y", [33.06, 31.42], 0.0),
        ("Figure 10b", "left", "x", [62.84, 6.20], 0.14),
        ("Figure 10c", "right", "y", [45.46, 44.00], 0.0),
        ("Figure 10d", "right", "x", [62.84, 4.14], 0.14),
    ];
    let half_space = cases
        .par_iter()
        .map(|&(panel, side, axis, extent, g)| {
            integrate(Experiment {
                panel,
                n: 64,
                extent,
                dt: 0.25,
                steps: 512,
                sigma: 0.8,
                h: 0.05,
                mu: 2.0,
                gamma: 0.5,
                adaptation_gain: g,
                adaptation_tau: 10.0,
                forcing_axis: axis,
                forced_half: Some(side),
                requested_forcing_wavenumber: 2.0 * source_static_turing_wavenumber(0.8),
                detuning_fraction: None,
                expected_abs_wavevector: None,
            })
        })
        .collect();
    FullFieldDiagnostics {
        format: "nicks-full-field-v1",
        amplitude_floor: AMPLITUDE_FLOOR,
        large_response_rms: LARGE_RESPONSE_RMS,
        method:"Nicks equations 2.1–2.5 with a periodic Fourier convolution, multiplicative cosine input, explicit Euler and deterministic broadband initial activity",
        scope:"Fixed Figure 8 parameters and Figure 10 half-space examples independent of the configurable amplitude sweep. Wavevector error uses the strongest non-DC Fourier mode at the final time. No inference of wave speed or asymptotic stability.",
        grid_note:"The nearest periodic forcing mode approximates 2 kx globally and 2 k0 for half-space cases. Spatial resolution, time step, initial conditions and half-space forcing frequencies are numerical choices. Zero forcing wavenumber gives uniform drive.",
        implementation_status: "finite-time field diagnostics",
        public_claim_level: "equation-derived diagnostic",
        calibration_claim_allowed: false,
        global,
        half_space,
    }
}

struct Transform {
    n: usize,
    forward: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
    scratch: Vec<Complex64>,
}
impl Transform {
    fn new(n: usize) -> Self {
        let mut plan = FftPlanner::<f64>::new();
        let forward = plan.plan_fft_forward(n);
        let inverse = plan.plan_fft_inverse(n);
        let scratch = vec![
            Complex64::default();
            forward
                .get_inplace_scratch_len()
                .max(inverse.get_inplace_scratch_len())
        ];
        Self {
            n,
            forward,
            inverse,
            scratch,
        }
    }
    // A row transform followed by a transpose, twice, preserves axis order.
    fn apply(&mut self, values: &mut [Complex64], inverse: bool) {
        let fft = if inverse {
            &self.inverse
        } else {
            &self.forward
        };
        for _ in 0..2 {
            fft.process_with_scratch(values, &mut self.scratch);
            for y in 0..self.n {
                for x in 0..y {
                    values.swap(y * self.n + x, x * self.n + y);
                }
            }
        }
        if inverse {
            for z in values.iter_mut() {
                *z /= (self.n * self.n) as f64;
            }
        }
    }
}

fn abs_wavevector(i: usize, p: Experiment) -> [f64; 2] {
    let k = |j: usize, length: f64| 2.0 * PI * (j.min(p.n - j) as f64) / length;
    [k(i % p.n, p.extent[0]), k(i / p.n, p.extent[1])]
}

struct Solution {
    u: Vec<f64>,
    rhs_linf: f64,
    peak: [f64; 2],
}

fn solve(p: Experiment, kf: f64) -> Solution {
    let n = p.n;
    let mut transform = Transform::new(n);
    let mut buf = vec![Complex64::default(); n * n];
    let mut u = vec![0.0; n * n];
    let mut a = vec![0.0; n * n];
    let mut forcing = vec![0.0; n * n];
    let mut symbol = vec![0.0; n * n];
    let mut seed = 17_u64;
    for i in 0..u.len() {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        u[i] = 0.002 * ((seed >> 32) as f64 / u32::MAX as f64 - 0.5);
        let [kx, ky] = abs_wavevector(i, p);
        symbol[i] = source_kernel_hat(p.sigma, kx.hypot(ky));
        let x = ((i % n) as f64 / n as f64 - 0.5) * p.extent[0];
        let y = ((i / n) as f64 / n as f64 - 0.5) * p.extent[1];
        if p.forced_half
            .is_none_or(|side| (side == "left") == (x < 0.0))
        {
            let coordinate = if p.forcing_axis == "x" { x } else { y };
            forcing[i] = p.gamma * (kf * coordinate).cos();
        }
    }
    let mut rhs_linf = 0.0_f64;
    for step in 0..=p.steps {
        for (z, v) in buf.iter_mut().zip(&u) {
            *z = Complex64::from(source_sigmoid_value(*v, p.h, p.mu));
        }
        transform.apply(&mut buf, false);
        for (z, w) in buf.iter_mut().zip(&symbol) {
            *z *= *w;
        }
        transform.apply(&mut buf, true);
        rhs_linf = 0.0;
        for i in 0..u.len() {
            let du = (forcing[i] - 1.0) * u[i] + buf[i].re - p.adaptation_gain * a[i];
            let da = (u[i] - a[i]) / p.adaptation_tau;
            rhs_linf = rhs_linf.max(du.abs());
            if p.adaptation_gain > 0.0 {
                rhs_linf = rhs_linf.max(da.abs());
            }
            if step < p.steps {
                u[i] += p.dt * du;
                a[i] += p.dt * da;
            }
        }
    }
    for (z, v) in buf.iter_mut().zip(&u) {
        *z = Complex64::from(*v);
    }
    transform.apply(&mut buf, false);
    let peak = (1..buf.len())
        .max_by(|&i, &j| buf[i].norm_sqr().total_cmp(&buf[j].norm_sqr()))
        .unwrap();
    Solution {
        u,
        rhs_linf,
        peak: abs_wavevector(peak, p),
    }
}

fn integrate(p: Experiment) -> FieldRow {
    let n = p.n;
    let length = if p.forcing_axis == "x" {
        p.extent[0]
    } else {
        p.extent[1]
    };
    let kf = (p.requested_forcing_wavenumber * length / (2.0 * PI)).round() * 2.0 * PI / length;
    let fine = Experiment {
        dt: p.dt / 2.,
        steps: p.steps * 2,
        ..p
    };
    let Solution {
        u,
        rhs_linf,
        peak: [kx, ky],
    } = solve(p, kf);
    let refined = solve(fine, kf);
    let final_rms = (u.iter().map(|v| v * v).sum::<f64>() / u.len() as f64).sqrt();
    let reference_rms = (refined.u.iter().map(|v| v * v).sum::<f64>() / u.len() as f64).sqrt();
    let difference = (u
        .iter()
        .zip(&refined.u)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        / u.len() as f64)
        .sqrt();
    let active = final_rms >= AMPLITUDE_FLOOR;
    let comparable = active && reference_rms >= AMPLITUDE_FLOOR;
    FieldRow {
        refinement: TimeRefinement {
            dt: fine.dt,
            steps: fine.steps,
            field_rms_difference: difference,
            relative_rms_difference: comparable.then(|| difference / reference_rms),
            peak_wavevector_shift: comparable
                .then(|| (kx - refined.peak[0]).hypot(ky - refined.peak[1])),
        },
        experiment: p,
        realized_forcing_wavenumber: kf,
        final_rms,
        rhs_linf,
        peak_abs_wavevector: active.then_some([kx, ky]),
        wavevector_error: p
            .expected_abs_wavevector
            .filter(|_| active)
            .map(|[x, y]| (kx - x).hypot(ky - y)),
        unforced_gradient_energy_xy: p.forced_half.map(|side| unforced_gradient(&u, p, side)),
        final_field: (active && final_rms < LARGE_RESPONSE_RMS)
            .then(|| nicks_field_thumbnail(&u, n)),
        status: if !active {
            "decayed below diagnostic amplitude floor"
        } else if final_rms >= LARGE_RESPONSE_RMS {
            "large growth under strong forcing, no stationary comparison"
        } else if p.gamma >= 1.0 {
            "strong-drive diagnostic, boundedness not assumed"
        } else {
            "finite-time diagnostic"
        },
    }
}

fn unforced_gradient(u: &[f64], p: Experiment, side: &str) -> [f64; 2] {
    let n = p.n;
    let start = if side == "left" { n / 2 } else { 0 };
    let mut energy = [0.; 2];
    let mut count = 0;
    for y in 0..n {
        for x in (start + 1)..(start + n / 2 - 1) {
            let i = y * n + x;
            let dx = (u[i + 1] - u[i - 1]) * n as f64 / (2.0 * p.extent[0]);
            let dy = (u[((y + 1) % n) * n + x] - u[((y + n - 1) % n) * n + x]) * n as f64
                / (2.0 * p.extent[1]);
            energy[0] += dx * dx;
            energy[1] += dy * dy;
            count += 1;
        }
    }
    energy.map(|v| v / count as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_zero_amplitudes_do_not_become_normalized_patterns() {
        let p = Experiment {
            panel: "decay",
            n: 16,
            extent: [10., 10.],
            dt: 0.25,
            steps: 512,
            sigma: 0.8,
            mu: 2.0,
            h: 0.05,
            gamma: 0.5,
            adaptation_gain: 0.,
            adaptation_tau: 10.,
            forcing_axis: "x",
            forced_half: Some("left"),
            requested_forcing_wavenumber: 2.0,
            detuning_fraction: None,
            expected_abs_wavevector: None,
        };
        let row = integrate(p);
        assert!(row.final_rms < 1e-9);
        assert!(row.final_field.is_none() && row.peak_abs_wavevector.is_none());
        assert_eq!(row.status, "decayed below diagnostic amplitude floor");
    }

    #[test]
    fn convolution_preserves_axis_order_and_fft_normalization() {
        let n = 16;
        let mut transform = Transform::new(n);
        let original: Vec<_> = (0..n * n)
            .map(|i| {
                let phase = 2.0 * PI * ((i % n) + 3 * (i / n)) as f64 / n as f64;
                Complex64::from(1.0 + phase.cos())
            })
            .collect();
        let mut spectrum = original.clone();
        transform.apply(&mut spectrum, false);
        assert!((spectrum[3 * n + 1].re - 128.0).abs() < 1e-10);
        let multiplier = source_kernel_hat(0.5, 10.0_f64.sqrt());
        for (i, z) in spectrum.iter_mut().enumerate() {
            let kx = (i % n).min(n - i % n) as f64;
            let ky = (i / n).min(n - i / n) as f64;
            *z *= source_kernel_hat(0.5, kx.hypot(ky));
        }
        transform.apply(&mut spectrum, true);
        for (v, input) in spectrum.iter().zip(original) {
            assert!((v.re - (input.re - 1.0) * multiplier).abs() < 1e-10);
            assert!(v.im.abs() < 1e-10);
        }
    }
}
