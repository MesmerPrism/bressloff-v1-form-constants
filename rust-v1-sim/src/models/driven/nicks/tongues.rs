//! Cubic existence thresholds for the unadapted one-dimensional stripe problem.
use serde::Serialize;

const SIGMA: f64 = 0.8;
const EPSILON2_DELTA: f64 = 1.0e-4;

#[derive(Serialize)]
pub(crate) struct Tongues {
    format: &'static str,
    registry_id: &'static str,
    source_reference: &'static str,
    sigma: f64,
    h: f64,
    epsilon2_delta: f64,
    k0: f64,
    beta_c: f64,
    kernel_curvature: f64,
    forcing_wavenumber_over_k0: Vec<f64>,
    pub(super) orders: Vec<Order>,
    interpretation: &'static str,
    calibration_claim_allowed: bool,
}

#[derive(Serialize)]
pub(super) struct Order {
    n: usize,
    minimum_nonnegative_gamma: Vec<Option<f64>>,
}

fn kernel(k: f64) -> f64 {
    2.0 * (1.0 / (1.0 + (SIGMA * k).powi(2)) - 1.0 / (1.0 + k * k))
}

fn threshold(n: usize, ratio: f64, k0: f64, beta: f64, curvature: f64) -> Option<f64> {
    let kf = ratio * k0;
    let v = k0 - kf / n as f64;
    let drive = (-curvature * beta * v * v - 2.0 * EPSILON2_DELTA / beta).max(0.0);
    if n == 2 {
        return Some(drive);
    }
    let plus = 1.0 - beta * kernel(kf + k0);
    let minus = 1.0 - beta * kernel(kf - k0);
    if plus <= 1e-12 || minus <= 1e-12 {
        return None;
    }
    let sidebands = 1.0 / plus + if n == 1 { 2.0 / minus } else { 1.0 / minus };
    Some((2.0 * drive / sidebands).sqrt())
}

pub(super) fn diagnostics() -> Tongues {
    let k0 = 1.0 / SIGMA.sqrt();
    let beta_c = kernel(k0).recip();
    let curvature = 16.0 * SIGMA.powi(2) * (SIGMA - 1.0) / (1.0 + SIGMA).powi(3);
    let ratios: Vec<_> = (10..=450).map(|i| i as f64 / 100.0).collect();
    let orders = (1..=4)
        .map(|n| Order {
            n,
            minimum_nonnegative_gamma: ratios
                .iter()
                .map(|&r| threshold(n, r, k0, beta_c, curvature))
                .collect(),
        })
        .collect();
    Tongues {
        format: "nicks-stripe-existence-v1",
        registry_id: "nicks_1d_resonance_tongues",
        source_reference: "Nicks et al. Figure 3 and equations 3.13, 3.21, 3.25, 3.31, 3.34",
        sigma: SIGMA,
        h: 0.0,
        epsilon2_delta: EPSILON2_DELTA,
        k0,
        beta_c,
        kernel_curvature: curvature,
        forcing_wavenumber_over_k0: ratios,
        orders,
        interpretation:"Nonnegative lower bounds for cubic stripe existence. Null samples indicate singular sideband factors. The reduction applies locally at weak drive and small detuning. Existence alone does not establish stability.",
        calibration_claim_allowed: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resonance_centers_curvature_and_singular_sidebands() {
        let d = diagnostics();
        let step = 1e-4;
        let fd = (kernel(d.k0 - step) - 2.0 * kernel(d.k0) + kernel(d.k0 + step)) / step.powi(2);
        assert!((d.kernel_curvature - fd).abs() < 1e-6);
        for order in &d.orders {
            assert_eq!(
                order.minimum_nonnegative_gamma[100 * order.n - 10],
                Some(0.0)
            );
            assert_eq!(order.minimum_nonnegative_gamma[190].is_none(), order.n != 2);
            let mut positive = 0;
            for (&ratio, &gamma) in d
                .forcing_wavenumber_over_k0
                .iter()
                .zip(&order.minimum_nonnegative_gamma)
            {
                if let Some(g) = gamma.filter(|v| *v > 0.0) {
                    let kf = ratio * d.k0;
                    let v = d.k0 - kf / order.n as f64;
                    let beta = d.beta_c;
                    let sideband = |k: f64| 1.0 / (1.0 - beta * kernel(k));
                    let forcing = if order.n == 2 {
                        beta * g / 2.0
                    } else {
                        beta * (g / 2.0).powi(2)
                            * (sideband(kf + d.k0)
                                + sideband(kf - d.k0) * if order.n == 1 { 2.0 } else { 1.0 })
                    };
                    let residual =
                        d.epsilon2_delta + 0.5 * d.kernel_curvature * (beta * v).powi(2) + forcing;
                    assert!(residual.abs() < 1e-12);
                    positive += 1;
                }
            }
            assert!(positive > 0);
        }
    }
}
