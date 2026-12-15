use super::*;
use serde_json::{json, Value};

type Curve = Vec<[f64; 2]>;
type Targets = BTreeMap<String, [Curve; 2]>;

#[derive(Default)]
pub(crate) struct Diagnostics {
    targets: Targets,
    quintic_eta: Option<f64>,
}

impl Diagnostics {
    pub(crate) fn selection(
        &self,
        b: &BranchSelectionDetails,
        checks: &mut [CalibrationCheck],
        odd_hex: bool,
    ) -> (&'static str, &'static str, &'static str) {
        let Some(eta) = self.quintic_eta.filter(|_| odd_hex) else {
            return ("normalized_cubic", b.selected_family, b.selected_pattern);
        };
        let pattern = odd_pattern(b.gamma0, b.gamma_hex, eta);
        let family = match pattern {
            "spiral" => "roll",
            "undetermined" => "undetermined",
            _ => "hexagonal",
        };
        for check in checks {
            let actual = match check.name {
                "selected-pattern" | "same-lattice-branch-pattern" => pattern,
                "selected-family" | "same-lattice-branch-family" => family,
                _ => continue,
            };
            check.actual = actual.to_string();
            check.passed = check.expected == actual;
        }
        ("source_higher_order_odd_hex", family, pattern)
    }

    pub(crate) fn load(raw: &HashMap<String, String>) -> Result<Self, Box<dyn std::error::Error>> {
        let path = raw
            .get("stability_targets")
            .map(String::as_str)
            .unwrap_or("private/figure-targets/stability-v1.json");
        let targets: Targets = match fs::read(path) {
            Ok(data) => serde_json::from_slice(&data)?,
            Err(error)
                if error.kind() == std::io::ErrorKind::NotFound
                    && !raw.contains_key("stability_targets") =>
            {
                Targets::new()
            }
            Err(error) => return Err(error.into()),
        };
        for curves in targets.values() {
            for curve in curves {
                if curve.len() < 2
                    || curve.windows(2).any(|p| p[0][0] >= p[1][0])
                    || curve[0][0] < 0.0
                    || curve.last().unwrap()[0] > 5.1
                {
                    return Err("invalid or unordered stability target".into());
                }
            }
        }
        let quintic_eta = match raw
            .get("selector")
            .map(String::as_str)
            .unwrap_or("normalized_cubic")
        {
            "normalized_cubic" if !raw.contains_key("odd_quintic_eta") => None,
            "normalized_cubic" => {
                return Err(
                    "--odd-quintic-eta requires --selector source_higher_order_odd_hex".into(),
                )
            }
            "source_higher_order_odd_hex" => Some(
                raw.get("odd_quintic_eta")
                    .and_then(|s| s.parse::<f64>().ok())
                    .filter(|v| v.is_finite())
                    .ok_or("source_higher_order_odd_hex requires finite --odd-quintic-eta")?,
            ),
            _ => return Err("unknown Bressloff selector".into()),
        };
        Ok(Self {
            targets,
            quintic_eta,
        })
    }

    pub(crate) fn metrics(
        &self,
        id: &str,
        params: FrameParams,
        plan: &PlanformDetails,
    ) -> Option<Value> {
        let b = &plan.branch_selection;
        Some(match id {
            "fig16_odd" => marginal(params, &self.targets, "fig16"),
            "fig17_even" => marginal(params, &self.targets, "fig17"),
            "fig37_even_coefficients" => coefficients(params, Parity::Even, &self.targets, "fig37"),
            "fig39_odd_coefficients" => coefficients(params, Parity::Odd, &self.targets, "fig39"),
            "fig38_even_hex_bifurcation" => even_curves(b),
            "fig40_odd_hex_bifurcation" | "fig36_triangle_odd" | "fig36_hex_zero_odd" => {
                odd_curves(b, self.quintic_eta)
            }
            "rhombic_stability_angle"
            | "fig31_square_even"
            | "fig32_square_odd"
            | "fig5_square_cortical"
            | "fig6_visual_field_planforms" => {
                let square = id != "rhombic_stability_angle";
                let eigen = orientation_eigen_details(params, plan.stability.critical_q);
                let gap =
                    2.0 * if square {
                        b.gamma_square
                    } else {
                        b.gamma_rhombic
                    } - b.gamma0;
                let points: Vec<_> = (0..=90)
                    .map(|deg| {
                        [
                            deg as f64,
                            2.0 * amplitude_gamma3((deg as f64).to_radians(), &eigen) - b.gamma0,
                        ]
                    })
                    .collect();
                let transitions: Vec<_> = points
                    .windows(2)
                    .filter(|p| p[0][1].signum() != p[1][1].signum())
                    .map(|p| p[0][0] - p[0][1] / (p[1][1] - p[0][1]))
                    .collect();
                json!({"status":"normalized-cubic","columns":["theta_deg","two_gamma_theta_minus_gamma0"],
                    "points":points,"exchange_angles_deg":transitions,"leading_order_angles_deg":[30,60],
                    "lattice_gap":gap,"diagnosis":if gap>0.0 {"roll-favored"} else if gap<0.0 {"two-mode-favored"} else {"degenerate"}})
            }
            "fig35_hex_even" | "fig5_hex_cortical" | "fig35_hex_zero_even" => json!({
                "status":"phase-sign-diagnostic","eta":b.eta_hex,
                "required_eta_sign":if id=="fig35_hex_zero_even" {"positive"}else{"negative"},
                "diagnosis":"The quadratic projection assumes a positive sigmoid prefactor. Its sign controls the preferred phase."}),
            _ => return None,
        })
    }
}

fn correlation(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.len() != y.len() || [x, y].iter().any(|a| !a.windows(2).any(|w| w[0] != w[1])) {
        return None;
    }
    Some(crate::numeric::metrics::correlation(x, y).clamp(-1.0, 1.0))
}

fn extreme_q(curve: &Curve, minimize: bool) -> f64 {
    curve
        .iter()
        .min_by(|a, b| {
            if minimize {
                a[1].total_cmp(&b[1])
            } else {
                b[1].total_cmp(&a[1])
            }
        })
        .unwrap()[0]
}

fn compare(points: &[[f64; 3]], targets: &Targets, key: &str, is_marginal: bool) -> Value {
    let Some(source) = targets.get(key) else {
        return json!({"status":"source-unavailable"});
    };
    let mut measurements = vec![];
    let mut minima = [[0.0; 2]; 2];
    for (index, curve) in source.iter().enumerate() {
        // Compare on a uniform grid. PDF path vertices cluster at extrema.
        let mut x = vec![];
        let mut y = vec![];
        let mut generated = vec![];
        for &[q, a, b] in points {
            let value = if index == 0 { a } else { b };
            generated.push([q, value]);
            if q < curve[0][0] || q > curve.last().unwrap()[0] {
                continue;
            }
            let j = curve.partition_point(|p| p[0] < q).max(1);
            let [q0, v0] = curve[j - 1];
            let [q1, v1] = curve[j];
            x.push(value);
            y.push(v0 + (v1 - v0) * (q - q0) / (q1 - q0));
        }
        if x.is_empty() {
            return json!({"status":"no-overlap"});
        }
        let rms =
            (x.iter().zip(&y).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
        let mut row =
            json!({"samples":x.len(),"shape_correlation":correlation(&x,&y),"rms_error":rms});
        if is_marginal || index == 0 {
            let qs = extreme_q(curve, is_marginal);
            let qg = extreme_q(&generated, is_marginal);
            row["source_critical_q"] = json!(qs);
            row["critical_q_error"] = json!((qg - qs).abs());
        }
        minima[index] = [
            curve.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min),
            generated.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min),
        ];
        measurements.push(row);
    }
    let mut result =
        json!({"status":"compared","series":measurements,"calibration_claim_allowed":false});
    if is_marginal {
        result["critical_parity_agrees"] =
            json!((minima[0][0] < minima[1][0]) == (minima[0][1] < minima[1][1]));
    }
    result
}

fn marginal(params: FrameParams, targets: &Targets, key: &str) -> Value {
    // Figures 16a and 17 use first order beta/W1 = 0.4, not the viewer's
    // second-order growth. The normalized threshold is the reciprocal gain.
    let mut critical = (f64::INFINITY, 0.0, "");
    let points: Vec<_> = (0..=200)
        .map(|i| {
            let q = i as f64 / 40.0;
            let mu = |parity| 1.0 / (1.0 + 0.4 * signed_lateral_pair(params, parity, 0, 2, q));
            let even = mu(Parity::Even);
            let odd = mu(Parity::Odd);
            for (value, parity) in [(even, "even"), (odd, "odd")] {
                if value < critical.0 {
                    critical = (value, q, parity);
                }
            }
            [q, even, odd]
        })
        .collect();
    json!({"status":"first-order-normalized","beta_over_w1":0.4,
        "columns":["q","mu_even","mu_odd"],"points":points,"critical_q":critical.1,
        "critical_branch":critical.2,"source_comparison":compare(&points,targets,key,true)})
}

fn u3(params: FrameParams, parity: Parity, q: f64) -> f64 {
    signed_lateral_pair(params, parity, 2, 4, q)
        / safe_denominator(local_weight_coeff(params, 1) - local_weight_coeff(params, 3))
}

fn coefficients(params: FrameParams, parity: Parity, targets: &Targets, key: &str) -> Value {
    let points: Vec<_> = (0..=200)
        .map(|i| {
            let q = i as f64 / 40.0;
            [
                q,
                signed_lateral_pair(params, parity, 0, 2, q),
                u3(params, parity, q),
            ]
        })
        .collect();
    let peak = points.iter().max_by(|a, b| a[1].total_cmp(&b[1])).unwrap();
    let sign_matches = match parity {
        Parity::Even => peak[2] > 0.0,
        Parity::Odd => peak[2] < 0.0,
    };
    json!({"status":"normalized-local-kernel","columns":["q","w","u3"],"points":points,
        "critical_q":peak[0],"u3_at_critical_q":peak[2],"sign_agrees":sign_matches,
        "source_comparison":compare(&points,targets,key,false)})
}

fn even_exchange(g0: f64, g: f64, eta: f64) -> Value {
    let delta = 2.0 * g - g0;
    if delta <= 0.0 || eta == 0.0 {
        return json!({"status":"no-positive-roll-exchange","gap":delta});
    }
    let scale = (eta / delta).powi(2);
    json!({"status":"normalized-jacobian","gap":delta,"roll_gain":g0*scale,
           "hex_loss":2.0*(g0+g)*scale})
}

fn even_curves(b: &BranchSelectionDetails) -> Value {
    let eta = b.eta_hex.abs();
    let d = b.gamma0 + 4.0 * b.gamma_hex;
    let fold = -eta * eta / (4.0 * d);
    let exchange = even_exchange(b.gamma0, b.gamma_hex, eta);
    let upper = exchange["hex_loss"].as_f64().unwrap_or(b.lambda).max(0.01) * 1.1;
    let points: Vec<_> = (-20..=80)
        .map(|i| {
            let lambda = if i < 0 {
                -fold * i as f64 / 20.0
            } else {
                upper * i as f64 / 80.0
            };
            let root = (eta * eta + 4.0 * d * lambda).max(0.0).sqrt();
            let roll = (lambda >= 0.0).then(|| (lambda / b.gamma0).sqrt());
            json!([
                lambda,
                (eta + root) / (2.0 * d),
                (eta - root).abs() / (2.0 * d),
                roll
            ])
        })
        .collect();
    json!({"status":"schematic-source","exchange":exchange,"source_exchange_error":null,
        "columns":["lambda","favored_hex","lower_or_opposite_hex","roll"],"points":points,
        "fold_lambda":fold,"favored_phase":if eta==0.0 {"undetermined"} else if b.eta_hex>0.0 {"zero"}else{"pi"}})
}

// Table 21, Bressloff et al., Nonlinearity 14 (2001). In this notation
// alpha=-gamma0, beta=-2 gamma_hex. The quintic eta differs from eta_hex.
fn odd_pattern(g0: f64, g: f64, quintic: f64) -> &'static str {
    if g0 <= 0.0 || g0 + 4.0 * g <= 0.0 || (2.0 * g - g0).abs() < 1e-12 {
        "undetermined"
    } else if 2.0 * g > g0 {
        "spiral"
    } else if quintic < 0.0 {
        "triangle"
    } else if quintic > 0.0 {
        "honeycomb"
    } else {
        "undetermined"
    }
}

fn odd_curves(b: &BranchSelectionDetails, quintic: Option<f64>) -> Value {
    let gap = 2.0 * b.gamma_hex - b.gamma0;
    let pattern = odd_pattern(b.gamma0, b.gamma_hex, quintic.unwrap_or(0.0));
    let points: Vec<_> = (0..=50)
        .map(|i| {
            let lambda = i as f64 / 5000.0;
            let amplitude =
                |count: f64| (lambda / (b.gamma0 + 2.0 * (count - 1.0) * b.gamma_hex)).sqrt();
            [lambda, amplitude(3.0), amplitude(2.0), amplitude(1.0)]
        })
        .collect();
    json!({"status":"schematic-source","source_exchange_error":null,
        "columns":["lambda","hexagon_or_triangle","patchwork_quilt","roll"],"points":points,
        "amplitude_order":"leading-cubic","alpha_minus_beta":gap,
        "selector":"source_higher_order_odd_hex","quintic_eta":quintic,
        "selected_pattern":pattern,"normalized_cubic_pattern":b.selected_pattern,
        "diagnosis":if gap.abs()<1e-12 {"degenerate-cubic-gap"} else if pattern=="undetermined" {"missing-nonzero-quintic-sign"} else {"conditional-near-onset"},
        "patchwork_quilt_odd_branch":{"basis":[0,1,-1],"stability":"unstable-at-generic-onset","analytic_pattern":"patchwork_quilt"},
        "calibration_claim_allowed":false})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::bressloff::presets::apply_paper_preset;

    #[test]
    fn patchwork_uses_odd_signed_pair_on_hexagonal_lattice() {
        let params = coerce_params(&HashMap::from([
            ("generator".into(), "planform".into()),
            ("pattern".into(), "patchwork_quilt".into()),
            ("parity".into(), "even".into()),
            ("contour_mode".into(), "noncontoured".into()),
        ]));
        assert_eq!(params.pattern.as_str(), "patchwork_quilt");
        assert_eq!(params.parity.as_str(), "odd");
        assert_eq!(params.contour_mode.as_str(), "contoured");
        assert_eq!(pattern_family(params.pattern), "hexagonal");
        let modes = planform_modes(params, params.pattern);
        assert_eq!(modes.len(), 2);
        assert_eq!(modes[0].amplitude, 1.0);
        assert_eq!(modes[1].amplitude, -1.0);
        assert!(((modes[0].normal_angle - modes[1].normal_angle).cos() + 0.5).abs() < 1e-12);
    }

    #[test]
    fn angular_exchange_uses_the_stability_wave_number() {
        let params = apply_paper_preset(FrameParams::default(), PaperPreset::Fig33RhombicEven);
        let plan = planform_details(params, cell_mm_for(params));
        let row = Diagnostics::default()
            .metrics("rhombic_stability_angle", params, &plan)
            .unwrap();
        assert!(
            (row["points"][45][1].as_f64().unwrap() - row["lattice_gap"].as_f64().unwrap()).abs()
                < 1e-10
        );
    }

    #[test]
    fn symmetry_distinguishes_odd_phase_only_with_quintic_sign() {
        assert_eq!(odd_pattern(0.4, 0.18, 0.0), "undetermined");
        assert_eq!(odd_pattern(0.4, 0.18, 0.1), "honeycomb");
        assert_eq!(odd_pattern(0.4, 0.18, -0.1), "triangle");
        assert_eq!(odd_pattern(0.4, 0.22, -0.1), "spiral");
        assert_eq!(odd_pattern(0.4, 0.20, -0.1), "undetermined");
    }

    #[test]
    fn source_first_order_scan_is_independent_of_normalized_scan() {
        for (preset, parity) in [
            (PaperPreset::Fig16Odd, "odd"),
            (PaperPreset::Fig17Even, "even"),
        ] {
            let params = apply_paper_preset(FrameParams::default(), preset);
            let scan = marginal(params, &Targets::default(), "missing");
            assert_eq!(scan["critical_branch"], parity);
            assert!((scan["critical_q"].as_f64().unwrap() - 1.05).abs() < 0.08);
            assert_eq!(scan["source_comparison"]["status"], "source-unavailable");
            assert_eq!(scan["points"][0], serde_json::json!([0.0, 1.0, 1.0]));
        }
    }

    #[test]
    fn coefficient_signs_and_zero_mean_correlation() {
        let even = apply_paper_preset(FrameParams::default(), PaperPreset::Fig17Even);
        let odd = apply_paper_preset(FrameParams::default(), PaperPreset::Fig16Odd);
        assert!(u3(even, Parity::Even, 1.0) > 0.0);
        assert!(u3(odd, Parity::Odd, 1.0) < 0.0);
        assert_eq!(correlation(&[1., 2., 3.], &[4., 3., 2.]), Some(-1.));
        assert_eq!(correlation(&[1., 1.], &[1., 2.]), None);
    }

    #[test]
    fn phase_and_exchange_use_local_jacobian() {
        let exchange = even_exchange(0.4, 0.3, 0.02);
        assert!((exchange["roll_gain"].as_f64().unwrap() - 0.004).abs() < 1e-10);
        assert!((exchange["hex_loss"].as_f64().unwrap() - 0.014).abs() < 1e-10);
        assert!(even_exchange(0.4, 0.19, 0.02)["roll_gain"].is_null());
    }
}
