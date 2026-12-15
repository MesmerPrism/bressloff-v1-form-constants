//! Small, deterministic architecture and perception examples. These do not
//! share dynamics, a fit objective, or acceptance gates with the V1 solvers.
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::{json, Value};
use std::f64::consts::{PI, TAU};

const N: usize = 128;
type Rgb = [u8; 3];
type Map = Vec<Rgb>;

struct Pair {
    family: &'static str,
    source: &'static str,
    doi: &'static str,
    ids: [&'static str; 2],
    labels: [&'static str; 2],
    note: &'static str,
    generate: fn(bool) -> (Map, Value, Value),
}

pub(crate) fn report() -> Value {
    let pairs=[
        Pair {family:"contrast_gradient_phase",source:"carroll-bressloff-2018",doi:"10.1137/16M1076125",
            ids:["contrast_gradient","contrast_tangent"],labels:["Contrast gradient","Level-set tangent"],
            note:"Arrows show local directions on a generated contrast field. The tangent rotates the gradient by a quarter turn. No laminar dynamics are simulated.", generate:gradient},
        Pair {family:"perceptual_grouping_affinity",source:"sarti-citti-2015",doi:"10.1007/s10827-014-0540-6",
            ids:["grouping_oriented","grouping_isotropic"],labels:["Orientation-sensitive grouping","Distance-only grouping"],
            note:"Brightness encodes the leading eigenvector on identical line fragments. This symmetric affinity is an illustrative approximation to orientation-dependent connectivity.",generate:grouping},
        Pair {family:"pinwheel_lattice_architecture",source:"veltz-chossat-faugeras-2015",doi:"10.1186/s13408-015-0023-8",
            ids:["pinwheel_square","pinwheel_roll"],labels:["Square pinwheel lattice","Parallel orientation bands"],
            note:"Hue represents preferred orientation modulo half a turn. Dark cores indicate low field magnitude. The maps describe architecture only.",generate:pinwheel},
        Pair {family:"spatial_color_planforms",source:"faugeras-song-veltz-2022",doi:"10.5802/crmath.289",
            ids:["color_opponent","color_achromatic"],labels:["Opponent color planform","Achromatic planform"],
            note:"Two opponent channels modulate the same scalar lattice. The RGB projection is illustrative. No spatio-chromatic branch stability is inferred.",generate:color},
    ];
    let mut examples = vec![];
    for pair in pairs {
        for j in 0..2 {
            let (field, metrics, parameters) = (pair.generate)(j == 0);
            examples.push(json!({
                "id":pair.ids[j],"label":pair.labels[j],"model_family":pair.family,
                "source_key":pair.source,"source_url":format!("https://doi.org/{}",pair.doi),
                "implementation_status":"reduced-example","public_claim_level":"exploratory diagnostic",
                "rights_status":"generated fields only","calibration_claim_allowed":false,
                "control_id":pair.ids[1-j],"note":pair.note,"metrics":metrics,"parameters":parameters,
                "width":N,"height":N,"channels":3,"encoding":"base64","color_space":"rgb8",
                "data_base64":STANDARD.encode(field.as_flattened())
            }));
        }
    }
    json!({"format":"v1-extensions-v1","examples":examples})
}

fn sample(mut f: impl FnMut(f64, f64) -> Rgb) -> Map {
    (0..N * N)
        .map(|k| f((k % N) as f64 + 0.5, (k / N) as f64 + 0.5))
        .collect()
}

fn rgb(values: [f64; 3]) -> Rgb {
    values.map(|v| (255. * v.clamp(0., 1.)).round() as u8)
}

// Draw a short, centered line segment with one-pixel edge antialiasing.
fn stroke(field: &mut Map, center: [f64; 2], angle: f64, length: f64, color: Rgb) {
    let [x, y] = center;
    let (s, c) = angle.sin_cos();
    let radius = (length * 0.5 + 2.).ceil() as i32;
    for row in (y as i32 - radius).max(0)..=(y as i32 + radius).min(N as i32 - 1) {
        for col in (x as i32 - radius).max(0)..=(x as i32 + radius).min(N as i32 - 1) {
            let dx = col as f64 + 0.5 - x;
            let dy = row as f64 + 0.5 - y;
            let along = (c * dx + s * dy).clamp(-length * 0.5, length * 0.5);
            let coverage = (1.35 - (dx - along * c).hypot(dy - along * s)).clamp(0., 1.);
            let px = &mut field[row as usize * N + col as usize];
            for (p, q) in px.iter_mut().zip(color) {
                *p = (*p as f64 * (1. - coverage) + q as f64 * coverage).round() as u8;
            }
        }
    }
}

fn gradient(normal: bool) -> (Map, Value, Value) {
    let q = TAU / N as f64;
    let phase = |x: f64, y: f64| 2. * q * x + 1.5 * (q * y).sin();
    let contrast = |x: f64, y: f64| phase(x, y).sin();
    let mut field = sample(|x, y| {
        let v = 0.5 + 0.5 * contrast(x, y);
        rgb([0.06 + 0.12 * v, 0.12 + 0.36 * v, 0.22 + 0.34 * v])
    });
    let mut alignment = 0.;
    let mut error = 0.;
    let mut count = 0;
    for row in (6..N).step_by(12) {
        for col in (6..N).step_by(12) {
            let (x, y) = (col as f64, row as f64);
            let dx = (contrast(x + 1., y) - contrast(x - 1., y)) * 0.5;
            let dy = (contrast(x, y + 1.) - contrast(x, y - 1.)) * 0.5;
            if dx.hypot(dy) < 0.008 {
                continue;
            }
            let theta = dy.atan2(dx);
            let angle = theta + if normal { 0. } else { PI / 2. };
            let analytic =
                (1.5 * q * (q * y).cos() * phase(x, y).cos()).atan2(2. * q * phase(x, y).cos());
            error += 1. - (theta - analytic).cos();
            alignment += (angle - theta).cos();
            count += 1;
            let ink = [255, 225, 147];
            stroke(&mut field, [x, y], angle, 7., ink);
            for offset in [-0.62, 0.62] {
                let t = angle + offset;
                let p = [
                    x + 3.5 * angle.cos() - 1.45 * t.cos(),
                    y + 3.5 * angle.sin() - 1.45 * t.sin(),
                ];
                stroke(&mut field, p, t, 2.9, ink);
            }
        }
    }
    (
        field,
        json!({"vector_count":count,"gradient_alignment":alignment/count as f64,"analytic_direction_error":error/count as f64}),
        json!({"spacing_pixels":12,"minimum_gradient":0.008,"normal":normal}),
    )
}

fn pinwheel(square: bool) -> (Map, Value, Value) {
    let mut angles = vec![];
    let field = sample(|x, y| {
        let q = 2. * TAU / N as f64;
        let (u, v) = if square {
            ((q * x).sin(), (q * y).sin())
        } else {
            ((q * x).cos(), (q * x).sin())
        };
        let angle = v.atan2(u);
        angles.push(angle);
        let brightness = u.hypot(v).min(1.).sqrt();
        rgb([0., -TAU / 3., TAU / 3.]
            .map(|shift| brightness * (0.56 + 0.39 * (angle + shift).cos())))
    });
    let (mut positive, mut negative) = (0, 0);
    for y in 0..N {
        for x in 0..N {
            let at = |i: usize, j: usize| angles[(j % N) * N + (i % N)];
            let loop_angles = [
                at(x, y),
                at(x + 1, y),
                at(x + 1, y + 1),
                at(x, y + 1),
                at(x, y),
            ];
            let winding = loop_angles
                .windows(2)
                .map(|pair| (pair[1] - pair[0] + PI).rem_euclid(TAU) - PI)
                .sum::<f64>()
                / TAU;
            if winding > 0.5 {
                positive += 1;
            }
            if winding < -0.5 {
                negative += 1;
            }
        }
    }
    (
        field,
        json!({"positive_half_defects":positive,"negative_half_defects":negative,"net_charge":(positive-negative) as f64/2.}),
        json!({"cycles":2,"periodic":true,"square":square}),
    )
}

fn color(opponent: bool) -> (Map, Value, Value) {
    let mut energy = 0.;
    let mut mean = 0.;
    let field = sample(|x, y| {
        let (u, v) = (TAU * 3. * x / N as f64, TAU * 3. * y / N as f64);
        let lum = 0.5 + 0.14 * (u.cos() + v.cos());
        mean += lum;
        let (a, b) = if opponent {
            (0.20 * u.sin(), 0.20 * v.sin())
        } else {
            (0., 0.)
        };
        energy += a * a + b * b;
        // Two zero-sum opponent vectors leave the channel mean unchanged.
        rgb([lum + a - b / 2., lum - a - b / 2., lum + b])
    });
    (
        field,
        json!({"opponent_rms":(energy/(N*N) as f64).sqrt(),"scalar_mean":mean/(N*N) as f64}),
        json!({"cycles":3,"opponent_gain":if opponent{0.20}else{0.}}),
    )
}

fn grouping(oriented: bool) -> (Map, Value, Value) {
    // Ground truth is used only for evaluation. All fragments enter one matrix.
    let mut fragments = vec![];
    for i in 0..20 {
        let t = TAU * i as f64 / 20.;
        fragments.push((64. + 34. * t.cos(), 64. + 34. * t.sin(), t + PI / 2.));
    }
    for i in 0..100 {
        let x = 9. + 12. * (i % 10) as f64;
        let y = 9. + 12. * (i / 10) as f64;
        if ((x - 64.).hypot(y - 64.) - 34.).abs() > 8. {
            fragments.push((x, y, (i as f64 * 2.399963).rem_euclid(PI)));
        }
    }
    let n = fragments.len();
    let mut matrix = vec![0.; n * n];
    for (i, &(x, y, a)) in fragments.iter().enumerate() {
        for (j, &(u, v, b)) in fragments.iter().enumerate().take(i) {
            let d2 = (u - x).powi(2) + (v - y).powi(2);
            let t = (v - y).atan2(u - x);
            let mismatch = if oriented {
                (a - t).sin().powi(2) + (b - t).sin().powi(2)
            } else {
                0.
            };
            let w = (-d2 / (2. * 15. * 15.) - 4. * mismatch).exp();
            matrix[i * n + j] = w;
            matrix[j * n + i] = w;
        }
    }
    let apply = |x: &[f64]| {
        matrix
            .chunks_exact(n)
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum::<f64>())
            .collect::<Vec<_>>()
    };
    let mut v = vec![1. / (n as f64).sqrt(); n];
    let mut iterations = 0;
    for k in 1..=1024 {
        let mut next = apply(&v);
        let norm = next.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in &mut next {
            *x /= norm;
        }
        let delta = next
            .iter()
            .zip(&v)
            .map(|(x, y)| (x - y).abs())
            .fold(0., f64::max);
        v = next;
        iterations = k;
        if delta < 1e-11 {
            break;
        }
    }
    let av = apply(&v);
    let lambda = av.iter().zip(&v).map(|(x, y)| x * y).sum::<f64>();
    let residual = av
        .iter()
        .zip(&v)
        .map(|(x, y)| (x - lambda * y).powi(2))
        .sum::<f64>()
        .sqrt();
    let target = v[..20].iter().map(|x| x * x).sum::<f64>();
    let peak = v.iter().copied().fold(0., f64::max);
    let mut field = vec![[11, 22, 32]; N * N];
    for ((x, y, a), weight) in fragments.iter().zip(&v) {
        let s = weight / peak;
        stroke(
            &mut field,
            [*x, *y],
            *a,
            7.5,
            rgb([0.24 + 0.61 * s, 0.34 + 0.64 * s, 0.42 + 0.40 * s]),
        );
    }
    (
        field,
        json!({"target_energy_fraction":target,"eigenvalue":lambda,"eigen_residual":residual,"iterations":iterations,"fragments":n}),
        json!({"angular_penalty":if oriented{4.}else{0.},"distance_sigma_pixels":15.,"target_count":20}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paired_diagnostics_are_generated_and_claim_limited() {
        let report = report();
        let rows = report["examples"].as_array().unwrap();
        assert_eq!(rows.len(), 8);
        for row in rows {
            assert_eq!(row["calibration_claim_allowed"], false);
            assert!(rows.iter().any(|other| other["id"] == row["control_id"]
                && other["model_family"] == row["model_family"]
                && other["data_base64"] != row["data_base64"]));
            let bytes = STANDARD
                .decode(row["data_base64"].as_str().unwrap())
                .unwrap();
            assert_eq!(bytes.len(), 3 * 128 * 128);
            assert!(bytes.windows(2).any(|s| s[1] != s[0]));
        }
        let metric = |id: &str, key: &str| {
            rows.iter().find(|row| row["id"] == id).unwrap()["metrics"][key]
                .as_f64()
                .unwrap()
        };
        assert!(metric("contrast_gradient", "gradient_alignment") > 0.999);
        assert!(metric("contrast_tangent", "gradient_alignment").abs() < 1e-10);
        assert!(metric("grouping_oriented", "eigen_residual") < 1e-7);
        assert!(
            metric("grouping_oriented", "target_energy_fraction")
                > metric("grouping_isotropic", "target_energy_fraction")
        );
        assert_eq!(metric("pinwheel_square", "positive_half_defects"), 8.);
        assert_eq!(metric("pinwheel_square", "negative_half_defects"), 8.);
        assert_eq!(metric("pinwheel_roll", "positive_half_defects"), 0.);
        assert_eq!(metric("color_achromatic", "opponent_rms"), 0.);
        assert!(metric("color_opponent", "opponent_rms") > 0.1);
    }
}
