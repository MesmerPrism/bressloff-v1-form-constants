//! Periodic centered field. Independent of the original finite Dynamics stencil.
use crate::SplitMix64;
use rustfft::{num_complex::Complex64, Fft, FftPlanner};
use serde::Deserialize;
use std::{collections::HashMap, f64::consts::PI, io};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    kind: String,
    angle: usize,
    cells: usize,
    n: usize,
    m: usize,
    q: f64,
    mu: f64,
    dt: f64,
    steps: usize,
    bias: f64,
}

impl Config {
    fn preset(
        kind: &str,
        angle: usize,
        cells: usize,
        excess: f64,
        steps: usize,
    ) -> Result<Self, &'static str> {
        // Critical wavenumbers and gains from bressloff_emergence.critical.
        let (m, q, critical) = match kind {
            "bulk" => (1, 0.9963205775924944, 0.9084976362512358),
            "odd" => (24, 1.050438622264408, 0.8923716003176351),
            "even" => (24, 1.0058471725331024, 0.9049920429084171),
            _ => return Err("unknown field"),
        };
        if !matches!(angle, 45 | 90 | 120)
            || !matches!(cells, 1 | 3)
            || !(-0.04..=0.04).contains(&excess)
            || !(1..=2400).contains(&steps)
        {
            return Err("unsupported experiment");
        }
        Ok(Self {
            kind: kind.into(),
            angle,
            cells,
            n: cells * 9,
            m,
            q,
            mu: critical * (1. + excess),
            dt: 1.,
            steps,
            bias: 0.,
        })
    }

    fn validate(&self) -> Result<(), &'static str> {
        if !matches!(
            (self.kind.as_str(), self.m),
            ("bulk", 1) | ("odd" | "even", 24 | 48)
        ) || !matches!(self.angle, 45 | 90 | 120)
            || !matches!(self.cells, 1 | 3)
            || !(9..=39).contains(&self.n)
            || self.n.is_multiple_of(2)
            || !(0.8..=1.2).contains(&self.q)
            || !(0.7..=1.1).contains(&self.mu)
            || !(0.1..=1.).contains(&self.dt)
            || !(-0.2..=0.2).contains(&self.bias)
            || !(1..=24000).contains(&self.steps)
        {
            return Err("invalid spectral parameters");
        }
        Ok(())
    }
}

fn angular(m: usize) -> Vec<f64> {
    if m == 1 {
        return vec![1.];
    }
    let weight = |p: f64| (-2. * (p * PI / 9.).powi(2)).exp() - (-2. * (p * PI / 3.).powi(2)).exp();
    (0..m)
        .map(|j| {
            (0..m)
                .map(|p| weight(p.min(m - p) as f64) * (2. * PI * (p * j) as f64 / m as f64).cos())
                .sum::<f64>()
                / (m as f64 * weight(1.))
        })
        .collect()
}

// Composite eight-point Gauss rule for the finite spread. The scalar field
// averages a whole axial period with the periodic trapezoidal rule.
fn directions(kind: &str) -> Vec<(f64, f64)> {
    if kind == "odd" {
        return vec![(0., 1.)];
    }
    if kind == "bulk" {
        return (0..192)
            .map(|j| (PI * j as f64 / 192., 1. / 192.))
            .collect();
    }
    let mut nodes = Vec::new();
    for panel in 0..16 {
        for (x, w) in [
            (0.9602898564975363, 0.1012285362903763),
            (0.7966664774136267, 0.2223810344533745),
            (0.525532409916329, 0.3137066458778873),
            (0.1834346424956498, 0.362683783378362),
        ] {
            for dx in [-x, x] {
                nodes.push(((2. * panel as f64 - 15. + dx) * PI / 48., w / 32.));
            }
        }
    }
    nodes
}

fn diagonal(c: &Config) -> Vec<f64> {
    let n = c.n;
    let scale = c.q / c.cells as f64;
    let dir = directions(&c.kind);
    let angle = (c.angle as f64).to_radians();
    let freq = |i: usize| {
        if i <= n / 2 {
            i as f64
        } else {
            i as f64 - n as f64
        }
    };
    let mut d = Vec::with_capacity(n * n * c.m);
    for a in 0..c.m {
        let rays: Vec<_> = dir
            .iter()
            .map(|(offset, w)| {
                let theta = PI * a as f64 / c.m as f64 + offset;
                (theta.cos(), theta.sin(), *w)
            })
            .collect();
        for i in 0..n {
            for j in 0..n {
                let x = scale * (freq(i) + freq(j) * angle.cos());
                let y = scale * freq(j) * angle.sin();
                let h: f64 = rays
                    .iter()
                    .map(|(ca, sa, w)| {
                        let t = -0.5 * (ca * x + sa * y).powi(2);
                        w * (t.exp() - (9. * t).exp())
                    })
                    .sum();
                d.push(0.2 * h / (n * n) as f64);
            }
        }
    }
    d
}

// Buffers are channel-major for the spatial transforms, site-major at the API.
fn spatial(z: &mut [Complex64], fft: &dyn Fft<f64>, scratch: &mut [Complex64]) {
    let n = fft.len();
    fft.process_with_scratch(z, scratch);
    for plane in z.chunks_exact_mut(n * n) {
        for i in 0..n {
            for j in 0..i {
                plane.swap(i * n + j, j * n + i);
            }
        }
    }
    fft.process_with_scratch(z, scratch);
}

fn solve(c: &Config, mut u: Vec<f64>) -> Result<Vec<f64>, &'static str> {
    c.validate()?;
    let (n, m) = (c.n, c.m);
    if u.len() != n * n * m || !u.iter().all(|v| v.abs() <= 10.) {
        return Err("invalid initial field");
    }
    let local = angular(m);
    let mut weights = Vec::with_capacity(m * m);
    for a in 0..m {
        for b in 0..m {
            weights.push(local[(a + m - b) % m]);
        }
    }
    let mut d = diagonal(c);
    // The forward transform finishes transposed. Transpose the multiplier
    // instead of transposing the entire field back at every step.
    for plane in d.chunks_exact_mut(n * n) {
        for i in 0..n {
            for j in 0..i {
                plane.swap(i * n + j, j * n + i);
            }
        }
    }
    let mut planner = FftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(n);
    let rev = planner.plan_fft_inverse(n);
    let mut scratch = vec![
        Complex64::default();
        fwd.get_inplace_scratch_len()
            .max(rev.get_inplace_scratch_len())
    ];
    let mut z = vec![Complex64::default(); u.len()];
    let mut response = vec![0.; u.len()];
    let mut mid = vec![0.; u.len()];
    let mut slope = vec![0.; u.len()];
    let mut rhs = |input: &[f64], out: &mut [f64]| {
        for (idx, x) in input.iter().enumerate() {
            let v = x.tanh();
            let y = v / (1. - c.bias * v);
            response[idx] = y;
            z[(idx % m) * n * n + idx / m] = Complex64::new(y, 0.);
        }
        spatial(&mut z, &*fwd, &mut scratch);
        for (a, b) in z.iter_mut().zip(&d) {
            *a *= *b;
        }
        spatial(&mut z, &*rev, &mut scratch);
        for (site, values) in response.chunks_exact(m).enumerate() {
            for (a, row) in weights.chunks_exact(m).enumerate() {
                let sum: f64 = row.iter().zip(values).map(|(w, x)| w * x).sum();
                out[site * m + a] = c.mu * (sum + z[a * n * n + site].re) - input[site * m + a];
            }
        }
    };
    for _ in 0..c.steps {
        rhs(&u, &mut slope);
        for ((p, x), s) in mid.iter_mut().zip(&u).zip(&slope) {
            *p = x + 0.5 * c.dt * s;
        }
        rhs(&mid, &mut slope);
        for (x, s) in u.iter_mut().zip(&slope) {
            *x += c.dt * s;
        }
    }
    if !u.iter().all(|x| x.is_finite()) {
        return Err("nonfinite solution");
    }
    Ok(u)
}

#[derive(Deserialize)]
struct Request {
    config: Config,
    initial: Vec<f64>,
}

pub(crate) fn command() -> Result<(), Box<dyn std::error::Error>> {
    let request: Request = serde_json::from_reader(io::stdin().lock())?;
    let field = solve(&request.config, request.initial)?;
    serde_json::to_writer(io::stdout().lock(), &field)?;
    Ok(())
}

pub(crate) fn live(query: &HashMap<String, String>) -> Result<serde_json::Value, &'static str> {
    let get = |key: &str| {
        query
            .get(key)
            .map(|s| s.as_str())
            .ok_or("missing parameter")
    };
    let kind = get("kind")?;
    let angle = get("angle")?.parse().map_err(|_| "invalid angle")?;
    let cells = get("cells")?.parse().map_err(|_| "invalid cells")?;
    let excess = get("excess")?.parse().map_err(|_| "invalid excess")?;
    let steps = get("steps")?.parse().map_err(|_| "invalid steps")?;
    let seed: u32 = get("seed")?.parse().map_err(|_| "invalid seed")?;
    let c = Config::preset(kind, angle, cells, excess, steps)?;
    let mut rng = SplitMix64::new(seed as u64);
    let initial = (0..c.n * c.n * c.m)
        .map(|_| {
            let r = (-2. * (1. - rng.next_f64()).ln()).sqrt();
            1.0e-4 * r * (2. * PI * rng.next_f64()).cos()
        })
        .collect();
    let field = solve(&c, initial)?;
    Ok(
        serde_json::json!({"kind":kind,"angle":angle,"cells":cells,"n":c.n,"m":c.m,
        "mu":c.mu,"q":c.q,"seed":seed,"steps":steps,"field":field}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_is_deterministic_and_bounded() {
        let mut p = HashMap::from([
            ("kind".to_owned(), "odd".to_owned()),
            ("angle".into(), "45".into()),
            ("cells".into(), "1".into()),
            ("excess".into(), "0.012".into()),
            ("steps".into(), "1".into()),
            ("seed".into(), "11".into()),
        ]);
        let first = live(&p).unwrap();
        assert_eq!(first, live(&p).unwrap());
        assert_eq!(first["field"].as_array().unwrap().len(), 9 * 9 * 24);
        p.insert("steps".into(), "2401".into());
        assert!(live(&p).is_err());
    }

    #[test]
    fn scalar_uniform_solution_has_no_lateral_term() {
        let c = Config::preset("bulk", 90, 1, 0.012, 1).unwrap();
        let state = vec![0.21_f64; 81];
        let result = solve(&c, state).unwrap();
        let f = |x: f64| c.mu * x.tanh() - x;
        let expected = 0.21 + f(0.21 + 0.5 * f(0.21));
        assert!(result.iter().all(|v| (v - expected).abs() < 1e-13));
    }

    #[test]
    fn local_first_harmonic_has_unit_gain() {
        for m in [24, 48] {
            let weights = angular(m);
            let sum: f64 = weights
                .iter()
                .enumerate()
                .map(|(i, w)| w * (2. * PI * i as f64 / m as f64).cos())
                .sum();
            assert!((sum - 1.).abs() < 1e-13);
            assert!(weights.iter().sum::<f64>().abs() < 1e-13);
        }
    }

    #[test]
    fn guards_and_unforced_origin() {
        assert!(Config::preset("odd", 90, 100, 0., 1).is_err());
        assert!(Config::preset("odd", 90, 1, f64::NAN, 1).is_err());
        let c = Config::preset("even", 120, 1, 0.012, 2).unwrap();
        assert!(solve(&c, vec![0.; 1]).is_err());
        assert!(solve(&c, vec![0.; 9 * 9 * 24])
            .unwrap()
            .iter()
            .all(|v| *v == 0.));
    }
}
