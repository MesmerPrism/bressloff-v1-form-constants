//! Machine-readable probes of the actual finite Dynamics operator.
//! Keep raw initial/final fields off disk. The Python driver retains metrics only.
use crate::{step_rk4, FrameParams, SplitMix64, Structure};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io;

#[derive(Deserialize)]
struct Probe {
    mu: f64,
    seed: u64,
    center: Vec<f64>,
    amplitude: f64,
    dt: f64,
    steps: usize,
}

fn stencil(s: &Structure, p: FrameParams) -> Value {
    let offsets: Vec<Vec<_>> = s
        .sector_sources
        .iter()
        .map(|sector| {
            sector.entries[..sector.per_cell]
                .iter()
                .map(|source| {
                    let cell = source.source_index / p.m;
                    (cell / p.n, cell % p.n, source.weight)
                })
                .collect()
        })
        .collect();
    json!({"n":p.n,"m":p.m,"angular":s.angle_weights,"offsets":offsets,
           "beta":p.beta,"mu":p.mu,"r0":p.r0,"alpha":p.alpha})
}

fn probe(s: &Structure, p: FrameParams, r: Probe) -> Result<Value, Box<dyn std::error::Error>> {
    if r.center.len() != p.m
        || !r.center.iter().all(|v| v.is_finite() && v.abs() <= 100.)
        || !(0.0..=100.0).contains(&r.mu)
        || !(0.0..=0.1).contains(&r.amplitude)
        || !(0.001..=0.08).contains(&r.dt)
        || r.steps > 5000
    {
        return Err("invalid stencil probe".into());
    }
    let params = FrameParams { mu: r.mu, ..p };
    let mut rng = SplitMix64::new(r.seed);
    let initial: Vec<f64> = (0..p.n * p.n * p.m)
        .map(|j| r.center[j % p.m] + (2. * rng.next_f64() - 1.) * r.amplitude)
        .collect();
    let mut u = initial.clone();
    for _ in 0..r.steps {
        step_rk4(&mut u, s, params, r.dt);
    }
    if !u.iter().all(|x| x.is_finite()) {
        return Err("nonfinite stencil state".into());
    }
    Ok(json!({"initial":initial,"final":u}))
}

pub(crate) fn command(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let [action, n, m] = args else {
        return Err("usage: bressloff-stencil (weights|probe) N M".into());
    };
    let p = FrameParams {
        n: n.parse()?,
        m: m.parse()?,
        ..FrameParams::default()
    };
    if !(8..=64).contains(&p.n) || !(4..=36).contains(&p.m) {
        return Err("expected grid 8..64 and 4..36 orientations".into());
    }
    let s = Structure::new(p.n, p.m, p.r0);
    let result = match action.as_str() {
        "weights" => stencil(&s, p),
        "probe" => probe(&s, p, serde_json::from_reader(io::stdin().lock())?)?,
        _ => return Err("expected weights or probe".into()),
    };
    serde_json::to_writer(io::stdout().lock(), &result)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn step_from_noise_matches_viewer() {
        let p = FrameParams {
            n: 12,
            m: 8,
            t: 0.08,
            frames: 2,
            preview_step: 0.08,
            solver: crate::Solver::Accurate,
            export_orientation_channels: true,
            ..FrameParams::default()
        };
        let s = Structure::new(p.n, p.m, p.r0);
        let x = probe(
            &s,
            p,
            Probe {
                mu: p.mu,
                seed: p.seed,
                center: vec![0.; p.m],
                amplitude: 1.0e-12,
                dt: 0.08,
                steps: 1,
            },
        )
        .unwrap();
        let (_, _, channels) = crate::simulate_frames(p, &s, &mut Vec::new());
        let data = channels.unwrap();
        for (i, key) in ["initial", "final"].iter().enumerate() {
            let block = x[*key].as_array().unwrap();
            for (j, v) in block.iter().enumerate() {
                assert_eq!(v.as_f64().unwrap() as f32, data[i * block.len() + j]);
            }
        }
    }
}
