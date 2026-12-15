//! Independent, offline RK4 propagator for the coupled sheet's nonzero modes.
//! Input: Hz, steps per period, then a periodic record of half-step
//! samples (or one repeating cycle), then (G_e,G_i,|D|) triples.
//! Output: log rescaling and the normalized matrix for each mode.
use std::io::{self, Read};

type Mat = [[f64; 3]; 3];
fn add<const N: usize>(x: [f64; N], y: [f64; N], dt: f64) -> [f64; N] {
    std::array::from_fn(|i| x[i] + dt * y[i])
}
fn rk<const N: usize>(
    x: [f64; N],
    dt: f64,
    mut f: impl FnMut([f64; N], usize) -> [f64; N],
) -> [f64; N] {
    let a = f(x, 0);
    let b = f(add(x, a, dt * 0.5), 1);
    let c = f(add(x, b, dt * 0.5), 2);
    let d = f(add(x, c, dt), 3);
    std::array::from_fn(|i| x[i] + dt / 6.0 * (a[i] + 2.0 * b[i] + 2.0 * c[i] + d[i]))
}
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn main() {
    let mut text = String::new();
    io::stdin().read_to_string(&mut text).unwrap();
    let mut read = text.split_whitespace().map(|x| x.parse::<f64>().unwrap());
    let hz = read.next().unwrap();
    let n = read.next().unwrap() as usize;
    let length = read.next().unwrap() as usize;
    let pulse: Vec<_> = read.by_ref().take(length).collect();
    let dt = 1000.0 / (hz * n as f64);
    let mut base = [0.2, 0.2];
    let mut stages = Vec::new();
    let warm = (hz * 2.0) as usize * n;
    for step in 0..3 * warm {
        let mut derivatives = [[0.0; 2]; 4];
        let mut f = |[e, i]: [f64; 2], k: usize| {
            let input = pulse[(step * 2 + [0, 1, 1, 2][k]) % length];
            let a = sigmoid(10.0 * e - 8.5 * i + input - 2.0);
            let b = sigmoid(12.0 * e - 3.0 * i - 3.5);
            derivatives[k] = [a * (1.0 - a), b * (1.0 - b)];
            [(a - e) / 10.0, (b - i) / 20.0]
        };
        base = rk(base, dt, &mut f);
        if step >= warm {
            stages.push(derivatives);
        }
    }

    while let Some(ge) = read.next() {
        let gi = read.next().unwrap();
        let h = read.next().unwrap();
        // Each row stores the response to a different unit perturbation.
        let mut v: Mat = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let mut log_norm = 0.0;
        for cycle in stages.chunks_exact(n) {
            for stage in cycle {
                for col in &mut v {
                    *col = rk(*col, dt, |[e, i, q], k| {
                        let [a, b] = stage[k];
                        let x = e * ge;
                        let y = i * gi;
                        [
                            (a * (10.0 * x - 8.5 * y + 2.0 * h * q) - e) / 10.0,
                            (b * (12.0 * x - 3.0 * y) - i) / 20.0,
                            (h * x - q) / 12.0,
                        ]
                    });
                }
            }
            let scale = v.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
            log_norm += scale.ln();
            for x in v.iter_mut().flatten() {
                *x /= scale;
            }
        }
        print!("{}", log_norm);
        for x in v.iter().flatten() {
            print!(" {}", x);
        }
        println!();
    }
}
