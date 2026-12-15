//! Generated geometry only. All target masks stay in the local comparison path.
use super::planform::{orientation_eigen_value, planform_scalar_activity};
use crate::*;
use rayon::prelude::*;

pub(super) const SIDE: usize = 192;

#[derive(Clone, Copy, Serialize)]
struct Settings {
    center_offset_px: [f64; 2],
    square_extension: bool,
    sample_stride: usize,
    wave_number_scale: f64,
    phase_offset: f64,
    rotation_degrees: f64,
    response_threshold: f64,
}

#[derive(Serialize)]
pub(crate) struct GeometryFit {
    base_phase_radians: f64,
    base_wave_number: f64,
    renderer: &'static str,
    parameters: Settings,
    baseline: Settings,
    candidates: usize,
    objective: &'static str,
    baseline_score: Option<f64>,
    selected_score: Option<f64>,
    in_sample_fit: bool,
}

pub(super) fn edge_dice(a: &[u8], b: &[u8], width: usize) -> Option<f64> {
    if width == 0 || a.len() != b.len() || !a.len().is_multiple_of(width) {
        return None;
    }
    let (mut hits, mut total) = (0, 0);
    for i in 0..a.len() {
        let mut count = |j: usize| {
            let x = a[i] != a[j];
            let y = b[i] != b[j];
            hits += usize::from(x && y);
            total += usize::from(x) + usize::from(y);
        };
        if i % width != 0 {
            count(i - 1);
        }
        if i >= width {
            count(i - width);
        }
    }
    (total > 0).then(|| 2.0 * hits as f64 / total as f64)
}

fn cortical_coordinates(rx: f64, ry: f64, half: f64) -> Option<(f64, f64, f64)> {
    let r = rx.hypot(ry);
    let theta = ry.atan2(rx);
    let x = RETINO_ALPHA / RETINO_EPS * (RETINO_EPS * r / RETINO_W0).ln();
    let y = RETINO_BETA * theta / RETINO_EPS;
    (x.abs() <= half && y.abs() <= half).then_some((x, y, theta))
}

type Sample = (usize, usize, f64, f64, f64);

fn sample_grid(half: f64, stride: usize, square: bool, offset: [f64; 2]) -> Vec<Sample> {
    let radius = inverse_retino_cortical_map(half, 0.).0;
    let scale = 2. * radius / SIDE as f64;
    let mut grid = Vec::new();
    for row in (stride / 2..SIDE).step_by(stride) {
        for col in (stride / 2..SIDE).step_by(stride) {
            let rx = (col as f64 + 0.5 - SIDE as f64 / 2. - offset[0]) * scale;
            let ry = (SIDE as f64 / 2. - row as f64 - 0.5 + offset[1]) * scale;
            // Analytic continuation to the square corners is a fit option only.
            if let Some((x, y, theta)) =
                cortical_coordinates(rx, ry, if square { half * 1.25 } else { half })
            {
                grid.push((col, row, x, y, theta));
            }
        }
    }
    grid
}

fn glyph(mask: &mut [u8], col: usize, row: usize, angle: f64, strength: f64) {
    let length = 2.5 * (0.55 + 0.45 * strength);
    let (dy, dx) = angle.sin_cos();
    for t in -6..=6 {
        let offset = t as f64 * length / 6.;
        let x = (col as f64 + dx * offset).round() as isize;
        let y = (row as f64 - dy * offset).round() as isize;
        if (0..SIDE as isize).contains(&x) && (0..SIDE as isize).contains(&y) {
            mask[y as usize * SIDE + x as usize] = 255;
        }
    }
}

fn draw(
    plan: &PlanformDetails,
    grid: &[Sample],
    params: Settings,
    phase: f64,
    samples: usize,
) -> Vec<u8> {
    let mut mask = vec![0; SIDE * SIDE];
    let mut modes = plan.modes.clone();
    for mode in &mut modes {
        mode.normal_angle += params.rotation_degrees.to_radians();
    }
    let w = plan.wave_number * params.wave_number_scale;
    let phase = phase + params.phase_offset;
    if plan.contour_mode == "noncontoured" {
        for &(col, row, x, y, _) in grid {
            let activity = planform_scalar_activity(x, y, w, phase, &modes) / modes.len() as f64;
            if activity >= params.response_threshold {
                mask[row * SIDE + col] = 255;
            }
        }
        return mask;
    }
    // Sample the same axial eigenfunctions and local maxima as the viewer.
    let phi = |i: usize| PI * i as f64 / samples as f64;
    let eigen: Vec<Vec<_>> = modes
        .iter()
        .map(|m| {
            (0..samples)
                .map(|k| orientation_eigen_value(phi(k) - m.normal_angle - PI / 2., &plan.eigen))
                .collect()
        })
        .collect();
    let mut strength = vec![0.; samples];
    let mut peaks = Vec::new();
    for &(col, row, x, y, theta) in grid {
        strength.fill(0.);
        for (m, values) in modes.iter().zip(&eigen) {
            let spatial = planform_scalar_activity(x, y, w, phase, std::slice::from_ref(m));
            for (s, v) in strength.iter_mut().zip(values) {
                *s += spatial * v;
            }
        }
        for s in &mut strength {
            *s = (*s / modes.len() as f64).abs().min(1.);
        }
        peaks.clear();
        for (i, &s) in strength.iter().enumerate() {
            if s >= params.response_threshold
                && s >= strength[(i + samples - 1) % samples]
                && s >= strength[(i + 1) % samples]
            {
                peaks.push(i);
            }
        }
        peaks.sort_by(|&a, &b| strength[b].total_cmp(&strength[a]));
        if let Some(&first) = peaks.first() {
            glyph(&mut mask, col, row, phi(first) + theta, strength[first]);
            if let Some(&second) = peaks.iter().find(|&&k| {
                let d = (phi(k) - phi(first)).abs();
                d.min(PI - d) > PI / 8.
            }) {
                glyph(&mut mask, col, row, phi(second) + theta, strength[second]);
            }
        }
    }
    mask
}

fn score(a: &[u8], b: &[u8]) -> f64 {
    let mut both = 0;
    let mut total = 0;
    for (&x, &y) in a.iter().zip(b) {
        both += usize::from(x != 0 && y != 0);
        total += usize::from(x != 0) + usize::from(y != 0);
    }
    both as f64 / total.max(1) as f64 + 0.5 * edge_dice(a, b, SIDE).unwrap_or(0.)
}

pub(super) fn render(
    payload: &Payload,
    source: Option<&BressloffSourceProfile>,
    fit: bool,
) -> Result<(Vec<u8>, GeometryFit), Box<dyn std::error::Error>> {
    let plan = payload
        .planform
        .as_ref()
        .ok_or("geometry needs a planform")?;
    let scalar = plan.contour_mode == "noncontoured";
    let baseline = Settings {
        center_offset_px: [0.; 2],
        square_extension: false,
        sample_stride: if scalar { 1 } else { 4 },
        wave_number_scale: 1.,
        phase_offset: 0.,
        rotation_degrees: 0.,
        response_threshold: if scalar { 0. } else { 0.3 },
    };
    let half = payload.width as f64 * payload.cell_mm / 2.;
    let grids: Vec<_> = if scalar { vec![1] } else { vec![3, 4, 5, 6] }
        .into_iter()
        .flat_map(|stride| {
            [false, true].map(|sq| ((stride, sq), sample_grid(half, stride, sq, [0.; 2])))
        })
        .collect();
    let phase = if payload.frame_count > 1 {
        plan.phase_base
    } else {
        0.
    };
    let generate = |p: Settings| {
        if p.center_offset_px != [0.; 2] {
            return draw(
                plan,
                &sample_grid(
                    half,
                    p.sample_stride,
                    p.square_extension,
                    p.center_offset_px,
                ),
                p,
                phase,
                payload.orientation_count.max(16),
            );
        }
        let (_, grid) = grids
            .iter()
            .find(|(k, _)| *k == (p.sample_stride, p.square_extension))
            .unwrap();
        draw(plan, grid, p, phase, payload.orientation_count.max(16))
    };
    let mut frame = generate(baseline);
    let mut details = GeometryFit {
        base_wave_number: plan.wave_number,
        base_phase_radians: phase,
        renderer: if scalar {
            "retinal scalar mask"
        } else {
            "retinal orientation glyphs"
        },
        parameters: baseline,
        baseline,
        candidates: 1,
        objective: "mean of foreground Dice and edge Dice",
        baseline_score: source.map(|s| score(&frame, &s.pixels)),
        selected_score: None,
        in_sample_fit: false,
    };
    details.selected_score = details.baseline_score;
    if let Some(s) = source.filter(|_| fit) {
        let mut trials = vec![];
        let center = baseline.response_threshold;
        for scale in [0.75, 1., 1.25, 1.5, 1.75, 2., 2.5, 3.] {
            for offset in [0., -phase, PI / 2. - phase, PI - phase, 1.5 * PI - phase] {
                for angle in [0., -10., 10., 45., 90.] {
                    for threshold in [center, center + 0.2] {
                        trials.push(Settings {
                            center_offset_px: [0.; 2],
                            square_extension: true,
                            sample_stride: baseline.sample_stride,
                            wave_number_scale: scale,
                            phase_offset: offset,
                            rotation_degrees: angle,
                            response_threshold: threshold,
                        });
                    }
                }
            }
        }
        // Refine the original best at three decreasing scales. This is a bounded
        // in-sample search. It does not change the preset or its stability scan.
        for step in [0., 1., 0.5, 0.25] {
            if step > 0. {
                trials.clear();
                let p = details.parameters;
                for ((sample_stride, square_extension), _) in &grids {
                    for dt in -3..=3 {
                        trials.push(Settings {
                            sample_stride: *sample_stride,
                            square_extension: *square_extension,
                            response_threshold: (p.response_threshold + dt as f64 * 0.1 * step)
                                .clamp(if scalar { -0.5 } else { 0.05 }, 0.95),
                            ..p
                        });
                    }
                }
                for angle in [-5., -2., 0., 2., 5.] {
                    for ds in -2..=2 {
                        for dp in -2..=2 {
                            trials.push(Settings {
                                rotation_degrees: p.rotation_degrees + step * angle,
                                wave_number_scale: p.wave_number_scale + ds as f64 * step / 12.,
                                phase_offset: p.phase_offset + dp as f64 * step * PI / 6.,
                                ..p
                            });
                        }
                    }
                }
            }
            // Indexed collection keeps ties deterministic across Rayon worker counts.
            let scores: Vec<_> = trials
                .par_iter()
                .map(|&p| score(&generate(p), &s.pixels))
                .collect();
            details.candidates += scores.len();
            details.in_sample_fit = true;
            for (parameters, value) in trials.iter().copied().zip(scores) {
                if value > details.selected_score.unwrap_or_default() {
                    details.parameters = parameters;
                    details.selected_score = Some(value);
                }
            }
        }
        if scalar {
            // Sample subpixel registration uncertainty within the central pixel.
            let p = details.parameters;
            let offsets: Vec<_> = (-2..=2)
                .flat_map(|x| {
                    (-2..=2).flat_map(move |y| {
                        (-2..=2).map(move |dp| Settings {
                            center_offset_px: [x as f64 / 4., y as f64 / 4.],
                            phase_offset: p.phase_offset + dp as f64 * PI / 96.,
                            ..p
                        })
                    })
                })
                .collect();
            let scores: Vec<_> = offsets
                .par_iter()
                .map(|&p| score(&generate(p), &s.pixels))
                .collect();
            details.candidates += scores.len();
            for (parameters, value) in offsets.into_iter().zip(scores) {
                if value > details.selected_score.unwrap_or_default() {
                    details.parameters = parameters;
                    details.selected_score = Some(value);
                }
            }
        }
        frame = generate(details.parameters);
    }
    Ok((frame, details))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_score_needs_spatial_agreement() {
        let a = [0, 255, 255, 255, 0, 255, 255, 255];
        let b = [0, 0, 0, 255, 0, 0, 0, 255];
        assert_eq!(edge_dice(&a, &a, 4), Some(1.0));
        assert_eq!(edge_dice(&a, &b, 4), Some(0.0));
        assert_eq!(edge_dice(&[0; 8], &[0; 8], 4), None);
        assert_eq!(edge_dice(&a, &b[..4], 4), None);
    }

    #[test]
    fn visual_map_round_trip() {
        let (rx, ry) = inverse_retino_cortical_map(4.0, -7.0);
        let (x, y, theta) = cortical_coordinates(rx, ry, 50.0).unwrap();
        assert!((x - 4.0).abs() < 1e-10 && (y + 7.0).abs() < 1e-10);
        assert!(theta < 0. && cortical_coordinates(0., 0., 50.).is_none());
    }
}
