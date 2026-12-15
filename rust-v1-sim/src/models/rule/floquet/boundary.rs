use std::collections::HashMap;

use super::dynamics::{
    floquet_mode_margin, rule_floquet_mode, rule_floquet_orbit_steps, rule_wave_number_for_cycles,
    RuleOrbitStep,
};
use crate::models::rule::sweep::rule_sweep_params;
use crate::*;

pub(crate) fn rule_floquet_boundary_candidates(
    points: &[RuleFloquetGridPoint],
    periods: &[f64],
    amplitudes: &[f64],
    stim_i_fractions: &[f64],
) -> Vec<RuleFloquetBoundaryCandidate> {
    let periods = sorted_unique_f64(periods);
    let amplitudes = sorted_unique_f64(amplitudes);
    let stim_i_fractions = sorted_unique_f64(stim_i_fractions);
    let mut candidates = Vec::new();
    for stim_i_fraction in &stim_i_fractions {
        for amplitude in &amplitudes {
            for pair in periods.windows(2) {
                if let (Some(from), Some(to)) = (
                    find_rule_floquet_point(points, pair[0], *amplitude, *stim_i_fraction),
                    find_rule_floquet_point(points, pair[1], *amplitude, *stim_i_fraction),
                ) {
                    candidates.extend(rule_floquet_boundary_between(from, to, "period"));
                }
            }
        }
        for period in &periods {
            for pair in amplitudes.windows(2) {
                if let (Some(from), Some(to)) = (
                    find_rule_floquet_point(points, *period, pair[0], *stim_i_fraction),
                    find_rule_floquet_point(points, *period, pair[1], *stim_i_fraction),
                ) {
                    candidates.extend(rule_floquet_boundary_between(from, to, "amplitude"));
                }
            }
        }
    }
    candidates.extend(rule_floquet_beta_boundary_candidates(points));
    candidates.extend(rule_floquet_nearest_boundary_candidates(points, 6));
    candidates.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| a.period_ms.total_cmp(&b.period_ms))
            .then_with(|| a.amplitude.total_cmp(&b.amplitude))
            .then_with(|| a.beta_cycles.total_cmp(&b.beta_cycles))
    });
    candidates
}

fn sorted_unique_f64(values: &[f64]) -> Vec<f64> {
    let mut values = values.to_vec();
    values.sort_by(|a, b| a.total_cmp(b));
    values.dedup_by(|a, b| (*a - *b).abs() < 1.0e-9);
    values
}

fn find_rule_floquet_point(
    points: &[RuleFloquetGridPoint],
    period_ms: f64,
    amplitude: f64,
    stim_i_fraction: f64,
) -> Option<&RuleFloquetGridPoint> {
    points.iter().find(|point| {
        point.orbit.closed
            && (point.period_ms - period_ms).abs() < 1.0e-6
            && (point.amplitude - amplitude).abs() < 1.0e-6
            && (point.stim_i_fraction - stim_i_fraction).abs() < 1.0e-6
    })
}

fn rule_floquet_boundary_between(
    from: &RuleFloquetGridPoint,
    to: &RuleFloquetGridPoint,
    axis: &'static str,
) -> Vec<RuleFloquetBoundaryCandidate> {
    const KINDS: [&str; 3] = [
        "minus_period_doubling",
        "plus_one_to_one",
        "unstable_complex",
    ];
    let mut candidates = Vec::new();
    for from_mode in &from.modes {
        let Some(to_mode) = to
            .modes
            .iter()
            .find(|mode| (mode.beta_cycles - from_mode.beta_cycles).abs() < 1.0e-6)
        else {
            continue;
        };
        for kind in KINDS {
            let margin_from = floquet_mode_margin(from_mode, kind);
            let margin_to = floquet_mode_margin(to_mode, kind);
            if !margin_from.is_finite() || !margin_to.is_finite() {
                continue;
            }
            let crosses =
                (margin_from <= 0.0 && margin_to > 0.0) || (margin_to <= 0.0 && margin_from > 0.0);
            if !crosses {
                continue;
            }
            let denom = margin_to - margin_from;
            let t = if denom.abs() < 1.0e-12 {
                0.5
            } else {
                (-margin_from / denom).clamp(0.0, 1.0)
            };
            candidates.push(RuleFloquetBoundaryCandidate {
                kind,
                evidence: "sign_change",
                beta_cycles: from_mode.beta_cycles,
                axis,
                period_ms: from.period_ms + (to.period_ms - from.period_ms) * t,
                amplitude: from.amplitude + (to.amplitude - from.amplitude) * t,
                stim_i_fraction: from.stim_i_fraction
                    + (to.stim_i_fraction - from.stim_i_fraction) * t,
                from_period_ms: from.period_ms,
                from_amplitude: from.amplitude,
                from_beta_cycles: from_mode.beta_cycles,
                to_period_ms: to.period_ms,
                to_amplitude: to.amplitude,
                to_beta_cycles: to_mode.beta_cycles,
                margin_from,
                margin_to,
                confidence: (margin_to - margin_from).abs().min(1.0),
            });
        }
    }
    candidates
}

fn rule_floquet_beta_boundary_candidates(
    points: &[RuleFloquetGridPoint],
) -> Vec<RuleFloquetBoundaryCandidate> {
    const KINDS: [&str; 3] = [
        "minus_period_doubling",
        "plus_one_to_one",
        "unstable_complex",
    ];
    let mut candidates = Vec::new();
    for point in points.iter().filter(|p| p.orbit.closed) {
        let mut modes = point.modes.clone();
        modes.sort_by(|a, b| a.beta_cycles.total_cmp(&b.beta_cycles));
        for pair in modes.windows(2) {
            let from_mode = pair[0];
            let to_mode = pair[1];
            for kind in KINDS {
                let margin_from = floquet_mode_margin(&from_mode, kind);
                let margin_to = floquet_mode_margin(&to_mode, kind);
                if !margin_from.is_finite() || !margin_to.is_finite() {
                    continue;
                }
                let crosses = (margin_from <= 0.0 && margin_to > 0.0)
                    || (margin_to <= 0.0 && margin_from > 0.0);
                if !crosses {
                    continue;
                }
                let denom = margin_to - margin_from;
                let t = if denom.abs() < 1.0e-12 {
                    0.5
                } else {
                    (-margin_from / denom).clamp(0.0, 1.0)
                };
                candidates.push(RuleFloquetBoundaryCandidate {
                    kind,
                    evidence: "sign_change",
                    beta_cycles: from_mode.beta_cycles
                        + (to_mode.beta_cycles - from_mode.beta_cycles) * t,
                    axis: "beta",
                    period_ms: point.period_ms,
                    amplitude: point.amplitude,
                    stim_i_fraction: point.stim_i_fraction,
                    from_period_ms: point.period_ms,
                    from_amplitude: point.amplitude,
                    from_beta_cycles: from_mode.beta_cycles,
                    to_period_ms: point.period_ms,
                    to_amplitude: point.amplitude,
                    to_beta_cycles: to_mode.beta_cycles,
                    margin_from,
                    margin_to,
                    confidence: (margin_to - margin_from).abs().min(1.0),
                });
            }
        }
    }
    candidates
}

pub(super) fn rule_floquet_beta_boundary_curves(
    points: &[RuleFloquetGridPoint],
    raw: &HashMap<String, String>,
    grid: &RuleSweepGridConfig,
    tolerance: f64,
    max_steps: usize,
) -> Vec<RuleFloquetBoundaryCurve> {
    const KINDS: [&str; 3] = [
        "minus_period_doubling",
        "plus_one_to_one",
        "unstable_complex",
    ];
    let mut refined_points = Vec::new();
    for point in points.iter().filter(|p| p.orbit.closed) {
        let params = rule_sweep_params(
            raw,
            grid,
            point.period_ms,
            point.amplitude,
            point.stim_i_fraction,
        );
        let (orbit_params, _, steps) = rule_floquet_orbit_steps(params);
        let mut modes = point.modes.clone();
        modes.sort_by(|a, b| a.beta_cycles.total_cmp(&b.beta_cycles));
        for pair in modes.windows(2) {
            let from_mode = pair[0];
            let to_mode = pair[1];
            for kind in KINDS {
                let margin_from = floquet_mode_margin(&from_mode, kind);
                let margin_to = floquet_mode_margin(&to_mode, kind);
                if !floquet_margins_cross(margin_from, margin_to) {
                    continue;
                }
                if let Some(refined) = refine_rule_floquet_beta_boundary(
                    orbit_params,
                    &steps,
                    kind,
                    from_mode.beta_cycles,
                    to_mode.beta_cycles,
                    tolerance,
                    max_steps,
                ) {
                    refined_points.push(refined);
                }
            }
        }
    }
    let periods = sorted_unique_f64(&points.iter().map(|p| p.period_ms).collect::<Vec<_>>());
    rule_floquet_boundary_curves_from_points(refined_points, &periods)
}

fn refine_rule_floquet_beta_boundary(
    params: FrameParams,
    steps: &[RuleOrbitStep],
    kind: &'static str,
    beta_low: f64,
    beta_high: f64,
    tolerance: f64,
    max_steps: usize,
) -> Option<RuleFloquetBoundaryCurvePoint> {
    let eval = |beta: f64| floquet_mode_margin(&rule_floquet_mode(params, steps, beta), kind);
    let (beta_cycles, margin, iterations, bracket_low_beta_cycles, bracket_high_beta_cycles) =
        bisect_root(beta_low, beta_high, tolerance, max_steps, eval)?;
    // det(M) = 1 also holds for reciprocal real multipliers off the circle.
    if kind == "unstable_complex"
        && rule_floquet_mode(params, steps, beta_cycles).multiplier_1_imag == 0.
    {
        return None;
    }
    Some(RuleFloquetBoundaryCurvePoint {
        kind,
        branch_label: rule_floquet_branch_label(kind),
        branch_periodicity: rule_floquet_branch_periodicity(kind),
        axis: "beta",
        period_ms: params.rule_stim_period_ms,
        stimulus_frequency_hz: 1000.0 / params.rule_stim_period_ms.max(1.0e-9),
        amplitude: params.rule_stim_amplitude,
        stim_i_fraction: params.rule_stim_i_fraction,
        beta_cycles,
        wave_number_radians: rule_wave_number_for_cycles(beta_cycles, params.n),
        bracket_low_beta_cycles,
        bracket_high_beta_cycles,
        bracket_width_beta_cycles: bracket_high_beta_cycles - bracket_low_beta_cycles,
        margin,
        condition_value: -margin,
        iterations,
        residual_abs: margin.abs(),
    })
}

pub(crate) fn rule_floquet_branch_label(kind: &str) -> &'static str {
    match kind {
        "minus_period_doubling" => "-1 period-doubling",
        "plus_one_to_one" => "+1 one-to-one",
        "unstable_complex" => "complex unit-circle",
        _ => "unknown",
    }
}

pub(crate) fn rule_floquet_branch_periodicity(kind: &str) -> &'static str {
    match kind {
        "minus_period_doubling" => "2T",
        "plus_one_to_one" => "T",
        "unstable_complex" => "complex",
        _ => "unknown",
    }
}

#[cfg(test)]
pub(crate) fn refine_scalar_sign_change<F>(
    low: f64,
    high: f64,
    tolerance: f64,
    max_iterations: usize,
    eval: F,
) -> Option<(f64, f64, usize)>
where
    F: FnMut(f64) -> f64,
{
    bisect_root(low, high, tolerance, max_iterations, eval).map(|(x, y, i, _, _)| (x, y, i))
}

fn bisect_root<F>(
    low: f64,
    high: f64,
    tolerance: f64,
    max_iterations: usize,
    mut eval: F,
) -> Option<(f64, f64, usize, f64, f64)>
where
    F: FnMut(f64) -> f64,
{
    let mut lo = low.min(high);
    let mut hi = low.max(high);
    let mut f_lo = eval(lo);
    let f_hi = eval(hi);
    if f_lo == 0. {
        return Some((lo, 0., 0, lo, lo));
    }
    if f_hi == 0. {
        return Some((hi, 0., 0, hi, hi));
    }
    if !floquet_margins_cross(f_lo, f_hi) {
        return None;
    }
    for iteration in 1..=max_iterations {
        let mid = 0.5 * (lo + hi);
        let f_mid = eval(mid);
        if !f_mid.is_finite() {
            return None;
        }
        if f_mid == 0. {
            return Some((mid, f_mid, iteration, mid, mid));
        }
        if (hi - lo).abs() <= tolerance || iteration == max_iterations {
            return Some((mid, f_mid, iteration, lo, hi));
        }
        if floquet_margins_cross(f_lo, f_mid) {
            hi = mid;
        } else {
            lo = mid;
            f_lo = f_mid;
        }
    }
    None
}

fn floquet_margins_cross(from: f64, to: f64) -> bool {
    from.is_finite() && to.is_finite() && ((from <= 0.0 && to > 0.0) || (to <= 0.0 && from > 0.0))
}

fn rule_floquet_boundary_curves_from_points(
    mut points: Vec<RuleFloquetBoundaryCurvePoint>,
    periods: &[f64],
) -> Vec<RuleFloquetBoundaryCurve> {
    points.sort_by(|a, b| {
        a.kind
            .cmp(b.kind)
            .then_with(|| a.stim_i_fraction.total_cmp(&b.stim_i_fraction))
            .then_with(|| a.amplitude.total_cmp(&b.amplitude))
            .then_with(|| a.period_ms.total_cmp(&b.period_ms))
            .then_with(|| a.beta_cycles.total_cmp(&b.beta_cycles))
    });
    let mut curves: Vec<RuleFloquetBoundaryCurve> = Vec::new();
    let mut index = 0usize;
    while index < points.len() {
        let start = index;
        let key = (
            points[index].kind,
            points[index].amplitude,
            points[index].stim_i_fraction,
        );
        while index < points.len()
            && points[index].kind == key.0
            && (points[index].amplitude - key.1).abs() < 1.0e-9
            && (points[index].stim_i_fraction - key.2).abs() < 1.0e-9
        {
            index += 1;
        }
        let branches = split_rule_floquet_boundary_branches(points[start..index].to_vec(), periods);
        for (branch_index, branch_points) in branches.into_iter().enumerate() {
            if let Some(point) = branch_points.first().copied() {
                curves.push(RuleFloquetBoundaryCurve {
                    curve_id: format!(
                        "{}-branch-{:02}-amp-{:.3}-stim-i-{:.3}",
                        point.kind,
                        branch_index + 1,
                        point.amplitude,
                        point.stim_i_fraction
                    ),
                    kind: point.kind,
                    branch_label: format!("{} branch {}", point.branch_label, branch_index + 1),
                    branch_periodicity: point.branch_periodicity,
                    axis: "beta",
                    source_axis: "wave_number_vs_forcing_period",
                    amplitude: point.amplitude,
                    stim_i_fraction: point.stim_i_fraction,
                    point_count: 0,
                    period_min_ms: point.period_ms,
                    period_max_ms: point.period_ms,
                    beta_min_cycles: point.beta_cycles,
                    beta_max_cycles: point.beta_cycles,
                    wave_number_min_radians: point.wave_number_radians,
                    wave_number_max_radians: point.wave_number_radians,
                    mean_residual_abs: 0.0,
                    max_residual_abs: 0.0,
                    mean_bracket_width_beta_cycles: 0.0,
                    max_bracket_width_beta_cycles: 0.0,
                    mean_period_gap_ms: 0.0,
                    max_period_gap_ms: 0.0,
                    continuity_score: 0.0,
                    fit: empty_rule_floquet_curve_fit(),
                    source_comparison: RuleFloquetBoundarySourceComparison::missing(),
                    points: branch_points,
                });
            }
        }
    }

    for curve in &mut curves {
        curve.points.sort_by(|a, b| {
            a.period_ms
                .total_cmp(&b.period_ms)
                .then_with(|| a.beta_cycles.total_cmp(&b.beta_cycles))
        });
        curve.point_count = curve.points.len();
        if let Some(first) = curve.points.first() {
            curve.period_min_ms = first.period_ms;
            curve.period_max_ms = first.period_ms;
            curve.beta_min_cycles = first.beta_cycles;
            curve.beta_max_cycles = first.beta_cycles;
            curve.wave_number_min_radians = first.wave_number_radians;
            curve.wave_number_max_radians = first.wave_number_radians;
        }
        for point in &curve.points {
            curve.period_min_ms = curve.period_min_ms.min(point.period_ms);
            curve.period_max_ms = curve.period_max_ms.max(point.period_ms);
            curve.beta_min_cycles = curve.beta_min_cycles.min(point.beta_cycles);
            curve.beta_max_cycles = curve.beta_max_cycles.max(point.beta_cycles);
            curve.wave_number_min_radians =
                curve.wave_number_min_radians.min(point.wave_number_radians);
            curve.wave_number_max_radians =
                curve.wave_number_max_radians.max(point.wave_number_radians);
        }
        update_rule_floquet_curve_quality(curve);
        curve.fit = fit_rule_floquet_boundary_curve(&curve.points);
    }
    curves
}

fn split_rule_floquet_boundary_branches(
    mut points: Vec<RuleFloquetBoundaryCurvePoint>,
    periods: &[f64],
) -> Vec<Vec<RuleFloquetBoundaryCurvePoint>> {
    points.sort_by(|a, b| {
        a.period_ms
            .total_cmp(&b.period_ms)
            .then_with(|| a.beta_cycles.total_cmp(&b.beta_cycles))
    });
    let mut branches: Vec<Vec<RuleFloquetBoundaryCurvePoint>> = Vec::new();
    let mut index = 0usize;
    while index < points.len() {
        let period = points[index].period_ms;
        let start = index;
        while index < points.len() && (points[index].period_ms - period).abs() < 1.0e-9 {
            index += 1;
        }
        // A missing root ends a track. Predict with the previous secant, then
        // assign closest pairs first, using each track and root at most once.
        let previous = periods.iter().rev().find(|t| **t < period - 1e-9);
        let roots = &points[start..index];
        let mut costs = Vec::new();
        for (i, branch) in branches.iter().enumerate() {
            let last = branch.last().unwrap();
            if previous.is_none_or(|t| (last.period_ms - t).abs() > 1e-9) {
                continue;
            }
            let mut prediction = last.beta_cycles;
            if branch.len() >= 2 {
                let prev = &branch[branch.len() - 2];
                let ratio = (period - last.period_ms) / (last.period_ms - prev.period_ms);
                prediction += ratio.min(2.) * (last.beta_cycles - prev.beta_cycles);
            }
            for (j, p) in roots.iter().enumerate() {
                costs.push(((prediction - p.beta_cycles).abs(), i, j));
            }
        }
        costs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut matched = vec![false; roots.len()];
        for (_, i, j) in costs {
            if !matched[j] && branches[i].last().unwrap().period_ms < period - 1e-9 {
                matched[j] = true;
                branches[i].push(roots[j]);
            }
        }
        for (j, root) in roots.iter().enumerate() {
            if !matched[j] {
                branches.push(vec![*root]);
            }
        }
    }
    branches.sort_by(|a, b| {
        let a_first = a.first().map(|point| point.beta_cycles).unwrap_or(0.0);
        let b_first = b.first().map(|point| point.beta_cycles).unwrap_or(0.0);
        a_first.total_cmp(&b_first)
    });
    branches
}

pub(crate) fn empty_rule_floquet_curve_fit() -> RuleFloquetBoundaryCurveFit {
    RuleFloquetBoundaryCurveFit {
        model: "polynomial_period_to_wave_number",
        degree: 0,
        x_axis: "forcing_period_ms",
        y_axis: "wave_number_radians",
        x_origin_ms: 0.0,
        x_scale_ms: 1.0,
        coefficients: vec![0.0],
        rms_residual: 0.0,
        max_abs_residual: 0.0,
    }
}

fn fit_rule_floquet_boundary_curve(
    points: &[RuleFloquetBoundaryCurvePoint],
) -> RuleFloquetBoundaryCurveFit {
    if points.is_empty() {
        return empty_rule_floquet_curve_fit();
    }

    let x_origin_ms = points.iter().map(|point| point.period_ms).sum::<f64>() / points.len() as f64;
    let x_scale_ms = points
        .iter()
        .map(|point| (point.period_ms - x_origin_ms).abs())
        .fold(0.0, f64::max)
        .max(1.0);
    let requested_degree = if points.len() >= 3 {
        2usize
    } else if points.len() >= 2 {
        1usize
    } else {
        0usize
    };

    let coefficients = polynomial_fit_normalized(
        points
            .iter()
            .map(|point| {
                (
                    (point.period_ms - x_origin_ms) / x_scale_ms,
                    point.wave_number_radians,
                )
            })
            .collect::<Vec<_>>()
            .as_slice(),
        requested_degree,
    )
    .unwrap_or_else(|| {
        vec![
            points
                .iter()
                .map(|point| point.wave_number_radians)
                .sum::<f64>()
                / points.len() as f64,
        ]
    });
    let degree = coefficients.len().saturating_sub(1);
    let residuals = points
        .iter()
        .map(|point| {
            let x = (point.period_ms - x_origin_ms) / x_scale_ms;
            polynomial_value(&coefficients, x) - point.wave_number_radians
        })
        .collect::<Vec<_>>();
    let rms_residual = (residuals
        .iter()
        .map(|residual| residual * residual)
        .sum::<f64>()
        / residuals.len().max(1) as f64)
        .sqrt();
    let max_abs_residual = residuals
        .iter()
        .map(|residual| residual.abs())
        .fold(0.0, f64::max);

    RuleFloquetBoundaryCurveFit {
        model: "polynomial_period_to_wave_number",
        degree,
        x_axis: "forcing_period_ms",
        y_axis: "wave_number_radians",
        x_origin_ms,
        x_scale_ms,
        coefficients,
        rms_residual,
        max_abs_residual,
    }
}

fn polynomial_fit_normalized(points: &[(f64, f64)], degree: usize) -> Option<Vec<f64>> {
    let terms = degree + 1;
    if points.len() < terms {
        return None;
    }
    let mut matrix = vec![vec![0.0; terms]; terms];
    let mut rhs = vec![0.0; terms];
    for (x, y) in points {
        let mut powers = vec![1.0; terms * 2];
        for i in 1..powers.len() {
            powers[i] = powers[i - 1] * x;
        }
        for row in 0..terms {
            rhs[row] += y * powers[row];
            for col in 0..terms {
                matrix[row][col] += powers[row + col];
            }
        }
    }
    solve_linear_system(matrix, rhs)
}

fn solve_linear_system(mut matrix: Vec<Vec<f64>>, mut rhs: Vec<f64>) -> Option<Vec<f64>> {
    let n = rhs.len();
    for col in 0..n {
        let pivot =
            (col..n).max_by(|a, b| matrix[*a][col].abs().total_cmp(&matrix[*b][col].abs()))?;
        if matrix[pivot][col].abs() < 1.0e-12 {
            return None;
        }
        matrix.swap(col, pivot);
        rhs.swap(col, pivot);
        let pivot_value = matrix[col][col];
        for value in matrix[col].iter_mut().take(n).skip(col) {
            *value /= pivot_value;
        }
        rhs[col] /= pivot_value;
        let pivot_row = matrix[col].clone();
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = matrix[row][col];
            for (cell, pivot_cell) in matrix[row]
                .iter_mut()
                .zip(pivot_row.iter())
                .take(n)
                .skip(col)
            {
                *cell -= factor * *pivot_cell;
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    Some(rhs)
}

fn polynomial_value(coefficients: &[f64], x: f64) -> f64 {
    coefficients
        .iter()
        .rev()
        .fold(0.0, |acc, coefficient| acc * x + coefficient)
}

fn update_rule_floquet_curve_quality(curve: &mut RuleFloquetBoundaryCurve) {
    let point_count = curve.points.len();
    if point_count == 0 {
        return;
    }

    curve.mean_residual_abs = curve
        .points
        .iter()
        .map(|point| point.residual_abs)
        .sum::<f64>()
        / point_count as f64;
    curve.max_residual_abs = curve
        .points
        .iter()
        .map(|point| point.residual_abs)
        .fold(0.0, f64::max);
    curve.mean_bracket_width_beta_cycles = curve
        .points
        .iter()
        .map(|point| point.bracket_width_beta_cycles)
        .sum::<f64>()
        / point_count as f64;
    curve.max_bracket_width_beta_cycles = curve
        .points
        .iter()
        .map(|point| point.bracket_width_beta_cycles)
        .fold(0.0, f64::max);

    let gaps = curve
        .points
        .windows(2)
        .map(|pair| (pair[1].period_ms - pair[0].period_ms).abs())
        .collect::<Vec<_>>();
    if gaps.is_empty() {
        curve.mean_period_gap_ms = 0.0;
        curve.max_period_gap_ms = 0.0;
        curve.continuity_score = 0.0;
        return;
    }

    curve.mean_period_gap_ms = gaps.iter().sum::<f64>() / gaps.len() as f64;
    curve.max_period_gap_ms = gaps.iter().copied().fold(0.0, f64::max);
    let span = (curve.period_max_ms - curve.period_min_ms).abs();
    curve.continuity_score = if span <= 1.0e-9 {
        1.0
    } else {
        (1.0 - (curve.max_period_gap_ms / span).clamp(0.0, 1.0)).clamp(0.0, 1.0)
    };
}

fn rule_floquet_nearest_boundary_candidates(
    points: &[RuleFloquetGridPoint],
    limit_per_kind: usize,
) -> Vec<RuleFloquetBoundaryCandidate> {
    const KINDS: [&str; 3] = [
        "minus_period_doubling",
        "plus_one_to_one",
        "unstable_complex",
    ];
    let mut candidates = Vec::new();
    for kind in KINDS {
        let mut scored = Vec::new();
        for point in points.iter().filter(|p| p.orbit.closed) {
            for mode in &point.modes {
                if kind == "unstable_complex" && mode.multiplier_1_imag == 0. {
                    continue;
                }
                let margin = floquet_mode_margin(mode, kind);
                if !margin.is_finite() {
                    continue;
                }
                scored.push((
                    margin.abs(),
                    RuleFloquetBoundaryCandidate {
                        kind,
                        evidence: "nearest_margin",
                        beta_cycles: mode.beta_cycles,
                        axis: "nearest",
                        period_ms: point.period_ms,
                        amplitude: point.amplitude,
                        stim_i_fraction: point.stim_i_fraction,
                        from_period_ms: point.period_ms,
                        from_amplitude: point.amplitude,
                        from_beta_cycles: mode.beta_cycles,
                        to_period_ms: point.period_ms,
                        to_amplitude: point.amplitude,
                        to_beta_cycles: mode.beta_cycles,
                        margin_from: margin,
                        margin_to: margin,
                        confidence: (1.0 - margin.abs().min(1.0)).max(0.0),
                    },
                ));
            }
        }
        scored.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| b.1.confidence.total_cmp(&a.1.confidence))
                .then_with(|| a.1.period_ms.total_cmp(&b.1.period_ms))
                .then_with(|| a.1.amplitude.total_cmp(&b.1.amplitude))
        });
        candidates.extend(
            scored
                .into_iter()
                .take(limit_per_kind)
                .map(|(_, candidate)| candidate),
        );
    }
    candidates
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source_params(period: f64) -> FrameParams {
        let mut raw = HashMap::new();
        apply_rule_parameter_set(&mut raw, "rule_fig8_source_like");
        FrameParams {
            n: 32,
            rule_stim_period_ms: period,
            rule_stim_amplitude: 0.6,
            rule_stim_i_fraction: 0.,
            preview_step: 0.1,
            ..coerce_params(&raw)
        }
    }

    #[test]
    fn complex_crossing_requires_nonreal_multipliers() {
        let (p, _, steps) = rule_floquet_orbit_steps(source_params(36.2));
        if let Some(point) =
            refine_rule_floquet_beta_boundary(p, &steps, "unstable_complex", 0., 2.4, 1e-8, 40)
        {
            let mode = rule_floquet_mode(p, &steps, point.beta_cycles);
            assert_ne!(mode.multiplier_1_imag, 0.);
        }
    }

    #[test]
    fn short_period_orbit_closes() {
        for period in [20., 24.2, 29., 36.2, 60., 110.] {
            let (p, _, steps) = rule_floquet_orbit_steps(source_params(period));
            let mut end = (steps[0].ue, steps[0].ui);
            let mut time = 14. * period;
            for step in &steps {
                end = super::super::dynamics::rule_homogeneous_step(p, end.0, end.1, time, step.dt);
                time += step.dt;
            }
            assert!(
                (end.0 - steps[0].ue).abs().max((end.1 - steps[0].ui).abs()) < 1e-9,
                "{period} ms"
            );
        }
    }

    #[test]
    fn root_handles_endpoints_and_nonfinite_interior() {
        assert_eq!(
            refine_scalar_sign_change(0., 1., 1e-8, 24, |x| x - 1.)
                .unwrap()
                .0,
            1.
        );
        assert!(refine_scalar_sign_change(-1., 1., 1e-8, 24, |x| 1. / x).is_none());
    }

    #[test]
    fn tracker_never_bridges_a_missing_period() {
        let point = |period_ms: f64, beta_cycles: f64| RuleFloquetBoundaryCurvePoint {
            period_ms,
            beta_cycles,
            kind: "plus_one_to_one",
            axis: "beta",
            branch_label: "+1",
            branch_periodicity: "T",
            amplitude: 0.6,
            stim_i_fraction: 0.,
            stimulus_frequency_hz: 1000. / period_ms,
            wave_number_radians: 1.,
            bracket_low_beta_cycles: 0.,
            bracket_high_beta_cycles: 3.,
            bracket_width_beta_cycles: 3.,
            margin: 0.,
            condition_value: 0.,
            iterations: 1,
            residual_abs: 0.,
        };
        let curves = split_rule_floquet_boundary_branches(
            vec![
                point(20., 1.),
                point(20., 2.),
                point(30., 1.4),
                point(30., 1.6),
                point(40., 1.2),
                point(40., 1.8),
                point(60., 1.),
            ],
            &[20., 30., 40., 50., 60.],
        );
        assert_eq!(curves.len(), 3);
        assert_eq!(
            curves
                .iter()
                .find(|c| c[0].period_ms == 20. && c[0].beta_cycles == 1.)
                .unwrap()[2]
                .beta_cycles,
            1.8
        );
    }
}
