//! Simar & Wilson (1998, Management Science) smoothed homogeneous bootstrap for
//! DEA bias correction, variance estimation, and reflected percentile confidence intervals.

use std::f64::consts::PI;

use crate::data::DeaDataset;
use crate::dea::{
    resolve_num_threads, solve_stage1_scores_and_bases_with_self_basis, BootstrapDeaWorkspace,
    HullDeaWorkspace, Orientation, ReturnsToScale,
};
use crate::error::{BankdeaError, Result};
use crate::linalg::{
    kahan_sum, quantile_type7, quantile_type7_presorted, scale_copy_fast4, std_normal_pdf,
    WelfordAccumulator,
};
use crate::rng::Xoshiro256PlusPlus;
use crate::simplex::SimplexConfig;

/// Smoothing bandwidth selection rule for the reflected Gaussian kernel density estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BandwidthMethod {
    /// Silverman (1986) robust rule (`bw.nrd0`): $0.9 \min(\hat{\sigma}, \text{IQR}/1.34) N^{-1/5}$.
    Silverman,
    /// Silverman robust rule applied to the $2N$ boundary-reflected efficiency vector
    /// $\{\hat{s}_j, 2 - \hat{s}_j\}$ (Simar & Wilson 1998, §4).
    SilvermanReflected,
    /// Normal reference rule: $(4 / (3 N))^{1/5} \hat{\sigma}$.
    NormalReference,
    /// Sheather & Jones (1991, JRSS-B) direct plug-in bandwidth on the reflected density.
    SheatherJones,
    /// Explicit user-supplied positive bandwidth $h > 0$ (useful for cross-package parity).
    Fixed(f64),
}

/// Configuration for [`simar_wilson_1998_bootstrap`].
#[derive(Debug, Clone)]
pub struct BootstrapConfig {
    /// Radial DEA orientation.
    pub orientation: Orientation,
    /// Returns-to-scale technology assumption.
    pub rts: ReturnsToScale,
    /// Number of bootstrap replications $B$ (default `1_000`; must be $\ge 2$).
    pub replications: usize,
    /// Two-sided significance level $\alpha \in (0, 1)$ for $(1 - \alpha)$ CIs (default `0.05`).
    pub alpha: f64,
    /// Kernel smoothing bandwidth selection method.
    pub bandwidth: BandwidthMethod,
    /// Deterministic master seed for thread-count-invariant RNG streams.
    pub seed: u64,
    /// Worker thread count (`0` = automatic via `std::thread::available_parallelism`).
    pub num_threads: usize,
    /// Underlying Revised Simplex LP solver configuration.
    pub simplex: SimplexConfig,
}

impl Default for BootstrapConfig {
    fn default() -> Self {
        Self {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Vrs,
            replications: 1_000,
            alpha: 0.05,
            bandwidth: BandwidthMethod::SilvermanReflected,
            seed: 2026_0101,
            num_threads: 0,
            simplex: SimplexConfig::default(),
        }
    }
}

/// Simar & Wilson (1998) bootstrap summary for a single DMU.
#[derive(Debug, Clone)]
pub struct BootstrapDmuResult {
    /// Zero-based DMU index.
    pub dmu_index: usize,
    /// DMU identifier.
    pub dmu_id: String,
    /// Original Farrell DEA efficiency score $\hat{s}_i$.
    pub original_score: f64,
    /// Estimated finite-sample bias $\widehat{\operatorname{bias}}_B(\hat{s}_i) = \bar{\hat{s}}_i^* - \hat{s}_i$.
    pub bias: f64,
    /// Bias-corrected Farrell efficiency score $\hat{\hat{s}}_i = 2\hat{s}_i - \bar{\hat{s}}_i^*$.
    pub bias_corrected_score: f64,
    /// Bootstrap sample variance $\hat{\sigma}_i^{*2}$ with $B_i - 1$ degrees of freedom.
    pub bootstrap_variance: f64,
    /// Bootstrap standard error $\hat{\sigma}_i^*$.
    pub bootstrap_std_err: f64,
    /// Lower bound of the reflected $(1 - \alpha)$ percentile confidence interval.
    pub ci_lower: f64,
    /// Upper bound of the reflected $(1 - \alpha)$ percentile confidence interval.
    pub ci_upper: f64,
    /// Simar & Wilson (1998, §4.2) MSE superiority flag: $\hat{\sigma}_i^{*2} < \frac{1}{3} \widehat{\operatorname{bias}}_i^2$.
    pub bias_correction_recommended: bool,
    /// Number of valid finite bootstrap replications $B_i \le B$ used for this DMU.
    pub valid_replications: usize,
}

/// Full output of the Simar & Wilson (1998) smoothed homogeneous bootstrap.
#[derive(Debug, Clone)]
pub struct BootstrapResult {
    /// Orientation used.
    pub orientation: Orientation,
    /// Returns-to-scale assumption used.
    pub rts: ReturnsToScale,
    /// Actual smoothing bandwidth $h$ applied.
    pub bandwidth_used: f64,
    /// Requested number of bootstrap replications $B$.
    pub replications: usize,
    /// Significance level $\alpha$ used for confidence intervals.
    pub alpha: f64,
    /// Master RNG seed used.
    pub seed: u64,
    /// Per-DMU bootstrap bias-corrected estimates and confidence intervals.
    pub dmus: Vec<BootstrapDmuResult>,
    /// Mean original Farrell score across DMUs.
    pub mean_original_score: f64,
    /// Mean bias-corrected Farrell score across DMUs.
    pub mean_bias_corrected_score: f64,
    /// Mean estimated bias across DMUs.
    pub mean_bias: f64,
}

fn sample_std_dev(values: &[f64]) -> f64 {
    let mut acc = WelfordAccumulator::new();
    for &v in values {
        acc.push(v);
    }
    acc.sample_variance().unwrap_or(0.0).sqrt()
}

fn interquartile_range(values: &[f64]) -> Result<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let q75 = quantile_type7_presorted(&sorted, 0.75)?;
    let q25 = quantile_type7_presorted(&sorted, 0.25)?;
    Ok((q75 - q25).max(0.0))
}

fn silverman_rule(values: &[f64]) -> Result<f64> {
    let n = values.len();
    let sd = sample_std_dev(values);
    let iqr = interquartile_range(values)?;
    let iqr_scaled = iqr / 1.34;
    let scale = if iqr_scaled > 0.0 {
        sd.min(iqr_scaled)
    } else {
        sd
    };
    Ok(0.9 * scale * (n as f64).powf(-0.2))
}

/// Evaluates binned Gaussian kernel derivative sums $\hat{S}_D(\alpha)$ (order 4) or
/// $\hat{T}_D(\alpha)$ (order 6) on a sample of size $M$ for Sheather–Jones (1991).
fn sj_kernel_deriv_sum(grid_x: &[f64], weights: &[f64], m_total: f64, bw: f64, order: u8) -> f64 {
    let inv_bw = 1.0 / bw;
    let g = grid_x.len();
    let mut total = 0.0_f64;

    // Diagonal terms (u = 0): phi^(4)(0) = 3 * phi(0), -phi^(6)(0) = 15 * phi(0).
    let phi0 = std_normal_pdf(0.0);
    let diag_val = if order == 4 { 3.0 * phi0 } else { 15.0 * phi0 };
    for &w in weights {
        if w > 0.0 {
            total += w * w * diag_val;
        }
    }

    // Off-diagonal symmetric pairs (i < j), doubled.
    for i in 0..g {
        let wi = weights[i];
        if wi == 0.0 {
            continue;
        }
        let xi = grid_x[i];
        for j in (i + 1)..g {
            let wj = weights[j];
            if wj == 0.0 {
                continue;
            }
            let u = (grid_x[j] - xi) * inv_bw;
            if u > 8.5 {
                break;
            }
            let u2 = u * u;
            let phi_u = std_normal_pdf(u);
            let k_val = if order == 4 {
                (u2 * u2 - 6.0 * u2 + 3.0) * phi_u
            } else {
                -((u2 * u2 * u2 - 15.0 * u2 * u2 + 45.0 * u2 - 15.0) * phi_u)
            };
            total += 2.0 * wi * wj * k_val;
        }
    }

    let denom = if order == 4 {
        m_total * m_total * bw.powi(5)
    } else {
        m_total * m_total * bw.powi(7)
    };
    total / denom
}

fn sheather_jones_reflected(reflected: &[f64]) -> Result<f64> {
    let fallback = silverman_rule(reflected)?;
    if fallback <= 1e-15 {
        return Ok(fallback);
    }
    let m = reflected.len() as f64;
    let iqr = interquartile_range(reflected)?;
    if iqr <= 1e-15 {
        return Ok(fallback);
    }

    // Linear binning onto up to 400 equally spaced grid points (matching R stats::bw.SJ).
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    for &v in reflected {
        if v < min_x {
            min_x = v;
        }
        if v > max_x {
            max_x = v;
        }
    }
    let span = max_x - min_x;
    if span <= 1e-15 {
        return Ok(fallback);
    }

    let n_bins: usize = 400;
    let dx = span / ((n_bins - 1) as f64);
    let grid_x: Vec<f64> = (0..n_bins).map(|i| min_x + (i as f64) * dx).collect();
    let mut weights = vec![0.0_f64; n_bins];
    for &v in reflected {
        let pos = ((v - min_x) / dx).clamp(0.0, (n_bins - 1) as f64);
        let lo = (pos.floor() as usize).min(n_bins - 1);
        let frac = pos - (lo as f64);
        if lo + 1 < n_bins {
            weights[lo] += 1.0 - frac;
            weights[lo + 1] += frac;
        } else {
            weights[lo] += 1.0;
        }
    }

    let a_pilot = 0.920 * iqr * m.powf(-1.0 / 7.0);
    let b_pilot = 0.912 * iqr * m.powf(-1.0 / 9.0);
    let sd_a = sj_kernel_deriv_sum(&grid_x, &weights, m, a_pilot, 4);
    let td_b = sj_kernel_deriv_sum(&grid_x, &weights, m, b_pilot, 6);
    if !sd_a.is_finite() || !td_b.is_finite() || sd_a <= 0.0 || td_b <= 0.0 {
        return Ok(fallback);
    }

    let c_alpha = 1.357 * (sd_a / td_b).powf(1.0 / 7.0);
    // R(K) = 1 / (2 sqrt(pi)), mu_2(K) = 1 for standard Gaussian kernel.
    let rk = 1.0 / (2.0 * PI.sqrt());

    let sj_residual = |h: f64| -> Option<f64> {
        let alpha_h = c_alpha * h.powf(5.0 / 7.0);
        let s_val = sj_kernel_deriv_sum(&grid_x, &weights, m, alpha_h, 4);
        if !s_val.is_finite() || s_val <= 0.0 {
            return None;
        }
        let lhs = (rk / (m * s_val)).powf(0.2);
        Some(lhs - h)
    };

    let mut lo = 0.1 * fallback;
    let mut hi = 5.0 * fallback;
    let mut f_lo = match sj_residual(lo) {
        Some(v) => v,
        None => return Ok(fallback),
    };
    let mut f_hi = match sj_residual(hi) {
        Some(v) => v,
        None => return Ok(fallback),
    };

    // Expand bracket if necessary.
    for _ in 0..10 {
        if f_lo * f_hi <= 0.0 {
            break;
        }
        if f_lo < 0.0 {
            lo *= 0.5;
            if let Some(v) = sj_residual(lo) {
                f_lo = v;
            } else {
                break;
            }
        } else {
            hi *= 2.0;
            if let Some(v) = sj_residual(hi) {
                f_hi = v;
            } else {
                break;
            }
        }
    }

    if f_lo * f_hi > 0.0 {
        return Ok(fallback);
    }

    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if (hi - lo) <= 1e-11 * (1.0 + mid) {
            return Ok(mid);
        }
        let Some(f_mid) = sj_residual(mid) else {
            return Ok(fallback);
        };
        if f_mid == 0.0 {
            return Ok(mid);
        }
        if f_lo * f_mid <= 0.0 {
            hi = mid;
        } else {
            lo = mid;
            f_lo = f_mid;
        }
    }

    Ok(0.5 * (lo + hi))
}

/// Computes the smoothing bandwidth $h > 0$ from efficiency scores according to `method`.
pub fn select_bandwidth(scores: &[f64], method: BandwidthMethod) -> Result<f64> {
    if scores.len() < 2 {
        return Err(BankdeaError::InsufficientObservations {
            required: 2,
            actual: scores.len(),
            context: "bootstrap::select_bandwidth",
        });
    }
    for &s in scores {
        if !s.is_finite() {
            return Err(BankdeaError::NonFiniteValue {
                context: "bootstrap::select_bandwidth",
            });
        }
    }

    match method {
        BandwidthMethod::Fixed(h) => {
            if !h.is_finite() || h <= 0.0 {
                return Err(BankdeaError::InvalidConfig(format!(
                    "fixed bandwidth must be finite and strictly positive, got {h}"
                )));
            }
            Ok(h)
        }
        BandwidthMethod::Silverman => silverman_rule(scores),
        BandwidthMethod::SilvermanReflected => {
            let mut reflected = Vec::with_capacity(scores.len() * 2);
            reflected.extend_from_slice(scores);
            for &s in scores {
                reflected.push(2.0 - s);
            }
            silverman_rule(&reflected)
        }
        BandwidthMethod::NormalReference => {
            let sd = sample_std_dev(scores);
            Ok((4.0 / (3.0 * (scores.len() as f64))).powf(0.2) * sd)
        }
        BandwidthMethod::SheatherJones => {
            let mut reflected = Vec::with_capacity(scores.len() * 2);
            reflected.extend_from_slice(scores);
            for &s in scores {
                reflected.push(2.0 - s);
            }
            sheather_jones_reflected(&reflected)
        }
    }
}

/// Runs the Simar & Wilson (1998) smoothed homogeneous bootstrap in parallel using
/// `std::thread::scope` with thread-count-invariant deterministic seeding.
pub fn simar_wilson_1998_bootstrap(
    dataset: &DeaDataset,
    config: &BootstrapConfig,
) -> Result<BootstrapResult> {
    if config.replications < 2 {
        return Err(BankdeaError::InvalidConfig(format!(
            "bootstrap replications must be at least 2, got {}",
            config.replications
        )));
    }
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(BankdeaError::InvalidConfig(format!(
            "bootstrap alpha must lie in (0, 1), got {}",
            config.alpha
        )));
    }

    let n = dataset.n_dmus();
    let m = dataset.n_inputs();
    let s = dataset.n_outputs();
    let b_reps = config.replications;
    let threads = resolve_num_threads(config.num_threads).min(b_reps).max(1);

    // 1. Original Stage 1 radial Farrell DEA scores & optimal bases for warm-starting replications.
    let (orig_opt, orig_bases, _basis_p) = solve_stage1_scores_and_bases_with_self_basis(
        dataset,
        dataset,
        config.orientation,
        config.rts,
        &config.simplex,
        threads,
        true,
    )?;
    let mut orig_scores = Vec::with_capacity(n);
    for (i, opt) in orig_opt.into_iter().enumerate() {
        let val = opt.ok_or_else(|| BankdeaError::LpInfeasible {
            context: format!("SW98 original Stage 1 DEA DMU {i}"),
        })?;
        orig_scores.push(val);
    }

    // 2. Smoothing bandwidth and population variance of original scores.
    let h = select_bandwidth(&orig_scores, config.bandwidth)?;
    let mut pop_acc = WelfordAccumulator::new();
    for &sc in &orig_scores {
        pop_acc.push(sc);
    }
    let pop_var = pop_acc.population_variance().unwrap_or(0.0);
    let rescale_denom = if pop_var > 1e-24 && h > 0.0 {
        (1.0 + (h * h) / pop_var).sqrt()
    } else {
        1.0
    };

    // 3. Parallel bootstrap replications with thread-count-invariant per-replication RNG
    //    and exact Dulá (2011) Frontier-Hull DEA workspaces (zero heap allocs per rep).
    let frontier_seed: Vec<usize> = (0..n)
        .filter(|&i| (orig_scores[i] - 1.0).abs() <= 1e-6)
        .collect();
    let chunk_size = b_reps.div_ceil(threads);
    let mut all_scores = vec![f64::NAN; b_reps * n];
    let x_orig = dataset.inputs_slice();
    let y_orig = dataset.outputs_slice();
    let use_hull = n >= 48 && (m + s + usize::from(config.rts != ReturnsToScale::Crs)) <= 32;
    let k_init = if n >= 128 { 64 } else { 0 };

    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(threads);
        for (tid, out_chunk) in all_scores.chunks_mut(chunk_size * n).enumerate() {
            let start = tid * chunk_size;
            let orig_ref = &orig_scores;
            let orig_bases_ref = &orig_bases;
            let seed_ref = &frontier_seed;

            handles.push(scope.spawn(move || -> Result<()> {
                let mut beta_star = vec![0.0_f64; n];
                let mut s_star = vec![0.0_f64; n];
                let mut ratios = vec![0.0_f64; n];
                let mut rank_idx: Vec<usize> = (0..n).collect();
                let mut priority_seed = Vec::with_capacity(256);
                let mut pseudo_buf = match config.orientation {
                    Orientation::Input => vec![0.0_f64; x_orig.len()],
                    Orientation::Output => vec![0.0_f64; y_orig.len()],
                };
                let mut hull_ws = if use_hull {
                    Some(HullDeaWorkspace::new(
                        n,
                        m,
                        s,
                        config.orientation,
                        config.rts,
                        &config.simplex,
                        seed_ref,
                    )?)
                } else {
                    None
                };
                let mut dea_ws = if !use_hull {
                    Some(BootstrapDeaWorkspace::new(
                        n,
                        m,
                        s,
                        config.orientation,
                        config.rts,
                        &config.simplex,
                        seed_ref,
                    )?)
                } else {
                    None
                };
                let q_slack_start = n + 1;
                let q_total_s1 = n
                    + 1
                    + m
                    + s
                    + usize::from(matches!(
                        config.rts,
                        ReturnsToScale::Nirs | ReturnsToScale::Ndrs
                    ));

                for (offset, rep_out) in out_chunk.chunks_exact_mut(n).enumerate() {
                    let b = start + offset;
                    let mut rng =
                        Xoshiro256PlusPlus::for_replication(config.seed, 0x5357_3139_3938, b);

                    // Draw beta_star uniformly with replacement from orig_scores.
                    for slot_val in beta_star.iter_mut().take(n) {
                        let idx = rng.next_usize_below(n)?;
                        *slot_val = orig_ref[idx];
                    }
                    let beta_bar = kahan_sum(&beta_star) / (n as f64);

                    // Smooth, reflect across boundary 1, and variance-rescale (SW98 Eq. 4.10).
                    if pop_var <= 1e-24 || h <= 0.0 {
                        s_star.copy_from_slice(&beta_star);
                    } else {
                        for j in 0..n {
                            let mut accepted = beta_star[j];
                            for _ in 0..1000 {
                                let eps = rng.next_standard_normal();
                                let raw = beta_star[j] + h * eps;
                                let tilde = match config.orientation {
                                    Orientation::Input => {
                                        if raw <= 1.0 {
                                            raw
                                        } else {
                                            2.0 - raw
                                        }
                                    }
                                    Orientation::Output => {
                                        if raw >= 1.0 {
                                            raw
                                        } else {
                                            2.0 - raw
                                        }
                                    }
                                };
                                let candidate = beta_bar + (tilde - beta_bar) / rescale_denom;
                                match config.orientation {
                                    Orientation::Input => {
                                        if candidate > 1e-8 && candidate <= 1.0 + 1e-12 {
                                            accepted = candidate.min(1.0);
                                            break;
                                        }
                                    }
                                    Orientation::Output => {
                                        if candidate >= 1.0 - 1e-12 && candidate.is_finite() {
                                            accepted = candidate.max(1.0);
                                            break;
                                        }
                                    }
                                }
                            }
                            s_star[j] = accepted;
                        }
                    }

                    // Update pseudo-frontier (X_b*, Y_b*) and exact radial ratios in-place.
                    if let Some(ref mut hws) = hull_ws {
                        for j in 0..n {
                            let ratio = orig_ref[j] / s_star[j];
                            ratios[j] = ratio;
                            match config.orientation {
                                Orientation::Input => {
                                    let off = j * m;
                                    scale_copy_fast4(
                                        ratio,
                                        &x_orig[off..off + m],
                                        &mut pseudo_buf[off..off + m],
                                    );
                                }
                                Orientation::Output => {
                                    let off = j * s;
                                    scale_copy_fast4(
                                        ratio,
                                        &y_orig[off..off + s],
                                        &mut pseudo_buf[off..off + s],
                                    );
                                }
                            }
                        }
                        rank_idx.sort_unstable_by(|&a, &b_idx| match config.orientation {
                            Orientation::Input => s_star[b_idx].total_cmp(&s_star[a]),
                            Orientation::Output => s_star[a].total_cmp(&s_star[b_idx]),
                        });
                        match config.orientation {
                            Orientation::Input => {
                                hws.evaluate_self_scaled_into(
                                    x_orig,
                                    y_orig,
                                    &pseudo_buf,
                                    y_orig,
                                    true,
                                    false,
                                    Some(&ratios),
                                    &rank_idx,
                                    k_init,
                                    Some(orig_bases_ref.as_slice()),
                                    Some(seed_ref.as_slice()),
                                    rep_out,
                                )?;
                            }
                            Orientation::Output => {
                                hws.evaluate_self_scaled_into(
                                    x_orig,
                                    y_orig,
                                    x_orig,
                                    &pseudo_buf,
                                    false,
                                    true,
                                    Some(&ratios),
                                    &rank_idx,
                                    k_init,
                                    Some(orig_bases_ref.as_slice()),
                                    Some(seed_ref.as_slice()),
                                    rep_out,
                                )?;
                            }
                        }
                    } else if let Some(ref mut dws) = dea_ws {
                        let n_slacks = q_total_s1 - q_slack_start;
                        let k_front = 64usize.min(128usize.saturating_sub(n_slacks)).min(n);
                        priority_seed.clear();
                        if k_front > 0 && n > 32 {
                            let cmp = |&a: &usize, &b_idx: &usize| match config.orientation {
                                Orientation::Input => s_star[b_idx].total_cmp(&s_star[a]),
                                Orientation::Output => s_star[a].total_cmp(&s_star[b_idx]),
                            };
                            if k_front < n {
                                rank_idx.select_nth_unstable_by(k_front, cmp);
                            }
                            priority_seed.extend_from_slice(&rank_idx[..k_front]);
                        }
                        for slack_col in q_slack_start..q_total_s1 {
                            priority_seed.push(slack_col);
                        }
                        let prio_opt = if n > 32 {
                            Some(priority_seed.as_slice())
                        } else {
                            None
                        };

                        match config.orientation {
                            Orientation::Input => {
                                for j in 0..n {
                                    let ratio = orig_ref[j] / s_star[j];
                                    let off = j * m;
                                    scale_copy_fast4(
                                        ratio,
                                        &x_orig[off..off + m],
                                        &mut pseudo_buf[off..off + m],
                                    );
                                }
                                dws.evaluate_into_warm(
                                    x_orig,
                                    y_orig,
                                    &pseudo_buf,
                                    y_orig,
                                    true,
                                    false,
                                    Some(orig_bases_ref.as_slice()),
                                    prio_opt,
                                    rep_out,
                                )?;
                            }
                            Orientation::Output => {
                                for j in 0..n {
                                    let ratio = orig_ref[j] / s_star[j];
                                    let off = j * s;
                                    scale_copy_fast4(
                                        ratio,
                                        &y_orig[off..off + s],
                                        &mut pseudo_buf[off..off + s],
                                    );
                                }
                                dws.evaluate_into_warm(
                                    x_orig,
                                    y_orig,
                                    x_orig,
                                    &pseudo_buf,
                                    false,
                                    true,
                                    Some(orig_bases_ref.as_slice()),
                                    prio_opt,
                                    rep_out,
                                )?;
                            }
                        }
                    }
                }
                Ok(())
            }));
        }

        for h_join in handles {
            match h_join.join() {
                Ok(res) => res?,
                Err(_) => {
                    return Err(BankdeaError::NumericalFailure(
                        "worker thread panicked during SW98 bootstrap".to_string(),
                    ));
                }
            }
        }
        Ok(())
    })?;

    // 4. Aggregate per-DMU bias, bias-corrected scores, Welford variance, and reflected CIs.
    let p_lo = 0.5 * config.alpha;
    let p_hi = 1.0 - p_lo;
    let mut dmus = Vec::with_capacity(n);
    let mut bc_scores = Vec::with_capacity(n);
    let mut biases = Vec::with_capacity(n);
    let mut draws = Vec::with_capacity(b_reps);

    for i in 0..n {
        draws.clear();
        let mut acc = WelfordAccumulator::new();
        for b in 0..b_reps {
            let val = all_scores[b * n + i];
            if val.is_finite() {
                draws.push(val);
                acc.push(val);
            }
        }
        let valid_replications = draws.len();
        if valid_replications < 2 {
            return Err(BankdeaError::InsufficientObservations {
                required: 2,
                actual: valid_replications,
                context: "SW98 bootstrap valid replications per DMU",
            });
        }

        let orig = orig_scores[i];
        let mean_star = acc.mean().unwrap_or(orig);
        let bias = mean_star - orig;
        let bias_corrected_score = 2.0 * orig - mean_star;
        let bootstrap_variance = acc.sample_variance().unwrap_or(0.0);
        let bootstrap_std_err = bootstrap_variance.sqrt();
        let bias_correction_recommended = bootstrap_variance < (bias * bias) / 3.0;

        let q_lo = quantile_type7(&mut draws, p_lo)?;
        let q_hi = quantile_type7_presorted(&draws, p_hi)?;
        let ci_lower = 2.0 * orig - q_hi;
        let ci_upper = 2.0 * orig - q_lo;

        bc_scores.push(bias_corrected_score);
        biases.push(bias);
        dmus.push(BootstrapDmuResult {
            dmu_index: i,
            dmu_id: dataset.dmu_ids()[i].clone(),
            original_score: orig,
            bias,
            bias_corrected_score,
            bootstrap_variance,
            bootstrap_std_err,
            ci_lower,
            ci_upper,
            bias_correction_recommended,
            valid_replications,
        });
    }

    let mean_original_score = kahan_sum(&orig_scores) / (n as f64);
    let mean_bias_corrected_score = kahan_sum(&bc_scores) / (n as f64);
    let mean_bias = kahan_sum(&biases) / (n as f64);

    Ok(BootstrapResult {
        orientation: config.orientation,
        rts: config.rts,
        bandwidth_used: h,
        replications: b_reps,
        alpha: config.alpha,
        seed: config.seed,
        dmus,
        mean_original_score,
        mean_bias_corrected_score,
        mean_bias,
    })
}

/// Output of the Simar & Wilson (2002, *Journal of Productivity Analysis*) smoothed
/// homogeneous bootstrap test of Returns to Scale ($H_0: \text{CRS}$ or $\text{NIRS}$ vs $H_1: \text{VRS}$).
#[derive(Debug, Clone)]
pub struct SimarWilsonRtsTestResult {
    /// Null returns-to-scale hypothesis (`Crs` or `Nirs`).
    pub null_rts: ReturnsToScale,
    /// Orientation used.
    pub orientation: Orientation,
    /// Smoothing bandwidth $h$ computed under $H_0$.
    pub bandwidth_used: f64,
    /// Observed ratio-of-sums scale statistic $\hat{S}_1 \in (0, 1]$ (`1.0` under exact $H_0$; left-tailed rejection).
    pub stat_ratio_of_sums: f64,
    /// Bootstrap $\alpha$-quantile critical value for $\hat{S}_1$.
    pub critical_value_ratio_of_sums: f64,
    /// Bootstrap empirical left-tail $p$-value for $\hat{S}_1$.
    pub p_value_ratio_of_sums: f64,
    /// Observed mean-of-ratios scale statistic $\hat{S}_2 = \frac{1}{N} \sum \text{SE}_i \in (0, 1]$.
    pub stat_mean_of_ratios: f64,
    /// Bootstrap $\alpha$-quantile critical value for $\hat{S}_2$.
    pub critical_value_mean_of_ratios: f64,
    /// Bootstrap empirical left-tail $p$-value for $\hat{S}_2$.
    pub p_value_mean_of_ratios: f64,
    /// Valid bootstrap replications completed.
    pub valid_replications: usize,
    /// Significance level $\alpha$.
    pub alpha: f64,
}

fn compute_sw02_stats(
    h0_scores: &[f64],
    vrs_scores: &[f64],
    orientation: Orientation,
) -> (f64, f64) {
    let n = h0_scores.len();
    let mut r_sum = 0.0_f64;
    let mut r_comp = 0.0_f64;
    match orientation {
        Orientation::Input => {
            // Farrell theta_H0 <= theta_VRS <= 1 => S1 = sum(theta_H0)/sum(theta_VRS) in (0, 1].
            let s1 = (kahan_sum(h0_scores) / kahan_sum(vrs_scores)).clamp(0.0, 1.0);
            for (&a, &b) in h0_scores.iter().zip(vrs_scores.iter()) {
                let r = (a / b).clamp(0.0, 1.0);
                let t = r_sum + r;
                if r_sum.abs() >= r.abs() {
                    r_comp += (r_sum - t) + r;
                } else {
                    r_comp += (r - t) + r_sum;
                }
                r_sum = t;
            }
            (s1, (r_sum + r_comp) / (n as f64))
        }
        Orientation::Output => {
            // Farrell phi_H0 >= phi_VRS >= 1 => Shephard D_O = 1/phi; S1 = sum(phi_VRS)/sum(phi_H0) in (0, 1].
            let s1 = (kahan_sum(vrs_scores) / kahan_sum(h0_scores)).clamp(0.0, 1.0);
            for (&a, &b) in h0_scores.iter().zip(vrs_scores.iter()) {
                let r = (b / a).clamp(0.0, 1.0);
                let t = r_sum + r;
                if r_sum.abs() >= r.abs() {
                    r_comp += (r_sum - t) + r;
                } else {
                    r_comp += (r - t) + r_sum;
                }
                r_sum = t;
            }
            (s1, (r_sum + r_comp) / (n as f64))
        }
    }
}

/// Executes the Simar & Wilson (2002) nonparametric smoothed homogeneous bootstrap test
/// of Returns to Scale ($H_0: \text{null\_rts} \in \{\text{CRS}, \text{NIRS}\}$ against $H_1: \text{VRS}$)
/// in parallel across `std::thread::scope`.
pub fn simar_wilson_2002_rts_test(
    dataset: &DeaDataset,
    null_rts: ReturnsToScale,
    config: &BootstrapConfig,
) -> Result<SimarWilsonRtsTestResult> {
    if !matches!(null_rts, ReturnsToScale::Crs | ReturnsToScale::Nirs) {
        return Err(BankdeaError::InvalidConfig(format!(
            "simar_wilson_2002_rts_test requires null_rts Crs or Nirs, got {null_rts:?}"
        )));
    }
    if config.replications < 2 {
        return Err(BankdeaError::InvalidConfig(format!(
            "bootstrap replications must be at least 2, got {}",
            config.replications
        )));
    }
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(BankdeaError::InvalidConfig(format!(
            "bootstrap alpha must lie in (0, 1), got {}",
            config.alpha
        )));
    }

    let n = dataset.n_dmus();
    let m = dataset.n_inputs();
    let s = dataset.n_outputs();
    let b_reps = config.replications;
    let threads = resolve_num_threads(config.num_threads).min(b_reps).max(1);

    let (h0_opt, h0_bases, _) = solve_stage1_scores_and_bases_with_self_basis(
        dataset,
        dataset,
        config.orientation,
        null_rts,
        &config.simplex,
        threads,
        true,
    )?;
    let (vrs_opt, vrs_bases, _) = solve_stage1_scores_and_bases_with_self_basis(
        dataset,
        dataset,
        config.orientation,
        ReturnsToScale::Vrs,
        &config.simplex,
        threads,
        true,
    )?;

    let mut h0_scores = Vec::with_capacity(n);
    let mut vrs_scores = Vec::with_capacity(n);
    for i in 0..n {
        h0_scores.push(h0_opt[i].ok_or_else(|| BankdeaError::LpInfeasible {
            context: format!("SW02 RTS test H0 DMU {i}"),
        })?);
        vrs_scores.push(vrs_opt[i].ok_or_else(|| BankdeaError::LpInfeasible {
            context: format!("SW02 RTS test VRS DMU {i}"),
        })?);
    }

    let (obs_s1, obs_s2) = compute_sw02_stats(&h0_scores, &vrs_scores, config.orientation);
    let h = select_bandwidth(&h0_scores, config.bandwidth)?;

    let mut pop_acc = WelfordAccumulator::new();
    for &sc in &h0_scores {
        pop_acc.push(sc);
    }
    let pop_var = pop_acc.population_variance().unwrap_or(0.0);
    let rescale_denom = if pop_var > 1e-24 && h > 0.0 {
        (1.0 + (h * h) / pop_var).sqrt()
    } else {
        1.0
    };

    let h0_frontier_seed: Vec<usize> = (0..n)
        .filter(|&i| (h0_scores[i] - 1.0).abs() <= 1e-6)
        .collect();
    let vrs_frontier_seed: Vec<usize> = (0..n)
        .filter(|&i| (vrs_scores[i] - 1.0).abs() <= 1e-6)
        .collect();
    let chunk_size = b_reps.div_ceil(threads);
    let mut stats_flat = vec![(f64::NAN, f64::NAN); b_reps];
    let x_orig = dataset.inputs_slice();
    let y_orig = dataset.outputs_slice();

    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(threads);
        for (tid, stat_chunk) in stats_flat.chunks_mut(chunk_size).enumerate() {
            let start = tid * chunk_size;
            let h0_ref = &h0_scores;
            let h0_bases_ref = &h0_bases;
            let vrs_bases_ref = &vrs_bases;
            let h0_seed_ref = &h0_frontier_seed;
            let vrs_seed_ref = &vrs_frontier_seed;

            handles.push(scope.spawn(move || -> Result<()> {
                let mut beta_star = vec![0.0_f64; n];
                let mut s_star = vec![0.0_f64; n];
                let mut pseudo_buf = match config.orientation {
                    Orientation::Input => vec![0.0_f64; x_orig.len()],
                    Orientation::Output => vec![0.0_f64; y_orig.len()],
                };
                let mut rep_h0 = vec![f64::NAN; n];
                let mut rep_vrs = vec![f64::NAN; n];
                let mut ws_h0 = BootstrapDeaWorkspace::new(
                    n,
                    m,
                    s,
                    config.orientation,
                    null_rts,
                    &config.simplex,
                    h0_seed_ref,
                )?;
                let mut ws_vrs = BootstrapDeaWorkspace::new(
                    n,
                    m,
                    s,
                    config.orientation,
                    ReturnsToScale::Vrs,
                    &config.simplex,
                    vrs_seed_ref,
                )?;

                for (offset, stat_slot) in stat_chunk.iter_mut().enumerate() {
                    let b = start + offset;
                    let mut rng =
                        Xoshiro256PlusPlus::for_replication(config.seed, 0x5357_3230_3032, b);
                    for slot_val in beta_star.iter_mut().take(n) {
                        let idx = rng.next_usize_below(n)?;
                        *slot_val = h0_ref[idx];
                    }
                    let beta_bar = kahan_sum(&beta_star) / (n as f64);

                    if pop_var <= 1e-24 || h <= 0.0 {
                        s_star.copy_from_slice(&beta_star);
                    } else {
                        for j in 0..n {
                            let mut accepted = beta_star[j];
                            for _ in 0..1000 {
                                let eps = rng.next_standard_normal();
                                let raw = beta_star[j] + h * eps;
                                let tilde = match config.orientation {
                                    Orientation::Input => {
                                        if raw <= 1.0 {
                                            raw
                                        } else {
                                            2.0 - raw
                                        }
                                    }
                                    Orientation::Output => {
                                        if raw >= 1.0 {
                                            raw
                                        } else {
                                            2.0 - raw
                                        }
                                    }
                                };
                                let candidate = beta_bar + (tilde - beta_bar) / rescale_denom;
                                match config.orientation {
                                    Orientation::Input => {
                                        if candidate > 1e-8 && candidate <= 1.0 + 1e-12 {
                                            accepted = candidate.min(1.0);
                                            break;
                                        }
                                    }
                                    Orientation::Output => {
                                        if candidate >= 1.0 - 1e-12 && candidate.is_finite() {
                                            accepted = candidate.max(1.0);
                                            break;
                                        }
                                    }
                                }
                            }
                            s_star[j] = accepted;
                        }
                    }

                    // Generate pseudo-sample ON the H0 frontier projected back by s_star (zero alloc).
                    match config.orientation {
                        Orientation::Input => {
                            for j in 0..n {
                                let ratio = h0_ref[j] / s_star[j];
                                let off = j * m;
                                scale_copy_fast4(
                                    ratio,
                                    &x_orig[off..off + m],
                                    &mut pseudo_buf[off..off + m],
                                );
                            }
                            ws_h0.evaluate_into_warm(
                                &pseudo_buf,
                                y_orig,
                                &pseudo_buf,
                                y_orig,
                                true,
                                false,
                                Some(h0_bases_ref.as_slice()),
                                None,
                                &mut rep_h0,
                            )?;
                            ws_vrs.evaluate_into_warm(
                                &pseudo_buf,
                                y_orig,
                                &pseudo_buf,
                                y_orig,
                                true,
                                false,
                                Some(vrs_bases_ref.as_slice()),
                                None,
                                &mut rep_vrs,
                            )?;
                        }
                        Orientation::Output => {
                            for j in 0..n {
                                let ratio = h0_ref[j] / s_star[j];
                                let off = j * s;
                                scale_copy_fast4(
                                    ratio,
                                    &y_orig[off..off + s],
                                    &mut pseudo_buf[off..off + s],
                                );
                            }
                            ws_h0.evaluate_into_warm(
                                x_orig,
                                &pseudo_buf,
                                x_orig,
                                &pseudo_buf,
                                false,
                                true,
                                Some(h0_bases_ref.as_slice()),
                                None,
                                &mut rep_h0,
                            )?;
                            ws_vrs.evaluate_into_warm(
                                x_orig,
                                &pseudo_buf,
                                x_orig,
                                &pseudo_buf,
                                false,
                                true,
                                Some(vrs_bases_ref.as_slice()),
                                None,
                                &mut rep_vrs,
                            )?;
                        }
                    }

                    let mut all_valid = true;
                    for i in 0..n {
                        let a = rep_h0[i];
                        let bv = rep_vrs[i];
                        if !a.is_finite() || !bv.is_finite() || a <= 0.0 || bv <= 0.0 {
                            all_valid = false;
                            break;
                        }
                    }
                    if all_valid {
                        *stat_slot = compute_sw02_stats(&rep_h0, &rep_vrs, config.orientation);
                    }
                }
                Ok(())
            }));
        }

        for h_join in handles {
            match h_join.join() {
                Ok(res) => res?,
                Err(_) => {
                    return Err(BankdeaError::NumericalFailure(
                        "worker thread panicked during SW02 RTS bootstrap test".to_string(),
                    ));
                }
            }
        }
        Ok(())
    })?;

    let mut s1_draws = Vec::with_capacity(b_reps);
    let mut s2_draws = Vec::with_capacity(b_reps);
    for &(s1, s2) in &stats_flat {
        if s1.is_finite() && s2.is_finite() {
            s1_draws.push(s1);
            s2_draws.push(s2);
        }
    }
    let valid_replications = s1_draws.len();
    if valid_replications < 2 {
        return Err(BankdeaError::InsufficientObservations {
            required: 2,
            actual: valid_replications,
            context: "SW02 RTS test valid bootstrap replications",
        });
    }

    let le_s1 = s1_draws.iter().filter(|&&v| v <= obs_s1 + 1e-14).count();
    let le_s2 = s2_draws.iter().filter(|&&v| v <= obs_s2 + 1e-14).count();
    let p_value_ratio_of_sums = ((le_s1 + 1) as f64) / ((valid_replications + 1) as f64);
    let p_value_mean_of_ratios = ((le_s2 + 1) as f64) / ((valid_replications + 1) as f64);

    let critical_value_ratio_of_sums = quantile_type7(&mut s1_draws, config.alpha)?;
    let critical_value_mean_of_ratios = quantile_type7(&mut s2_draws, config.alpha)?;

    Ok(SimarWilsonRtsTestResult {
        null_rts,
        orientation: config.orientation,
        bandwidth_used: h,
        stat_ratio_of_sums: obs_s1,
        critical_value_ratio_of_sums,
        p_value_ratio_of_sums,
        stat_mean_of_ratios: obs_s2,
        critical_value_mean_of_ratios,
        p_value_mean_of_ratios,
        valid_replications,
        alpha: config.alpha,
    })
}
