//! Worked PhD Empirical Replication & Monte Carlo Size/Power Study for `bankdea-rs`.
//!
//! Run with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Sections:
//! 1. **Part I-A**: Monte Carlo finite-sample comparison of Naive OLS (HC1), Simar & Wilson (2007)
//!    Algorithm #1, and Simar & Wilson (2007) Algorithm #2 across N in {50, 100, 200}:
//!    bias, RMSE, 95% CI empirical coverage, empirical size (null beta_2 = 0), and empirical
//!    power (signal beta_1 = -0.15).
//! 2. **Part I-B**: Monte Carlo SW98 frontier bias-correction / 95% CI coverage study and
//!    Returns-to-Scale test size (under CRS, gamma = 1.0) and power (under DRS, gamma = 0.82)
//!    for Simar & Wilson (2002) S1/S2 and Banker (1993) Exponential / Half-Normal F-tests.
//! 3. **Part II**: Worked empirical research & policy replication on US Commercial Banks
//!    (FDIC/FFIEC Call Reports, 2024Q4-2025Q4 balanced panel, N = 100), including CCR/BCC DEA,
//!    FGL RTS classification, Banker & SW02 RTS tests, SW98 bootstrap, Malmquist TFP with VRS
//!    decomposition, bank-size permutation tests, Naive OLS vs. SW07 Alg. #1 vs. SW07 Alg. #2,
//!    and pooled 2024Q4-2025Q4 truncated-normal MLE with bank-clustered CGM standard errors.
//! 4. Publication-ready LaTeX (`booktabs` + `threeparttable`) Tables 1, 2, and 3.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use bankdea_core::io::read_csv;
use bankdea_core::linalg::{
    kahan_sum, quantile_type7, student_t_inv_cdf, student_t_two_sided_pvalue,
    CholeskyFactorization, DenseMatrix, WelfordAccumulator,
};
use bankdea_core::{
    cluster_robust_trunc_reg_inference, fit_left_truncated_normal_mle,
    permutation_test_group_efficiency, simar_wilson_1998_bootstrap, simar_wilson_2002_rts_test,
    simar_wilson_2007_algorithm1, simar_wilson_2007_algorithm2, solve_dea, solve_malmquist,
    test_rts_banker, Algorithm1Config, Algorithm2Config, BandwidthMethod, BankdeaError,
    BootstrapConfig, DeaConfig, DeaDataset, EnvironmentalData, MalmquistConfig, Orientation,
    PanelDeaDataset, Result, ReturnsToScale, RtsClassification, TruncRegConfig, Xoshiro256PlusPlus,
};

const ALPHA: f64 = 0.05;
const SAMPLE_SIZES: [usize; 3] = [50, 100, 200];
const MC_REPS_STAGE2: usize = 100;
const MC_REPS_FRONTIER: usize = 60;
const BETA_TRUE: [f64; 3] = [1.25, -0.15, 0.0];
const SIGMA_TRUE: f64 = 0.25;
const GAMMA_CRS: f64 = 1.0;
const GAMMA_DRS: f64 = 0.82;
const INPUT_COLS: [&str; 3] = ["total_deposits", "total_equity", "interest_expense"];
const OUTPUT_COLS: [&str; 3] = ["total_loans_net", "other_earning_assets", "interest_income"];
const COVARIATE_COLS: [&str; 3] = [
    "log_total_assets",
    "tier1_leverage_ratio_pct",
    "loans_to_assets",
];

#[derive(Debug, Clone)]
struct OlsFit {
    beta: Vec<f64>,
    std_errors: Vec<f64>,
    ci_lower: Vec<f64>,
    ci_upper: Vec<f64>,
    p_values: Vec<f64>,
    r_squared: f64,
    n_obs: usize,
}

#[derive(Debug, Clone, Copy)]
struct ParamOutcome {
    estimate: f64,
    ci_lower: f64,
    ci_upper: f64,
}

#[derive(Debug, Clone, Copy)]
struct Stage2RepResult {
    ols_b1: ParamOutcome,
    ols_b2: ParamOutcome,
    sw1_b1: ParamOutcome,
    sw1_b2: ParamOutcome,
    sw1_sig: ParamOutcome,
    sw2_b1: ParamOutcome,
    sw2_b2: ParamOutcome,
    sw2_sig: ParamOutcome,
}

#[derive(Debug, Clone, Copy)]
struct MetricSummary {
    mean: f64,
    bias: f64,
    rmse: f64,
    coverage: f64,
    reject_rate: f64,
}

#[derive(Debug, Clone, Copy)]
struct Stage2Aggregate {
    n: usize,
    reps: usize,
    ols_b1: MetricSummary,
    ols_b2: MetricSummary,
    sw1_b1: MetricSummary,
    sw1_b2: MetricSummary,
    sw1_sig: MetricSummary,
    sw2_b1: MetricSummary,
    sw2_b2: MetricSummary,
    sw2_sig: MetricSummary,
}

#[derive(Debug, Clone, Copy)]
struct FrontierRepResult {
    raw_bias: f64,
    raw_sq_err: f64,
    bc_bias: f64,
    bc_sq_err: f64,
    ci_cov: f64,
    bc_bias_narrow: f64,
    ci_cov_narrow: f64,
    crs_rej_sw02_s1: bool,
    crs_rej_sw02_s2: bool,
    crs_rej_sw02_s1_narrow: bool,
    crs_rej_banker_exp: bool,
    crs_rej_banker_hn: bool,
    drs_rej_sw02_s1: bool,
    drs_rej_sw02_s2: bool,
    drs_rej_banker_exp: bool,
    drs_rej_banker_hn: bool,
}

#[derive(Debug, Clone, Copy)]
struct FrontierAggregate {
    n: usize,
    reps: usize,
    raw_mean_bias: f64,
    raw_rmse: f64,
    bc_mean_bias: f64,
    bc_rmse: f64,
    sw98_ci_coverage: f64,
    bc_mean_bias_narrow: f64,
    sw98_ci_coverage_narrow: f64,
    size_sw02_s1: f64,
    size_sw02_s2: f64,
    size_sw02_s1_narrow: f64,
    size_banker_exp: f64,
    size_banker_hn: f64,
    power_sw02_s1: f64,
    power_sw02_s2: f64,
    power_banker_exp: f64,
    power_banker_hn: f64,
}

#[derive(Debug, Clone)]
struct DescStat {
    label: String,
    mean: f64,
    sd: f64,
    median: f64,
}

#[derive(Debug, Clone)]
struct EmpiricalCrossSection {
    dataset: DeaDataset,
    env: EnvironmentalData,
    log_assets: Vec<f64>,
    dmu_ids: Vec<String>,
}

#[derive(Debug, Clone)]
struct EmpiricalBankSummary {
    n_banks: usize,
    desc_2024: Vec<DescStat>,
    desc_2025: Vec<DescStat>,
    ccr_2024_mean: f64,
    ccr_2024_gmean: f64,
    ccr_2024_weak: usize,
    ccr_2024_strong: usize,
    bcc_2024_mean: f64,
    bcc_2024_gmean: f64,
    bcc_2024_weak: usize,
    bcc_2024_strong: usize,
    se_2024_mean: f64,
    rts_2024_crs: usize,
    rts_2024_irs: usize,
    rts_2024_drs: usize,
    ccr_2025_mean: f64,
    bcc_2025_mean: f64,
    se_2025_mean: f64,
    rts_2025_crs: usize,
    rts_2025_irs: usize,
    rts_2025_drs: usize,
    banker_exp_f: f64,
    banker_exp_p: f64,
    banker_hn_f: f64,
    banker_hn_p: f64,
    sw02_s1: f64,
    sw02_s1_cv: f64,
    sw02_s1_p: f64,
    sw02_s2: f64,
    sw02_s2_cv: f64,
    sw02_s2_p: f64,
    sw98_bw: f64,
    sw98_orig_mean: f64,
    sw98_bc_mean: f64,
    sw98_bias_mean: f64,
    sw98_ci_width_mean: f64,
    sw98_mse_rec_share: f64,
    malm_feasible: usize,
    malm_tfp: f64,
    malm_ec: f64,
    malm_tc: f64,
    malm_pec: f64,
    malm_sec: f64,
    malm_identity_max_err: f64,
    perm_eff_small_mean: f64,
    perm_eff_large_mean: f64,
    perm_eff_diff: f64,
    perm_eff_p: f64,
    perm_tfp_small_mean: f64,
    perm_tfp_large_mean: f64,
    perm_tfp_diff: f64,
    perm_tfp_p: f64,
    ols_2024: OlsFit,
    sw1_2024_est: Vec<f64>,
    sw1_2024_se: Vec<f64>,
    sw1_2024_lo: Vec<f64>,
    sw1_2024_hi: Vec<f64>,
    sw1_2024_p: Vec<f64>,
    sw1_2024_sig: (f64, f64, f64, f64),
    sw1_2024_n_int: usize,
    sw1_2024_ll: f64,
    sw2_2024_est: Vec<f64>,
    sw2_2024_se: Vec<f64>,
    sw2_2024_lo: Vec<f64>,
    sw2_2024_hi: Vec<f64>,
    sw2_2024_p: Vec<f64>,
    sw2_2024_sig: (f64, f64, f64, f64),
    sw2_2024_n_used: usize,
    sw2_2024_ll: f64,
    pooled_beta: Vec<f64>,
    pooled_se_cgm: Vec<f64>,
    pooled_p_cgm: Vec<f64>,
    pooled_sigma: f64,
    pooled_sigma_se_cgm: f64,
    pooled_n_obs: usize,
    pooled_n_clusters: usize,
    pooled_ll: f64,
    pooled_lr_stat: Option<f64>,
    pooled_lr_p: Option<f64>,
    pooled_aic: f64,
    pooled_bic: f64,
}

fn significance_stars(p: f64) -> &'static str {
    if !p.is_finite() {
        ""
    } else if p < 0.01 {
        "^{***}"
    } else if p < 0.05 {
        "^{**}"
    } else if p < 0.10 {
        "^{*}"
    } else {
        ""
    }
}

fn summarize_vec(label: &str, values: &[f64]) -> Result<DescStat> {
    let mut acc = WelfordAccumulator::new();
    for &v in values {
        acc.push(v);
    }
    let mean = acc.mean().ok_or(BankdeaError::EmptyDataset)?;
    let sd = acc.sample_variance().unwrap_or(0.0).sqrt();
    let mut buf = values.to_vec();
    let median = quantile_type7(&mut buf, 0.5)?;
    Ok(DescStat {
        label: label.to_string(),
        mean,
        sd,
        median,
    })
}

fn fit_ols_hc1(y: &[f64], z: &DenseMatrix, alpha: f64) -> Result<OlsFit> {
    let n = y.len();
    let k = z.ncols();
    if z.nrows() != n {
        return Err(BankdeaError::DimensionMismatch {
            expected: n,
            actual: z.nrows(),
            context: "fit_ols_hc1 rows",
        });
    }
    if n <= k {
        return Err(BankdeaError::InsufficientObservations {
            required: k + 1,
            actual: n,
            context: "fit_ols_hc1",
        });
    }

    let ztz = z.xt_x()?;
    let zty = z.xt_y(y)?;
    let chol = CholeskyFactorization::factorize(&ztz)?;
    let beta = chol.solve(&zty)?;
    let inv_ztz = chol.inverse()?;

    let mut meat = DenseMatrix::zeros(k, k)?;
    let mut sse_terms = Vec::with_capacity(n);
    let y_mean = kahan_sum(y) / (n as f64);
    let mut sst_terms = Vec::with_capacity(n);

    for (i, &yi) in y.iter().enumerate() {
        let row = z.row(i)?;
        let mut pred = 0.0_f64;
        for j in 0..k {
            pred += row[j] * beta[j];
        }
        let resid = yi - pred;
        let r2 = resid * resid;
        sse_terms.push(r2);
        let dy = yi - y_mean;
        sst_terms.push(dy * dy);

        for a in 0..k {
            for b in a..k {
                let v = meat.get(a, b)? + r2 * row[a] * row[b];
                meat.set(a, b, v)?;
                if a != b {
                    meat.set(b, a, v)?;
                }
            }
        }
    }

    let hc1_scale = (n as f64) / ((n - k) as f64);
    let cov = inv_ztz.mat_mul(&meat)?.mat_mul(&inv_ztz)?;
    let df = (n - k) as f64;
    let t_crit = student_t_inv_cdf(1.0 - 0.5 * alpha, df)?;

    let mut std_errors = Vec::with_capacity(k);
    let mut ci_lower = Vec::with_capacity(k);
    let mut ci_upper = Vec::with_capacity(k);
    let mut p_values = Vec::with_capacity(k);

    for (j, &bj) in beta.iter().enumerate() {
        let var_j = (hc1_scale * cov.get(j, j)?).max(0.0);
        let se_j = var_j.sqrt();
        let t_stat = if se_j > 0.0 { bj / se_j } else { 0.0 };
        let p_val = student_t_two_sided_pvalue(t_stat, df)?;
        std_errors.push(se_j);
        ci_lower.push(bj - t_crit * se_j);
        ci_upper.push(bj + t_crit * se_j);
        p_values.push(p_val);
    }

    let sse = kahan_sum(&sse_terms);
    let sst = kahan_sum(&sst_terms);
    let r_squared = if sst > 0.0 { 1.0 - sse / sst } else { 0.0 };

    Ok(OlsFit {
        beta,
        std_errors,
        ci_lower,
        ci_upper,
        p_values,
        r_squared,
        n_obs: n,
    })
}

fn dgp_cobb_douglas_sample(
    n: usize,
    scale_elasticity: f64,
    beta_true: &[f64; 3],
    sigma_true: f64,
    rng: &mut Xoshiro256PlusPlus,
) -> Result<(DeaDataset, EnvironmentalData, Vec<f64>)> {
    let mut dmu_ids = Vec::with_capacity(n);
    let mut inputs = Vec::with_capacity(n * 2);
    let mut outputs = Vec::with_capacity(n);
    let mut z_raw_data = Vec::with_capacity(n * 2);
    let mut true_delta = Vec::with_capacity(n);

    for i in 0..n {
        dmu_ids.push(format!("D{}", i + 1));
        let x1 = 1.0 + 4.0 * rng.next_f64_unit();
        let x2 = 1.0 + 4.0 * rng.next_f64_unit();
        let z1 = rng.next_standard_normal();
        let z2 = rng.next_standard_normal();

        let mu = beta_true[0] + beta_true[1] * z1 + beta_true[2] * z2;
        let eps = rng.next_left_truncated_normal(0.0, sigma_true, 1.0 - mu)?;
        let delta = (mu + eps).max(1.0);
        let frontier_y = (x1.powf(0.55) * x2.powf(0.45)).powf(scale_elasticity);
        let y = frontier_y / delta;

        inputs.push(x1);
        inputs.push(x2);
        outputs.push(y);
        z_raw_data.push(z1);
        z_raw_data.push(z2);
        true_delta.push(delta);
    }

    let ds = DeaDataset::new(
        dmu_ids,
        vec!["x1".to_string(), "x2".to_string()],
        vec!["y".to_string()],
        inputs,
        outputs,
    )?;
    let z_raw = DenseMatrix::from_row_major(n, 2, z_raw_data)?;
    let env = EnvironmentalData::with_intercept(vec!["z1".to_string(), "z2".to_string()], &z_raw)?;
    Ok((ds, env, true_delta))
}

fn aggregate_param(outcomes: &[ParamOutcome], truth: f64) -> MetricSummary {
    let r = outcomes.len() as f64;
    let mut est_sum = Vec::with_capacity(outcomes.len());
    let mut sq_err = Vec::with_capacity(outcomes.len());
    let mut cov_count = 0usize;
    let mut rej_count = 0usize;
    for o in outcomes {
        est_sum.push(o.estimate);
        let e = o.estimate - truth;
        sq_err.push(e * e);
        if o.ci_lower <= truth && truth <= o.ci_upper {
            cov_count += 1;
        }
        if o.ci_lower > 0.0 || o.ci_upper < 0.0 {
            rej_count += 1;
        }
    }
    let mean = kahan_sum(&est_sum) / r;
    MetricSummary {
        mean,
        bias: mean - truth,
        rmse: (kahan_sum(&sq_err) / r).sqrt(),
        coverage: (cov_count as f64) / r,
        reject_rate: (rej_count as f64) / r,
    }
}

fn run_stage2_rep(n: usize, rep: usize) -> Result<Stage2RepResult> {
    let mut rng = Xoshiro256PlusPlus::for_replication(2026_0301, n as u64, rep);
    let (ds, env, _delta_true) =
        dgp_cobb_douglas_sample(n, GAMMA_CRS, &BETA_TRUE, SIGMA_TRUE, &mut rng)?;

    let dea_cfg = DeaConfig {
        orientation: Orientation::Output,
        rts: ReturnsToScale::Crs,
        compute_slacks: false,
        num_threads: 1,
        ..DeaConfig::default()
    };
    let dea = solve_dea(&ds, &dea_cfg)?;
    let delta_hat: Vec<f64> = dea.dmus.iter().map(|d| d.inefficiency_delta).collect();
    let ols = fit_ols_hc1(&delta_hat, env.matrix(), ALPHA)?;

    let sw1_cfg = Algorithm1Config {
        orientation: Orientation::Output,
        rts: ReturnsToScale::Crs,
        replications: 300,
        alpha: ALPHA,
        seed: 2026_0310 ^ ((n as u64) << 16) ^ (rep as u64),
        num_threads: 1,
        trunc_reg: TruncRegConfig::default(),
        ..Algorithm1Config::default()
    };
    let sw1 = simar_wilson_2007_algorithm1(&ds, &env, &sw1_cfg)?;

    let sw2_cfg = Algorithm2Config {
        orientation: Orientation::Output,
        rts: ReturnsToScale::Crs,
        l1_replications: 50,
        l2_replications: 300,
        alpha: ALPHA,
        seed: 2026_0320 ^ ((n as u64) << 16) ^ (rep as u64),
        num_threads: 1,
        trunc_reg: TruncRegConfig::default(),
        ..Algorithm2Config::default()
    };
    let sw2 = simar_wilson_2007_algorithm2(&ds, &env, &sw2_cfg)?;

    Ok(Stage2RepResult {
        ols_b1: ParamOutcome {
            estimate: ols.beta[1],
            ci_lower: ols.ci_lower[1],
            ci_upper: ols.ci_upper[1],
        },
        ols_b2: ParamOutcome {
            estimate: ols.beta[2],
            ci_lower: ols.ci_lower[2],
            ci_upper: ols.ci_upper[2],
        },
        sw1_b1: ParamOutcome {
            estimate: sw1.coefficients[1].estimate,
            ci_lower: sw1.coefficients[1].ci_lower,
            ci_upper: sw1.coefficients[1].ci_upper,
        },
        sw1_b2: ParamOutcome {
            estimate: sw1.coefficients[2].estimate,
            ci_lower: sw1.coefficients[2].ci_lower,
            ci_upper: sw1.coefficients[2].ci_upper,
        },
        sw1_sig: ParamOutcome {
            estimate: sw1.sigma_inference.estimate,
            ci_lower: sw1.sigma_inference.ci_lower,
            ci_upper: sw1.sigma_inference.ci_upper,
        },
        sw2_b1: ParamOutcome {
            estimate: sw2.coefficients[1].estimate,
            ci_lower: sw2.coefficients[1].ci_lower,
            ci_upper: sw2.coefficients[1].ci_upper,
        },
        sw2_b2: ParamOutcome {
            estimate: sw2.coefficients[2].estimate,
            ci_lower: sw2.coefficients[2].ci_lower,
            ci_upper: sw2.coefficients[2].ci_upper,
        },
        sw2_sig: ParamOutcome {
            estimate: sw2.sigma_inference.estimate,
            ci_lower: sw2.sigma_inference.ci_lower,
            ci_upper: sw2.sigma_inference.ci_upper,
        },
    })
}

fn run_stage2_monte_carlo(n_threads: usize) -> Result<Vec<Stage2Aggregate>> {
    let mut aggregates = Vec::with_capacity(SAMPLE_SIZES.len());

    for &n in &SAMPLE_SIZES {
        let mut results: Vec<Option<Result<Stage2RepResult>>> = std::iter::repeat_with(|| None)
            .take(MC_REPS_STAGE2)
            .collect();
        let chunk_size = MC_REPS_STAGE2.div_ceil(n_threads).max(1);

        std::thread::scope(|s| {
            for (chunk_idx, chunk) in results.chunks_mut(chunk_size).enumerate() {
                let start = chunk_idx * chunk_size;
                s.spawn(move || {
                    for (offset, slot) in chunk.iter_mut().enumerate() {
                        *slot = Some(run_stage2_rep(n, start + offset));
                    }
                });
            }
        });

        let mut ols_b1 = Vec::with_capacity(MC_REPS_STAGE2);
        let mut ols_b2 = Vec::with_capacity(MC_REPS_STAGE2);
        let mut sw1_b1 = Vec::with_capacity(MC_REPS_STAGE2);
        let mut sw1_b2 = Vec::with_capacity(MC_REPS_STAGE2);
        let mut sw1_sig = Vec::with_capacity(MC_REPS_STAGE2);
        let mut sw2_b1 = Vec::with_capacity(MC_REPS_STAGE2);
        let mut sw2_b2 = Vec::with_capacity(MC_REPS_STAGE2);
        let mut sw2_sig = Vec::with_capacity(MC_REPS_STAGE2);

        for slot in results {
            let r = slot.ok_or_else(|| {
                BankdeaError::NumericalFailure("missing stage-2 MC replication".to_string())
            })??;
            ols_b1.push(r.ols_b1);
            ols_b2.push(r.ols_b2);
            sw1_b1.push(r.sw1_b1);
            sw1_b2.push(r.sw1_b2);
            sw1_sig.push(r.sw1_sig);
            sw2_b1.push(r.sw2_b1);
            sw2_b2.push(r.sw2_b2);
            sw2_sig.push(r.sw2_sig);
        }

        aggregates.push(Stage2Aggregate {
            n,
            reps: MC_REPS_STAGE2,
            ols_b1: aggregate_param(&ols_b1, BETA_TRUE[1]),
            ols_b2: aggregate_param(&ols_b2, BETA_TRUE[2]),
            sw1_b1: aggregate_param(&sw1_b1, BETA_TRUE[1]),
            sw1_b2: aggregate_param(&sw1_b2, BETA_TRUE[2]),
            sw1_sig: aggregate_param(&sw1_sig, SIGMA_TRUE),
            sw2_b1: aggregate_param(&sw2_b1, BETA_TRUE[1]),
            sw2_b2: aggregate_param(&sw2_b2, BETA_TRUE[2]),
            sw2_sig: aggregate_param(&sw2_sig, SIGMA_TRUE),
        });
    }

    Ok(aggregates)
}

fn run_frontier_rep(n: usize, rep: usize) -> Result<FrontierRepResult> {
    let mut rng_crs = Xoshiro256PlusPlus::for_replication(2026_0351, n as u64, rep);
    let (ds_crs, _env_crs, delta_true_crs) =
        dgp_cobb_douglas_sample(n, GAMMA_CRS, &BETA_TRUE, SIGMA_TRUE, &mut rng_crs)?;

    let boot_cfg = BootstrapConfig {
        orientation: Orientation::Output,
        rts: ReturnsToScale::Crs,
        replications: 200,
        alpha: ALPHA,
        bandwidth: BandwidthMethod::SilvermanReflected,
        seed: 2026_0360 ^ ((n as u64) << 16) ^ (rep as u64),
        num_threads: 1,
        ..BootstrapConfig::default()
    };
    let sw98 = simar_wilson_1998_bootstrap(&ds_crs, &boot_cfg)?;
    let boot_cfg_narrow = BootstrapConfig {
        bandwidth: BandwidthMethod::Fixed(0.02),
        ..boot_cfg.clone()
    };
    let sw98_narrow = simar_wilson_1998_bootstrap(&ds_crs, &boot_cfg_narrow)?;

    let mut raw_errs = Vec::with_capacity(n);
    let mut raw_sq = Vec::with_capacity(n);
    let mut bc_errs = Vec::with_capacity(n);
    let mut bc_sq = Vec::with_capacity(n);
    let mut cov_hits = 0usize;
    let mut bc_errs_narrow = Vec::with_capacity(n);
    let mut cov_hits_narrow = 0usize;

    for ((dmu, dmu_n), &truth) in sw98
        .dmus
        .iter()
        .zip(sw98_narrow.dmus.iter())
        .zip(delta_true_crs.iter())
    {
        let e_raw = dmu.original_score - truth;
        let e_bc = dmu.bias_corrected_score - truth;
        raw_errs.push(e_raw);
        raw_sq.push(e_raw * e_raw);
        bc_errs.push(e_bc);
        bc_sq.push(e_bc * e_bc);
        if dmu.ci_lower <= truth && truth <= dmu.ci_upper {
            cov_hits += 1;
        }
        bc_errs_narrow.push(dmu_n.bias_corrected_score - truth);
        if dmu_n.ci_lower <= truth && truth <= dmu_n.ci_upper {
            cov_hits_narrow += 1;
        }
    }

    let nf = n as f64;
    let dea_cfg = DeaConfig {
        orientation: Orientation::Output,
        rts: ReturnsToScale::Crs,
        compute_slacks: false,
        num_threads: 1,
        ..DeaConfig::default()
    };

    let sw02_crs = simar_wilson_2002_rts_test(&ds_crs, ReturnsToScale::Crs, &boot_cfg)?;
    let sw02_crs_narrow =
        simar_wilson_2002_rts_test(&ds_crs, ReturnsToScale::Crs, &boot_cfg_narrow)?;
    let banker_crs = test_rts_banker(&ds_crs, Orientation::Output, &dea_cfg)?;

    let mut rng_drs = Xoshiro256PlusPlus::for_replication(2026_0371, n as u64, rep);
    let (ds_drs, _env_drs, _delta_true_drs) =
        dgp_cobb_douglas_sample(n, GAMMA_DRS, &BETA_TRUE, SIGMA_TRUE, &mut rng_drs)?;
    let sw02_drs = simar_wilson_2002_rts_test(&ds_drs, ReturnsToScale::Crs, &boot_cfg)?;
    let banker_drs = test_rts_banker(&ds_drs, Orientation::Output, &dea_cfg)?;

    Ok(FrontierRepResult {
        raw_bias: kahan_sum(&raw_errs) / nf,
        raw_sq_err: kahan_sum(&raw_sq) / nf,
        bc_bias: kahan_sum(&bc_errs) / nf,
        bc_sq_err: kahan_sum(&bc_sq) / nf,
        ci_cov: (cov_hits as f64) / nf,
        bc_bias_narrow: kahan_sum(&bc_errs_narrow) / nf,
        ci_cov_narrow: (cov_hits_narrow as f64) / nf,
        crs_rej_sw02_s1: sw02_crs.p_value_ratio_of_sums < ALPHA,
        crs_rej_sw02_s2: sw02_crs.p_value_mean_of_ratios < ALPHA,
        crs_rej_sw02_s1_narrow: sw02_crs_narrow.p_value_ratio_of_sums < ALPHA,
        crs_rej_banker_exp: banker_crs.p_value_exponential < ALPHA,
        crs_rej_banker_hn: banker_crs.p_value_half_normal < ALPHA,
        drs_rej_sw02_s1: sw02_drs.p_value_ratio_of_sums < ALPHA,
        drs_rej_sw02_s2: sw02_drs.p_value_mean_of_ratios < ALPHA,
        drs_rej_banker_exp: banker_drs.p_value_exponential < ALPHA,
        drs_rej_banker_hn: banker_drs.p_value_half_normal < ALPHA,
    })
}

fn run_frontier_monte_carlo(n_threads: usize) -> Result<Vec<FrontierAggregate>> {
    let mut aggregates = Vec::with_capacity(SAMPLE_SIZES.len());

    for &n in &SAMPLE_SIZES {
        let mut results: Vec<Option<Result<FrontierRepResult>>> = std::iter::repeat_with(|| None)
            .take(MC_REPS_FRONTIER)
            .collect();
        let chunk_size = MC_REPS_FRONTIER.div_ceil(n_threads).max(1);

        std::thread::scope(|s| {
            for (chunk_idx, chunk) in results.chunks_mut(chunk_size).enumerate() {
                let start = chunk_idx * chunk_size;
                s.spawn(move || {
                    for (offset, slot) in chunk.iter_mut().enumerate() {
                        *slot = Some(run_frontier_rep(n, start + offset));
                    }
                });
            }
        });

        let rf = MC_REPS_FRONTIER as f64;
        let mut raw_biases = Vec::with_capacity(MC_REPS_FRONTIER);
        let mut raw_sq = Vec::with_capacity(MC_REPS_FRONTIER);
        let mut bc_biases = Vec::with_capacity(MC_REPS_FRONTIER);
        let mut bc_sq = Vec::with_capacity(MC_REPS_FRONTIER);
        let mut ci_covs = Vec::with_capacity(MC_REPS_FRONTIER);
        let mut bc_biases_narrow = Vec::with_capacity(MC_REPS_FRONTIER);
        let mut ci_covs_narrow = Vec::with_capacity(MC_REPS_FRONTIER);
        let mut counts = [0usize; 9];

        for slot in results {
            let r = slot.ok_or_else(|| {
                BankdeaError::NumericalFailure("missing frontier MC replication".to_string())
            })??;
            raw_biases.push(r.raw_bias);
            raw_sq.push(r.raw_sq_err);
            bc_biases.push(r.bc_bias);
            bc_sq.push(r.bc_sq_err);
            ci_covs.push(r.ci_cov);
            bc_biases_narrow.push(r.bc_bias_narrow);
            ci_covs_narrow.push(r.ci_cov_narrow);
            counts[0] += usize::from(r.crs_rej_sw02_s1);
            counts[1] += usize::from(r.crs_rej_sw02_s2);
            counts[2] += usize::from(r.crs_rej_sw02_s1_narrow);
            counts[3] += usize::from(r.crs_rej_banker_exp);
            counts[4] += usize::from(r.crs_rej_banker_hn);
            counts[5] += usize::from(r.drs_rej_sw02_s1);
            counts[6] += usize::from(r.drs_rej_sw02_s2);
            counts[7] += usize::from(r.drs_rej_banker_exp);
            counts[8] += usize::from(r.drs_rej_banker_hn);
        }

        aggregates.push(FrontierAggregate {
            n,
            reps: MC_REPS_FRONTIER,
            raw_mean_bias: kahan_sum(&raw_biases) / rf,
            raw_rmse: (kahan_sum(&raw_sq) / rf).sqrt(),
            bc_mean_bias: kahan_sum(&bc_biases) / rf,
            bc_rmse: (kahan_sum(&bc_sq) / rf).sqrt(),
            sw98_ci_coverage: kahan_sum(&ci_covs) / rf,
            bc_mean_bias_narrow: kahan_sum(&bc_biases_narrow) / rf,
            sw98_ci_coverage_narrow: kahan_sum(&ci_covs_narrow) / rf,
            size_sw02_s1: (counts[0] as f64) / rf,
            size_sw02_s2: (counts[1] as f64) / rf,
            size_sw02_s1_narrow: (counts[2] as f64) / rf,
            size_banker_exp: (counts[3] as f64) / rf,
            size_banker_hn: (counts[4] as f64) / rf,
            power_sw02_s1: (counts[5] as f64) / rf,
            power_sw02_s2: (counts[6] as f64) / rf,
            power_banker_exp: (counts[7] as f64) / rf,
            power_banker_hn: (counts[8] as f64) / rf,
        });
    }

    Ok(aggregates)
}

fn locate_parity_csv() -> PathBuf {
    let manifest_rel =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/data/parity.csv");
    if manifest_rel.exists() {
        manifest_rel
    } else {
        PathBuf::from("benchmarks/data/parity.csv")
    }
}

fn parse_cell_f64(cell: &str, col_name: &str, row_num: usize) -> Result<f64> {
    let trimmed = cell.trim();
    let v = trimmed
        .parse::<f64>()
        .map_err(|_| BankdeaError::ParseError {
            line: row_num,
            message: format!("invalid f64 '{trimmed}' in column '{col_name}'"),
        })?;
    if !v.is_finite() {
        return Err(BankdeaError::NonFiniteValue {
            context: "parity.csv value",
        });
    }
    Ok(v)
}

fn load_fdic_period(
    csv_path: &Path,
    target_period: &str,
    ordered_ids: Option<&[String]>,
) -> Result<EmpiricalCrossSection> {
    let table = read_csv(csv_path)?;
    let id_idx = table.column_index("dmu_id")?;
    let period_idx = table.column_index("period")?;
    let in_indices = [
        table.column_index(INPUT_COLS[0])?,
        table.column_index(INPUT_COLS[1])?,
        table.column_index(INPUT_COLS[2])?,
    ];
    let out_indices = [
        table.column_index(OUTPUT_COLS[0])?,
        table.column_index(OUTPUT_COLS[1])?,
        table.column_index(OUTPUT_COLS[2])?,
    ];
    let cov_indices = [
        table.column_index(COVARIATE_COLS[0])?,
        table.column_index(COVARIATE_COLS[1])?,
        table.column_index(COVARIATE_COLS[2])?,
    ];

    type RowVals = ([f64; 3], [f64; 3], [f64; 3]);
    let mut by_id: HashMap<String, RowVals> = HashMap::new();
    let mut raw_order = Vec::new();

    for (idx, row) in table.rows().iter().enumerate() {
        if row[period_idx].trim() != target_period {
            continue;
        }
        let line_no = idx + 2;
        let id = row[id_idx].trim().to_string();
        let x = [
            parse_cell_f64(&row[in_indices[0]], INPUT_COLS[0], line_no)?,
            parse_cell_f64(&row[in_indices[1]], INPUT_COLS[1], line_no)?,
            parse_cell_f64(&row[in_indices[2]], INPUT_COLS[2], line_no)?,
        ];
        let y = [
            parse_cell_f64(&row[out_indices[0]], OUTPUT_COLS[0], line_no)?,
            parse_cell_f64(&row[out_indices[1]], OUTPUT_COLS[1], line_no)?,
            parse_cell_f64(&row[out_indices[2]], OUTPUT_COLS[2], line_no)?,
        ];
        let z = [
            parse_cell_f64(&row[cov_indices[0]], COVARIATE_COLS[0], line_no)?,
            parse_cell_f64(&row[cov_indices[1]], COVARIATE_COLS[1], line_no)?,
            parse_cell_f64(&row[cov_indices[2]], COVARIATE_COLS[2], line_no)?,
        ];
        if by_id.insert(id.clone(), (x, y, z)).is_some() {
            return Err(BankdeaError::UnbalancedPanel(format!(
                "duplicate bank {id} in period {target_period}"
            )));
        }
        raw_order.push(id);
    }

    let dmu_ids: Vec<String> = match ordered_ids {
        Some(base) => base.to_vec(),
        None => raw_order,
    };

    let n = dmu_ids.len();
    let mut inputs = Vec::with_capacity(n * 3);
    let mut outputs = Vec::with_capacity(n * 3);
    let mut z_raw_data = Vec::with_capacity(n * 3);
    let mut log_assets = Vec::with_capacity(n);

    for id in &dmu_ids {
        let (x, y, z) = by_id.remove(id).ok_or_else(|| {
            BankdeaError::UnbalancedPanel(format!("missing bank {id} in period {target_period}"))
        })?;
        inputs.extend_from_slice(&x);
        outputs.extend_from_slice(&y);
        z_raw_data.extend_from_slice(&z);
        log_assets.push(z[0]);
    }

    let dataset = DeaDataset::new(
        dmu_ids.clone(),
        INPUT_COLS.iter().map(|s| (*s).to_string()).collect(),
        OUTPUT_COLS.iter().map(|s| (*s).to_string()).collect(),
        inputs,
        outputs,
    )?;
    let z_raw = DenseMatrix::from_row_major(n, 3, z_raw_data)?;
    let env = EnvironmentalData::with_intercept(
        COVARIATE_COLS.iter().map(|s| (*s).to_string()).collect(),
        &z_raw,
    )?;

    Ok(EmpiricalCrossSection {
        dataset,
        env,
        log_assets,
        dmu_ids,
    })
}

fn collect_descriptives(cs: &EmpiricalCrossSection) -> Result<Vec<DescStat>> {
    let n = cs.dataset.n_dmus();
    let in_mat = cs.dataset.inputs_slice();
    let out_mat = cs.dataset.outputs_slice();
    let z_mat = cs.env.matrix();
    let mut stats = Vec::with_capacity(9);

    for (j, name) in INPUT_COLS.iter().enumerate() {
        let col: Vec<f64> = (0..n).map(|i| in_mat[i * 3 + j] / 1_000.0).collect();
        stats.push(summarize_vec(&format!("{name} ($M)"), &col)?);
    }
    for (j, name) in OUTPUT_COLS.iter().enumerate() {
        let col: Vec<f64> = (0..n).map(|i| out_mat[i * 3 + j] / 1_000.0).collect();
        stats.push(summarize_vec(&format!("{name} ($M)"), &col)?);
    }
    for (j, name) in COVARIATE_COLS.iter().enumerate() {
        let mut col = Vec::with_capacity(n);
        for i in 0..n {
            col.push(z_mat.get(i, j + 1)?);
        }
        stats.push(summarize_vec(name, &col)?);
    }
    Ok(stats)
}

fn count_rts(dmus: &[bankdea_core::DeaDmuResult]) -> (usize, usize, usize, f64) {
    let mut crs = 0usize;
    let mut irs = 0usize;
    let mut drs = 0usize;
    let mut se_vals = Vec::with_capacity(dmus.len());
    for d in dmus {
        if let Some(se) = d.scale_efficiency {
            se_vals.push(se);
        }
        match d.rts_classification {
            Some(RtsClassification::Constant) => crs += 1,
            Some(RtsClassification::Increasing) => irs += 1,
            Some(RtsClassification::Decreasing) => drs += 1,
            None => {}
        }
    }
    let mean_se = if se_vals.is_empty() {
        f64::NAN
    } else {
        kahan_sum(&se_vals) / (se_vals.len() as f64)
    };
    (crs, irs, drs, mean_se)
}

fn run_empirical_banking_study() -> Result<EmpiricalBankSummary> {
    let csv_path = locate_parity_csv();
    let cs24 = load_fdic_period(&csv_path, "2024-12-31", None)?;
    let cs25 = load_fdic_period(&csv_path, "2025-12-31", Some(&cs24.dmu_ids))?;
    let n_banks = cs24.dataset.n_dmus();

    let desc_2024 = collect_descriptives(&cs24)?;
    let desc_2025 = collect_descriptives(&cs25)?;

    let ccr_cfg = DeaConfig {
        orientation: Orientation::Input,
        rts: ReturnsToScale::Crs,
        compute_slacks: true,
        compute_rts_classification: false,
        num_threads: 0,
        ..DeaConfig::default()
    };
    let bcc_cfg = DeaConfig {
        orientation: Orientation::Input,
        rts: ReturnsToScale::Vrs,
        compute_slacks: true,
        compute_rts_classification: true,
        num_threads: 0,
        ..DeaConfig::default()
    };

    let ccr24 = solve_dea(&cs24.dataset, &ccr_cfg)?;
    let bcc24 = solve_dea(&cs24.dataset, &bcc_cfg)?;
    let (rts_2024_crs, rts_2024_irs, rts_2024_drs, se_2024_mean) = count_rts(&bcc24.dmus);

    let ccr25 = solve_dea(&cs25.dataset, &ccr_cfg)?;
    let bcc25 = solve_dea(&cs25.dataset, &bcc_cfg)?;
    let (rts_2025_crs, rts_2025_irs, rts_2025_drs, se_2025_mean) = count_rts(&bcc25.dmus);

    let banker24 = test_rts_banker(&cs24.dataset, Orientation::Input, &ccr_cfg)?;
    let sw02_cfg = BootstrapConfig {
        orientation: Orientation::Input,
        rts: ReturnsToScale::Crs,
        replications: 1_000,
        alpha: ALPHA,
        bandwidth: BandwidthMethod::SilvermanReflected,
        seed: 2026_0401,
        num_threads: 0,
        ..BootstrapConfig::default()
    };
    let sw02_24 = simar_wilson_2002_rts_test(&cs24.dataset, ReturnsToScale::Crs, &sw02_cfg)?;

    let sw98_cfg = BootstrapConfig {
        orientation: Orientation::Input,
        rts: ReturnsToScale::Vrs,
        replications: 1_000,
        alpha: ALPHA,
        bandwidth: BandwidthMethod::SilvermanReflected,
        seed: 2026_0402,
        num_threads: 0,
        ..BootstrapConfig::default()
    };
    let sw98_24 = simar_wilson_1998_bootstrap(&cs24.dataset, &sw98_cfg)?;
    let ci_widths: Vec<f64> = sw98_24
        .dmus
        .iter()
        .map(|d| d.ci_upper - d.ci_lower)
        .collect();
    let sw98_ci_width_mean = kahan_sum(&ci_widths) / (n_banks as f64);
    let sw98_mse_rec_share = (sw98_24
        .dmus
        .iter()
        .filter(|d| d.bias_correction_recommended)
        .count() as f64)
        / (n_banks as f64);

    let panel = PanelDeaDataset::new(
        vec!["2024-12-31".to_string(), "2025-12-31".to_string()],
        vec![cs24.dataset.clone(), cs25.dataset.clone()],
    )?;
    let malm = solve_malmquist(
        &panel,
        &MalmquistConfig {
            orientation: Orientation::Output,
            decompose_vrs: true,
            num_threads: 0,
            ..MalmquistConfig::default()
        },
    )?;
    let tr = &malm.transitions[0];
    let mut malm_identity_max_err = 0.0_f64;
    let mut tfp_scores = Vec::with_capacity(n_banks);
    let mut tfp_is_large = Vec::with_capacity(n_banks);

    let mut log_assets_buf = cs24.log_assets.clone();
    let median_log_assets = quantile_type7(&mut log_assets_buf, 0.5)?;
    let is_large: Vec<bool> = cs24
        .log_assets
        .iter()
        .map(|&la| la > median_log_assets)
        .collect();

    for (i, d) in tr.dmus.iter().enumerate() {
        if let (Some(tfp), Some(pec), Some(sec), Some(tc)) = (
            d.tfp_change,
            d.pure_efficiency_change,
            d.scale_efficiency_change,
            d.technical_change,
        ) {
            let err = (tfp - pec * sec * tc).abs();
            if err > malm_identity_max_err {
                malm_identity_max_err = err;
            }
            tfp_scores.push(tfp);
            tfp_is_large.push(is_large[i]);
        }
    }

    let bc_scores: Vec<f64> = sw98_24
        .dmus
        .iter()
        .map(|d| d.bias_corrected_score)
        .collect();
    let perm_eff = permutation_test_group_efficiency(&bc_scores, &is_large, 10_000, 2026_0403)?;
    let perm_tfp =
        permutation_test_group_efficiency(&tfp_scores, &tfp_is_large, 10_000, 2026_0403)?;

    let delta_2024: Vec<f64> = bcc24.dmus.iter().map(|d| d.inefficiency_delta).collect();
    let ols_2024 = fit_ols_hc1(&delta_2024, cs24.env.matrix(), ALPHA)?;

    let sw1_24 = simar_wilson_2007_algorithm1(
        &cs24.dataset,
        &cs24.env,
        &Algorithm1Config {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Vrs,
            replications: 2_000,
            alpha: ALPHA,
            seed: 2026_0404,
            num_threads: 0,
            trunc_reg: TruncRegConfig::default(),
            ..Algorithm1Config::default()
        },
    )?;

    let sw2_24 = simar_wilson_2007_algorithm2(
        &cs24.dataset,
        &cs24.env,
        &Algorithm2Config {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Vrs,
            l1_replications: 200,
            l2_replications: 2_000,
            alpha: ALPHA,
            seed: 2026_0405,
            num_threads: 0,
            trunc_reg: TruncRegConfig::default(),
            ..Algorithm2Config::default()
        },
    )?;

    // Pooled 2024Q4-2025Q4 left-truncated MLE on interior observations with bank-clustered CGM SEs.
    let mut pooled_y = Vec::new();
    let mut pooled_z_data = Vec::new();
    let mut pooled_clusters = Vec::new();
    let bnd = 1.0 + 1e-9;

    for (period_flag, cs, bcc) in [(0.0_f64, &cs24, &bcc24), (1.0_f64, &cs25, &bcc25)] {
        for (i, dmu) in bcc.dmus.iter().enumerate() {
            if dmu.inefficiency_delta > bnd {
                pooled_y.push(dmu.inefficiency_delta);
                pooled_z_data.push(1.0);
                let row = cs.env.matrix().row(i)?;
                pooled_z_data.extend_from_slice(&row[1..]);
                pooled_z_data.push(period_flag);
                pooled_clusters.push(cs.dmu_ids[i].clone());
            }
        }
    }

    let pooled_z = DenseMatrix::from_row_major(pooled_y.len(), 5, pooled_z_data)?;
    let trunc_cfg = TruncRegConfig::default();
    let pooled_mle = fit_left_truncated_normal_mle(&pooled_y, &pooled_z, &trunc_cfg)?;
    let pooled_cgm = cluster_robust_trunc_reg_inference(
        &pooled_mle,
        &pooled_y,
        &pooled_z,
        &pooled_clusters,
        trunc_cfg.truncation_point,
    )?;

    Ok(EmpiricalBankSummary {
        n_banks,
        desc_2024,
        desc_2025,
        ccr_2024_mean: ccr24.mean_score,
        ccr_2024_gmean: ccr24.geometric_mean_score,
        ccr_2024_weak: ccr24.n_weakly_efficient,
        ccr_2024_strong: ccr24.n_strongly_efficient,
        bcc_2024_mean: bcc24.mean_score,
        bcc_2024_gmean: bcc24.geometric_mean_score,
        bcc_2024_weak: bcc24.n_weakly_efficient,
        bcc_2024_strong: bcc24.n_strongly_efficient,
        se_2024_mean,
        rts_2024_crs,
        rts_2024_irs,
        rts_2024_drs,
        ccr_2025_mean: ccr25.mean_score,
        bcc_2025_mean: bcc25.mean_score,
        se_2025_mean,
        rts_2025_crs,
        rts_2025_irs,
        rts_2025_drs,
        banker_exp_f: banker24.f_stat_exponential,
        banker_exp_p: banker24.p_value_exponential,
        banker_hn_f: banker24.f_stat_half_normal,
        banker_hn_p: banker24.p_value_half_normal,
        sw02_s1: sw02_24.stat_ratio_of_sums,
        sw02_s1_cv: sw02_24.critical_value_ratio_of_sums,
        sw02_s1_p: sw02_24.p_value_ratio_of_sums,
        sw02_s2: sw02_24.stat_mean_of_ratios,
        sw02_s2_cv: sw02_24.critical_value_mean_of_ratios,
        sw02_s2_p: sw02_24.p_value_mean_of_ratios,
        sw98_bw: sw98_24.bandwidth_used,
        sw98_orig_mean: sw98_24.mean_original_score,
        sw98_bc_mean: sw98_24.mean_bias_corrected_score,
        sw98_bias_mean: sw98_24.mean_bias,
        sw98_ci_width_mean,
        sw98_mse_rec_share,
        malm_feasible: tr.n_feasible,
        malm_tfp: malm.overall_geom_mean_tfp,
        malm_ec: malm.overall_geom_mean_ec,
        malm_tc: malm.overall_geom_mean_tc,
        malm_pec: malm.overall_geom_mean_pec.unwrap_or(f64::NAN),
        malm_sec: malm.overall_geom_mean_sec.unwrap_or(f64::NAN),
        malm_identity_max_err,
        perm_eff_small_mean: perm_eff.mean_group_a,
        perm_eff_large_mean: perm_eff.mean_group_b,
        perm_eff_diff: perm_eff.observed_diff,
        perm_eff_p: perm_eff.p_value_two_sided,
        perm_tfp_small_mean: perm_tfp.mean_group_a,
        perm_tfp_large_mean: perm_tfp.mean_group_b,
        perm_tfp_diff: perm_tfp.observed_diff,
        perm_tfp_p: perm_tfp.p_value_two_sided,
        ols_2024,
        sw1_2024_est: sw1_24.coefficients.iter().map(|c| c.estimate).collect(),
        sw1_2024_se: sw1_24
            .coefficients
            .iter()
            .map(|c| c.bootstrap_std_err)
            .collect(),
        sw1_2024_lo: sw1_24.coefficients.iter().map(|c| c.ci_lower).collect(),
        sw1_2024_hi: sw1_24.coefficients.iter().map(|c| c.ci_upper).collect(),
        sw1_2024_p: sw1_24
            .coefficients
            .iter()
            .map(|c| c.p_value_two_sided)
            .collect(),
        sw1_2024_sig: (
            sw1_24.sigma_inference.estimate,
            sw1_24.sigma_inference.bootstrap_std_err,
            sw1_24.sigma_inference.ci_lower,
            sw1_24.sigma_inference.ci_upper,
        ),
        sw1_2024_n_int: sw1_24.n_interior,
        sw1_2024_ll: sw1_24.mle.log_likelihood,
        sw2_2024_est: sw2_24.coefficients.iter().map(|c| c.estimate).collect(),
        sw2_2024_se: sw2_24
            .coefficients
            .iter()
            .map(|c| c.bootstrap_std_err)
            .collect(),
        sw2_2024_lo: sw2_24.coefficients.iter().map(|c| c.ci_lower).collect(),
        sw2_2024_hi: sw2_24.coefficients.iter().map(|c| c.ci_upper).collect(),
        sw2_2024_p: sw2_24
            .coefficients
            .iter()
            .map(|c| c.p_value_two_sided)
            .collect(),
        sw2_2024_sig: (
            sw2_24.sigma_inference.estimate,
            sw2_24.sigma_inference.bootstrap_std_err,
            sw2_24.sigma_inference.ci_lower,
            sw2_24.sigma_inference.ci_upper,
        ),
        sw2_2024_n_used: sw2_24.n_stage2_used,
        sw2_2024_ll: sw2_24.stage2_mle.log_likelihood,
        pooled_beta: pooled_mle.beta,
        pooled_se_cgm: pooled_cgm.std_errors_beta,
        pooled_p_cgm: pooled_cgm.p_values_beta,
        pooled_sigma: pooled_mle.sigma,
        pooled_sigma_se_cgm: pooled_cgm.std_error_sigma,
        pooled_n_obs: pooled_mle.n_obs,
        pooled_n_clusters: pooled_cgm.n_clusters,
        pooled_ll: pooled_mle.log_likelihood,
        pooled_lr_stat: pooled_mle.lr_statistic,
        pooled_lr_p: pooled_mle.lr_p_value,
        pooled_aic: pooled_mle.aic,
        pooled_bic: pooled_mle.bic,
    })
}

fn print_monte_carlo_summary(s2: &[Stage2Aggregate], fr: &[FrontierAggregate]) {
    println!("================================================================================");
    println!("PART I-A: MONTE CARLO SECOND-STAGE STUDY (Bias, RMSE, 95% Coverage, Size, Power)");
    println!("  DGP: Cobb-Douglas CRS (gamma=1.0), m=2, s=1, beta=(1.25, -0.15, 0.00), sigma=0.25");
    println!(
        "  Reps={} (per N={}), Alg#1 L=300, Alg#2 L1=50/L2=300, nominal alpha=0.05",
        s2[0].reps,
        SAMPLE_SIZES
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("/")
    );
    println!("--------------------------------------------------------------------------------");
    println!(
        "{:>4} {:<10} | {:>7} {:>7} {:>7} {:>7} | {:>7} {:>7} {:>7} {:>7}",
        "N",
        "Estimator",
        "b1_Bias",
        "b1_RMSE",
        "b1_Cov",
        "b1_Pow",
        "b2_Bias",
        "b2_RMSE",
        "b2_Cov",
        "b2_Size"
    );
    for a in s2 {
        println!(
            "{:>4} {:<10} | {:>7.4} {:>7.4} {:>7.3} {:>7.3} | {:>7.4} {:>7.4} {:>7.3} {:>7.3}",
            a.n,
            "Naive OLS",
            a.ols_b1.bias,
            a.ols_b1.rmse,
            a.ols_b1.coverage,
            a.ols_b1.reject_rate,
            a.ols_b2.bias,
            a.ols_b2.rmse,
            a.ols_b2.coverage,
            a.ols_b2.reject_rate
        );
        println!(
            "{:>4} {:<10} | {:>7.4} {:>7.4} {:>7.3} {:>7.3} | {:>7.4} {:>7.4} {:>7.3} {:>7.3}",
            a.n,
            "SW07 Alg1",
            a.sw1_b1.bias,
            a.sw1_b1.rmse,
            a.sw1_b1.coverage,
            a.sw1_b1.reject_rate,
            a.sw1_b2.bias,
            a.sw1_b2.rmse,
            a.sw1_b2.coverage,
            a.sw1_b2.reject_rate
        );
        println!(
            "{:>4} {:<10} | {:>7.4} {:>7.4} {:>7.3} {:>7.3} | {:>7.4} {:>7.4} {:>7.3} {:>7.3}",
            a.n,
            "SW07 Alg2",
            a.sw2_b1.bias,
            a.sw2_b1.rmse,
            a.sw2_b1.coverage,
            a.sw2_b1.reject_rate,
            a.sw2_b2.bias,
            a.sw2_b2.rmse,
            a.sw2_b2.coverage,
            a.sw2_b2.reject_rate
        );
    }

    println!();
    println!("  Scale Parameter sigma (true = 0.25):");
    for a in s2 {
        println!(
            "    N={:>3} | Alg1: mean={:.4} bias={:+.4} rmse={:.4} cov={:.3} | Alg2: mean={:.4} bias={:+.4} rmse={:.4} cov={:.3}",
            a.n,
            a.sw1_sig.mean,
            a.sw1_sig.bias,
            a.sw1_sig.rmse,
            a.sw1_sig.coverage,
            a.sw2_sig.mean,
            a.sw2_sig.bias,
            a.sw2_sig.rmse,
            a.sw2_sig.coverage
        );
    }

    println!();
    println!("================================================================================");
    println!("PART I-B: MONTE CARLO SW98 FRONTIER & RTS TEST SIZE/POWER STUDY");
    println!(
        "  Reps={} (per N), B=200 (SW98 & SW02), H0: CRS (gamma=1.0) vs H1: DRS (gamma=0.82)",
        fr[0].reps
    );
    println!("--------------------------------------------------------------------------------");
    println!(
        "{:>4} | {:>8} {:>8} {:>8} {:>8} {:>6} | {:>5} {:>5} {:>5} {:>5} | {:>5} {:>5} {:>5} {:>5}",
        "N",
        "RawBias",
        "RawRMSE",
        "BC_Bias",
        "BC_RMSE",
        "SW98Cv",
        "SzS1",
        "SzS2",
        "SzExp",
        "SzHN",
        "PwS1",
        "PwS2",
        "PwExp",
        "PwHN"
    );
    for a in fr {
        println!(
            "{:>4} | {:>+8.4} {:>8.4} {:>+8.4} {:>8.4} {:>6.3} | {:>5.3} {:>5.3} {:>5.3} {:>5.3} | {:>5.3} {:>5.3} {:>5.3} {:>5.3}",
            a.n,
            a.raw_mean_bias,
            a.raw_rmse,
            a.bc_mean_bias,
            a.bc_rmse,
            a.sw98_ci_coverage,
            a.size_sw02_s1,
            a.size_sw02_s2,
            a.size_banker_exp,
            a.size_banker_hn,
            a.power_sw02_s1,
            a.power_sw02_s2,
            a.power_banker_exp,
            a.power_banker_hn
        );
    }
    println!();
    println!("  Bandwidth Sensitivity (SW98/SW02 boundary rescaling dead-zone diagnostic, Fixed h=0.02 vs SilvermanReflected):");
    for a in fr {
        println!(
            "    N={:>3} | Fixed(0.02): BC_Bias={:+.4} SW98Cv={:.3} SzS1={:.3} | SilvermanRef: BC_Bias={:+.4} SW98Cv={:.3} SzS1={:.3}",
            a.n,
            a.bc_mean_bias_narrow,
            a.sw98_ci_coverage_narrow,
            a.size_sw02_s1_narrow,
            a.bc_mean_bias,
            a.sw98_ci_coverage,
            a.size_sw02_s1
        );
    }
    println!();
}

fn print_empirical_summary(emp: &EmpiricalBankSummary) {
    println!("================================================================================");
    println!(
        "PART II: EMPIRICAL US COMMERCIAL BANK REPLICATION (FDIC/FFIEC, N={})",
        emp.n_banks
    );
    println!("--------------------------------------------------------------------------------");
    println!("Descriptive Statistics (2024Q4 vs 2025Q4):");
    for (s24, s25) in emp.desc_2024.iter().zip(emp.desc_2025.iter()) {
        println!(
            "  {:<26} | 2024: mean={:>10.2} sd={:>10.2} med={:>9.2} | 2025: mean={:>10.2} sd={:>10.2} med={:>9.2}",
            s24.label, s24.mean, s24.sd, s24.median, s25.mean, s25.sd, s25.median
        );
    }
    println!();
    println!(
        "2024Q4 CCR (CRS): mean={:.4} (geom={:.4}), weak={}, strong={}",
        emp.ccr_2024_mean, emp.ccr_2024_gmean, emp.ccr_2024_weak, emp.ccr_2024_strong
    );
    println!(
        "2024Q4 BCC (VRS): mean={:.4} (geom={:.4}), weak={}, strong={}, mean_SE={:.4}, RTS(C/I/D)={}/{}/{}",
        emp.bcc_2024_mean,
        emp.bcc_2024_gmean,
        emp.bcc_2024_weak,
        emp.bcc_2024_strong,
        emp.se_2024_mean,
        emp.rts_2024_crs,
        emp.rts_2024_irs,
        emp.rts_2024_drs
    );
    println!(
        "2025Q4 CCR={:.4}, BCC={:.4}, mean_SE={:.4}, RTS(C/I/D)={}/{}/{}",
        emp.ccr_2025_mean,
        emp.bcc_2025_mean,
        emp.se_2025_mean,
        emp.rts_2025_crs,
        emp.rts_2025_irs,
        emp.rts_2025_drs
    );
    println!(
        "2024Q4 RTS Tests (H0: CRS vs H1: VRS): Banker Exp F={:.4} (p={:.4}), HN F={:.4} (p={:.4})",
        emp.banker_exp_f, emp.banker_exp_p, emp.banker_hn_f, emp.banker_hn_p
    );
    println!(
        "  SW02 Bootstrap (B=1000): S1={:.4} (cv={:.4}, p={:.4}), S2={:.4} (cv={:.4}, p={:.4})",
        emp.sw02_s1, emp.sw02_s1_cv, emp.sw02_s1_p, emp.sw02_s2, emp.sw02_s2_cv, emp.sw02_s2_p
    );
    println!(
        "2024Q4 SW98 VRS Input (B=1000): h={:.5}, orig={:.4}, bc={:.4}, bias={:+.4}, avg_CI_width={:.4}, MSE_rec={:.1}%",
        emp.sw98_bw,
        emp.sw98_orig_mean,
        emp.sw98_bc_mean,
        emp.sw98_bias_mean,
        emp.sw98_ci_width_mean,
        100.0 * emp.sw98_mse_rec_share
    );
    println!(
        "Malmquist 2024Q4->2025Q4 ({}/{} feasible): TFP={:.4} = EC({:.4}) x TC({:.4}) = PEC({:.4}) x SEC({:.4}) x TC({:.4}) [max_id_err={:.2e}]",
        emp.malm_feasible,
        emp.n_banks,
        emp.malm_tfp,
        emp.malm_ec,
        emp.malm_tc,
        emp.malm_pec,
        emp.malm_sec,
        emp.malm_tc,
        emp.malm_identity_max_err
    );
    println!(
        "Policy Split (Median log_total_assets, 10,000 perms): SW98_BC small={:.4} vs large={:.4} (diff={:+.4}, p={:.4}) | TFP small={:.4} vs large={:.4} (diff={:+.4}, p={:.4})",
        emp.perm_eff_small_mean,
        emp.perm_eff_large_mean,
        emp.perm_eff_diff,
        emp.perm_eff_p,
        emp.perm_tfp_small_mean,
        emp.perm_tfp_large_mean,
        emp.perm_tfp_diff,
        emp.perm_tfp_p
    );
    println!(
        "Pooled 2024Q4-2025Q4 Truncated MLE (M={}, G={} banks): LL={:.3}, AIC={:.3}, BIC={:.3}, sigma={:.4} (CGM SE={:.4})",
        emp.pooled_n_obs,
        emp.pooled_n_clusters,
        emp.pooled_ll,
        emp.pooled_aic,
        emp.pooled_bic,
        emp.pooled_sigma,
        emp.pooled_sigma_se_cgm
    );
    if let (Some(lr), Some(lrp)) = (emp.pooled_lr_stat, emp.pooled_lr_p) {
        println!("  Omnibus LR test (chi2_4): LR={lr:.3}, p={lrp:.4}");
    }
    println!("  2024Q4 SW07 95% CIs (centered percentile):");
    let ci_names = ["intercept", "log_assets", "tier1_lev", "loans_assets"];
    for (j, name) in ci_names.iter().enumerate() {
        println!(
            "    {:<12} | Alg1: [{:+.4}, {:+.4}] | Alg2: [{:+.4}, {:+.4}]",
            name, emp.sw1_2024_lo[j], emp.sw1_2024_hi[j], emp.sw2_2024_lo[j], emp.sw2_2024_hi[j]
        );
    }
    println!();
}

fn print_latex_tables(
    s2: &[Stage2Aggregate],
    fr: &[FrontierAggregate],
    emp: &EmpiricalBankSummary,
) {
    println!("================================================================================");
    println!("PUBLICATION-READY LATEX TABLES (requires booktabs + threeparttable)");
    println!("================================================================================");
    println!();

    // Table 1: Monte Carlo Finite-Sample Study
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{Monte Carlo Finite-Sample Performance: Bias, RMSE, 95\% CI Coverage, Size, and Power}}"
    );
    println!(r"\label{{tab:mc_power_study}}");
    println!(r"\small");
    println!(r"\begin{{tabular}}{{rlrrrrrrrr}}");
    println!(r"\toprule");
    println!(
        r"\multicolumn{{10}}{{l}}{{\textit{{Panel A: Second-Stage Estimators ($\beta_0=1.25$, $\beta_1=-0.15$ [power], $\beta_2=0.00$ [size], $\sigma_\varepsilon=0.25$; $R={MC_REPS_STAGE2}$)}}}} \\"
    );
    println!(r"\midrule");
    println!(
        r"$N$ & Estimator & $\beta_1$ Bias & $\beta_1$ RMSE & $\beta_1$ Cov. & $\beta_1$ Power & $\beta_2$ Bias & $\beta_2$ RMSE & $\beta_2$ Cov. & $\beta_2$ Size \\"
    );
    println!(r"\midrule");
    for a in s2 {
        println!(
            "{} & Naive OLS (HC1) & {:+.4} & {:.4} & {:.3} & {:.3} & {:+.4} & {:.4} & {:.3} & {:.3} \\\\",
            a.n,
            a.ols_b1.bias,
            a.ols_b1.rmse,
            a.ols_b1.coverage,
            a.ols_b1.reject_rate,
            a.ols_b2.bias,
            a.ols_b2.rmse,
            a.ols_b2.coverage,
            a.ols_b2.reject_rate
        );
        println!(
            "{} & SW07 Alg. \\#1 & {:+.4} & {:.4} & {:.3} & {:.3} & {:+.4} & {:.4} & {:.3} & {:.3} \\\\",
            a.n,
            a.sw1_b1.bias,
            a.sw1_b1.rmse,
            a.sw1_b1.coverage,
            a.sw1_b1.reject_rate,
            a.sw1_b2.bias,
            a.sw1_b2.rmse,
            a.sw1_b2.coverage,
            a.sw1_b2.reject_rate
        );
        println!(
            "{} & SW07 Alg. \\#2 & {:+.4} & {:.4} & {:.3} & {:.3} & {:+.4} & {:.4} & {:.3} & {:.3} \\\\",
            a.n,
            a.sw2_b1.bias,
            a.sw2_b1.rmse,
            a.sw2_b1.coverage,
            a.sw2_b1.reject_rate,
            a.sw2_b2.bias,
            a.sw2_b2.rmse,
            a.sw2_b2.coverage,
            a.sw2_b2.reject_rate
        );
        if a.n != SAMPLE_SIZES[SAMPLE_SIZES.len() - 1] {
            println!(r"\addlinespace");
        }
    }
    println!(r"\midrule");
    println!(
        r"\multicolumn{{10}}{{l}}{{\textit{{Panel B: SW98 Frontier Bias Correction \& RTS Test Size ($H_0$: CRS, $\gamma=1.0$) / Power ($H_1$: DRS, $\gamma=0.82$); $R={MC_REPS_FRONTIER}$}}}} \\"
    );
    println!(r"\midrule");
    println!(
        r"$N$ & Raw Bias & Raw RMSE & BC Bias & BC RMSE & SW98 Cov. & SW02 $\hat{{S}}_1$ & SW02 $\hat{{S}}_2$ & Banker Exp. & Banker HN \\"
    );
    println!(r"\midrule");
    for a in fr {
        println!(
            "{} & {:+.4} & {:.4} & {:+.4} & {:.4} & {:.3} & {:.3} / {:.3} & {:.3} / {:.3} & {:.3} / {:.3} & {:.3} / {:.3} \\\\",
            a.n,
            a.raw_mean_bias,
            a.raw_rmse,
            a.bc_mean_bias,
            a.bc_rmse,
            a.sw98_ci_coverage,
            a.size_sw02_s1,
            a.power_sw02_s1,
            a.size_sw02_s2,
            a.power_sw02_s2,
            a.size_banker_exp,
            a.power_banker_exp,
            a.size_banker_hn,
            a.power_banker_hn
        );
    }
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}[flushleft]\footnotesize");
    println!(
        r"\item Notes: Cobb--Douglas DGP with $m=2$ inputs $x_{{1}}, x_{{2}} \sim U(1,5)$, $s=1$ output $y = (x_1^{{0.55}} x_2^{{0.45}})^\gamma / \delta$, and independent covariates $z_1, z_2 \sim \mathcal{{N}}(0,1)$. In Panel B, RTS columns report ``size / power'' at nominal $\alpha=0.05$ using \texttt{{SilvermanReflected}}; see stdout bandwidth-sensitivity diagnostic for the variance-rescaling dead-zone effect at large $h$."
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
    println!();

    // Table 2: Empirical Bank Efficiency, RTS & Malmquist TFP
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{US Commercial Bank Efficiency, Returns to Scale, and Malmquist TFP (2024Q4--2025Q4, $N={}$)}}",
        emp.n_banks
    );
    println!(r"\label{{tab:fdic_efficiency_tfp}}");
    println!(r"\small");
    println!(r"\begin{{tabular}}{{lrrr}}");
    println!(r"\toprule");
    println!(r"Metric / Diagnostic & 2024Q4 & 2025Q4 & Test / Change \\");
    println!(r"\midrule");
    println!(
        "CCR (CRS) mean score & {:.4} & {:.4} & --- \\\\",
        emp.ccr_2024_mean, emp.ccr_2025_mean
    );
    println!(
        "BCC (VRS) mean score & {:.4} & {:.4} & --- \\\\",
        emp.bcc_2024_mean, emp.bcc_2025_mean
    );
    println!(
        "BCC strongly / weakly efficient & {} / {} & --- & --- \\\\",
        emp.bcc_2024_strong, emp.bcc_2024_weak
    );
    println!(
        "Mean Scale Efficiency (SE) & {:.4} & {:.4} & --- \\\\",
        emp.se_2024_mean, emp.se_2025_mean
    );
    println!(
        "FGL RTS counts (CRS / IRS / DRS) & {} / {} / {} & {} / {} / {} & --- \\\\",
        emp.rts_2024_crs,
        emp.rts_2024_irs,
        emp.rts_2024_drs,
        emp.rts_2025_crs,
        emp.rts_2025_irs,
        emp.rts_2025_drs
    );
    println!(
        "SW98 VRS bias-corrected ($B=1{{,}}000$) & {:.4} & --- & bias = {:+.4} \\\\",
        emp.sw98_bc_mean, emp.sw98_bias_mean
    );
    println!(
        "SW98 mean 95\\% CI width / MSE rec. & {:.4} & --- & {:.1}\\% \\\\",
        emp.sw98_ci_width_mean,
        100.0 * emp.sw98_mse_rec_share
    );
    println!(r"\midrule");
    println!(
        "Banker (1993) Exponential $F_{{2N,2N}}$ & {:.4} & --- & $p={:.4}$ \\\\",
        emp.banker_exp_f, emp.banker_exp_p
    );
    println!(
        "Banker (1993) Half-Normal $F_{{N,N}}$ & {:.4} & --- & $p={:.4}$ \\\\",
        emp.banker_hn_f, emp.banker_hn_p
    );
    println!(
        "SW02 Bootstrap RTS $\\hat{{S}}_1$ / $\\hat{{S}}_2$ & {:.4} / {:.4} & --- & $p={:.4}$ / {:.4} \\\\",
        emp.sw02_s1, emp.sw02_s2, emp.sw02_s1_p, emp.sw02_s2_p
    );
    println!(r"\midrule");
    println!(
        "Malmquist TFP ($\\text{{EC}} \\times \\text{{TC}}$) & \\multicolumn{{2}}{{c}}{{{:.4} ({}/{} feasible)}} & $\\text{{EC}}={:.4}$, $\\text{{TC}}={:.4}$ \\\\",
        emp.malm_tfp, emp.malm_feasible, emp.n_banks, emp.malm_ec, emp.malm_tc
    );
    println!(
        "VRS decomposition ($\\text{{PEC}} \\times \\text{{SEC}}$) & \\multicolumn{{2}}{{c}}{{max err $= {:.1e}$}} & $\\text{{PEC}}={:.4}$, $\\text{{SEC}}={:.4}$ \\\\",
        emp.malm_identity_max_err, emp.malm_pec, emp.malm_sec
    );
    println!(
        "Size tier: SW98 BC (small vs. large) & {:.4} & {:.4} & $\\Delta={:+.4}$ ($p={:.4}$) \\\\",
        emp.perm_eff_small_mean, emp.perm_eff_large_mean, emp.perm_eff_diff, emp.perm_eff_p
    );
    println!(
        "Size tier: Malmquist TFP (small vs. large) & {:.4} & {:.4} & $\\Delta={:+.4}$ ($p={:.4}$) \\\\",
        emp.perm_tfp_small_mean, emp.perm_tfp_large_mean, emp.perm_tfp_diff, emp.perm_tfp_p
    );
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}[flushleft]\footnotesize");
    println!(
        r"\item Notes: Source: FDIC/FFIEC Call Reports (\texttt{{benchmarks/data/parity.csv}}). Intermediation inputs: total deposits, total equity, interest expense; outputs: net loans, other earning assets, interest income. Policy split uses median 2024Q4 $\ln(\text{{Assets}})$ with 10,000 exact permutation draws."
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
    println!();

    // Table 3: Second-Stage Determinants of Inefficiency
    let labels = [
        "Intercept",
        "Log Total Assets",
        "Tier 1 Leverage Ratio (\\%)",
        "Loans-to-Assets Ratio",
    ];
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{Second-Stage Determinants of US Commercial Bank Inefficiency ($\hat{{\delta}}_i = 1/\hat{{\theta}}_i^{{\text{{VRS}}}} \ge 1$)}}"
    );
    println!(r"\label{{tab:fdic_stage2}}");
    println!(r"\small");
    println!(r"\begin{{tabular}}{{lcccc}}");
    println!(r"\toprule");
    println!(
        r" & (1) Naive OLS & (2) SW07 Alg. \#1 & (3) SW07 Alg. \#2 & (4) Pooled Trunc. MLE \\"
    );
    println!(
        r"Covariate & (HC1 SE) & (2024Q4, $L=2{{,}}000$) & (2024Q4, Double) & (CGM Bank-Clustered) \\"
    );
    println!(r"\midrule");
    for (j, lbl) in labels.iter().enumerate() {
        println!(
            "{} & ${:+.4}{}$ & ${:+.4}{}$ & ${:+.4}{}$ & ${:+.4}{}$ \\\\",
            lbl,
            emp.ols_2024.beta[j],
            significance_stars(emp.ols_2024.p_values[j]),
            emp.sw1_2024_est[j],
            significance_stars(emp.sw1_2024_p[j]),
            emp.sw2_2024_est[j],
            significance_stars(emp.sw2_2024_p[j]),
            emp.pooled_beta[j],
            significance_stars(emp.pooled_p_cgm[j])
        );
        println!(
            " & ({:.4}) & ({:.4}) & ({:.4}) & ({:.4}) \\\\",
            emp.ols_2024.std_errors[j],
            emp.sw1_2024_se[j],
            emp.sw2_2024_se[j],
            emp.pooled_se_cgm[j]
        );
    }
    println!(
        "2025Q4 Indicator & --- & --- & --- & ${:+.4}{}$ \\\\",
        emp.pooled_beta[4],
        significance_stars(emp.pooled_p_cgm[4])
    );
    println!(" & & & & ({:.4}) \\\\", emp.pooled_se_cgm[4]);
    println!(r"\midrule");
    println!(
        "$\\sigma_\\varepsilon$ & --- & {:.4} & {:.4} & {:.4} \\\\",
        emp.sw1_2024_sig.0, emp.sw2_2024_sig.0, emp.pooled_sigma
    );
    println!(
        " & & ({:.4}) & ({:.4}) & ({:.4}) \\\\",
        emp.sw1_2024_sig.1, emp.sw2_2024_sig.1, emp.pooled_sigma_se_cgm
    );
    println!(
        "Observations ($M$) & {} & {} & {} & {} \\\\",
        emp.ols_2024.n_obs, emp.sw1_2024_n_int, emp.sw2_2024_n_used, emp.pooled_n_obs
    );
    println!(
        "Banks / Clusters ($G$) & {} & {} & {} & {} \\\\",
        emp.n_banks, emp.n_banks, emp.n_banks, emp.pooled_n_clusters
    );
    println!(
        "Log-Likelihood / $R^2$ & $R^2={:.3}$ & {:.2} & {:.2} & {:.2} \\\\",
        emp.ols_2024.r_squared, emp.sw1_2024_ll, emp.sw2_2024_ll, emp.pooled_ll
    );
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}[flushleft]\footnotesize");
    println!(
        r"\item Notes: Dependent variable is Shephard input inefficiency $\delta_i = 1/\theta_i^{{\text{{VRS}}}} \ge 1$ (positive coefficients denote higher inefficiency). Standard errors in parentheses: HC1 for (1), bootstrap SE for (2)--(3), Cameron--Gelbach--Miller bank-clustered $t_{{G-1}}$ SE for (4). Significance: $^{{***}}p<0.01$, $^{{**}}p<0.05$, $^{{*}}p<0.10$."
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
}

fn validate_results(
    s2: &[Stage2Aggregate],
    fr: &[FrontierAggregate],
    emp: &EmpiricalBankSummary,
) -> Result<()> {
    let first = &s2[0];
    let last = &s2[s2.len() - 1];

    if !last.sw2_b1.rmse.is_finite() || !first.sw2_b1.rmse.is_finite() {
        return Err(BankdeaError::NumericalFailure(
            "non-finite SW07 Alg#2 RMSE".to_string(),
        ));
    }
    if last.sw2_b1.rmse >= first.sw2_b1.rmse {
        return Err(BankdeaError::NumericalFailure(format!(
            "expected SW07 Alg#2 beta_1 RMSE to shrink from N={} ({:.4}) to N={} ({:.4})",
            first.n, first.sw2_b1.rmse, last.n, last.sw2_b1.rmse
        )));
    }
    if last.sw2_b1.reject_rate <= last.sw2_b2.reject_rate {
        return Err(BankdeaError::NumericalFailure(format!(
            "expected SW07 Alg#2 power ({:.3}) > size ({:.3}) at N={}",
            last.sw2_b1.reject_rate, last.sw2_b2.reject_rate, last.n
        )));
    }
    for a in fr {
        if !a.sw98_ci_coverage.is_finite() || !a.power_sw02_s1.is_finite() {
            return Err(BankdeaError::NumericalFailure(format!(
                "non-finite frontier MC output at N={}",
                a.n
            )));
        }
    }
    if emp.malm_identity_max_err > 1e-12 {
        return Err(BankdeaError::NumericalFailure(format!(
            "Malmquist identity error {:.3e} exceeds 1e-12",
            emp.malm_identity_max_err
        )));
    }
    Ok(())
}

fn main() -> Result<()> {
    let t_start = Instant::now();
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    println!(
        "bankdea-rs PhD Replication & Monte Carlo Study (threads={n_threads}, seed_base=20260301)"
    );

    let t_s2 = Instant::now();
    let s2 = run_stage2_monte_carlo(n_threads)?;
    let s2_secs = t_s2.elapsed().as_secs_f64();

    let t_fr = Instant::now();
    let fr = run_frontier_monte_carlo(n_threads)?;
    let fr_secs = t_fr.elapsed().as_secs_f64();

    let t_emp = Instant::now();
    let emp = run_empirical_banking_study()?;
    let emp_secs = t_emp.elapsed().as_secs_f64();

    print_monte_carlo_summary(&s2, &fr);
    print_empirical_summary(&emp);
    print_latex_tables(&s2, &fr, &emp);

    validate_results(&s2, &fr, &emp)?;

    let total_secs = t_start.elapsed().as_secs_f64();
    println!();
    println!(
        "TIMING: Stage2_MC={s2_secs:.2}s | Frontier_RTS_MC={fr_secs:.2}s | Empirical_FDIC={emp_secs:.2}s | Total={total_secs:.2}s"
    );
    println!("SANITY CHECKS: ALL PASSED.");
    Ok(())
}
