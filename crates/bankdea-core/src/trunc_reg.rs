//! Simar & Wilson (2007, Journal of Econometrics) left-truncated normal maximum
//! likelihood regression and single/double bootstrap inference (Algorithms #1 & #2).

use std::f64::consts::PI;

use crate::data::{DeaDataset, EnvironmentalData};
use crate::dea::{
    resolve_num_threads, solve_stage1_scores_and_bases_with_self_basis,
    solve_stage1_scores_with_self_basis, BootstrapDeaWorkspace, HullDeaWorkspace, Orientation,
    ReturnsToScale,
};
use crate::error::{BankdeaError, Result};
use crate::linalg::{
    chi2_sf, dot_fast4, inv_mills_ratio, kahan_sum, laplace_tail_cf, quantile_type7,
    quantile_type7_presorted, scale_copy_fast4, std_normal_cdf, std_normal_log_cdf,
    std_normal_pdf_and_cdf, student_t_two_sided_pvalue, CholeskyFactorization, DenseMatrix,
    LuFactorization, QrFactorization, WelfordAccumulator,
};
use crate::rng::Xoshiro256PlusPlus;
use crate::simplex::SimplexConfig;

/// Optimization configuration for left-truncated normal MLE (`delta_i = z_i' beta + eps_i >= c`).
#[derive(Debug, Clone)]
pub struct TruncRegConfig {
    /// Left truncation point $c$ (default `1.0` for Simar–Wilson 2007 $\delta_i \ge 1$).
    pub truncation_point: f64,
    /// Maximum damped Newton–Raphson iterations (default `200`).
    pub max_iterations: usize,
    /// Convergence tolerance on $\|\nabla \ell\|_\infty$ (default `1e-10`).
    pub grad_tol: f64,
    /// Convergence tolerance on step norm $\|\Delta \theta\|_\infty$ (default `1e-11`).
    pub step_tol: f64,
    /// Boundary threshold $\epsilon_{\text{bnd}}$ for identifying interior observations $\hat{\delta}_i > c + \epsilon_{\text{bnd}}$ (default `1e-9`).
    pub boundary_tol: f64,
}

impl Default for TruncRegConfig {
    fn default() -> Self {
        Self {
            truncation_point: 1.0,
            max_iterations: 200,
            grad_tol: 1e-10,
            step_tol: 1e-11,
            boundary_tol: 1e-9,
        }
    }
}

/// Maximum likelihood estimation output for left-truncated normal regression.
#[derive(Debug, Clone)]
pub struct TruncRegResult {
    /// Estimated regression slope/intercept vector $\hat{\beta} \in \mathbb{R}^k$.
    pub beta: Vec<f64>,
    /// Estimated innovation standard deviation $\hat{\sigma}_\varepsilon > 0$.
    pub sigma: f64,
    /// Maximized log-likelihood $\ell(\hat{\beta}, \hat{\sigma}_\varepsilon)$.
    pub log_likelihood: f64,
    /// Asymptotic MLE standard errors for $\hat{\beta}$ from $[-H(\hat{\beta}, \hat{\sigma})]^{-1}$.
    pub std_errors_beta: Vec<f64>,
    /// Asymptotic MLE standard error for $\hat{\sigma}_\varepsilon$.
    pub std_error_sigma: f64,
    /// Asymptotic Wald $z$-statistics $\hat{\beta}_j / \text{SE}(\hat{\beta}_j)$.
    pub z_stats_beta: Vec<f64>,
    /// Asymptotic two-sided normal Wald $p$-values for $H_0: \beta_j = 0$.
    pub p_values_beta: Vec<f64>,
    /// Full $(k + 1) \times (k + 1)$ asymptotic covariance matrix $[-H(\hat{\beta}, \hat{\sigma})]^{-1}$.
    pub covariance: DenseMatrix,
    /// Small-sample-adjusted ($M / (M - k - 1)$) Huber–White QML sandwich covariance matrix.
    pub sandwich_covariance: DenseMatrix,
    /// Huber–White QML robust standard errors for $\hat{\beta}$.
    pub robust_std_errors_beta: Vec<f64>,
    /// Huber–White QML robust standard error for $\hat{\sigma}_\varepsilon$.
    pub robust_std_error_sigma: f64,
    /// Robust Wald $z$-statistics $\hat{\beta}_j / \text{SE}_{\text{HC1}}(\hat{\beta}_j)$.
    pub robust_z_stats_beta: Vec<f64>,
    /// Asymptotic two-sided normal $p$-values using robust standard errors.
    pub robust_p_values_beta: Vec<f64>,
    /// Akaike Information Criterion $-2\ell + 2(k + 1)$.
    pub aic: f64,
    /// Bayesian Information Criterion $-2\ell + (k + 1)\ln M$.
    pub bic: f64,
    /// Likelihood Ratio test statistic $2(\ell_{\text{full}} - \ell_{\text{null}})$ against intercept-only truncated normal (`None` if $k \le 1$).
    pub lr_statistic: Option<f64>,
    /// Exact $\chi^2_{k-1}$ upper-tail $p$-value for the omnibus LR test (`None` if $k \le 1$).
    pub lr_p_value: Option<f64>,
    /// Number of observations $M$ included in estimation.
    pub n_obs: usize,
    /// Residual degrees of freedom $M - k - 1$.
    pub dof: usize,
    /// Newton–Raphson iterations executed.
    pub iterations: usize,
    /// Final infinity norm of the score vector $\|\nabla \ell\|_\infty$.
    pub grad_norm: f64,
    /// `true` iff convergence tolerances were satisfied.
    pub converged: bool,
}

/// Cameron–Gelbach–Miller small-sample-corrected cluster-robust inference for left-truncated normal MLE.
#[derive(Debug, Clone)]
pub struct ClusterRobustInference {
    /// Number of distinct clusters $G$.
    pub n_clusters: usize,
    /// Cluster-robust covariance matrix $(k + 1) \times (k + 1)$.
    pub covariance: DenseMatrix,
    /// Cluster-robust standard errors for $\hat{\beta}$.
    pub std_errors_beta: Vec<f64>,
    /// Cluster-robust standard error for $\hat{\sigma}_\varepsilon$.
    pub std_error_sigma: f64,
    /// Cluster-robust $t$-statistics $\hat{\beta}_j / \text{SE}_{\text{cluster}}(\hat{\beta}_j)$.
    pub t_stats_beta: Vec<f64>,
    /// Two-sided $p$-values evaluated on $t_{G - 1}$ degrees of freedom.
    pub p_values_beta: Vec<f64>,
}

/// Bootstrap inference summary for a single regression parameter ($\beta_j$ or $\sigma_\varepsilon$).
#[derive(Debug, Clone)]
pub struct CoefficientInference {
    /// Covariate or parameter name.
    pub name: String,
    /// Point estimate ($\hat{\beta}_j$ in Alg #1, $\hat{\hat{\beta}}_j$ in Alg #2).
    pub estimate: f64,
    /// Mean across valid bootstrap replications.
    pub bootstrap_mean: f64,
    /// Estimated bootstrap bias ($\bar{\theta}^* - \hat{\theta}$).
    pub bootstrap_bias: f64,
    /// Bootstrap standard error (Bessel DOF $L - 1$).
    pub bootstrap_std_err: f64,
    /// Lower bound of Simar & Wilson (2007) centered $(1 - \alpha)$ percentile CI.
    pub ci_lower: f64,
    /// Upper bound of Simar & Wilson (2007) centered $(1 - \alpha)$ percentile CI.
    pub ci_upper: f64,
    /// Direct $\alpha/2$ bootstrap quantile $Q_{\alpha/2}(\theta^*)$.
    pub quantile_lower: f64,
    /// Direct $1 - \alpha/2$ bootstrap quantile $Q_{1-\alpha/2}(\theta^*)$.
    pub quantile_upper: f64,
    /// Empirical two-sided $p$-value testing $H_0: \theta = 0$.
    pub p_value_two_sided: f64,
}

/// Configuration for Simar & Wilson (2007) Algorithm #1 (single parametric bootstrap).
#[derive(Debug, Clone)]
pub struct Algorithm1Config {
    /// Radial DEA orientation.
    pub orientation: Orientation,
    /// Returns-to-scale technology assumption.
    pub rts: ReturnsToScale,
    /// Number of parametric bootstrap replications $L$ (default `2_000`).
    pub replications: usize,
    /// Two-sided significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Deterministic master seed.
    pub seed: u64,
    /// Worker thread count (`0` = automatic via `std::thread::available_parallelism`).
    pub num_threads: usize,
    /// Truncated normal MLE optimizer settings.
    pub trunc_reg: TruncRegConfig,
    /// Revised Simplex LP solver settings.
    pub simplex: SimplexConfig,
}

impl Default for Algorithm1Config {
    fn default() -> Self {
        Self {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Vrs,
            replications: 2_000,
            alpha: 0.05,
            seed: 2026_0201,
            num_threads: 0,
            trunc_reg: TruncRegConfig::default(),
            simplex: SimplexConfig::default(),
        }
    }
}

/// Output of Simar & Wilson (2007) Algorithm #1.
#[derive(Debug, Clone)]
pub struct Algorithm1Result {
    /// Truncated normal MLE fit on the $M$ interior observations ($\hat{\delta}_i > 1$).
    pub mle: TruncRegResult,
    /// Bootstrap inference for each covariate coefficient $\beta_j$.
    pub coefficients: Vec<CoefficientInference>,
    /// Bootstrap inference for $\sigma_\varepsilon$.
    pub sigma_inference: CoefficientInference,
    /// Total DMUs $N$ in the DEA dataset.
    pub n_total: usize,
    /// Interior DMUs $M < N$ with $\hat{\delta}_i > 1 + \epsilon_{\text{bnd}}$.
    pub n_interior: usize,
    /// Valid converged bootstrap replications.
    pub valid_replications: usize,
    /// Significance level $\alpha$.
    pub alpha: f64,
}

/// Configuration for Simar & Wilson (2007) Algorithm #2 (double bootstrap).
#[derive(Debug, Clone)]
pub struct Algorithm2Config {
    /// Radial DEA orientation.
    pub orientation: Orientation,
    /// Returns-to-scale technology assumption.
    pub rts: ReturnsToScale,
    /// First-stage DEA bias-correction bootstrap replications $L_1$ (default `100`).
    pub l1_replications: usize,
    /// Second-stage parametric MLE bootstrap replications $L_2$ (default `2_000`).
    pub l2_replications: usize,
    /// Two-sided significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Deterministic master seed.
    pub seed: u64,
    /// Worker thread count (`0` = automatic via `std::thread::available_parallelism`).
    pub num_threads: usize,
    /// Truncated normal MLE optimizer settings.
    pub trunc_reg: TruncRegConfig,
    /// Revised Simplex LP solver settings.
    pub simplex: SimplexConfig,
}

impl Default for Algorithm2Config {
    fn default() -> Self {
        Self {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Vrs,
            l1_replications: 100,
            l2_replications: 2_000,
            alpha: 0.05,
            seed: 2026_0202,
            num_threads: 0,
            trunc_reg: TruncRegConfig::default(),
            simplex: SimplexConfig::default(),
        }
    }
}

/// Output of Simar & Wilson (2007) Algorithm #2 double bootstrap.
#[derive(Debug, Clone)]
pub struct Algorithm2Result {
    /// First-stage truncated normal MLE $(\hat{\beta}, \hat{\sigma}_\varepsilon)$ on interior DMUs.
    pub stage1_mle: TruncRegResult,
    /// Second-stage truncated normal MLE $(\hat{\hat{\beta}}, \hat{\hat{\sigma}}_\varepsilon)$ on bias-corrected scores.
    pub stage2_mle: TruncRegResult,
    /// Original DEA inefficiency scores $\hat{\delta}_i \ge 1$ ($N$).
    pub original_delta: Vec<f64>,
    /// First-stage bootstrap bias estimates $\widehat{\operatorname{bias}}_i$ ($N$).
    pub bias: Vec<f64>,
    /// Bias-corrected inefficiency scores $\hat{\hat{\delta}}_i = 2\hat{\delta}_i - \bar{\hat{\delta}}_i^*$ ($N$).
    pub bias_corrected_delta: Vec<f64>,
    /// Second-stage double-bootstrap inference for each covariate coefficient $\beta_j$.
    pub coefficients: Vec<CoefficientInference>,
    /// Second-stage double-bootstrap inference for $\sigma_\varepsilon$.
    pub sigma_inference: CoefficientInference,
    /// Total DMUs $N$.
    pub n_total: usize,
    /// Interior DMUs $M$ used in Stage 1 initial MLE.
    pub n_stage1_interior: usize,
    /// DMUs with $\hat{\hat{\delta}}_i > 1$ used in Stage 2 MLE.
    pub n_stage2_used: usize,
    /// First-stage replications $L_1$.
    pub l1_replications: usize,
    /// Valid converged second-stage replications out of $L_2$.
    pub l2_valid_replications: usize,
    /// Significance level $\alpha$.
    pub alpha: f64,
}

/// Reusable zero-allocation workspace for damped Newton–Raphson left-truncated normal MLE.
///
/// Allocated once per thread in parametric bootstrap loops (`L = 2,000`), eliminating all
/// heap allocations across Newton iterations, Cholesky solves, LM damping, and Armijo line search.
struct TruncRegWorkspace {
    k: usize,
    dim: usize,
    beta: Vec<f64>,
    eta: f64,
    next_beta: Vec<f64>,
    grad: Vec<f64>,
    hess: Vec<f64>,
    neg_h: Vec<f64>,
    damped: Vec<f64>,
    chol_lower: Vec<f64>,
    chol_y: Vec<f64>,
    step_dir: Vec<f64>,
    cand_grad: Vec<f64>,
    cand_hess: Vec<f64>,
}

impl TruncRegWorkspace {
    fn new(k: usize) -> Self {
        let dim = k + 1;
        Self {
            k,
            dim,
            beta: vec![0.0_f64; k],
            eta: 0.0,
            next_beta: vec![0.0_f64; k],
            grad: vec![0.0_f64; dim],
            hess: vec![0.0_f64; dim * dim],
            neg_h: vec![0.0_f64; dim * dim],
            damped: vec![0.0_f64; dim * dim],
            chol_lower: vec![0.0_f64; dim * dim],
            chol_y: vec![0.0_f64; dim],
            step_dir: vec![0.0_f64; dim],
            cand_grad: vec![0.0_f64; dim],
            cand_hess: vec![0.0_f64; dim * dim],
        }
    }
}

/// Evaluates log-likelihood, analytical gradient, and analytical Hessian in
/// $(\beta_0, \dots, \beta_{k-1}, \eta)$ coordinates where $\sigma = e^\eta$
/// directly into pre-allocated slices `grad` (`k + 1`) and `hess` (`(k + 1)^2`).
///
/// Uses cancellation-free continued-fraction algebra for extreme negative tails $a_i < -5$.
#[allow(clippy::too_many_arguments)]
fn eval_loglik_grad_hess_eta_into(
    y: &[f64],
    z_slice: &[f64],
    k: usize,
    c: f64,
    beta: &[f64],
    eta: f64,
    grad: &mut [f64],
    hess: &mut [f64],
) -> Result<f64> {
    let m = y.len();
    let dim = k + 1;
    let sigma = eta.exp();
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(BankdeaError::NonFiniteValue {
            context: "eval_loglik_grad_hess_eta sigma",
        });
    }
    let inv_sigma = 1.0 / sigma;
    let inv_sigma2 = inv_sigma * inv_sigma;
    let half_ln_2pi = 0.5 * (2.0 * PI).ln();

    let mut ll_sum = 0.0_f64;
    let mut ll_comp = 0.0_f64;
    grad.fill(0.0);
    hess.fill(0.0);

    if k == 4 {
        let [b0, b1, b2, b3] = [beta[0], beta[1], beta[2], beta[3]];
        let (mut g0, mut g1, mut g2, mut g3, mut g4) =
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let (mut h00, mut h01, mut h02, mut h03, mut h04) =
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let (mut h11, mut h12, mut h13, mut h14) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let (mut h22, mut h23, mut h24) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (mut h33, mut h34) = (0.0_f64, 0.0_f64);
        let mut h44 = 0.0_f64;

        for (i, &yi) in y.iter().enumerate().take(m) {
            let z_row = &z_slice[i * 4..i * 4 + 4];
            let [z0, z1, z2, z3] = [z_row[0], z_row[1], z_row[2], z_row[3]];
            let zb = (z0 * b0 + z1 * b1) + (z2 * b2 + z3 * b3);
            let a_i = (zb - c) * inv_sigma;
            let (ll_i, g_b, g_e, h_bb, h_be, h_ee) = if a_i >= -5.0 {
                let e_i = (yi - zb) * inv_sigma;
                let (pdf_a, log_phi_a, cdf) = if a_i >= 5.0 {
                    let (pdf, tail) = std_normal_pdf_and_cdf(-a_i);
                    (pdf, (-tail).ln_1p(), 1.0 - tail)
                } else {
                    let (pdf, c_val) = std_normal_pdf_and_cdf(a_i);
                    (pdf, c_val.ln(), c_val)
                };
                let lam = pdf_a / cdf;
                let kap = (lam * (a_i + lam)).clamp(0.0, 1.0);
                let omk = (1.0 - kap).max(0.0);

                let ll_i = -half_ln_2pi - eta - 0.5 * e_i * e_i - log_phi_a;
                let g_b = (e_i - lam) * inv_sigma;
                let g_e = e_i * e_i - 1.0 + a_i * lam;
                let h_bb = omk * inv_sigma2;
                let h_be = -(2.0 * e_i - lam + a_i * kap) * inv_sigma;
                let h_ee = -2.0 * e_i * e_i - a_i * lam + a_i * a_i * kap;
                (ll_i, g_b, g_e, h_bb, h_be, h_ee)
            } else {
                let x = -a_i;
                let d = (yi - c) * inv_sigma;
                let h1 = laplace_tail_cf(x, 1);
                let h2 = laplace_tail_cf(x, 2);
                let h3 = laplace_tail_cf(x, 3);
                let omk = (h1 * (h2 - h1)).max(0.0);
                let t_cf = (h1 * h2 * (h3 - h1)).max(0.0);

                let ll_i = -eta - 0.5 * d * d - d * x + (x + h1).ln();
                let g_b = (d - h1) * inv_sigma;
                let g_e = d * d + 2.0 * d * x - 1.0 - x * h1;
                let h_bb = omk * inv_sigma2;
                let h_be = -(2.0 * d - t_cf) * inv_sigma;
                let h_ee = -2.0 * d * d - 4.0 * d * x + x * t_cf;
                (ll_i, g_b, g_e, h_bb, h_be, h_ee)
            };

            let t = ll_sum + ll_i;
            if ll_sum.abs() >= ll_i.abs() {
                ll_comp += (ll_sum - t) + ll_i;
            } else {
                ll_comp += (ll_i - t) + ll_sum;
            }
            ll_sum = t;

            g0 += g_b * z0;
            g1 += g_b * z1;
            g2 += g_b * z2;
            g3 += g_b * z3;
            g4 += g_e;

            h04 += h_be * z0;
            h14 += h_be * z1;
            h24 += h_be * z2;
            h34 += h_be * z3;
            h44 += h_ee;

            let wz0 = h_bb * z0;
            h00 -= wz0 * z0;
            h01 -= wz0 * z1;
            h02 -= wz0 * z2;
            h03 -= wz0 * z3;

            let wz1 = h_bb * z1;
            h11 -= wz1 * z1;
            h12 -= wz1 * z2;
            h13 -= wz1 * z3;

            let wz2 = h_bb * z2;
            h22 -= wz2 * z2;
            h23 -= wz2 * z3;

            h33 -= h_bb * z3 * z3;
        }

        grad[0] = g0;
        grad[1] = g1;
        grad[2] = g2;
        grad[3] = g3;
        grad[4] = g4;

        hess[0] = h00;
        hess[1] = h01;
        hess[2] = h02;
        hess[3] = h03;
        hess[4] = h04;
        hess[5] = h01;
        hess[6] = h11;
        hess[7] = h12;
        hess[8] = h13;
        hess[9] = h14;
        hess[10] = h02;
        hess[11] = h12;
        hess[12] = h22;
        hess[13] = h23;
        hess[14] = h24;
        hess[15] = h03;
        hess[16] = h13;
        hess[17] = h23;
        hess[18] = h33;
        hess[19] = h34;
        hess[20] = h04;
        hess[21] = h14;
        hess[22] = h24;
        hess[23] = h34;
        hess[24] = h44;

        let log_lik = ll_sum + ll_comp;
        if !log_lik.is_finite() {
            return Err(BankdeaError::NonFiniteValue {
                context: "eval_loglik_grad_hess_eta log_likelihood",
            });
        }
        return Ok(log_lik);
    }

    for (i, &yi) in y.iter().enumerate().take(m) {
        let z_row = &z_slice[i * k..(i + 1) * k];
        let zb = dot_fast4(z_row, beta);
        let a_i = (zb - c) * inv_sigma;
        let (ll_i, g_beta_coef, g_eta_i, h_bb_weight, h_b_eta_coef, h_eta_eta_i) = if a_i >= -5.0 {
            let e_i = (yi - zb) * inv_sigma;
            // Single CDF + single PDF evaluation replaces 4 redundant erfc_accurate calls.
            let (pdf_a, log_phi_a, cdf) = if a_i >= 5.0 {
                let (pdf, tail) = std_normal_pdf_and_cdf(-a_i);
                (pdf, (-tail).ln_1p(), 1.0 - tail)
            } else {
                let (pdf, c_val) = std_normal_pdf_and_cdf(a_i);
                (pdf, c_val.ln(), c_val)
            };
            let lam = pdf_a / cdf;
            let kap = (lam * (a_i + lam)).clamp(0.0, 1.0);
            let omk = (1.0 - kap).max(0.0);

            let ll_i = -half_ln_2pi - eta - 0.5 * e_i * e_i - log_phi_a;
            let g_b = (e_i - lam) * inv_sigma;
            let g_e = e_i * e_i - 1.0 + a_i * lam;
            let h_bb = omk * inv_sigma2;
            let h_be = -(2.0 * e_i - lam + a_i * kap) * inv_sigma;
            let h_ee = -2.0 * e_i * e_i - a_i * lam + a_i * a_i * kap;
            (ll_i, g_b, g_e, h_bb, h_be, h_ee)
        } else {
            // Exact cancellation-free tail algebra for a_i = -x_i < -5, d_i = (y_i - c) / sigma >= 0.
            // Uses h_1(x + h_2) = 1 and h_2(x + h_3) = 2 to eliminate catastrophic cancellation
            // in both x*omk - h_1 = -t_cf and x*h_1 - x^2*omk = x*t_cf where t_cf = h_1*h_2*(h_3 - h_1).
            let x = -a_i;
            let d = (yi - c) * inv_sigma;
            let h1 = laplace_tail_cf(x, 1);
            let h2 = laplace_tail_cf(x, 2);
            let h3 = laplace_tail_cf(x, 3);
            let omk = (h1 * (h2 - h1)).max(0.0);
            let t_cf = (h1 * h2 * (h3 - h1)).max(0.0);

            let ll_i = -eta - 0.5 * d * d - d * x + (x + h1).ln();
            let g_b = (d - h1) * inv_sigma;
            let g_e = d * d + 2.0 * d * x - 1.0 - x * h1;
            let h_bb = omk * inv_sigma2;
            let h_be = -(2.0 * d - t_cf) * inv_sigma;
            let h_ee = -2.0 * d * d - 4.0 * d * x + x * t_cf;
            (ll_i, g_b, g_e, h_bb, h_be, h_ee)
        };

        // Compensated log-likelihood accumulation.
        let t = ll_sum + ll_i;
        if ll_sum.abs() >= ll_i.abs() {
            ll_comp += (ll_sum - t) + ll_i;
        } else {
            ll_comp += (ll_i - t) + ll_sum;
        }
        ll_sum = t;

        for j in 0..k {
            let zj = z_row[j];
            grad[j] += g_beta_coef * zj;
            hess[j * dim + k] += h_b_eta_coef * zj;
            let h_bb_zj = h_bb_weight * zj;
            let row_off = j * dim;
            for l in j..k {
                hess[row_off + l] -= h_bb_zj * z_row[l];
            }
        }
        grad[k] += g_eta_i;
        hess[k * dim + k] += h_eta_eta_i;
    }

    // Mirror upper triangle to lower triangle for exact symmetry.
    for j in 0..dim {
        for l in (j + 1)..dim {
            hess[l * dim + j] = hess[j * dim + l];
        }
    }

    let log_lik = ll_sum + ll_comp;
    if !log_lik.is_finite() {
        return Err(BankdeaError::NonFiniteValue {
            context: "eval_loglik_grad_hess_eta log_likelihood",
        });
    }

    Ok(log_lik)
}

/// Evaluates only the log-likelihood in $(\beta, \eta)$ coordinates for fast line search.
fn eval_loglik_eta(y: &[f64], z_slice: &[f64], k: usize, c: f64, beta: &[f64], eta: f64) -> f64 {
    let m = y.len();
    let sigma = eta.exp();
    if !sigma.is_finite() || sigma <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let inv_sigma = 1.0 / sigma;
    let half_ln_2pi = 0.5 * (2.0 * PI).ln();

    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    if k == 4 {
        let [b0, b1, b2, b3] = [beta[0], beta[1], beta[2], beta[3]];
        for (i, &yi) in y.iter().enumerate().take(m) {
            let z_row = &z_slice[i * 4..i * 4 + 4];
            let zb = (z_row[0] * b0 + z_row[1] * b1) + (z_row[2] * b2 + z_row[3] * b3);
            let a_i = (zb - c) * inv_sigma;
            let ll_i = if a_i >= -5.0 {
                let e_i = (yi - zb) * inv_sigma;
                -half_ln_2pi - eta - 0.5 * e_i * e_i - std_normal_log_cdf(a_i)
            } else {
                let x = -a_i;
                let d = (yi - c) * inv_sigma;
                let h1 = laplace_tail_cf(x, 1);
                -eta - 0.5 * d * d - d * x + (x + h1).ln()
            };
            if !ll_i.is_finite() {
                return f64::NEG_INFINITY;
            }
            let t = sum + ll_i;
            if sum.abs() >= ll_i.abs() {
                comp += (sum - t) + ll_i;
            } else {
                comp += (ll_i - t) + sum;
            }
            sum = t;
        }
        return sum + comp;
    }
    for (i, &yi) in y.iter().enumerate().take(m) {
        let z_row = &z_slice[i * k..(i + 1) * k];
        let zb = dot_fast4(z_row, beta);
        let a_i = (zb - c) * inv_sigma;
        let ll_i = if a_i >= -5.0 {
            let e_i = (yi - zb) * inv_sigma;
            -half_ln_2pi - eta - 0.5 * e_i * e_i - std_normal_log_cdf(a_i)
        } else {
            let x = -a_i;
            let d = (yi - c) * inv_sigma;
            let h1 = laplace_tail_cf(x, 1);
            -eta - 0.5 * d * d - d * x + (x + h1).ln()
        };
        if !ll_i.is_finite() {
            return f64::NEG_INFINITY;
        }
        let t = sum + ll_i;
        if sum.abs() >= ll_i.abs() {
            comp += (sum - t) + ll_i;
        } else {
            comp += (ll_i - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Transforms a $(k + 1) \times (k + 1)$ symmetric covariance matrix from QR-orthonormalized
/// $(\gamma, \sigma)$ coordinates back to original $(\beta, \sigma)$ coordinates via
/// $C_Z = T^{-1} C_Q (T^\top)^{-1}$ where $T = \operatorname{diag}(R, 1)$, avoiding condition-number
/// squaring of $Z^\top Z$.
fn transform_cov_from_qr(qr: &QrFactorization, cov_q: &DenseMatrix) -> Result<DenseMatrix> {
    let k = qr.ncols();
    let dim = k + 1;
    let cq = cov_q.as_slice();

    // Step 1: M = T^{-1} C_Q (solve R m_j[0..k] = c_j[0..k] for each column j).
    let mut m_mat = vec![0.0_f64; dim * dim];
    let mut col_rhs = vec![0.0_f64; k];
    let mut col_sol = vec![0.0_f64; k];
    for j in 0..dim {
        for i in 0..k {
            col_rhs[i] = cq[i * dim + j];
        }
        qr.solve_r_into(&col_rhs, &mut col_sol)?;
        for i in 0..k {
            m_mat[i * dim + j] = col_sol[i];
        }
        m_mat[k * dim + j] = cq[k * dim + j];
    }

    // Step 2: C_Z = M (T^T)^{-1} (solve R row_sol = m_row[0..k] for each row i).
    let mut cz = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        for j in 0..k {
            col_rhs[j] = m_mat[i * dim + j];
        }
        qr.solve_r_into(&col_rhs, &mut col_sol)?;
        for j in 0..k {
            cz[i * dim + j] = col_sol[j];
        }
        cz[i * dim + k] = m_mat[i * dim + k];
    }

    // Enforce exact floating-point symmetry.
    for i in 0..dim {
        for j in (i + 1)..dim {
            let avg = 0.5 * (cz[i * dim + j] + cz[j * dim + i]);
            cz[i * dim + j] = avg;
            cz[j * dim + i] = avg;
        }
    }

    DenseMatrix::from_row_major(dim, dim, cz)
}

/// Checks whether the constant vector $\mathbf{1}_m$ lies in the column space of orthonormal $Q$
/// ($\|\mathbf{1}_m - Q Q^\top \mathbf{1}_m\|_\infty \le 10^{-10}$), validating that an
/// intercept-only null model is strictly nested for the omnibus LR test.
fn colspace_contains_ones(q: &DenseMatrix) -> Result<bool> {
    let m = q.nrows();
    let ones = vec![1.0_f64; m];
    let coeffs = q.xt_y(&ones)?;
    let proj = q.mat_vec(&coeffs)?;
    let max_err = proj
        .iter()
        .fold(0.0_f64, |acc, &v| acc.max((1.0 - v).abs()));
    Ok(max_err <= 1e-10)
}

/// Evaluates the asymptotic covariance $[-H(\hat{\theta}, \hat{\sigma})]^{-1}$ in $(\theta, \sigma)$
/// coordinates from flat Hessian/gradient buffers in $(\theta, \eta = \ln \sigma)$.
fn compute_original_covariance(
    hess_eta: &[f64],
    grad_eta: &[f64],
    k: usize,
    sigma: f64,
) -> Result<(DenseMatrix, Vec<f64>, f64)> {
    let dim = k + 1;
    let inv_sigma = 1.0 / sigma;
    let inv_sigma2 = inv_sigma * inv_sigma;

    // Chain rule from (beta, eta) to (beta, sigma):
    // H_bb(orig) = H_bb(eta)
    // H_bs(orig) = (1/sigma) * H_be(eta)
    // H_ss(orig) = (1/sigma^2) * (H_ee(eta) - g_eta)
    let mut neg_h = DenseMatrix::zeros(dim, dim)?;
    let nh = neg_h.as_mut_slice();

    for j in 0..k {
        for l in 0..k {
            nh[j * dim + l] = -hess_eta[j * dim + l];
        }
        let bs = -hess_eta[j * dim + k] * inv_sigma;
        nh[j * dim + k] = bs;
        nh[k * dim + j] = bs;
    }
    nh[k * dim + k] = -(hess_eta[k * dim + k] - grad_eta[k]) * inv_sigma2;

    let cov = match CholeskyFactorization::factorize(&neg_h) {
        Ok(chol) => chol.inverse()?,
        Err(_) => LuFactorization::factorize(&neg_h)?.inverse()?,
    };

    let mut se_beta = Vec::with_capacity(k);
    for j in 0..k {
        let v = cov.get(j, j)?;
        se_beta.push(if v > 0.0 { v.sqrt() } else { f64::NAN });
    }
    let v_sig = cov.get(k, k)?;
    let se_sigma = if v_sig > 0.0 { v_sig.sqrt() } else { f64::NAN };

    Ok((cov, se_beta, se_sigma))
}

/// Runs the zero-allocation damped Newton–Raphson solver in `ws` starting from `(ws.beta, ws.eta)`.
///
/// Returns `(log_lik, iterations, grad_norm, converged)`.
fn run_newton_mle_into(
    y: &[f64],
    z_slice: &[f64],
    config: &TruncRegConfig,
    ws: &mut TruncRegWorkspace,
) -> Result<(f64, usize, f64, bool)> {
    let k = ws.k;
    let dim = ws.dim;
    let c = config.truncation_point;

    let mut log_lik = eval_loglik_grad_hess_eta_into(
        y,
        z_slice,
        k,
        c,
        &ws.beta,
        ws.eta,
        &mut ws.grad,
        &mut ws.hess,
    )?;

    let mut converged = false;
    let mut iterations = 0usize;
    let mut grad_norm = f64::INFINITY;

    for iter in 1..=config.max_iterations {
        iterations = iter;
        grad_norm = ws.grad.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if grad_norm <= config.grad_tol {
            converged = true;
            break;
        }

        // Build negated Hessian -H in-place.
        let mut max_diag = 0.0_f64;
        for idx in 0..(dim * dim) {
            ws.neg_h[idx] = -ws.hess[idx];
        }
        for j in 0..dim {
            let d = ws.neg_h[j * dim + j].abs();
            if d > max_diag {
                max_diag = d;
            }
        }

        let mut dir_ok = false;
        let mut dir_deriv = -1.0_f64;
        if CholeskyFactorization::factorize_slice_into(dim, &ws.neg_h, &mut ws.chol_lower).is_ok()
            && CholeskyFactorization::solve_lower_into(
                dim,
                &ws.chol_lower,
                &ws.grad,
                &mut ws.chol_y,
                &mut ws.step_dir,
            )
            .is_ok()
        {
            let dd = dot_fast4(&ws.grad, &ws.step_dir);
            if dd.is_finite() && dd > 0.0 {
                dir_deriv = dd;
                dir_ok = true;
            }
        }

        if !dir_ok {
            // Levenberg-Marquardt diagonal damping until (-H + mu I) is SPD and g^T p > 0.
            let mut mu = 1e-6 * max_diag.max(1.0);
            for _ in 0..24 {
                ws.damped.copy_from_slice(&ws.neg_h);
                for j in 0..dim {
                    ws.damped[j * dim + j] += mu;
                }
                if CholeskyFactorization::factorize_slice_into(dim, &ws.damped, &mut ws.chol_lower)
                    .is_ok()
                    && CholeskyFactorization::solve_lower_into(
                        dim,
                        &ws.chol_lower,
                        &ws.grad,
                        &mut ws.chol_y,
                        &mut ws.step_dir,
                    )
                    .is_ok()
                {
                    let dd = dot_fast4(&ws.grad, &ws.step_dir);
                    if dd.is_finite() && dd > 0.0 {
                        dir_deriv = dd;
                        dir_ok = true;
                        break;
                    }
                }
                mu *= 10.0;
            }
            if !dir_ok {
                // Steepest ascent fallback.
                let g_l2 = dot_fast4(&ws.grad, &ws.grad).sqrt();
                if g_l2 <= 0.0 || !g_l2.is_finite() {
                    break;
                }
                let inv_g = 1.0 / g_l2;
                for j in 0..dim {
                    ws.step_dir[j] = ws.grad[j] * inv_g;
                }
                dir_deriv = g_l2;
            }
        }

        // Armijo backtracking line search.
        let mut alpha = 1.0_f64;
        if ws.step_dir[k].abs() > 3.0 {
            alpha = (3.0 / ws.step_dir[k].abs()).min(1.0);
        }
        let mut accepted = false;
        let mut have_cand_gh = false;
        let mut cand_ll = f64::NEG_INFINITY;
        let mut next_eta = ws.eta;

        for ls_step in 0..45 {
            for j in 0..k {
                ws.next_beta[j] = ws.beta[j] + alpha * ws.step_dir[j];
            }
            next_eta = (ws.eta + alpha * ws.step_dir[k]).clamp(-20.0, 20.0);

            if ls_step == 0 {
                // Fast path: evaluate log-likelihood, gradient, and Hessian together on the first
                // trial step so accepted full Newton steps skip a duplicate pass over erfc/exp/ln.
                if let Ok(ll_new) = eval_loglik_grad_hess_eta_into(
                    y,
                    z_slice,
                    k,
                    c,
                    &ws.next_beta,
                    next_eta,
                    &mut ws.cand_grad,
                    &mut ws.cand_hess,
                ) {
                    if ll_new.is_finite() && ll_new >= log_lik + 1e-4 * alpha * dir_deriv {
                        accepted = true;
                        have_cand_gh = true;
                        cand_ll = ll_new;
                        break;
                    }
                    if (alpha - 1.0).abs() < 1e-15
                        && ll_new.is_finite()
                        && ll_new >= log_lik - 1e-12 * (1.0 + log_lik.abs())
                    {
                        let cand_gn = ws
                            .cand_grad
                            .iter()
                            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                        if cand_gn < grad_norm {
                            accepted = true;
                            have_cand_gh = true;
                            cand_ll = ll_new;
                            break;
                        }
                    }
                }
            } else {
                let ll_new = eval_loglik_eta(y, z_slice, k, c, &ws.next_beta, next_eta);
                if ll_new.is_finite() && ll_new >= log_lik + 1e-4 * alpha * dir_deriv {
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }

        if !accepted {
            if grad_norm <= config.grad_tol * 1e3 {
                converged = true;
            }
            break;
        }

        let mut step_inf = (next_eta - ws.eta).abs();
        for j in 0..k {
            let diff = (ws.next_beta[j] - ws.beta[j]).abs();
            if diff > step_inf {
                step_inf = diff;
            }
        }
        ws.beta.copy_from_slice(&ws.next_beta);
        ws.eta = next_eta;

        if have_cand_gh {
            log_lik = cand_ll;
            std::mem::swap(&mut ws.grad, &mut ws.cand_grad);
            std::mem::swap(&mut ws.hess, &mut ws.cand_hess);
        } else {
            log_lik = eval_loglik_grad_hess_eta_into(
                y,
                z_slice,
                k,
                c,
                &ws.beta,
                ws.eta,
                &mut ws.grad,
                &mut ws.hess,
            )?;
        }
        grad_norm = ws.grad.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

        if grad_norm <= config.grad_tol && step_inf <= config.step_tol {
            converged = true;
            break;
        }
        if step_inf <= 1e-14 && grad_norm <= 1e-7 * (1.0 + log_lik.abs().min(1e3)) {
            converged = true;
            break;
        }
    }

    Ok((log_lik, iterations, grad_norm, converged))
}

fn validate_trunc_reg_config(config: &TruncRegConfig) -> Result<()> {
    if !config.truncation_point.is_finite()
        || !config.grad_tol.is_finite()
        || config.grad_tol <= 0.0
        || !config.step_tol.is_finite()
        || config.step_tol <= 0.0
        || !config.boundary_tol.is_finite()
        || config.boundary_tol < 0.0
        || config.max_iterations == 0
    {
        return Err(BankdeaError::InvalidConfig(
            "TruncRegConfig tolerances must be finite/positive and max_iterations > 0".to_string(),
        ));
    }
    Ok(())
}

fn fit_truncated_normal_internal(
    y: &[f64],
    z: &DenseMatrix,
    config: &TruncRegConfig,
    warm_start: Option<(&[f64], f64)>,
    compute_cov: bool,
) -> Result<TruncRegResult> {
    validate_trunc_reg_config(config)?;
    let m = y.len();
    let k = z.ncols();
    if m == 0 || k == 0 {
        return Err(BankdeaError::EmptyDataset);
    }
    if z.nrows() != m {
        return Err(BankdeaError::DimensionMismatch {
            expected: m,
            actual: z.nrows(),
            context: "fit_left_truncated_normal_mle rows",
        });
    }
    if m <= k + 1 {
        return Err(BankdeaError::InsufficientObservations {
            required: k + 2,
            actual: m,
            context: "fit_left_truncated_normal_mle degrees of freedom",
        });
    }
    for &yi in y {
        if !yi.is_finite() {
            return Err(BankdeaError::NonFiniteValue {
                context: "fit_left_truncated_normal_mle y",
            });
        }
        if yi < config.truncation_point - 1e-12 {
            return Err(BankdeaError::InvalidInput(format!(
                "observation {yi} lies below truncation point {}",
                config.truncation_point
            )));
        }
    }

    // Thin Householder QR orthonormalization Z = Q R (exact linear reparameterization gamma = R beta,
    // Q gamma == Z beta): eliminates condition-number squaring in Newton Hessian and covariance inversion,
    // and enforces full column rank of Z cleanly.
    let qr = QrFactorization::factorize(z)?;
    let q_mat = qr.q_matrix()?;

    let dim = k + 1;
    let mut ws = TruncRegWorkspace::new(k);
    if let Some((b0, s0)) = warm_start {
        if b0.len() == k && s0.is_finite() && s0 > 0.0 {
            let gamma0 = qr.mul_r(b0)?;
            ws.beta.copy_from_slice(&gamma0);
            ws.eta = s0.ln();
        } else {
            let gamma0 = q_mat.xt_y(y)?;
            let fitted = q_mat.mat_vec(&gamma0)?;
            let mut ssr = 0.0_f64;
            for i in 0..m {
                let r = y[i] - fitted[i];
                ssr += r * r;
            }
            let sigma0 = (ssr / ((m - k) as f64)).sqrt().max(1e-3);
            ws.beta.copy_from_slice(&gamma0);
            ws.eta = sigma0.ln();
        }
    } else {
        let gamma0 = q_mat.xt_y(y)?;
        let fitted = q_mat.mat_vec(&gamma0)?;
        let mut ssr = 0.0_f64;
        for i in 0..m {
            let r = y[i] - fitted[i];
            ssr += r * r;
        }
        let sigma0 = (ssr / ((m - k) as f64)).sqrt().max(1e-3);
        ws.beta.copy_from_slice(&gamma0);
        ws.eta = sigma0.ln();
    }

    let (log_lik, iterations, grad_norm, converged) =
        run_newton_mle_into(y, q_mat.as_slice(), config, &mut ws)?;

    let gamma_hat = ws.beta.clone();
    let beta_hat = qr.solve_r(&gamma_hat)?;
    let sigma = ws.eta.exp();
    let dof = m - k - 1;
    let n_params = (k + 1) as f64;
    let aic = -2.0 * log_lik + 2.0 * n_params;
    let bic = -2.0 * log_lik + n_params * (m as f64).ln();

    let (
        covariance,
        std_errors_beta,
        std_error_sigma,
        z_stats_beta,
        p_values_beta,
        sandwich_covariance,
        robust_std_errors_beta,
        robust_std_error_sigma,
        robust_z_stats_beta,
        robust_p_values_beta,
        lr_statistic,
        lr_p_value,
    ) = if compute_cov {
        // Compute inverse observed information in well-conditioned Q-coordinates, then map via T^{-1} C_Q T^{-T}.
        let (cov_q, _, _) = compute_original_covariance(&ws.hess, &ws.grad, k, sigma)?;
        let cov = transform_cov_from_qr(&qr, &cov_q)?;
        let mut se_b = Vec::with_capacity(k);
        for j in 0..k {
            let v = cov.get(j, j)?;
            se_b.push(if v > 0.0 { v.sqrt() } else { f64::NAN });
        }
        let v_sig = cov.get(k, k)?;
        let se_s = if v_sig > 0.0 { v_sig.sqrt() } else { f64::NAN };
        let (z_b, p_b) = compute_normal_wald_stats(&beta_hat, &se_b);

        // HC1 QML sandwich computed in Q-coordinates and transformed via T^{-1} S_Q T^{-T} (no kappa(Z)^2 loss).
        let scores_q =
            compute_observation_scores(y, &q_mat, config.truncation_point, &gamma_hat, sigma)?;
        let meat_q = scores_q.xt_x()?;
        let mut sand_q = cov_q.mat_mul(&meat_q)?.mat_mul(&cov_q)?;
        let hc1_scale = (m as f64) / (dof as f64);
        for v in sand_q.as_mut_slice() {
            *v *= hc1_scale;
        }
        let sand = transform_cov_from_qr(&qr, &sand_q)?;
        let mut rob_se_b = Vec::with_capacity(k);
        for j in 0..k {
            let v = sand.get(j, j)?;
            rob_se_b.push(if v > 0.0 { v.sqrt() } else { f64::NAN });
        }
        let v_rs = sand.get(k, k)?;
        let rob_se_s = if v_rs > 0.0 { v_rs.sqrt() } else { f64::NAN };
        let (rob_z_b, rob_p_b) = compute_normal_wald_stats(&beta_hat, &rob_se_b);

        // Omnibus LR test against intercept-only model is valid iff 1_m lies in col(Z) and k > 1.
        let (lr_stat, lr_pv) = if k > 1 && colspace_contains_ones(&q_mat)? {
            let ones = DenseMatrix::from_row_major(m, 1, vec![1.0_f64; m])?;
            if let Ok(null_fit) = fit_truncated_normal_internal(y, &ones, config, None, false) {
                if null_fit.converged && null_fit.log_likelihood.is_finite() {
                    let stat = (2.0 * (log_lik - null_fit.log_likelihood)).max(0.0);
                    let pv = chi2_sf(stat, (k - 1) as f64)?;
                    (Some(stat), Some(pv))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        (
            cov, se_b, se_s, z_b, p_b, sand, rob_se_b, rob_se_s, rob_z_b, rob_p_b, lr_stat, lr_pv,
        )
    } else {
        (
            DenseMatrix::zeros(dim, dim)?,
            vec![0.0; k],
            0.0,
            vec![0.0; k],
            vec![1.0; k],
            DenseMatrix::zeros(dim, dim)?,
            vec![0.0; k],
            0.0,
            vec![0.0; k],
            vec![1.0; k],
            None,
            None,
        )
    };

    Ok(TruncRegResult {
        beta: beta_hat,
        sigma,
        log_likelihood: log_lik,
        std_errors_beta,
        std_error_sigma,
        z_stats_beta,
        p_values_beta,
        covariance,
        sandwich_covariance,
        robust_std_errors_beta,
        robust_std_error_sigma,
        robust_z_stats_beta,
        robust_p_values_beta,
        aic,
        bic,
        lr_statistic,
        lr_p_value,
        n_obs: m,
        dof,
        iterations,
        grad_norm,
        converged,
    })
}

fn compute_normal_wald_stats(beta: &[f64], std_errors: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut z_stats = Vec::with_capacity(beta.len());
    let mut p_vals = Vec::with_capacity(beta.len());
    for (&b, &se) in beta.iter().zip(std_errors.iter()) {
        if se.is_finite() && se > 0.0 {
            let z = b / se;
            let pv = (2.0 * std_normal_cdf(-z.abs())).clamp(0.0, 1.0);
            z_stats.push(z);
            p_vals.push(pv);
        } else {
            z_stats.push(f64::NAN);
            p_vals.push(f64::NAN);
        }
    }
    (z_stats, p_vals)
}

/// Computes the $M \times (k + 1)$ matrix of observation-level score contributions
/// $g_i(\beta, \sigma) = (\partial \ell_i / \partial \beta^\top, \partial \ell_i / \partial \sigma)^\top$
/// using cancellation-free tail expressions for $a_i < -5$.
fn compute_observation_scores(
    y: &[f64],
    z: &DenseMatrix,
    c: f64,
    beta: &[f64],
    sigma: f64,
) -> Result<DenseMatrix> {
    let m = y.len();
    let k = z.ncols();
    let dim = k + 1;
    let inv_sigma = 1.0 / sigma;
    let z_slice = z.as_slice();
    let mut scores = vec![0.0_f64; m * dim];

    for (i, &yi) in y.iter().enumerate().take(m) {
        let z_row = &z_slice[i * k..(i + 1) * k];
        let zb = dot_fast4(z_row, beta);
        let a_i = (zb - c) * inv_sigma;
        let (g_b_coef, g_sigma_i) = if a_i >= -5.0 {
            let e_i = (yi - zb) * inv_sigma;
            let lam = inv_mills_ratio(a_i);
            (
                (e_i - lam) * inv_sigma,
                (e_i * e_i - 1.0 + a_i * lam) * inv_sigma,
            )
        } else {
            let x = -a_i;
            let d = (yi - c) * inv_sigma;
            let h1 = laplace_tail_cf(x, 1);
            (
                (d - h1) * inv_sigma,
                (d * d + 2.0 * d * x - 1.0 - x * h1) * inv_sigma,
            )
        };
        let row_out = &mut scores[i * dim..(i + 1) * dim];
        for j in 0..k {
            row_out[j] = g_b_coef * z_row[j];
        }
        row_out[k] = g_sigma_i;
    }

    DenseMatrix::from_row_major(m, dim, scores)
}

/// Computes Cameron–Gelbach–Miller small-sample-corrected cluster-robust sandwich
/// standard errors and $t_{G-1}$ $p$-values for a fitted [`TruncRegResult`].
pub fn cluster_robust_trunc_reg_inference(
    fit: &TruncRegResult,
    y: &[f64],
    z: &DenseMatrix,
    cluster_ids: &[String],
    truncation_point: f64,
) -> Result<ClusterRobustInference> {
    let m = y.len();
    let k = z.ncols();
    let dim = k + 1;
    if z.nrows() != m || cluster_ids.len() != m || fit.beta.len() != k {
        return Err(BankdeaError::DimensionMismatch {
            expected: m,
            actual: cluster_ids.len(),
            context: "cluster_robust_trunc_reg_inference",
        });
    }
    if fit.covariance.nrows() != dim || fit.covariance.ncols() != dim {
        return Err(BankdeaError::DimensionMismatch {
            expected: dim,
            actual: fit.covariance.nrows(),
            context: "cluster_robust_trunc_reg_inference covariance",
        });
    }
    if !truncation_point.is_finite() || !fit.sigma.is_finite() || fit.sigma <= 0.0 {
        return Err(BankdeaError::InvalidInput(
            "cluster_robust_trunc_reg_inference requires finite truncation_point and sigma > 0"
                .to_string(),
        ));
    }
    if y.iter().any(|v| !v.is_finite())
        || z.as_slice().iter().any(|v| !v.is_finite())
        || fit.beta.iter().any(|v| !v.is_finite())
    {
        return Err(BankdeaError::NonFiniteValue {
            context: "cluster_robust_trunc_reg_inference inputs",
        });
    }
    for &yi in y {
        if yi < truncation_point - 1e-12 {
            return Err(BankdeaError::InvalidInput(format!(
                "observation {yi} lies below truncation point {truncation_point}"
            )));
        }
    }
    if m <= k + 1 {
        return Err(BankdeaError::InsufficientObservations {
            required: k + 2,
            actual: m,
            context: "cluster_robust_trunc_reg_inference observations",
        });
    }

    let scores = compute_observation_scores(y, z, truncation_point, &fit.beta, fit.sigma)?;
    let mut cluster_map: std::collections::BTreeMap<&str, Vec<f64>> =
        std::collections::BTreeMap::new();
    for (i, cid) in cluster_ids.iter().enumerate().take(m) {
        let entry = cluster_map
            .entry(cid.as_str())
            .or_insert_with(|| vec![0.0_f64; dim]);
        let s_row = scores.row(i)?;
        for j in 0..dim {
            entry[j] += s_row[j];
        }
    }

    let g_clusters = cluster_map.len();
    if g_clusters < 2 {
        return Err(BankdeaError::InsufficientObservations {
            required: 2,
            actual: g_clusters,
            context: "cluster_robust_trunc_reg_inference distinct clusters",
        });
    }

    let mut meat = DenseMatrix::zeros(dim, dim)?;
    for sum_vec in cluster_map.values() {
        for j in 0..dim {
            for l in j..dim {
                let v = meat.get(j, l)? + sum_vec[j] * sum_vec[l];
                meat.set(j, l, v)?;
                if j != l {
                    meat.set(l, j, v)?;
                }
            }
        }
    }

    let cgm_scale = ((g_clusters as f64) / ((g_clusters - 1) as f64))
        * (((m - 1) as f64) / ((m - k - 1) as f64));
    let mut cov = fit.covariance.mat_mul(&meat)?.mat_mul(&fit.covariance)?;
    for v in cov.as_mut_slice() {
        *v *= cgm_scale;
    }

    let mut std_errors_beta = Vec::with_capacity(k);
    let mut t_stats_beta = Vec::with_capacity(k);
    let mut p_values_beta = Vec::with_capacity(k);
    let df_cluster = (g_clusters - 1) as f64;

    for (j, &beta_j) in fit.beta.iter().enumerate().take(k) {
        let vj = cov.get(j, j)?;
        if vj.is_finite() && vj > 0.0 {
            let se = vj.sqrt();
            let t_stat = beta_j / se;
            let pv = student_t_two_sided_pvalue(t_stat, df_cluster)?;
            std_errors_beta.push(se);
            t_stats_beta.push(t_stat);
            p_values_beta.push(pv);
        } else {
            std_errors_beta.push(f64::NAN);
            t_stats_beta.push(f64::NAN);
            p_values_beta.push(f64::NAN);
        }
    }

    let vs = cov.get(k, k)?;
    let std_error_sigma = if vs.is_finite() && vs > 0.0 {
        vs.sqrt()
    } else {
        f64::NAN
    };

    Ok(ClusterRobustInference {
        n_clusters: g_clusters,
        covariance: cov,
        std_errors_beta,
        std_error_sigma,
        t_stats_beta,
        p_values_beta,
    })
}

/// Evaluates the left-truncated normal log-likelihood $\ell(\beta, \sigma)$,
/// analytical gradient $\nabla_{(\beta, \sigma)} \ell \in \mathbb{R}^{k+1}$, and
/// analytical Hessian $H_{(\beta, \sigma)} \in \mathbb{R}^{(k+1) \times (k+1)}$
/// for $y_i = z_i^\top \beta + \varepsilon_i \ge c$.
pub fn truncated_normal_loglik_grad_hess(
    y: &[f64],
    z: &DenseMatrix,
    truncation_point: f64,
    beta: &[f64],
    sigma: f64,
) -> Result<(f64, Vec<f64>, DenseMatrix)> {
    let m = y.len();
    let k = z.ncols();
    if m == 0 || k == 0 {
        return Err(BankdeaError::EmptyDataset);
    }
    if z.nrows() != m {
        return Err(BankdeaError::DimensionMismatch {
            expected: m,
            actual: z.nrows(),
            context: "truncated_normal_loglik_grad_hess rows",
        });
    }
    if beta.len() != k {
        return Err(BankdeaError::DimensionMismatch {
            expected: k,
            actual: beta.len(),
            context: "truncated_normal_loglik_grad_hess beta",
        });
    }
    if !truncation_point.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
        return Err(BankdeaError::InvalidInput(format!(
            "invalid truncation_point ({truncation_point}) or sigma ({sigma})"
        )));
    }
    for &yi in y {
        if !yi.is_finite() {
            return Err(BankdeaError::NonFiniteValue {
                context: "truncated_normal_loglik_grad_hess y",
            });
        }
        if yi < truncation_point - 1e-12 {
            return Err(BankdeaError::InvalidInput(format!(
                "observation {yi} lies below truncation point {truncation_point}"
            )));
        }
    }
    for &v in z.as_slice() {
        if !v.is_finite() {
            return Err(BankdeaError::NonFiniteValue {
                context: "truncated_normal_loglik_grad_hess z",
            });
        }
    }
    for &bj in beta {
        if !bj.is_finite() {
            return Err(BankdeaError::NonFiniteValue {
                context: "truncated_normal_loglik_grad_hess beta",
            });
        }
    }

    let dim = k + 1;
    let eta = sigma.ln();
    let mut grad_eta = vec![0.0_f64; dim];
    let mut hess_eta = vec![0.0_f64; dim * dim];
    let ll = eval_loglik_grad_hess_eta_into(
        y,
        z.as_slice(),
        k,
        truncation_point,
        beta,
        eta,
        &mut grad_eta,
        &mut hess_eta,
    )?;

    let inv_sigma = 1.0 / sigma;
    let inv_sigma2 = inv_sigma * inv_sigma;
    let mut grad = vec![0.0_f64; dim];
    grad[..k].copy_from_slice(&grad_eta[..k]);
    grad[k] = grad_eta[k] * inv_sigma;

    let mut hess_mat = DenseMatrix::zeros(dim, dim)?;
    let h = hess_mat.as_mut_slice();
    for j in 0..k {
        for l in 0..k {
            h[j * dim + l] = hess_eta[j * dim + l];
        }
        let h_bs = hess_eta[j * dim + k] * inv_sigma;
        h[j * dim + k] = h_bs;
        h[k * dim + j] = h_bs;
    }
    h[k * dim + k] = (hess_eta[k * dim + k] - grad_eta[k]) * inv_sigma2;

    Ok((ll, grad, hess_mat))
}

/// Fits a left-truncated normal regression model $y_i = z_i^\top \beta + \varepsilon_i \ge c$
/// by damped Newton–Raphson MLE with exact analytical gradient and Hessian.
pub fn fit_left_truncated_normal_mle(
    y: &[f64],
    z: &DenseMatrix,
    config: &TruncRegConfig,
) -> Result<TruncRegResult> {
    fit_truncated_normal_internal(y, z, config, None, true)
}

fn subset_design_matrix(z: &DenseMatrix, indices: &[usize]) -> Result<DenseMatrix> {
    let k = z.ncols();
    let mut data = Vec::with_capacity(indices.len() * k);
    for &idx in indices {
        data.extend_from_slice(z.row(idx)?);
    }
    DenseMatrix::from_row_major(indices.len(), k, data)
}

fn summarize_parameter_bootstrap(
    name: String,
    estimate: f64,
    draws: &[f64],
    alpha: f64,
) -> Result<CoefficientInference> {
    if draws.len() < 2 {
        return Err(BankdeaError::InsufficientObservations {
            required: 2,
            actual: draws.len(),
            context: "summarize_parameter_bootstrap",
        });
    }
    let mut acc = WelfordAccumulator::new();
    let mut n_reflected_le_0 = 0usize;
    let mut n_reflected_ge_0 = 0usize;
    for &v in draws {
        acc.push(v);
        let reflected = 2.0 * estimate - v;
        if reflected <= 0.0 {
            n_reflected_le_0 += 1;
        }
        if reflected >= 0.0 {
            n_reflected_ge_0 += 1;
        }
    }
    let bootstrap_mean = acc.mean().unwrap_or(estimate);
    let bootstrap_bias = bootstrap_mean - estimate;
    let bootstrap_std_err = acc.sample_variance().unwrap_or(0.0).sqrt();

    let mut sorted = draws.to_vec();
    let p_lo = 0.5 * alpha;
    let p_hi = 1.0 - p_lo;
    let quantile_lower = quantile_type7(&mut sorted, p_lo)?;
    let quantile_upper = quantile_type7_presorted(&sorted, p_hi)?;
    let ci_lower = 2.0 * estimate - quantile_upper;
    let ci_upper = 2.0 * estimate - quantile_lower;

    let min_tail = n_reflected_le_0.min(n_reflected_ge_0);
    let p_value_two_sided =
        (2.0 * ((min_tail as f64) + 1.0) / ((draws.len() as f64) + 1.0)).min(1.0);

    Ok(CoefficientInference {
        name,
        estimate,
        bootstrap_mean,
        bootstrap_bias,
        bootstrap_std_err,
        ci_lower,
        ci_upper,
        quantile_lower,
        quantile_upper,
        p_value_two_sided,
    })
}

/// Runs the parametric truncated normal bootstrap (used by both Algorithm #1 and Stage 2 of Algorithm #2)
/// using QR-orthonormalized coordinates and zero-allocation thread-local [`TruncRegWorkspace`] buffers.
#[allow(clippy::too_many_arguments)]
fn run_parametric_trunc_bootstrap(
    z: &DenseMatrix,
    beta_hat: &[f64],
    sigma_hat: f64,
    replications: usize,
    seed: u64,
    stream_id: u64,
    num_threads: usize,
    trunc_cfg: &TruncRegConfig,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let m = z.nrows();
    let k = z.ncols();
    let c = trunc_cfg.truncation_point;
    let threads = resolve_num_threads(num_threads).min(replications).max(1);
    let qr = QrFactorization::factorize(z)?;
    let q_mat = qr.q_matrix()?;
    let gamma_hat = qr.mul_r(beta_hat)?;
    let mu_vec = q_mat.mat_vec(&gamma_hat)?;
    let q_slice = q_mat.as_slice();
    let eta_hat = sigma_hat.ln();

    let chunk_size = replications.div_ceil(threads);
    // Flat contiguous buffers: betas_flat[rep * k + j], sigmas_flat[rep] (NaN if non-converged).
    let mut betas_flat = vec![f64::NAN; replications * k];
    let mut sigmas_flat = vec![f64::NAN; replications];

    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(threads);
        for (tid, (b_chunk, s_chunk)) in betas_flat
            .chunks_mut(chunk_size * k)
            .zip(sigmas_flat.chunks_mut(chunk_size))
            .enumerate()
        {
            let start = tid * chunk_size;
            let mu_ref = &mu_vec;
            let gamma_ref = &gamma_hat;
            let qr_ref = &qr;
            handles.push(scope.spawn(move || -> Result<()> {
                let mut y_star = vec![0.0_f64; m];
                let mut beta_back = vec![0.0_f64; k];
                let mut ws = TruncRegWorkspace::new(k);

                for (offset, (b_out, s_out)) in b_chunk
                    .chunks_exact_mut(k)
                    .zip(s_chunk.iter_mut())
                    .enumerate()
                {
                    let rep = start + offset;
                    let mut rng = Xoshiro256PlusPlus::for_replication(seed, stream_id, rep);
                    for i in 0..m {
                        y_star[i] = rng.next_left_truncated_normal(mu_ref[i], sigma_hat, c)?;
                    }
                    ws.beta.copy_from_slice(gamma_ref);
                    ws.eta = eta_hat;
                    if let Ok((_, _, _, converged)) =
                        run_newton_mle_into(&y_star, q_slice, trunc_cfg, &mut ws)
                    {
                        let sig = ws.eta.exp();
                        if converged
                            && sig.is_finite()
                            && qr_ref.solve_r_into(&ws.beta, &mut beta_back).is_ok()
                            && beta_back.iter().all(|v| v.is_finite())
                        {
                            b_out.copy_from_slice(&beta_back);
                            *s_out = sig;
                        }
                    }
                }
                Ok(())
            }));
        }

        for h in handles {
            match h.join() {
                Ok(res) => res?,
                Err(_) => {
                    return Err(BankdeaError::NumericalFailure(
                        "worker thread panicked during SW07 parametric bootstrap".to_string(),
                    ));
                }
            }
        }
        Ok(())
    })?;

    // Compact valid converged replications into flat column-major coef_draws (k * n_valid) and sigmas.
    let n_valid = sigmas_flat.iter().filter(|v| v.is_finite()).count();
    let mut coef_draws_flat = Vec::with_capacity(k * n_valid);
    for j in 0..k {
        for rep in 0..replications {
            if sigmas_flat[rep].is_finite() {
                coef_draws_flat.push(betas_flat[rep * k + j]);
            }
        }
    }
    let sigmas: Vec<f64> = sigmas_flat.into_iter().filter(|v| v.is_finite()).collect();

    Ok((coef_draws_flat, sigmas))
}

#[inline]
fn farrell_to_delta(score: f64, orientation: Orientation) -> f64 {
    match orientation {
        Orientation::Input => 1.0 / score,
        Orientation::Output => score,
    }
}

/// Executes Simar & Wilson (2007) Algorithm #1 (single bootstrap truncated regression)
/// in parallel using `std::thread::scope`.
pub fn simar_wilson_2007_algorithm1(
    dataset: &DeaDataset,
    env: &EnvironmentalData,
    config: &Algorithm1Config,
) -> Result<Algorithm1Result> {
    if dataset.n_dmus() != env.n_obs() {
        return Err(BankdeaError::DimensionMismatch {
            expected: dataset.n_dmus(),
            actual: env.n_obs(),
            context: "simar_wilson_2007_algorithm1 DMU vs environmental row count",
        });
    }
    if config.replications < 2 {
        return Err(BankdeaError::InvalidConfig(format!(
            "Algorithm #1 replications must be at least 2, got {}",
            config.replications
        )));
    }
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(BankdeaError::InvalidConfig(format!(
            "Algorithm #1 alpha must lie in (0, 1), got {}",
            config.alpha
        )));
    }

    let n = dataset.n_dmus();
    let k = env.n_covariates();
    let threads = resolve_num_threads(config.num_threads);

    // 1. Solve Stage 1 DEA for all N DMUs to obtain delta_i >= 1.
    let scores_opt = solve_stage1_scores_with_self_basis(
        dataset,
        dataset,
        config.orientation,
        config.rts,
        &config.simplex,
        threads,
    )?;
    let mut deltas = Vec::with_capacity(n);
    for (i, opt) in scores_opt.into_iter().enumerate() {
        let s = opt.ok_or_else(|| BankdeaError::LpInfeasible {
            context: format!("SW07 Alg #1 DEA DMU {i}"),
        })?;
        deltas.push(farrell_to_delta(s, config.orientation));
    }

    // 2. Interior subset M = |{i : delta_i > c + eps_bnd}|.
    let threshold = config.trunc_reg.truncation_point + config.trunc_reg.boundary_tol;
    let interior_indices: Vec<usize> = (0..n).filter(|&i| deltas[i] > threshold).collect();
    let n_interior = interior_indices.len();
    if n_interior <= k + 1 {
        return Err(BankdeaError::InsufficientObservations {
            required: k + 2,
            actual: n_interior,
            context: "SW07 Alg #1 interior observations",
        });
    }
    let y_int: Vec<f64> = interior_indices.iter().map(|&i| deltas[i]).collect();
    let z_int = subset_design_matrix(env.matrix(), &interior_indices)?;

    // 3. Truncated normal MLE on interior subset.
    let mle = fit_left_truncated_normal_mle(&y_int, &z_int, &config.trunc_reg)?;
    if !mle.converged {
        return Err(BankdeaError::ConvergenceFailure {
            iterations: mle.iterations,
            residual: mle.grad_norm,
            context: "SW07 Alg #1 truncated normal MLE",
        });
    }

    // 4. Parametric bootstrap L replications.
    let (coef_draws, sigma_draws) = run_parametric_trunc_bootstrap(
        &z_int,
        &mle.beta,
        mle.sigma,
        config.replications,
        config.seed,
        0x5357_3230_3037_0001,
        config.num_threads,
        &config.trunc_reg,
    )?;
    let valid_replications = sigma_draws.len();
    if valid_replications < 2 {
        return Err(BankdeaError::InsufficientObservations {
            required: 2,
            actual: valid_replications,
            context: "SW07 Alg #1 converged bootstrap replications",
        });
    }

    // 5. Inference summaries.
    let mut coefficients = Vec::with_capacity(k);
    for (j, name) in env.covariate_names().iter().enumerate() {
        let draws_j = &coef_draws[j * valid_replications..(j + 1) * valid_replications];
        coefficients.push(summarize_parameter_bootstrap(
            name.clone(),
            mle.beta[j],
            draws_j,
            config.alpha,
        )?);
    }
    let sigma_inference =
        summarize_parameter_bootstrap("sigma".to_string(), mle.sigma, &sigma_draws, config.alpha)?;

    Ok(Algorithm1Result {
        mle,
        coefficients,
        sigma_inference,
        n_total: n,
        n_interior,
        valid_replications,
        alpha: config.alpha,
    })
}

/// Executes Simar & Wilson (2007) Algorithm #2 (double bootstrap bias-corrected DEA +
/// truncated regression) in parallel using `std::thread::scope`.
pub fn simar_wilson_2007_algorithm2(
    dataset: &DeaDataset,
    env: &EnvironmentalData,
    config: &Algorithm2Config,
) -> Result<Algorithm2Result> {
    if dataset.n_dmus() != env.n_obs() {
        return Err(BankdeaError::DimensionMismatch {
            expected: dataset.n_dmus(),
            actual: env.n_obs(),
            context: "simar_wilson_2007_algorithm2 DMU vs environmental row count",
        });
    }
    if config.l1_replications < 2 || config.l2_replications < 2 {
        return Err(BankdeaError::InvalidConfig(format!(
            "Algorithm #2 requires l1 >= 2 and l2 >= 2, got l1={}, l2={}",
            config.l1_replications, config.l2_replications
        )));
    }
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(BankdeaError::InvalidConfig(format!(
            "Algorithm #2 alpha must lie in (0, 1), got {}",
            config.alpha
        )));
    }

    let n = dataset.n_dmus();
    let m_in = dataset.n_inputs();
    let s_out = dataset.n_outputs();
    let k = env.n_covariates();
    let c = config.trunc_reg.truncation_point;
    let threads = resolve_num_threads(config.num_threads);

    // 1. Original Stage 1 DEA inefficiency scores delta_i >= 1 & optimal bases for L1 warm-starts.
    let (orig_scores_opt, orig_bases, _) = solve_stage1_scores_and_bases_with_self_basis(
        dataset,
        dataset,
        config.orientation,
        config.rts,
        &config.simplex,
        threads,
        true,
    )?;
    let mut original_delta = Vec::with_capacity(n);
    for (i, opt) in orig_scores_opt.into_iter().enumerate() {
        let s = opt.ok_or_else(|| BankdeaError::LpInfeasible {
            context: format!("SW07 Alg #2 original DEA DMU {i}"),
        })?;
        original_delta.push(farrell_to_delta(s, config.orientation));
    }

    // 2. Stage 1 initial truncated normal MLE on interior DMUs.
    let threshold = c + config.trunc_reg.boundary_tol;
    let interior_indices: Vec<usize> = (0..n).filter(|&i| original_delta[i] > threshold).collect();
    let n_stage1_interior = interior_indices.len();
    if n_stage1_interior <= k + 1 {
        return Err(BankdeaError::InsufficientObservations {
            required: k + 2,
            actual: n_stage1_interior,
            context: "SW07 Alg #2 stage 1 interior observations",
        });
    }
    let y_s1: Vec<f64> = interior_indices
        .iter()
        .map(|&i| original_delta[i])
        .collect();
    let z_s1 = subset_design_matrix(env.matrix(), &interior_indices)?;
    let stage1_mle = fit_left_truncated_normal_mle(&y_s1, &z_s1, &config.trunc_reg)?;
    if !stage1_mle.converged {
        return Err(BankdeaError::ConvergenceFailure {
            iterations: stage1_mle.iterations,
            residual: stage1_mle.grad_norm,
            context: "SW07 Alg #2 stage 1 truncated normal MLE",
        });
    }

    // 3. First-stage bootstrap (L1 replications) across all N DMUs in parallel
    //    with zero-allocation thread-local DEA workspaces and flat output buffers.
    let l1 = config.l1_replications;
    let l1_threads = threads.min(l1).max(1);
    let mu_all = env.matrix().mat_vec(&stage1_mle.beta)?;
    let x_orig = dataset.inputs_slice();
    let y_orig = dataset.outputs_slice();
    let frontier_seed: Vec<usize> = (0..n)
        .filter(|&i| (original_delta[i] - 1.0).abs() <= 1e-6)
        .collect();

    let chunk_size = l1.div_ceil(l1_threads);
    let mut l1_deltas_flat = vec![f64::NAN; l1 * n];
    let use_hull = n >= 48 && (m_in + s_out + usize::from(config.rts != ReturnsToScale::Crs)) <= 32;
    let k_init = if n >= 128 { 32 } else { 0 };

    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(l1_threads);
        for (tid, out_chunk) in l1_deltas_flat.chunks_mut(chunk_size * n).enumerate() {
            let start = tid * chunk_size;
            let mu_ref = &mu_all;
            let orig_delta_ref = &original_delta;
            let orig_bases_ref = &orig_bases;
            let seed_ref = &frontier_seed;
            let sigma_s1 = stage1_mle.sigma;

            handles.push(scope.spawn(move || -> Result<()> {
                let mut delta_star = vec![0.0_f64; n];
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
                        m_in,
                        s_out,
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
                        m_in,
                        s_out,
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
                    + m_in
                    + s_out
                    + usize::from(matches!(
                        config.rts,
                        ReturnsToScale::Nirs | ReturnsToScale::Ndrs
                    ));

                for (offset, rep_out) in out_chunk.chunks_exact_mut(n).enumerate() {
                    let b = start + offset;
                    let mut rng =
                        Xoshiro256PlusPlus::for_replication(config.seed, 0x5357_3230_3037_0002, b);
                    for j in 0..n {
                        delta_star[j] = rng.next_left_truncated_normal(mu_ref[j], sigma_s1, c)?;
                    }

                    // Update pseudo-dataset (X_b*, Y_b*) in-place per SW07 Algorithm #2 Step 3.
                    if let Some(ref mut hws) = hull_ws {
                        for j in 0..n {
                            let ratio = match config.orientation {
                                Orientation::Input => delta_star[j] / orig_delta_ref[j],
                                Orientation::Output => orig_delta_ref[j] / delta_star[j],
                            };
                            ratios[j] = ratio;
                            match config.orientation {
                                Orientation::Input => {
                                    let off = j * m_in;
                                    scale_copy_fast4(
                                        ratio,
                                        &x_orig[off..off + m_in],
                                        &mut pseudo_buf[off..off + m_in],
                                    );
                                }
                                Orientation::Output => {
                                    let off = j * s_out;
                                    scale_copy_fast4(
                                        ratio,
                                        &y_orig[off..off + s_out],
                                        &mut pseudo_buf[off..off + s_out],
                                    );
                                }
                            }
                        }
                        rank_idx.sort_unstable_by(|&a, &b_idx| {
                            delta_star[a].total_cmp(&delta_star[b_idx])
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
                            let cmp = |&a: &usize, &b_idx: &usize| {
                                delta_star[a].total_cmp(&delta_star[b_idx])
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
                                    let ratio = delta_star[j] / orig_delta_ref[j];
                                    let off = j * m_in;
                                    scale_copy_fast4(
                                        ratio,
                                        &x_orig[off..off + m_in],
                                        &mut pseudo_buf[off..off + m_in],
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
                                    let ratio = orig_delta_ref[j] / delta_star[j];
                                    let off = j * s_out;
                                    scale_copy_fast4(
                                        ratio,
                                        &y_orig[off..off + s_out],
                                        &mut pseudo_buf[off..off + s_out],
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
                    if config.orientation == Orientation::Input {
                        for val in rep_out.iter_mut() {
                            if val.is_finite() && *val > 0.0 {
                                *val = 1.0 / *val;
                            } else {
                                *val = f64::NAN;
                            }
                        }
                    }
                }
                Ok(())
            }));
        }

        for h in handles {
            match h.join() {
                Ok(res) => res?,
                Err(_) => {
                    return Err(BankdeaError::NumericalFailure(
                        "worker thread panicked during SW07 Alg #2 L1 bootstrap".to_string(),
                    ));
                }
            }
        }
        Ok(())
    })?;

    // 4. Bias-corrected inefficiency scores across all N DMUs.
    let mut bias = Vec::with_capacity(n);
    let mut bias_corrected_delta = Vec::with_capacity(n);
    let mut vals = Vec::with_capacity(l1);
    for i in 0..n {
        vals.clear();
        for b in 0..l1 {
            let v = l1_deltas_flat[b * n + i];
            if v.is_finite() {
                vals.push(v);
            }
        }
        if vals.is_empty() {
            return Err(BankdeaError::InsufficientObservations {
                required: 1,
                actual: 0,
                context: "SW07 Alg #2 L1 valid draws per DMU",
            });
        }
        let mean_star = kahan_sum(&vals) / (vals.len() as f64);
        let b_i = mean_star - original_delta[i];
        let bc_i = 2.0 * original_delta[i] - mean_star;
        bias.push(b_i);
        bias_corrected_delta.push(bc_i);
    }

    // 5. Stage 2 truncated normal MLE on all observations with bias_corrected_delta > c.
    let stage2_indices: Vec<usize> = (0..n)
        .filter(|&i| bias_corrected_delta[i] > c + 1e-12)
        .collect();
    let n_stage2_used = stage2_indices.len();
    if n_stage2_used <= k + 1 {
        return Err(BankdeaError::InsufficientObservations {
            required: k + 2,
            actual: n_stage2_used,
            context: "SW07 Alg #2 stage 2 observations",
        });
    }
    let y_s2: Vec<f64> = stage2_indices
        .iter()
        .map(|&i| bias_corrected_delta[i])
        .collect();
    let z_s2 = subset_design_matrix(env.matrix(), &stage2_indices)?;

    let stage2_mle = fit_truncated_normal_internal(
        &y_s2,
        &z_s2,
        &config.trunc_reg,
        Some((&stage1_mle.beta, stage1_mle.sigma)),
        true,
    )?;
    if !stage2_mle.converged {
        return Err(BankdeaError::ConvergenceFailure {
            iterations: stage2_mle.iterations,
            residual: stage2_mle.grad_norm,
            context: "SW07 Alg #2 stage 2 truncated normal MLE",
        });
    }

    // 6. Second-stage parametric bootstrap (L2 replications).
    let (coef_draws, sigma_draws) = run_parametric_trunc_bootstrap(
        &z_s2,
        &stage2_mle.beta,
        stage2_mle.sigma,
        config.l2_replications,
        config.seed,
        0x5357_3230_3037_0003,
        config.num_threads,
        &config.trunc_reg,
    )?;
    let l2_valid_replications = sigma_draws.len();
    if l2_valid_replications < 2 {
        return Err(BankdeaError::InsufficientObservations {
            required: 2,
            actual: l2_valid_replications,
            context: "SW07 Alg #2 converged L2 replications",
        });
    }

    // 7. Double-bootstrap inference summaries.
    let mut coefficients = Vec::with_capacity(k);
    for (j, name) in env.covariate_names().iter().enumerate() {
        let draws_j = &coef_draws[j * l2_valid_replications..(j + 1) * l2_valid_replications];
        coefficients.push(summarize_parameter_bootstrap(
            name.clone(),
            stage2_mle.beta[j],
            draws_j,
            config.alpha,
        )?);
    }
    let sigma_inference = summarize_parameter_bootstrap(
        "sigma".to_string(),
        stage2_mle.sigma,
        &sigma_draws,
        config.alpha,
    )?;

    Ok(Algorithm2Result {
        stage1_mle,
        stage2_mle,
        original_delta,
        bias,
        bias_corrected_delta,
        coefficients,
        sigma_inference,
        n_total: n,
        n_stage1_interior,
        n_stage2_used,
        l1_replications: l1,
        l2_valid_replications,
        alpha: config.alpha,
    })
}
