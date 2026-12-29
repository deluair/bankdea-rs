//! CCR (CRS), BCC (VRS), NIRS, and NDRS Data Envelopment Analysis models:
//! two-stage exact efficiency scores, slacks, peers, dual multipliers, scale efficiency,
//! and Färe–Grosskopf–Lovell returns-to-scale classification.

use crate::data::DeaDataset;
use crate::error::{BankdeaError, Result};
use crate::linalg::{
    dot_fast4, dot_small, f_dist_sf, geometric_mean, kahan_sum, WelfordAccumulator,
};
use crate::rng::Xoshiro256StarStar;
use crate::simplex::{
    ftran_from_inv_b, init_dea_basis_inv_and_xb, rebuild_inv_b_from_lu,
    sherman_morrison_update_inv_b, vec_inf_norm, ConstraintSense, DeaAnalyticBasis, LpProblem,
    LpSense, LpStatus, SimplexConfig, SimplexScratch, SimplexSolver, StandardSimplexWorkspace,
    ACTIVE_CAP,
};

/// Radial projection orientation of a DEA model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Orientation {
    /// Input-oriented contraction: Farrell $\hat{\theta}_i \in (0, 1]$, Shephard $\hat{D}_I = 1/\hat{\theta}_i \ge 1$.
    Input,
    /// Output-oriented expansion: Farrell $\hat{\phi}_i \ge 1$, Shephard $\hat{D}_O = 1/\hat{\phi}_i \in (0, 1]$.
    Output,
}

/// Returns-to-scale technology specification for DEA intensity constraints $\Lambda_{\text{RTS}}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReturnsToScale {
    /// Constant Returns to Scale (CCR, Charnes–Cooper–Rhodes 1978): $\lambda \ge 0$.
    Crs,
    /// Variable Returns to Scale (BCC, Banker–Charnes–Cooper 1984): $\mathbf{1}^\top \lambda = 1, \lambda \ge 0$.
    Vrs,
    /// Non-Increasing Returns to Scale: $\mathbf{1}^\top \lambda \le 1, \lambda \ge 0$.
    Nirs,
    /// Non-Decreasing Returns to Scale: $\mathbf{1}^\top \lambda \ge 1, \lambda \ge 0$.
    Ndrs,
}

/// Local Returns-to-Scale classification via Färe, Grosskopf & Lovell (1985, 1994).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RtsClassification {
    /// Constant returns to scale (operating at Most Productive Scale Size, $\text{SE}_i = 1$).
    Constant,
    /// Increasing returns to scale (sub-optimal scale; too small).
    Increasing,
    /// Decreasing returns to scale (supra-optimal scale; too large).
    Decreasing,
}

/// Configuration for [`solve_dea`], [`solve_dea_against_reference`], and [`solve_scale_efficiency`].
#[derive(Debug, Clone)]
pub struct DeaConfig {
    /// Input- or output-oriented radial optimization.
    pub orientation: Orientation,
    /// Returns-to-scale frontier assumption.
    pub rts: ReturnsToScale,
    /// Whether to run Stage 2 max-slack LP for exact slacks, targets, and Pareto–Koopmans status.
    pub compute_slacks: bool,
    /// Whether to compute CRS/VRS/NIRS scale efficiency and local RTS classification.
    pub compute_rts_classification: bool,
    /// Minimum intensity $\lambda_j^*$ to report a DMU as an active peer (default `1e-9`).
    pub peer_tol: f64,
    /// Tolerance for classifying radial efficiency score as equal to `1.0` (default `1e-9`).
    pub efficiency_tol: f64,
    /// Tolerance for classifying total slack as zero for strong efficiency (default `1e-9`).
    pub slack_tol: f64,
    /// Tolerance for comparing CRS, VRS, and NIRS scores in RTS classification (default `1e-7`).
    pub rts_tol: f64,
    /// Worker thread count (`0` = automatic via `std::thread::available_parallelism`).
    pub num_threads: usize,
    /// Underlying Revised Simplex LP solver configuration.
    pub simplex: SimplexConfig,
}

impl Default for DeaConfig {
    fn default() -> Self {
        Self {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Vrs,
            compute_slacks: true,
            compute_rts_classification: false,
            peer_tol: 1e-9,
            efficiency_tol: 1e-9,
            slack_tol: 1e-9,
            rts_tol: 1e-7,
            num_threads: 0,
            simplex: SimplexConfig::default(),
        }
    }
}

/// Active reference peer weight $\lambda_j^* > \tau_{\text{peer}}$ for an evaluated DMU.
#[derive(Debug, Clone)]
pub struct PeerWeight {
    /// Zero-based index of the reference peer DMU.
    pub dmu_index: usize,
    /// Identifier of the reference peer DMU.
    pub dmu_id: String,
    /// Optimal intensity weight $\lambda_j^*$.
    pub weight: f64,
}

/// Complete DEA evaluation record for a single DMU.
#[derive(Debug, Clone)]
pub struct DeaDmuResult {
    /// Zero-based DMU index.
    pub dmu_index: usize,
    /// DMU identifier.
    pub dmu_id: String,
    /// Farrell radial efficiency score ($\hat{\theta}_i \in (0, 1]$ input; $\hat{\phi}_i \ge 1$ output).
    pub score: f64,
    /// Shephard distance function ($\hat{D}_I = 1/\hat{\theta}_i \ge 1$ input; $\hat{D}_O = 1/\hat{\phi}_i \in (0, 1]$ output).
    pub shephard_distance: f64,
    /// Unified $\ge 1$ inefficiency measure $\hat{\delta}_i$ used in Simar & Wilson (2007).
    pub inefficiency_delta: f64,
    /// `true` iff radial score equals `1.0` within `efficiency_tol`.
    pub is_weakly_efficient: bool,
    /// `true` iff weakly efficient AND scale-invariant normalized slack
    /// $\sum_r s_r^{-*}/\max_j x_{rj} + \sum_k s_k^{+*}/\max_j y_{kj} \le$ `slack_tol`
    /// (Pareto–Koopmans efficient).
    pub is_strongly_efficient: bool,
    /// Optimal Stage 2 input slacks $s^{-*} \in \mathbb{R}_+^m$.
    pub input_slacks: Vec<f64>,
    /// Optimal Stage 2 output slacks $s^{+*} \in \mathbb{R}_+^s$.
    pub output_slacks: Vec<f64>,
    /// Total slack $\mathbf{1}_m^\top s^{-*} + \mathbf{1}_s^\top s^{+*}$.
    pub total_slack: f64,
    /// Projected frontier input targets $x_i^* = X \lambda^*$.
    pub input_targets: Vec<f64>,
    /// Projected frontier output targets $y_i^* = Y \lambda^*$.
    pub output_targets: Vec<f64>,
    /// Non-zero reference peers $E_i = \{(j, \lambda_j^*) : \lambda_j^* > \tau_{\text{peer}}\}$.
    pub peers: Vec<PeerWeight>,
    /// Optimal Stage 1 dual input multipliers $v^* \in \mathbb{R}_+^m$.
    pub input_multipliers: Vec<f64>,
    /// Optimal Stage 1 dual output multipliers $u^* \in \mathbb{R}_+^s$.
    pub output_multipliers: Vec<f64>,
    /// Optimal Stage 1 dual RTS intercept ($u_0^*$ input; $w_0^*$ output; `0.0` for CRS).
    pub rts_intercept: f64,
    /// Scale efficiency $\text{SE}_i \in (0, 1]$, populated when `compute_rts_classification = true`.
    pub scale_efficiency: Option<f64>,
    /// Local RTS classification, populated when `compute_rts_classification = true`.
    pub rts_classification: Option<RtsClassification>,
}

/// Scale efficiency and local returns-to-scale diagnostic for a single DMU.
#[derive(Debug, Clone)]
pub struct ScaleEfficiencyResult {
    /// Zero-based DMU index.
    pub dmu_index: usize,
    /// DMU identifier.
    pub dmu_id: String,
    /// Farrell radial efficiency under CRS.
    pub crs_score: f64,
    /// Farrell radial efficiency under VRS.
    pub vrs_score: f64,
    /// Farrell radial efficiency under NIRS.
    pub nirs_score: f64,
    /// Scale efficiency $\text{SE}_i \in (0, 1]$.
    pub scale_efficiency: f64,
    /// Färe–Grosskopf–Lovell returns-to-scale classification.
    pub rts: RtsClassification,
}

/// Full DEA model output across all $N$ DMUs.
#[derive(Debug, Clone)]
pub struct DeaResult {
    /// Model orientation used.
    pub orientation: Orientation,
    /// Returns-to-scale assumption used.
    pub rts: ReturnsToScale,
    /// Per-DMU detailed results.
    pub dmus: Vec<DeaDmuResult>,
    /// Arithmetic mean of Farrell scores.
    pub mean_score: f64,
    /// Geometric mean of Farrell scores.
    pub geometric_mean_score: f64,
    /// Count of weakly (Farrell) efficient DMUs.
    pub n_weakly_efficient: usize,
    /// Count of strongly (Pareto–Koopmans) efficient DMUs.
    pub n_strongly_efficient: usize,
}

pub(crate) fn resolve_num_threads(requested: usize) -> usize {
    if requested > 0 {
        requested
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    }
}

fn validate_dea_config(config: &DeaConfig) -> Result<()> {
    if !config.peer_tol.is_finite()
        || config.peer_tol < 0.0
        || !config.efficiency_tol.is_finite()
        || config.efficiency_tol < 0.0
        || !config.slack_tol.is_finite()
        || config.slack_tol < 0.0
        || !config.rts_tol.is_finite()
        || config.rts_tol < 0.0
    {
        return Err(BankdeaError::InvalidConfig(
            "DEA tolerances must be finite and non-negative".to_string(),
        ));
    }
    Ok(())
}

/// Clamps tiny floating-point LP roundoff across the exact mathematical boundary `1.0`
/// for self-evaluation ($\hat{\theta}_i \le 1$ input; $\hat{\phi}_i \ge 1$ output).
#[inline]
fn clamp_self_score(score: f64, orientation: Orientation, verify_tol: f64) -> f64 {
    match orientation {
        Orientation::Input => {
            if score > 1.0 && score <= 1.0 + verify_tol {
                1.0
            } else {
                score
            }
        }
        Orientation::Output => {
            if score < 1.0 && score >= 1.0 - verify_tol {
                1.0
            } else {
                score
            }
        }
    }
}

/// Pre-scaled shared reference frontier layout for fast batch Stage 1 DEA solves.
struct ScaledStage1Template {
    n_ref: usize,
    m: usize,
    s: usize,
    p: usize,
    q: usize,
    orientation: Orientation,
    rts: ReturnsToScale,
    in_inv: Vec<f64>,
    out_inv: Vec<f64>,
    /// Column-major matrix of size `p * q`; column `n_ref` is reserved for the radial variable.
    a_base: Vec<f64>,
    /// Row-major transpose of `a_base` (`p x q`) for 4-wide vertical SIMD full pricing.
    a_rows_base: Vec<f64>,
    c: Vec<f64>,
}

impl ScaledStage1Template {
    fn from_reference(
        reference: &DeaDataset,
        orientation: Orientation,
        rts: ReturnsToScale,
    ) -> Self {
        let n_ref = reference.n_dmus();
        let m = reference.n_inputs();
        let s = reference.n_outputs();
        let has_rts_row = rts != ReturnsToScale::Crs;
        let has_rts_slack = matches!(rts, ReturnsToScale::Nirs | ReturnsToScale::Ndrs);
        let p = m + s + usize::from(has_rts_row);
        // Columns: [0..n_ref) lambdas, [n_ref] theta/phi, [n_ref+1..+m) s-, [+s) s+, optional rts slack.
        let q = n_ref + 1 + m + s + usize::from(has_rts_slack);

        let mut in_max = vec![0.0_f64; m];
        let mut out_max = vec![0.0_f64; s];
        let x_all = reference.inputs_slice();
        let y_all = reference.outputs_slice();
        for j in 0..n_ref {
            let x_row = &x_all[j * m..(j + 1) * m];
            for r in 0..m {
                if x_row[r] > in_max[r] {
                    in_max[r] = x_row[r];
                }
            }
            let y_row = &y_all[j * s..(j + 1) * s];
            for k in 0..s {
                if y_row[k] > out_max[k] {
                    out_max[k] = y_row[k];
                }
            }
        }
        let in_inv: Vec<f64> = in_max
            .iter()
            .map(|&v| if v > 0.0 { 1.0 / v } else { 1.0 })
            .collect();
        let out_inv: Vec<f64> = out_max
            .iter()
            .map(|&v| if v > 0.0 { 1.0 / v } else { 1.0 })
            .collect();

        let mut a_base = vec![0.0_f64; p * q];
        for j in 0..n_ref {
            let col_off = j * p;
            let x_row = &x_all[j * m..(j + 1) * m];
            for r in 0..m {
                a_base[col_off + r] = x_row[r] * in_inv[r];
            }
            let y_row = &y_all[j * s..(j + 1) * s];
            for k in 0..s {
                a_base[col_off + m + k] = y_row[k] * out_inv[k];
            }
            if has_rts_row {
                a_base[col_off + m + s] = 1.0;
            }
        }

        // Input slacks s^-_r (+e_r).
        let slack_in_start = n_ref + 1;
        for r in 0..m {
            let col = slack_in_start + r;
            a_base[col * p + r] = 1.0;
        }
        // Output surpluses s^+_k (-e_{m+k}).
        let slack_out_start = slack_in_start + m;
        for k in 0..s {
            let col = slack_out_start + k;
            a_base[col * p + m + k] = -1.0;
        }
        // Optional RTS slack/surplus.
        if has_rts_slack {
            let col = slack_out_start + s;
            a_base[col * p + m + s] = match rts {
                ReturnsToScale::Nirs => 1.0,
                ReturnsToScale::Ndrs => -1.0,
                ReturnsToScale::Crs | ReturnsToScale::Vrs => 0.0,
            };
        }

        let mut a_rows_base = vec![0.0_f64; p * q];
        for j in 0..q {
            let col = &a_base[j * p..(j + 1) * p];
            for r in 0..p {
                a_rows_base[r * q + j] = col[r];
            }
        }

        let mut c = vec![0.0_f64; q];
        c[n_ref] = match orientation {
            Orientation::Input => 1.0,
            Orientation::Output => -1.0,
        };

        Self {
            n_ref,
            m,
            s,
            p,
            q,
            orientation,
            rts,
            in_inv,
            out_inv,
            a_base,
            a_rows_base,
            c,
        }
    }

    fn fill_radial_col_and_rhs(
        &self,
        radial_col: &mut [f64],
        b_local: &mut [f64],
        x_eval: &[f64],
        y_eval: &[f64],
    ) {
        let m = self.m;
        let s = self.s;
        radial_col.fill(0.0);
        b_local.fill(0.0);

        match self.orientation {
            Orientation::Input => {
                for r in 0..m {
                    radial_col[r] = -x_eval[r] * self.in_inv[r];
                }
                for k in 0..s {
                    b_local[m + k] = y_eval[k] * self.out_inv[k];
                }
            }
            Orientation::Output => {
                for r in 0..m {
                    b_local[r] = x_eval[r] * self.in_inv[r];
                }
                for k in 0..s {
                    radial_col[m + k] = -y_eval[k] * self.out_inv[k];
                }
            }
        }
        if self.rts != ReturnsToScale::Crs {
            b_local[m + s] = 1.0;
        }
    }

    /// Constructs an exact zero-Phase-I primal-feasible CRS basis for evaluating `(x_eval, y_eval)`
    /// against an arbitrary positive reference DMU `j0` in `reference` (e.g., Malmquist mixed-period LPs).
    fn build_crs_cross_basis(
        &self,
        j0: usize,
        x_ref_j0: &[f64],
        y_ref_j0: &[f64],
        x_eval: &[f64],
        y_eval: &[f64],
        init_basis: &mut [usize],
    ) -> Option<DeaAnalyticBasis> {
        if self.rts != ReturnsToScale::Crs {
            return None;
        }
        let m = self.m;
        let s = self.s;
        let col_radial = self.n_ref;
        let slack_in_start = self.n_ref + 1;
        let slack_out_start = slack_in_start + m;

        let (r0, k0) = match self.orientation {
            Orientation::Input => {
                let mut best_k = 0usize;
                let mut max_y_ratio = -1.0_f64;
                for k in 0..s {
                    let ye = y_eval[k];
                    let yr = y_ref_j0[k];
                    if ye > 0.0 {
                        if yr <= 0.0 {
                            return None;
                        }
                        let ratio = ye / yr;
                        if ratio > max_y_ratio {
                            max_y_ratio = ratio;
                            best_k = k;
                        }
                    }
                }
                if max_y_ratio <= 0.0 || !max_y_ratio.is_finite() {
                    return None;
                }
                let mut best_r = 0usize;
                let mut max_x_ratio = -1.0_f64;
                for r in 0..m {
                    let xr = x_ref_j0[r];
                    let xe = x_eval[r];
                    if xr > 0.0 {
                        if xe <= 0.0 {
                            return None;
                        }
                        let ratio = (max_y_ratio * xr) / xe;
                        if ratio > max_x_ratio {
                            max_x_ratio = ratio;
                            best_r = r;
                        }
                    }
                }
                if max_x_ratio <= 0.0 || !max_x_ratio.is_finite() {
                    return None;
                }
                (best_r, best_k)
            }
            Orientation::Output => {
                let mut best_r = 0usize;
                let mut min_x_ratio = f64::INFINITY;
                for r in 0..m {
                    let xr = x_ref_j0[r];
                    let xe = x_eval[r];
                    if xr > 0.0 {
                        if xe <= 0.0 {
                            return None;
                        }
                        let ratio = xe / xr;
                        if ratio < min_x_ratio {
                            min_x_ratio = ratio;
                            best_r = r;
                        }
                    }
                }
                if !min_x_ratio.is_finite() || min_x_ratio <= 0.0 {
                    return None;
                }
                let mut best_k = 0usize;
                let mut min_y_ratio = f64::INFINITY;
                for k in 0..s {
                    let ye = y_eval[k];
                    let yr = y_ref_j0[k];
                    if ye > 0.0 {
                        if yr <= 0.0 {
                            return None;
                        }
                        let ratio = (min_x_ratio * yr) / ye;
                        if ratio < min_y_ratio {
                            min_y_ratio = ratio;
                            best_k = k;
                        }
                    }
                }
                if !min_y_ratio.is_finite() || min_y_ratio <= 0.0 {
                    return None;
                }
                (best_r, best_k)
            }
        };

        let mut pos = 0usize;
        init_basis[pos] = col_radial;
        pos += 1;
        init_basis[pos] = j0;
        pos += 1;
        for r in 0..m {
            if r != r0 {
                init_basis[pos] = slack_in_start + r;
                pos += 1;
            }
        }
        for k in 0..s {
            if k != k0 {
                init_basis[pos] = slack_out_start + k;
                pos += 1;
            }
        }
        Some(DeaAnalyticBasis {
            is_input: self.orientation == Orientation::Input,
            has_rts_row: false,
            m,
            s,
            r0,
            k0,
            ref_col_idx: j0,
        })
    }

    /// Constructs the exact, always-invertible zero-Phase-I starting basis when DMU `self_ref_idx`
    /// in the reference frontier is either identical to `(x_eval, y_eval)` or a radial scaling
    /// of it (as in Simar-Wilson bootstrap pseudo-datasets).
    fn build_self_init_basis(
        &self,
        self_ref_idx: usize,
        x_eval: &[f64],
        y_eval: &[f64],
        init_basis: &mut [usize],
    ) -> DeaAnalyticBasis {
        let m = self.m;
        let s = self.s;
        let col_radial = self.n_ref;
        let slack_in_start = self.n_ref + 1;
        let slack_out_start = slack_in_start + m;

        let mut r0 = 0usize;
        let mut best_x = -1.0_f64;
        for r in 0..m {
            let v = x_eval[r] * self.in_inv[r];
            if v > best_x {
                best_x = v;
                r0 = r;
            }
        }
        let mut k0 = 0usize;
        let mut best_y = -1.0_f64;
        for k in 0..s {
            let v = y_eval[k] * self.out_inv[k];
            if v > best_y {
                best_y = v;
                k0 = k;
            }
        }

        let mut pos = 0usize;
        init_basis[pos] = col_radial;
        pos += 1;
        init_basis[pos] = self_ref_idx;
        pos += 1;

        match (self.orientation, self.rts) {
            (Orientation::Input, ReturnsToScale::Crs)
            | (Orientation::Output, ReturnsToScale::Crs) => {
                for r in 0..m {
                    if r != r0 {
                        init_basis[pos] = slack_in_start + r;
                        pos += 1;
                    }
                }
                for k in 0..s {
                    if k != k0 {
                        init_basis[pos] = slack_out_start + k;
                        pos += 1;
                    }
                }
            }
            (Orientation::Input, _) => {
                for r in 0..m {
                    if r != r0 {
                        init_basis[pos] = slack_in_start + r;
                        pos += 1;
                    }
                }
                for k in 0..s {
                    init_basis[pos] = slack_out_start + k;
                    pos += 1;
                }
            }
            (Orientation::Output, _) => {
                for r in 0..m {
                    init_basis[pos] = slack_in_start + r;
                    pos += 1;
                }
                for k in 0..s {
                    if k != k0 {
                        init_basis[pos] = slack_out_start + k;
                        pos += 1;
                    }
                }
            }
        }
        DeaAnalyticBasis {
            is_input: self.orientation == Orientation::Input,
            has_rts_row: self.rts != ReturnsToScale::Crs,
            m,
            s,
            r0,
            k0,
            ref_col_idx: self_ref_idx,
        }
    }
}

struct Stage1Solved {
    score: f64,
    lambdas: Vec<f64>,
    input_slacks: Vec<f64>,
    output_slacks: Vec<f64>,
    input_multipliers: Vec<f64>,
    output_multipliers: Vec<f64>,
    rts_intercept: f64,
}

fn build_stage1_lp_problem(
    reference: &DeaDataset,
    x_eval: &[f64],
    y_eval: &[f64],
    orientation: Orientation,
    rts: ReturnsToScale,
    in_inv: &[f64],
    out_inv: &[f64],
) -> Result<LpProblem> {
    let n_ref = reference.n_dmus();
    let m = reference.n_inputs();
    let s = reference.n_outputs();
    let n_vars = n_ref + 1;
    let col_radial = n_ref;

    let mut obj = vec![0.0_f64; n_vars];
    obj[col_radial] = 1.0;
    let sense = match orientation {
        Orientation::Input => LpSense::Minimize,
        Orientation::Output => LpSense::Maximize,
    };
    let mut lp = LpProblem::new(sense, obj)?;

    let x_ref = reference.inputs_slice();
    let y_ref = reference.outputs_slice();

    // Input rows: X lambda - theta x_i <= 0 (input) OR X lambda <= x_i (output).
    for r in 0..m {
        let mut row = vec![0.0_f64; n_vars];
        for j in 0..n_ref {
            row[j] = x_ref[j * m + r] * in_inv[r];
        }
        let rhs = match orientation {
            Orientation::Input => {
                row[col_radial] = -x_eval[r] * in_inv[r];
                0.0
            }
            Orientation::Output => x_eval[r] * in_inv[r],
        };
        lp.add_constraint(row, ConstraintSense::LessOrEqual, rhs)?;
    }

    // Output rows: Y lambda >= y_i (input) OR Y lambda - phi y_i >= 0 (output).
    for k in 0..s {
        let mut row = vec![0.0_f64; n_vars];
        for j in 0..n_ref {
            row[j] = y_ref[j * s + k] * out_inv[k];
        }
        let rhs = match orientation {
            Orientation::Input => y_eval[k] * out_inv[k],
            Orientation::Output => {
                row[col_radial] = -y_eval[k] * out_inv[k];
                0.0
            }
        };
        lp.add_constraint(row, ConstraintSense::GreaterOrEqual, rhs)?;
    }

    // RTS convexity row.
    match rts {
        ReturnsToScale::Crs => {}
        ReturnsToScale::Vrs => {
            let mut row = vec![1.0_f64; n_vars];
            row[col_radial] = 0.0;
            lp.add_constraint(row, ConstraintSense::Equal, 1.0)?;
        }
        ReturnsToScale::Nirs => {
            let mut row = vec![1.0_f64; n_vars];
            row[col_radial] = 0.0;
            lp.add_constraint(row, ConstraintSense::LessOrEqual, 1.0)?;
        }
        ReturnsToScale::Ndrs => {
            let mut row = vec![1.0_f64; n_vars];
            row[col_radial] = 0.0;
            lp.add_constraint(row, ConstraintSense::GreaterOrEqual, 1.0)?;
        }
    }

    Ok(lp)
}

#[allow(clippy::too_many_arguments)]
fn extract_stage1_from_full_solution(
    sol: &crate::simplex::LpSolution,
    reference: &DeaDataset,
    x_eval: &[f64],
    y_eval: &[f64],
    orientation: Orientation,
    rts: ReturnsToScale,
    in_inv: &[f64],
    out_inv: &[f64],
) -> Stage1Solved {
    let n_ref = reference.n_dmus();
    let m = reference.n_inputs();
    let s = reference.n_outputs();
    let score = sol.objective_value;
    let lambdas = sol.primal[..n_ref].to_vec();

    // Compute exact primal slacks in original units from (X lambda, Y lambda).
    let x_ref = reference.inputs_slice();
    let y_ref = reference.outputs_slice();
    let mut input_slacks = vec![0.0_f64; m];
    for r in 0..m {
        let mut x_proj = 0.0_f64;
        for (j, &lam) in lambdas.iter().enumerate() {
            if lam > 0.0 {
                x_proj += lam * x_ref[j * m + r];
            }
        }
        let target_base = match orientation {
            Orientation::Input => score * x_eval[r],
            Orientation::Output => x_eval[r],
        };
        input_slacks[r] = (target_base - x_proj).max(0.0);
    }
    let mut output_slacks = vec![0.0_f64; s];
    for k in 0..s {
        let mut y_proj = 0.0_f64;
        for (j, &lam) in lambdas.iter().enumerate() {
            if lam > 0.0 {
                y_proj += lam * y_ref[j * s + k];
            }
        }
        let target_base = match orientation {
            Orientation::Input => y_eval[k],
            Orientation::Output => score * y_eval[k],
        };
        output_slacks[k] = (y_proj - target_base).max(0.0);
    }

    let mut input_multipliers = vec![0.0_f64; m];
    let mut output_multipliers = vec![0.0_f64; s];
    let rts_intercept = match orientation {
        Orientation::Input => {
            for r in 0..m {
                input_multipliers[r] = (-sol.dual[r] * in_inv[r]).max(0.0);
            }
            for k in 0..s {
                output_multipliers[k] = (sol.dual[m + k] * out_inv[k]).max(0.0);
            }
            if rts == ReturnsToScale::Crs {
                0.0
            } else {
                -sol.dual[m + s]
            }
        }
        Orientation::Output => {
            for r in 0..m {
                input_multipliers[r] = (sol.dual[r] * in_inv[r]).max(0.0);
            }
            for k in 0..s {
                output_multipliers[k] = (-sol.dual[m + k] * out_inv[k]).max(0.0);
            }
            if rts == ReturnsToScale::Crs {
                0.0
            } else {
                sol.dual[m + s]
            }
        }
    };

    Stage1Solved {
        score,
        lambdas,
        input_slacks,
        output_slacks,
        input_multipliers,
        output_multipliers,
        rts_intercept,
    }
}

type Stage2Slacks = (Vec<f64>, Vec<f64>, Vec<f64>);

fn solve_stage2_slacks(
    dataset: &DeaDataset,
    dmu_idx: usize,
    score: f64,
    orientation: Orientation,
    rts: ReturnsToScale,
    solver: &SimplexSolver,
) -> Result<Stage2Slacks> {
    let n = dataset.n_dmus();
    let m = dataset.n_inputs();
    let s = dataset.n_outputs();
    let x_eval = dataset.dmu_inputs(dmu_idx)?;
    let y_eval = dataset.dmu_outputs(dmu_idx)?;

    let attempt = |adj_score: f64| -> Result<Option<Stage2Slacks>> {
        let n_vars = n + m + s;
        let mut obj = vec![0.0_f64; n_vars];
        for v in obj.iter_mut().skip(n) {
            *v = 1.0;
        }
        let mut lp = LpProblem::new(LpSense::Maximize, obj)?;
        let x_all = dataset.inputs_slice();
        let y_all = dataset.outputs_slice();

        for r in 0..m {
            let mut row = vec![0.0_f64; n_vars];
            for j in 0..n {
                row[j] = x_all[j * m + r];
            }
            row[n + r] = 1.0;
            let rhs = match orientation {
                Orientation::Input => adj_score * x_eval[r],
                Orientation::Output => x_eval[r],
            };
            lp.add_constraint(row, ConstraintSense::Equal, rhs)?;
        }

        for k in 0..s {
            let mut row = vec![0.0_f64; n_vars];
            for j in 0..n {
                row[j] = y_all[j * s + k];
            }
            row[n + m + k] = -1.0;
            let rhs = match orientation {
                Orientation::Input => y_eval[k],
                Orientation::Output => adj_score * y_eval[k],
            };
            lp.add_constraint(row, ConstraintSense::Equal, rhs)?;
        }

        match rts {
            ReturnsToScale::Crs => {}
            ReturnsToScale::Vrs => {
                let mut row = vec![0.0_f64; n_vars];
                for v in row.iter_mut().take(n) {
                    *v = 1.0;
                }
                lp.add_constraint(row, ConstraintSense::Equal, 1.0)?;
            }
            ReturnsToScale::Nirs => {
                let mut row = vec![0.0_f64; n_vars];
                for v in row.iter_mut().take(n) {
                    *v = 1.0;
                }
                lp.add_constraint(row, ConstraintSense::LessOrEqual, 1.0)?;
            }
            ReturnsToScale::Ndrs => {
                let mut row = vec![0.0_f64; n_vars];
                for v in row.iter_mut().take(n) {
                    *v = 1.0;
                }
                lp.add_constraint(row, ConstraintSense::GreaterOrEqual, 1.0)?;
            }
        }

        let sol = solver.solve(&lp)?;
        if sol.status == LpStatus::Optimal {
            let lambdas = sol.primal[..n].to_vec();
            let s_in: Vec<f64> = sol.primal[n..n + m].iter().map(|&v| v.max(0.0)).collect();
            let s_out: Vec<f64> = sol.primal[n + m..n + m + s]
                .iter()
                .map(|&v| v.max(0.0))
                .collect();
            Ok(Some((lambdas, s_in, s_out)))
        } else {
            Ok(None)
        }
    };

    if let Some(res) = attempt(score)? {
        return Ok(res);
    }

    // Tiny relaxation fallbacks if Stage 1 rounding made exact equality infeasible by ~1e-14..1e-11.
    for &rel_eps in &[1e-12_f64, 1e-10_f64] {
        let relaxed = match orientation {
            Orientation::Input => score * (1.0 + rel_eps),
            Orientation::Output => score * (1.0 - rel_eps),
        };
        if let Some(res) = attempt(relaxed)? {
            return Ok(res);
        }
    }

    Err(BankdeaError::NumericalFailure(format!(
        "Stage 2 max-slack LP failed to converge for DMU {dmu_idx}"
    )))
}

fn compute_targets_and_peers_from_basis(
    dataset: &DeaDataset,
    basis: &[usize],
    x_b: &[f64],
    peer_tol: f64,
) -> (Vec<f64>, Vec<f64>, Vec<PeerWeight>) {
    let n = dataset.n_dmus();
    let m = dataset.n_inputs();
    let s = dataset.n_outputs();
    let x_all = dataset.inputs_slice();
    let y_all = dataset.outputs_slice();
    let ids = dataset.dmu_ids();

    let mut input_targets = vec![0.0_f64; m];
    let mut output_targets = vec![0.0_f64; s];
    let mut peers = Vec::with_capacity(basis.len());

    for (&var, &raw_w) in basis.iter().zip(x_b.iter()) {
        if var < n {
            let w = raw_w.max(0.0);
            if w > 0.0 {
                let x_row = &x_all[var * m..(var + 1) * m];
                for r in 0..m {
                    input_targets[r] += w * x_row[r];
                }
                let y_row = &y_all[var * s..(var + 1) * s];
                for k in 0..s {
                    output_targets[k] += w * y_row[k];
                }
                if w > peer_tol {
                    peers.push(PeerWeight {
                        dmu_index: var,
                        dmu_id: ids[var].clone(),
                        weight: w,
                    });
                }
            }
        }
    }
    peers.sort_unstable_by_key(|p| p.dmu_index);

    (input_targets, output_targets, peers)
}

fn compute_targets_and_peers(
    dataset: &DeaDataset,
    lambdas: &[f64],
    peer_tol: f64,
) -> (Vec<f64>, Vec<f64>, Vec<PeerWeight>) {
    let n = dataset.n_dmus();
    let m = dataset.n_inputs();
    let s = dataset.n_outputs();
    let x_all = dataset.inputs_slice();
    let y_all = dataset.outputs_slice();
    let ids = dataset.dmu_ids();

    let mut input_targets = vec![0.0_f64; m];
    let mut output_targets = vec![0.0_f64; s];
    let mut peers = Vec::new();

    for (j, &w) in lambdas.iter().enumerate().take(n) {
        if w > 0.0 {
            let x_row = &x_all[j * m..(j + 1) * m];
            for r in 0..m {
                input_targets[r] += w * x_row[r];
            }
            let y_row = &y_all[j * s..(j + 1) * s];
            for k in 0..s {
                output_targets[k] += w * y_row[k];
            }
            if w > peer_tol {
                peers.push(PeerWeight {
                    dmu_index: j,
                    dmu_id: ids[j].clone(),
                    weight: w,
                });
            }
        }
    }

    (input_targets, output_targets, peers)
}

/// Pre-scaled shared reference frontier layout for fast zero-allocation Stage 2 max-slack LPs.
struct ScaledStage2Template {
    m: usize,
    s: usize,
    p: usize,
    q_struct: usize,
    q_total: usize,
    orientation: Orientation,
    rts: ReturnsToScale,
    in_inv: Vec<f64>,
    out_inv: Vec<f64>,
    /// Read-only flat column-major matrix (`p * q_total`), shared across all threads.
    a_base: Vec<f64>,
    /// Read-only row-major structural matrix (`p * q_struct`) for 4-wide SIMD Phase II pricing.
    a_rows_struct: Vec<f64>,
    /// Minimized objective on scaled slacks (`-1/in_inv[r]` and `-1/out_inv[k]`).
    c: Vec<f64>,
    /// Exact Phase I initial basis (uses `+e_r` input slacks and unit artificials).
    init_basis: Vec<usize>,
}

impl ScaledStage2Template {
    fn from_stage1(dataset: &DeaDataset, s1: &ScaledStage1Template) -> Self {
        let n = dataset.n_dmus();
        let m = s1.m;
        let s = s1.s;
        let p = s1.p;
        let has_rts_row = s1.rts != ReturnsToScale::Crs;
        let has_rts_slack = matches!(s1.rts, ReturnsToScale::Nirs | ReturnsToScale::Ndrs);
        // Columns: [0..n) lambdas, [n..n+m) scaled s-, [n+m..n+m+s) scaled s+, optional rts slack.
        let q_struct = n + m + s + usize::from(has_rts_slack);
        let rts_needs_art = matches!(s1.rts, ReturnsToScale::Vrs | ReturnsToScale::Ndrs);
        let n_art = s + usize::from(rts_needs_art);
        let q_total = q_struct + n_art;

        let x_all = dataset.inputs_slice();
        let y_all = dataset.outputs_slice();
        let mut a_base = vec![0.0_f64; p * q_total];
        for j in 0..n {
            let col_off = j * p;
            let x_row = &x_all[j * m..(j + 1) * m];
            for r in 0..m {
                a_base[col_off + r] = x_row[r] * s1.in_inv[r];
            }
            let y_row = &y_all[j * s..(j + 1) * s];
            for k in 0..s {
                a_base[col_off + m + k] = y_row[k] * s1.out_inv[k];
            }
            if has_rts_row {
                a_base[col_off + m + s] = 1.0;
            }
        }

        let mut c = vec![0.0_f64; q_struct];
        let mut init_basis = vec![0usize; p];
        let mut max_slack_weight = 0.0_f64;
        for &inv in s1.in_inv.iter().chain(s1.out_inv.iter()) {
            let w = 1.0 / inv;
            if w > max_slack_weight {
                max_slack_weight = w;
            }
        }
        let obj_norm = if max_slack_weight > 0.0 {
            1.0 / max_slack_weight
        } else {
            1.0
        };

        for r in 0..m {
            let col = n + r;
            a_base[col * p + r] = 1.0;
            c[col] = -(1.0 / s1.in_inv[r]) * obj_norm;
            init_basis[r] = col;
        }
        for k in 0..s {
            let col = n + m + k;
            a_base[col * p + m + k] = -1.0;
            c[col] = -(1.0 / s1.out_inv[k]) * obj_norm;
            let art_col = q_struct + k;
            a_base[art_col * p + m + k] = 1.0;
            init_basis[m + k] = art_col;
        }
        if has_rts_slack {
            let col = n + m + s;
            a_base[col * p + m + s] = match s1.rts {
                ReturnsToScale::Nirs => 1.0,
                ReturnsToScale::Ndrs => -1.0,
                ReturnsToScale::Crs | ReturnsToScale::Vrs => 0.0,
            };
        }
        if has_rts_row {
            if rts_needs_art {
                let art_col = q_struct + s;
                a_base[art_col * p + m + s] = 1.0;
                init_basis[m + s] = art_col;
            } else {
                init_basis[m + s] = n + m + s;
            }
        }

        let mut a_rows_struct = vec![0.0_f64; p * q_struct];
        for j in 0..q_struct {
            let col = &a_base[j * p..(j + 1) * p];
            for r in 0..p {
                a_rows_struct[r * q_struct + j] = col[r];
            }
        }

        Self {
            m,
            s,
            p,
            q_struct,
            q_total,
            orientation: s1.orientation,
            rts: s1.rts,
            in_inv: s1.in_inv.clone(),
            out_inv: s1.out_inv.clone(),
            a_base,
            a_rows_struct,
            c,
            init_basis,
        }
    }

    fn fill_rhs(&self, b_local: &mut [f64], x_eval: &[f64], y_eval: &[f64], score: f64) {
        let m = self.m;
        let s = self.s;
        match self.orientation {
            Orientation::Input => {
                for r in 0..m {
                    b_local[r] = score * x_eval[r] * self.in_inv[r];
                }
                for k in 0..s {
                    b_local[m + k] = y_eval[k] * self.out_inv[k];
                }
            }
            Orientation::Output => {
                for r in 0..m {
                    b_local[r] = x_eval[r] * self.in_inv[r];
                }
                for k in 0..s {
                    b_local[m + k] = score * y_eval[k] * self.out_inv[k];
                }
            }
        }
        if self.rts != ReturnsToScale::Crs {
            b_local[m + s] = 1.0;
        }
    }
}

/// Exact Dulá (2011) Frontier-Hull DEA workspace for self-evaluated and radially scaled
/// Stage 1 batches (`SW98`, `SW02`, `SW07 Alg #2 L1`, and self-DEA).
///
/// Exploits the exact radial-scaling identity:
/// - Input: $\theta^*(X_{\text{eval}}[i], Y_i; X_{\text{ref}}, Y) = r_i \, \theta^*(X_{\text{ref}}[i], Y_i; X_{\text{ref}}, Y)$
/// - Output: $\phi^*(X_i, Y_{\text{eval}}[i]; X, Y_{\text{ref}}) = r_i \, \phi^*(X_i, Y_{\text{ref}}[i]; X, Y_{\text{ref}})$
///
/// Compresses the reference frontier to an L1d-resident exact superset $F$ of extreme points
/// (`|F| ~ 110-210` for `N = 1,000, m = 3, s = 3`), drops strictly interior DMUs in Pass 1,
/// and certifies dominated DMUs in Pass 2 via dual-feasibility checks over only newly added
/// hull columns (zero pivots on most DMUs). Automatically falls back to
/// [`BootstrapDeaWorkspace`] on any numerical edge case or when `p > 32`.
pub(crate) struct HullDeaWorkspace {
    n: usize,
    m: usize,
    s: usize,
    p: usize,
    n_fixed: usize,
    col_radial: usize,
    slack_in_start: usize,
    slack_out_start: usize,
    rts_slack_col: Option<usize>,
    orientation: Orientation,
    rts: ReturnsToScale,
    has_rts_row: bool,
    initialized: bool,
    in_max: Vec<f64>,
    out_max: Vec<f64>,
    in_inv: Vec<f64>,
    out_inv: Vec<f64>,
    scaled_x: Vec<f64>,
    scaled_y: Vec<f64>,
    hull_cap: usize,
    hull_len: usize,
    hull_dmu: Vec<usize>,
    in_hull: Vec<bool>,
    orig_to_slot: Vec<usize>,
    hull_cols: Vec<f64>,
    hull_rows: Vec<f64>,
    hull_inv_norm: Vec<f64>,
    hull_max_inv_norm: f64,
    fixed_cols: Vec<f64>,
    c_fixed: Vec<f64>,
    b_local: Vec<f64>,
    basis: Vec<usize>,
    is_basic: Vec<bool>,
    p1_score: Vec<f64>,
    p1_f_len: Vec<usize>,
    p1_pi: Vec<f64>,
    p1_basis: Vec<usize>,
    scratch: SimplexScratch,
    fallback: BootstrapDeaWorkspace,
    config: SimplexConfig,
}

impl HullDeaWorkspace {
    pub(crate) fn new(
        n: usize,
        m: usize,
        s: usize,
        orientation: Orientation,
        rts: ReturnsToScale,
        simplex_config: &SimplexConfig,
        frontier_seed_cols: &[usize],
    ) -> Result<Self> {
        let has_rts_row = rts != ReturnsToScale::Crs;
        let has_rts_slack = matches!(rts, ReturnsToScale::Nirs | ReturnsToScale::Ndrs);
        let p = m + s + usize::from(has_rts_row);
        let n_fixed = 1 + m + s + usize::from(has_rts_slack);
        let col_radial = n;
        let slack_in_start = n + 1;
        let slack_out_start = slack_in_start + m;
        let rts_slack_col = has_rts_slack.then_some(slack_out_start + s);

        let mut fixed_cols = vec![0.0_f64; n_fixed * p];
        for r in 0..m {
            fixed_cols[(1 + r) * p + r] = 1.0;
        }
        for k in 0..s {
            fixed_cols[(1 + m + k) * p + m + k] = -1.0;
        }
        if has_rts_slack {
            fixed_cols[(1 + m + s) * p + m + s] = match rts {
                ReturnsToScale::Nirs => 1.0,
                ReturnsToScale::Ndrs => -1.0,
                ReturnsToScale::Crs | ReturnsToScale::Vrs => 0.0,
            };
        }

        let mut c_fixed = vec![0.0_f64; n_fixed];
        c_fixed[0] = match orientation {
            Orientation::Input => 1.0,
            Orientation::Output => -1.0,
        };

        let hull_cap = n.clamp(8, 256).next_multiple_of(8);
        // Ensure row stride is never a multiple of 4 KiB (512 f64) to avoid L1d cache set aliasing.
        let hull_cap = if hull_cap % 64 == 0 {
            hull_cap + 8
        } else {
            hull_cap
        };
        let mut hull_cols = vec![0.0_f64; hull_cap * p];
        let mut hull_rows = vec![0.0_f64; p * hull_cap];
        if has_rts_row {
            for slot in 0..hull_cap {
                hull_cols[slot * p + m + s] = 1.0;
            }
            for v in &mut hull_rows[(m + s) * hull_cap..(m + s + 1) * hull_cap] {
                *v = 1.0;
            }
        }

        let fallback = BootstrapDeaWorkspace::new(
            n,
            m,
            s,
            orientation,
            rts,
            simplex_config,
            frontier_seed_cols,
        )?;

        Ok(Self {
            n,
            m,
            s,
            p,
            n_fixed,
            col_radial,
            slack_in_start,
            slack_out_start,
            rts_slack_col,
            orientation,
            rts,
            has_rts_row,
            initialized: false,
            in_max: vec![0.0_f64; m],
            out_max: vec![0.0_f64; s],
            in_inv: vec![1.0_f64; m],
            out_inv: vec![1.0_f64; s],
            scaled_x: vec![0.0_f64; n * m],
            scaled_y: vec![0.0_f64; n * s],
            hull_cap,
            hull_len: 0,
            hull_dmu: vec![0usize; hull_cap],
            in_hull: vec![false; n],
            orig_to_slot: vec![usize::MAX; n],
            hull_cols,
            hull_rows,
            hull_inv_norm: vec![1.0_f64; hull_cap],
            hull_max_inv_norm: 1.0,
            fixed_cols,
            c_fixed,
            b_local: vec![0.0_f64; p],
            basis: vec![0usize; p],
            is_basic: vec![false; n + n_fixed],
            p1_score: vec![f64::NAN; n],
            p1_f_len: vec![0usize; n],
            p1_pi: vec![0.0_f64; n * p],
            p1_basis: vec![0usize; n * p],
            scratch: SimplexScratch::new(p),
            fallback,
            config: simplex_config.clone(),
        })
    }

    fn grow_hull_cap(&mut self) {
        let old_cap = self.hull_cap;
        let max_cap = self.n.next_multiple_of(8).max(old_cap + 8);
        let mut new_cap = (old_cap * 2).min(max_cap).next_multiple_of(8);
        if new_cap % 64 == 0 {
            new_cap += 8;
        }
        if new_cap <= old_cap {
            return;
        }
        let p = self.p;
        self.hull_dmu.resize(new_cap, 0);
        self.hull_cols.resize(new_cap * p, 0.0);
        self.hull_inv_norm.resize(new_cap, 1.0);
        let mut new_rows = vec![0.0_f64; p * new_cap];
        for r in 0..p {
            let src = &self.hull_rows[r * old_cap..r * old_cap + self.hull_len];
            let dst = &mut new_rows[r * new_cap..r * new_cap + self.hull_len];
            dst.copy_from_slice(src);
        }
        if self.has_rts_row {
            let rts_row = self.m + self.s;
            for slot in self.hull_len..new_cap {
                self.hull_cols[slot * p + rts_row] = 1.0;
            }
            for v in &mut new_rows[rts_row * new_cap + self.hull_len..(rts_row + 1) * new_cap] {
                *v = 1.0;
            }
        }
        self.hull_rows = new_rows;
        self.hull_cap = new_cap;
    }

    #[inline(always)]
    fn write_hull_slot(&mut self, slot: usize, dmu: usize) {
        let m = self.m;
        let s = self.s;
        let p = self.p;
        let cap = self.hull_cap;
        let xr = &self.scaled_x[dmu * m..(dmu + 1) * m];
        let yr = &self.scaled_y[dmu * s..(dmu + 1) * s];
        let col_off = slot * p;
        let mut sq = 0.0_f64;
        for r in 0..m {
            let v = xr[r];
            self.hull_cols[col_off + r] = v;
            self.hull_rows[r * cap + slot] = v;
            sq += v * v;
        }
        for k in 0..s {
            let v = yr[k];
            self.hull_cols[col_off + m + k] = v;
            self.hull_rows[(m + k) * cap + slot] = v;
            sq += v * v;
        }
        if self.has_rts_row {
            self.hull_cols[col_off + m + s] = 1.0;
            self.hull_rows[(m + s) * cap + slot] = 1.0;
            sq += 1.0;
        }
        let inv = if sq > 1e-24 { 1.0 / sq.sqrt() } else { 1.0 };
        self.hull_inv_norm[slot] = inv;
        if inv > self.hull_max_inv_norm {
            self.hull_max_inv_norm = inv;
        }
    }

    #[inline(always)]
    fn hull_col_slice(&self, col: usize) -> &[f64] {
        if col < self.n {
            let off = col * self.p;
            &self.hull_cols[off..off + self.p]
        } else {
            let off = (col - self.n) * self.p;
            &self.fixed_cols[off..off + self.p]
        }
    }

    #[inline(always)]
    fn hull_cost(&self, col: usize) -> f64 {
        if col < self.n {
            0.0
        } else {
            self.c_fixed[col - self.n]
        }
    }

    fn factorize_hull_basis(&mut self) -> bool {
        let p = self.p;
        let n = self.n;
        for k in 0..p {
            let col_idx = self.basis[k];
            let col = if col_idx < n {
                &self.hull_cols[col_idx * p..(col_idx + 1) * p]
            } else {
                let f = col_idx - n;
                &self.fixed_cols[f * p..(f + 1) * p]
            };
            for (r, &v) in col.iter().enumerate().take(p) {
                self.scratch.b_mat[r * p + k] = v;
            }
        }
        self.scratch
            .lu
            .factorize_slice_into(p, &self.scratch.b_mat)
            .is_ok()
    }

    #[inline]
    fn btran_hull(&mut self) {
        let p = self.p;
        let col_radial = self.col_radial;
        for k in 0..p {
            if self.basis[k] == col_radial {
                let ck = self.c_fixed[0];
                let row = &self.scratch.inv_b[k * p..(k + 1) * p];
                if ck == 1.0 {
                    self.scratch.pi[..p].copy_from_slice(row);
                } else if ck == -1.0 {
                    for (dst, &src) in self.scratch.pi[..p].iter_mut().zip(row.iter()) {
                        *dst = -src;
                    }
                } else {
                    for (dst, &src) in self.scratch.pi[..p].iter_mut().zip(row.iter()) {
                        *dst = ck * src;
                    }
                }
                return;
            }
        }
        self.scratch.pi[..p].fill(0.0);
    }

    #[inline]
    fn price_hull_normalized(&self, n_lam: usize, opt_tol: f64) -> Option<usize> {
        // Zero-gather hybrid pricing:
        // - Exact Goldfarb-Reid steepest-edge (1 / sqrt(1 + ||B^-1 e_r||^2)) for the <= 8 fixed
        //   slack/radial columns (eliminates slack ping-pong in small-DMU bases at ~20 ns cost).
        // - L1d-resident 8-wide branchless-max-gated SIMD normalized pricing for lambda columns.
        // Optimality is exact: returns None iff every column satisfies rc >= -opt_tol.
        let p = self.p;
        let cap = self.hull_cap;
        let n = self.n;
        let pi = &self.scratch.pi[..p];
        let inv_b = &self.scratch.inv_b[..p * p];
        let p_scan = if self.has_rts_row { p - 1 } else { p };
        let pi_rts = if self.has_rts_row { pi[p - 1] } else { 0.0 };
        let thresh_min = opt_tol - pi_rts;
        let max_inv = self.hull_max_inv_norm.max(1e-12);
        let inv_max_inv = 1.0 / max_inv;
        let mut best = 0.0_f64;
        let mut best_j: Option<usize> = None;

        // Score the <= 8 fixed columns first with exact ||B^-1 a_f||_2.
        let neg_tol = -opt_tol;
        for f in 0..self.n_fixed {
            let col = n + f;
            if !self.is_basic[col] {
                let a = &self.fixed_cols[f * p..(f + 1) * p];
                let val = self.c_fixed[f] - dot_fast4(pi, a);
                if val < neg_tol {
                    let d_sq = if f >= 1 && f <= self.m + self.s {
                        let r = f - 1;
                        let mut ssq = 0.0_f64;
                        for k in 0..p {
                            let v = inv_b[k * p + r];
                            ssq += v * v;
                        }
                        ssq
                    } else {
                        let mut ssq = 0.0_f64;
                        for i in 0..p {
                            let di = dot_fast4(&inv_b[i * p..(i + 1) * p], a);
                            ssq += di * di;
                        }
                        ssq
                    };
                    let sc = val / (1.0 + d_sq).sqrt();
                    if sc < best {
                        best = sc;
                        best_j = Some(col);
                    }
                }
            }
        }

        let mut gate = if best < 0.0 {
            opt_tol.max((-best) * inv_max_inv * (1.0 - 1e-12)) - pi_rts
        } else {
            thresh_min
        };
        let n8 = (n_lam / 8) * 8;
        let inv_norm = &self.hull_inv_norm;

        // Invariant: gate >= thresh_min = opt_tol - pi_rts at all times, so $dl > gate
        // strictly implies $dl > thresh_min and rejects NaN automatically.
        macro_rules! check_lam {
            ($col:expr, $dl:expr) => {
                if $dl > gate && !self.is_basic[$col] {
                    let sc = -($dl + pi_rts) * inv_norm[$col];
                    if sc < best {
                        best = sc;
                        best_j = Some($col);
                        gate = opt_tol.max((-best) * inv_max_inv * (1.0 - 1e-12)) - pi_rts;
                    }
                }
            };
        }

        macro_rules! scan_rows_8wide {
            ($($r_idx:expr),+ ; $dot_expr:expr ; $($v:ident, $pvar:ident, $rsl:ident, $csl:ident, $tsl:ident),+) => {{
                $(
                    let $pvar = pi[$r_idx];
                    let $rsl = &self.hull_rows[$r_idx * cap..$r_idx * cap + n_lam];
                    let ($csl, $tsl) = $rsl.as_chunks::<8>();
                )+
                for ci in 0..(n_lam / 8) {
                    let mut d = [0.0_f64; 8];
                    $(let $v = &$csl[ci];)+
                    for lane in 0..8 {
                        d[lane] = $dot_expr($($pvar, $v[lane]),+);
                    }
                    let m0 = d[0].max(d[1]).max(d[2].max(d[3]));
                    let m1 = d[4].max(d[5]).max(d[6].max(d[7]));
                    if m0.max(m1) > gate {
                        let base = ci * 8;
                        for (lane, &dl) in d.iter().enumerate() {
                            check_lam!(base + lane, dl);
                        }
                    }
                }
                for lane in 0..(n_lam - n8) {
                    let dl = $dot_expr($($pvar, $tsl[lane]),+);
                    check_lam!(n8 + lane, dl);
                }
            }};
        }

        match p_scan {
            4 => scan_rows_8wide!(
                0, 1, 2, 3;
                |p0: f64, v0: f64, p1: f64, v1: f64, p2: f64, v2: f64, p3: f64, v3: f64| {
                    (p0 * v0 + p1 * v1) + (p2 * v2 + p3 * v3)
                };
                v0, p0, r0, c0, t0,
                v1, p1, r1, c1, t1,
                v2, p2, r2, c2, t2,
                v3, p3, r3, c3, t3
            ),
            5 => scan_rows_8wide!(
                0, 1, 2, 3, 4;
                |p0: f64, v0: f64, p1: f64, v1: f64, p2: f64, v2: f64, p3: f64, v3: f64, p4: f64, v4: f64| {
                    ((p0 * v0 + p1 * v1) + (p2 * v2 + p3 * v3)) + p4 * v4
                };
                v0, p0, r0, c0, t0,
                v1, p1, r1, c1, t1,
                v2, p2, r2, c2, t2,
                v3, p3, r3, c3, t3,
                v4, p4, r4, c4, t4
            ),
            6 => scan_rows_8wide!(
                0, 1, 2, 3, 4, 5;
                |p0: f64, v0: f64, p1: f64, v1: f64, p2: f64, v2: f64, p3: f64, v3: f64, p4: f64, v4: f64, p5: f64, v5: f64| {
                    ((p0 * v0 + p1 * v1) + (p2 * v2 + p3 * v3)) + (p4 * v4 + p5 * v5)
                };
                v0, p0, r0, c0, t0,
                v1, p1, r1, c1, t1,
                v2, p2, r2, c2, t2,
                v3, p3, r3, c3, t3,
                v4, p4, r4, c4, t4,
                v5, p5, r5, c5, t5
            ),
            7 => scan_rows_8wide!(
                0, 1, 2, 3, 4, 5, 6;
                |p0: f64, v0: f64, p1: f64, v1: f64, p2: f64, v2: f64, p3: f64, v3: f64, p4: f64, v4: f64, p5: f64, v5: f64, p6: f64, v6: f64| {
                    ((p0 * v0 + p1 * v1) + (p2 * v2 + p3 * v3)) + ((p4 * v4 + p5 * v5) + p6 * v6)
                };
                v0, p0, r0, c0, t0,
                v1, p1, r1, c1, t1,
                v2, p2, r2, c2, t2,
                v3, p3, r3, c3, t3,
                v4, p4, r4, c4, t4,
                v5, p5, r5, c5, t5,
                v6, p6, r6, c6, t6
            ),
            8 => scan_rows_8wide!(
                0, 1, 2, 3, 4, 5, 6, 7;
                |p0: f64, v0: f64, p1: f64, v1: f64, p2: f64, v2: f64, p3: f64, v3: f64, p4: f64, v4: f64, p5: f64, v5: f64, p6: f64, v6: f64, p7: f64, v7: f64| {
                    ((p0 * v0 + p1 * v1) + (p2 * v2 + p3 * v3)) + ((p4 * v4 + p5 * v5) + (p6 * v6 + p7 * v7))
                };
                v0, p0, r0, c0, t0,
                v1, p1, r1, c1, t1,
                v2, p2, r2, c2, t2,
                v3, p3, r3, c3, t3,
                v4, p4, r4, c4, t4,
                v5, p5, r5, c5, t5,
                v6, p6, r6, c6, t6,
                v7, p7, r7, c7, t7
            ),
            _ => {
                let mut j = 0usize;
                while j < n8 {
                    let mut d = [0.0_f64; 8];
                    for (r, &pr) in pi.iter().enumerate().take(p_scan) {
                        if pr != 0.0 {
                            let row = &self.hull_rows[r * cap + j..r * cap + j + 8];
                            for lane in 0..8 {
                                d[lane] += pr * row[lane];
                            }
                        }
                    }
                    let m0 = d[0].max(d[1]).max(d[2].max(d[3]));
                    let m1 = d[4].max(d[5]).max(d[6].max(d[7]));
                    if m0.max(m1) > gate {
                        for (lane, &dl) in d.iter().enumerate() {
                            check_lam!(j + lane, dl);
                        }
                    }
                    j += 8;
                }
                for col in n8..n_lam {
                    let mut dl = 0.0_f64;
                    for (r, &pr) in pi.iter().enumerate().take(p_scan) {
                        if pr != 0.0 {
                            dl += pr * self.hull_rows[r * cap + col];
                        }
                    }
                    check_lam!(col, dl);
                }
            }
        }
        best_j
    }

    #[inline]
    fn price_hull_bland(&self, n_lam: usize, opt_tol: f64) -> Option<usize> {
        let p = self.p;
        let cap = self.hull_cap;
        let n = self.n;
        let pi = &self.scratch.pi[..p];
        let p_scan = if self.has_rts_row { p - 1 } else { p };
        let pi_rts = if self.has_rts_row { pi[p - 1] } else { 0.0 };
        let thresh = opt_tol - pi_rts;

        for col in 0..n_lam {
            if self.is_basic[col] {
                continue;
            }
            let mut dl = 0.0_f64;
            for (r, &pr) in pi.iter().enumerate().take(p_scan) {
                if pr != 0.0 {
                    dl += pr * self.hull_rows[r * cap + col];
                }
            }
            if dl > thresh {
                return Some(col);
            }
        }
        let neg_tol = -opt_tol;
        for f in 0..self.n_fixed {
            let col = n + f;
            if !self.is_basic[col]
                && self.c_fixed[f] - dot_fast4(pi, &self.fixed_cols[f * p..(f + 1) * p]) < neg_tol
            {
                return Some(col);
            }
        }
        None
    }

    fn solve_hull_lp(&mut self, n_lam: usize, analytic: Option<DeaAnalyticBasis>) -> Option<f64> {
        let p = self.p;
        let n = self.n;
        self.is_basic[..n_lam].fill(false);
        self.is_basic[n..n + self.n_fixed].fill(false);
        for k in 0..p {
            self.is_basic[self.basis[k]] = true;
        }

        let b_inf = vec_inf_norm(&self.b_local[..p]);
        let feas_tol = self.config.feasibility_tol * (1.0 + b_inf);
        let neg_clamp = -100.0 * feas_tol;

        let analytic_ok = match analytic {
            Some(spec) => init_dea_basis_inv_and_xb(
                spec,
                p,
                &self.hull_cols,
                &self.fixed_cols[..p],
                &self.b_local[..p],
                &mut self.scratch.inv_b,
                &mut self.scratch.x_b,
            ),
            None => false,
        };
        if !analytic_ok {
            if !self.factorize_hull_basis()
                || self
                    .scratch
                    .lu
                    .solve_into(&self.b_local[..p], &mut self.scratch.x_b)
                    .is_err()
            {
                return None;
            }
            for v in &mut self.scratch.x_b[..p] {
                if *v < 0.0 && *v >= neg_clamp {
                    *v = 0.0;
                } else if *v < neg_clamp {
                    return None;
                }
            }
            if rebuild_inv_b_from_lu(p, &mut self.scratch).is_err() {
                return None;
            }
        } else {
            for v in &mut self.scratch.x_b[..p] {
                if *v < 0.0 && *v >= neg_clamp {
                    *v = 0.0;
                } else if *v < neg_clamp {
                    return None;
                }
            }
        }

        let refactor_freq = self.config.refactor_frequency.max(1);
        let mut inv_updates = 0usize;
        let mut stall_count = 0usize;
        let mut iters = 0usize;

        loop {
            self.btran_hull();
            let pi_inf = vec_inf_norm(&self.scratch.pi[..p]);
            let opt_tol = self.config.optimality_tol * (1.0 + 1.0_f64.max(pi_inf));
            let use_bland = stall_count >= self.config.stall_limit;

            let enter_col = if use_bland {
                self.price_hull_bland(n_lam, opt_tol)
            } else {
                self.price_hull_normalized(n_lam, opt_tol)
            };

            let Some(enter_j) = enter_col else {
                if inv_updates > 0 {
                    if !self.factorize_hull_basis()
                        || self
                            .scratch
                            .lu
                            .solve_into(&self.b_local[..p], &mut self.scratch.x_b)
                            .is_err()
                    {
                        return None;
                    }
                    for v in &mut self.scratch.x_b[..p] {
                        if *v < 0.0 && *v >= neg_clamp {
                            *v = 0.0;
                        } else if *v < neg_clamp {
                            return None;
                        }
                    }
                    for k in 0..p {
                        self.scratch.c_b[k] = self.hull_cost(self.basis[k]);
                    }
                    if self
                        .scratch
                        .lu
                        .solve_transpose_into(
                            &self.scratch.c_b,
                            &mut self.scratch.btran_work,
                            &mut self.scratch.pi_check,
                        )
                        .is_err()
                    {
                        return None;
                    }
                    let mut pi_drift = 0.0_f64;
                    for r in 0..p {
                        let d = (self.scratch.pi_check[r] - self.scratch.pi[r]).abs();
                        if d > pi_drift {
                            pi_drift = d;
                        }
                    }
                    self.scratch.pi[..p].copy_from_slice(&self.scratch.pi_check[..p]);
                    inv_updates = 0;
                    if pi_drift > 1e-12 * (1.0 + pi_inf) {
                        if rebuild_inv_b_from_lu(p, &mut self.scratch).is_err() {
                            return None;
                        }
                        continue;
                    }
                }
                // Verify primal residual and strong duality on active basis.
                let xb_inf = vec_inf_norm(&self.scratch.x_b[..p]);
                let neg_lim = -self.config.verify_tol * (1.0 + xb_inf);
                let mut obj_p = 0.0_f64;
                let mut obj_p_abs = 0.0_f64;
                for k in 0..p {
                    let val = self.scratch.x_b[k];
                    if val < neg_lim || !val.is_finite() {
                        return None;
                    }
                    let term = self.hull_cost(self.basis[k]) * val.max(0.0);
                    obj_p += term;
                    obj_p_abs += term.abs();
                }
                let mut primal_res = 0.0_f64;
                for r in 0..p {
                    let mut lhs = 0.0_f64;
                    for k in 0..p {
                        let val = self.scratch.x_b[k].max(0.0);
                        if val != 0.0 {
                            let col = self.hull_col_slice(self.basis[k]);
                            lhs += col[r] * val;
                        }
                    }
                    let err = (lhs - self.b_local[r]).abs();
                    if err > primal_res {
                        primal_res = err;
                    }
                }
                if !primal_res.is_finite() || primal_res > self.config.verify_tol * (1.0 + b_inf) {
                    return None;
                }
                let mut obj_d = 0.0_f64;
                let mut obj_d_abs = 0.0_f64;
                for r in 0..p {
                    let term = self.b_local[r] * self.scratch.pi[r];
                    obj_d += term;
                    obj_d_abs += term.abs();
                }
                let gap = (obj_p - obj_d).abs();
                if !obj_p.is_finite()
                    || gap > self.config.verify_tol * (1.0 + obj_p_abs.max(obj_d_abs))
                {
                    return None;
                }
                let score = match self.orientation {
                    Orientation::Input => obj_p,
                    Orientation::Output => -obj_p,
                };
                return (score.is_finite() && score > 0.0).then_some(score);
            };

            if iters >= self.config.max_iterations {
                return None;
            }

            let col_enter = if enter_j < n {
                &self.hull_cols[enter_j * p..(enter_j + 1) * p]
            } else {
                let f = enter_j - n;
                &self.fixed_cols[f * p..(f + 1) * p]
            };
            ftran_from_inv_b(p, &self.scratch.inv_b, col_enter, &mut self.scratch.d);

            let mut d_max = 0.0_f64;
            for &dk in &self.scratch.d[..p] {
                if dk > d_max {
                    d_max = dk;
                }
            }
            if d_max <= self.config.pivot_tol {
                if inv_updates > 0 {
                    inv_updates = 0;
                    if !self.factorize_hull_basis()
                        || self
                            .scratch
                            .lu
                            .solve_into(&self.b_local[..p], &mut self.scratch.x_b)
                            .is_err()
                        || rebuild_inv_b_from_lu(p, &mut self.scratch).is_err()
                    {
                        return None;
                    }
                    continue;
                }
                return None;
            }

            let leave_row = if use_bland {
                let mut min_ratio = f64::INFINITY;
                for k in 0..p {
                    let dk = self.scratch.d[k];
                    if dk > self.config.pivot_tol {
                        let ratio = self.scratch.x_b[k].max(0.0) / dk;
                        if ratio < min_ratio {
                            min_ratio = ratio;
                        }
                    }
                }
                let tie_tol = 1e-12 * (1.0 + min_ratio);
                let mut chosen = 0usize;
                let mut best_var = usize::MAX;
                for k in 0..p {
                    let dk = self.scratch.d[k];
                    if dk > self.config.pivot_tol {
                        let ratio = self.scratch.x_b[k].max(0.0) / dk;
                        if ratio <= min_ratio + tie_tol && self.basis[k] < best_var {
                            best_var = self.basis[k];
                            chosen = k;
                        }
                    }
                }
                chosen
            } else {
                let mut ratios = [0.0_f64; 32];
                let mut theta_max = f64::INFINITY;
                for k in 0..p {
                    let dk = self.scratch.d[k];
                    if dk > self.config.pivot_tol {
                        let xk = self.scratch.x_b[k].max(0.0);
                        ratios[k] = xk / dk;
                        let relaxed = (xk + feas_tol) / dk;
                        if relaxed < theta_max {
                            theta_max = relaxed;
                        }
                    }
                }
                let mut chosen: Option<usize> = None;
                let mut best_piv = 0.0_f64;
                for k in 0..p {
                    let dk = self.scratch.d[k];
                    if dk > self.config.pivot_tol && ratios[k] <= theta_max && dk > best_piv {
                        best_piv = dk;
                        chosen = Some(k);
                    }
                }
                match chosen {
                    Some(k) => k,
                    None => {
                        let mut best_k = 0usize;
                        let mut best_ratio = f64::INFINITY;
                        for k in 0..p {
                            if self.scratch.d[k] > self.config.pivot_tol && ratios[k] < best_ratio {
                                best_ratio = ratios[k];
                                best_k = k;
                            }
                        }
                        best_k
                    }
                }
            };

            let piv = self.scratch.d[leave_row];
            let step = (self.scratch.x_b[leave_row] / piv).max(0.0);
            let leaving_var = self.basis[leave_row];
            self.is_basic[leaving_var] = false;
            self.is_basic[enter_j] = true;
            self.basis[leave_row] = enter_j;
            iters += 1;

            if step <= feas_tol {
                stall_count += 1;
            } else {
                stall_count = 0;
            }

            let can_rank1 = inv_updates + 1 < refactor_freq
                && piv > 1e-4 * d_max
                && piv > self.config.pivot_tol * 1e3;
            if can_rank1 {
                sherman_morrison_update_inv_b(
                    p,
                    &mut self.scratch.inv_b,
                    &self.scratch.d,
                    leave_row,
                );
                for k in 0..p {
                    if k == leave_row {
                        self.scratch.x_b[k] = step;
                    } else {
                        self.scratch.x_b[k] =
                            (self.scratch.x_b[k] - step * self.scratch.d[k]).max(0.0);
                    }
                }
                inv_updates += 1;
            } else {
                inv_updates = 0;
                if !self.factorize_hull_basis()
                    || self
                        .scratch
                        .lu
                        .solve_into(&self.b_local[..p], &mut self.scratch.x_b)
                        .is_err()
                    || rebuild_inv_b_from_lu(p, &mut self.scratch).is_err()
                {
                    return None;
                }
                for v in &mut self.scratch.x_b[..p] {
                    if *v < 0.0 && *v >= neg_clamp {
                        *v = 0.0;
                    } else if *v < neg_clamp {
                        return None;
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn setup_dmu_radial_and_basis(&mut self, dmu: usize, ref_slot: usize) -> DeaAnalyticBasis {
        let m = self.m;
        let s = self.s;
        let xr = &self.scaled_x[dmu * m..(dmu + 1) * m];
        let yr = &self.scaled_y[dmu * s..(dmu + 1) * s];
        let p = self.p;
        self.fixed_cols[..p].fill(0.0);
        self.b_local[..p].fill(0.0);

        let mut r0 = 0usize;
        let mut best_x = -1.0_f64;
        for r in 0..m {
            let v = xr[r];
            if v > best_x {
                best_x = v;
                r0 = r;
            }
            match self.orientation {
                Orientation::Input => self.fixed_cols[r] = -v,
                Orientation::Output => self.b_local[r] = v,
            }
        }
        let mut k0 = 0usize;
        let mut best_y = -1.0_f64;
        for k in 0..s {
            let v = yr[k];
            if v > best_y {
                best_y = v;
                k0 = k;
            }
            match self.orientation {
                Orientation::Input => self.b_local[m + k] = v,
                Orientation::Output => self.fixed_cols[m + k] = -v,
            }
        }
        if self.has_rts_row {
            self.b_local[m + s] = 1.0;
        }

        let mut pos = 0usize;
        self.basis[pos] = self.col_radial;
        pos += 1;
        self.basis[pos] = ref_slot;
        pos += 1;
        match (self.orientation, self.rts) {
            (Orientation::Input, ReturnsToScale::Crs)
            | (Orientation::Output, ReturnsToScale::Crs) => {
                for r in 0..m {
                    if r != r0 {
                        self.basis[pos] = self.slack_in_start + r;
                        pos += 1;
                    }
                }
                for k in 0..s {
                    if k != k0 {
                        self.basis[pos] = self.slack_out_start + k;
                        pos += 1;
                    }
                }
            }
            (Orientation::Input, _) => {
                for r in 0..m {
                    if r != r0 {
                        self.basis[pos] = self.slack_in_start + r;
                        pos += 1;
                    }
                }
                for k in 0..s {
                    self.basis[pos] = self.slack_out_start + k;
                    pos += 1;
                }
            }
            (Orientation::Output, _) => {
                for r in 0..m {
                    self.basis[pos] = self.slack_in_start + r;
                    pos += 1;
                }
                for k in 0..s {
                    if k != k0 {
                        self.basis[pos] = self.slack_out_start + k;
                        pos += 1;
                    }
                }
            }
        }
        let _ = self.rts_slack_col;

        DeaAnalyticBasis {
            is_input: self.orientation == Orientation::Input,
            has_rts_row: self.has_rts_row,
            m,
            s,
            r0,
            k0,
            ref_col_idx: ref_slot,
        }
    }

    /// Evaluates `ratio[i] * self_score(i; ref_x, ref_y)` for all `i in 0..n` using exact
    /// Frontier-Hull compression (`Dulá 2011`) and zero heap allocations per replication.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evaluate_self_scaled_into(
        &mut self,
        eval_x_fallback: &[f64],
        eval_y_fallback: &[f64],
        ref_x: &[f64],
        ref_y: &[f64],
        ref_x_changed: bool,
        ref_y_changed: bool,
        ratios: Option<&[f64]>,
        priority_order: &[usize],
        k_init: usize,
        warm_bases: Option<&[usize]>,
        orig_seed: Option<&[usize]>,
        out_scores: &mut [f64],
    ) -> Result<()> {
        let n = self.n;
        let m = self.m;
        let s = self.s;
        let p = self.p;

        // Fall back for small N or high p > 32.
        if p > 32 || n < 48 {
            return self.fallback.evaluate_into_warm(
                eval_x_fallback,
                eval_y_fallback,
                ref_x,
                ref_y,
                ref_x_changed,
                ref_y_changed,
                None,
                None,
                out_scores,
            );
        }

        // 1. Update scaled reference coordinates only for modified side.
        let need_x = !self.initialized || ref_x_changed;
        let need_y = !self.initialized || ref_y_changed;
        if need_x {
            self.in_max.fill(0.0);
            for j in 0..n {
                let xr = &ref_x[j * m..(j + 1) * m];
                for r in 0..m {
                    if xr[r] > self.in_max[r] {
                        self.in_max[r] = xr[r];
                    }
                }
            }
            for r in 0..m {
                self.in_inv[r] = if self.in_max[r] > 0.0 {
                    1.0 / self.in_max[r]
                } else {
                    1.0
                };
            }
            for j in 0..n {
                let src = &ref_x[j * m..(j + 1) * m];
                let dst = &mut self.scaled_x[j * m..(j + 1) * m];
                for r in 0..m {
                    dst[r] = src[r] * self.in_inv[r];
                }
            }
        }
        if need_y {
            self.out_max.fill(0.0);
            for j in 0..n {
                let yr = &ref_y[j * s..(j + 1) * s];
                for k in 0..s {
                    if yr[k] > self.out_max[k] {
                        self.out_max[k] = yr[k];
                    }
                }
            }
            for k in 0..s {
                self.out_inv[k] = if self.out_max[k] > 0.0 {
                    1.0 / self.out_max[k]
                } else {
                    1.0
                };
            }
            for j in 0..n {
                let src = &ref_y[j * s..(j + 1) * s];
                let dst = &mut self.scaled_y[j * s..(j + 1) * s];
                for k in 0..s {
                    dst[k] = src[k] * self.out_inv[k];
                }
            }
        }
        self.initialized = true;

        // 2. Seed initial hull F with optional orig_seed (so warm_bases resolve in-hull) and top k_init candidates.
        self.hull_len = 0;
        self.hull_max_inv_norm = 0.0;
        self.in_hull.fill(false);
        self.orig_to_slot.fill(usize::MAX);
        self.p1_f_len.fill(usize::MAX);
        if let Some(seed_cols) = orig_seed {
            for &dmu in seed_cols {
                if dmu < n && !self.in_hull[dmu] {
                    if self.hull_len + 1 >= self.hull_cap {
                        self.grow_hull_cap();
                    }
                    let slot = self.hull_len;
                    self.write_hull_slot(slot, dmu);
                    self.hull_dmu[slot] = dmu;
                    self.in_hull[dmu] = true;
                    self.orig_to_slot[dmu] = slot;
                    self.hull_len += 1;
                }
            }
        }
        let init_len = k_init.min(n);
        for &dmu in priority_order.iter().take(init_len) {
            if !self.in_hull[dmu] {
                if self.hull_len + 1 >= self.hull_cap {
                    self.grow_hull_cap();
                }
                let slot = self.hull_len;
                self.write_hull_slot(slot, dmu);
                self.hull_dmu[slot] = dmu;
                self.in_hull[dmu] = true;
                self.orig_to_slot[dmu] = slot;
                self.hull_len += 1;
            }
        }
        if self.hull_max_inv_norm <= 0.0 {
            self.hull_max_inv_norm = 1.0;
        }

        // 3. Pass 1: exact self-DEA against F union {dmu}.
        //    Strictly interior DMUs (margin 1e-6) cannot enter any optimal basis.
        let mut hull_ok = true;
        for &dmu in priority_order.iter().skip(init_len) {
            if self.in_hull[dmu] {
                continue;
            }
            if self.hull_len + 1 >= self.hull_cap {
                self.grow_hull_cap();
            }
            let cand_slot = self.hull_len;
            self.write_hull_slot(cand_slot, dmu);

            // Try warm-starting directly from original optimal basis (zero degeneracy, 1-3 pivots).
            let mut solved_opt: Option<f64> = None;
            if let Some(wb_all) = warm_bases {
                let wb = &wb_all[dmu * p..(dmu + 1) * p];
                let mut mapped_ok = true;
                for (k, &orig_var) in wb.iter().enumerate().take(p) {
                    if orig_var < n {
                        let sl = if orig_var == dmu {
                            cand_slot
                        } else {
                            self.orig_to_slot[orig_var]
                        };
                        if sl == usize::MAX {
                            mapped_ok = false;
                            break;
                        }
                        self.basis[k] = sl;
                    } else if orig_var < n + self.n_fixed {
                        self.basis[k] = orig_var;
                    } else {
                        mapped_ok = false;
                        break;
                    }
                }
                if mapped_ok {
                    let xr = &self.scaled_x[dmu * m..(dmu + 1) * m];
                    let yr = &self.scaled_y[dmu * s..(dmu + 1) * s];
                    self.fixed_cols[..p].fill(0.0);
                    self.b_local[..p].fill(0.0);
                    match self.orientation {
                        Orientation::Input => {
                            for r in 0..m {
                                self.fixed_cols[r] = -xr[r];
                            }
                            self.b_local[m..(m + s)].copy_from_slice(&yr[..s]);
                        }
                        Orientation::Output => {
                            self.b_local[..m].copy_from_slice(&xr[..m]);
                            for k in 0..s {
                                self.fixed_cols[m + k] = -yr[k];
                            }
                        }
                    }
                    if self.has_rts_row {
                        self.b_local[m + s] = 1.0;
                    }
                    if let Some(sc) = self.solve_hull_lp(cand_slot + 1, None) {
                        solved_opt = Some(sc);
                    }
                }
            }

            let res_opt = match solved_opt {
                Some(sc) => Some(sc),
                None => {
                    let spec = self.setup_dmu_radial_and_basis(dmu, cand_slot);
                    self.solve_hull_lp(cand_slot + 1, Some(spec))
                }
            };
            let Some(score) = res_opt else {
                hull_ok = false;
                break;
            };
            let strictly_dominated = match self.orientation {
                Orientation::Input => score <= 1.0 - 1e-6,
                Orientation::Output => score >= 1.0 + 1e-6,
            } && !self.basis[..p].contains(&cand_slot);

            if strictly_dominated {
                self.p1_score[dmu] = score;
                self.p1_f_len[dmu] = cand_slot;
                self.p1_pi[dmu * p..(dmu + 1) * p].copy_from_slice(&self.scratch.pi[..p]);
                self.p1_basis[dmu * p..(dmu + 1) * p].copy_from_slice(&self.basis[..p]);
            } else {
                // Save Pass-1 certificate for hull DMU as well (remapping cand_slot == self slot).
                self.p1_score[dmu] = score;
                self.p1_f_len[dmu] = cand_slot + 1;
                self.p1_pi[dmu * p..(dmu + 1) * p].copy_from_slice(&self.scratch.pi[..p]);
                self.p1_basis[dmu * p..(dmu + 1) * p].copy_from_slice(&self.basis[..p]);
                self.hull_dmu[cand_slot] = dmu;
                self.in_hull[dmu] = true;
                self.orig_to_slot[dmu] = cand_slot;
                self.hull_len += 1;
            }
        }

        if !hull_ok {
            return self.fallback.evaluate_into_warm(
                eval_x_fallback,
                eval_y_fallback,
                ref_x,
                ref_y,
                ref_x_changed,
                ref_y_changed,
                None,
                None,
                out_scores,
            );
        }

        let final_len = self.hull_len;
        let p_scan = if self.has_rts_row { p - 1 } else { p };

        // 4. Pass 2a: certify dominated DMUs via dual check on only newly added hull columns.
        for dmu in 0..n {
            if self.in_hull[dmu] {
                continue;
            }
            let f_start = self.p1_f_len[dmu];
            let mut violated = false;
            if f_start < final_len {
                let pi = &self.p1_pi[dmu * p..(dmu + 1) * p];
                let pi_inf = vec_inf_norm(pi);
                let opt_tol = self.config.optimality_tol * (1.0 + 1.0_f64.max(pi_inf));
                let pi_rts = if self.has_rts_row { pi[p - 1] } else { 0.0 };
                let thresh = 0.5 * opt_tol - pi_rts;
                for slot in f_start..final_len {
                    let col = &self.hull_cols[slot * p..slot * p + p_scan];
                    if dot_small(&pi[..p_scan], col) > thresh {
                        violated = true;
                        break;
                    }
                }
            }
            let self_score = if !violated {
                self.p1_score[dmu]
            } else {
                let xr = &self.scaled_x[dmu * m..(dmu + 1) * m];
                let yr = &self.scaled_y[dmu * s..(dmu + 1) * s];
                self.fixed_cols[..p].fill(0.0);
                self.b_local[..p].fill(0.0);
                match self.orientation {
                    Orientation::Input => {
                        for r in 0..m {
                            self.fixed_cols[r] = -xr[r];
                        }
                        self.b_local[m..(m + s)].copy_from_slice(&yr[..s]);
                    }
                    Orientation::Output => {
                        self.b_local[..m].copy_from_slice(&xr[..m]);
                        for k in 0..s {
                            self.fixed_cols[m + k] = -yr[k];
                        }
                    }
                }
                if self.has_rts_row {
                    self.b_local[m + s] = 1.0;
                }
                self.basis[..p].copy_from_slice(&self.p1_basis[dmu * p..(dmu + 1) * p]);
                let Some(sc) = self.solve_hull_lp(final_len, None) else {
                    hull_ok = false;
                    break;
                };
                sc
            };
            let clamped = clamp_self_score(self_score, self.orientation, self.config.verify_tol);
            out_scores[dmu] = match ratios {
                Some(r) => r[dmu] * clamped,
                None => clamped,
            };
        }

        if !hull_ok {
            return self.fallback.evaluate_into_warm(
                eval_x_fallback,
                eval_y_fallback,
                ref_x,
                ref_y,
                ref_x_changed,
                ref_y_changed,
                None,
                None,
                out_scores,
            );
        }

        // 5. Pass 2b: certify or evaluate all hull DMUs against final hull F.
        for slot in 0..final_len {
            let dmu = self.hull_dmu[slot];
            let f_start = self.p1_f_len[dmu];
            let self_score = if f_start != usize::MAX {
                let mut violated = false;
                if f_start < final_len {
                    let pi = &self.p1_pi[dmu * p..(dmu + 1) * p];
                    let pi_inf = vec_inf_norm(pi);
                    let opt_tol = self.config.optimality_tol * (1.0 + 1.0_f64.max(pi_inf));
                    let pi_rts = if self.has_rts_row { pi[p - 1] } else { 0.0 };
                    let thresh = 0.5 * opt_tol - pi_rts;
                    for s_idx in f_start..final_len {
                        let col = &self.hull_cols[s_idx * p..s_idx * p + p_scan];
                        if dot_small(&pi[..p_scan], col) > thresh {
                            violated = true;
                            break;
                        }
                    }
                }
                if !violated {
                    self.p1_score[dmu]
                } else {
                    let xr = &self.scaled_x[dmu * m..(dmu + 1) * m];
                    let yr = &self.scaled_y[dmu * s..(dmu + 1) * s];
                    self.fixed_cols[..p].fill(0.0);
                    self.b_local[..p].fill(0.0);
                    match self.orientation {
                        Orientation::Input => {
                            for r in 0..m {
                                self.fixed_cols[r] = -xr[r];
                            }
                            self.b_local[m..(m + s)].copy_from_slice(&yr[..s]);
                        }
                        Orientation::Output => {
                            self.b_local[..m].copy_from_slice(&xr[..m]);
                            for k in 0..s {
                                self.fixed_cols[m + k] = -yr[k];
                            }
                        }
                    }
                    if self.has_rts_row {
                        self.b_local[m + s] = 1.0;
                    }
                    self.basis[..p].copy_from_slice(&self.p1_basis[dmu * p..(dmu + 1) * p]);
                    let Some(sc) = self.solve_hull_lp(final_len, None) else {
                        hull_ok = false;
                        break;
                    };
                    sc
                }
            } else {
                let spec = self.setup_dmu_radial_and_basis(dmu, slot);
                let Some(sc) = self.solve_hull_lp(final_len, Some(spec)) else {
                    hull_ok = false;
                    break;
                };
                sc
            };
            let clamped = clamp_self_score(self_score, self.orientation, self.config.verify_tol);
            out_scores[dmu] = match ratios {
                Some(r) => r[dmu] * clamped,
                None => clamped,
            };
        }

        if !hull_ok {
            return self.fallback.evaluate_into_warm(
                eval_x_fallback,
                eval_y_fallback,
                ref_x,
                ref_y,
                ref_x_changed,
                ref_y_changed,
                None,
                None,
                out_scores,
            );
        }

        Ok(())
    }
}

/// Reusable thread-local zero-allocation Stage 1 DEA workspace for bootstrap loops
/// (Simar-Wilson 1998, Simar-Wilson 2002 RTS test, Simar-Wilson 2007 Algorithm #2).
///
/// Allocated once per worker thread; performs zero heap allocations per bootstrap
/// replication and zero `DeaDataset` / `String` cloning.
pub(crate) struct BootstrapDeaWorkspace {
    n: usize,
    m: usize,
    s: usize,
    p: usize,
    q: usize,
    orientation: Orientation,
    rts: ReturnsToScale,
    initialized: bool,
    in_max: Vec<f64>,
    out_max: Vec<f64>,
    in_inv: Vec<f64>,
    out_inv: Vec<f64>,
    x_col_sq: Vec<f64>,
    y_col_sq: Vec<f64>,
    inv_norm_buf: Vec<f64>,
    a_cols: Vec<f64>,
    a_rows: Vec<f64>,
    radial_col: Vec<f64>,
    b_local: Vec<f64>,
    c: Vec<f64>,
    init_basis: Vec<usize>,
    seed_active: Vec<usize>,
    ws: StandardSimplexWorkspace,
    solver: SimplexSolver,
}

impl BootstrapDeaWorkspace {
    pub(crate) fn new(
        n: usize,
        m: usize,
        s: usize,
        orientation: Orientation,
        rts: ReturnsToScale,
        simplex_config: &SimplexConfig,
        frontier_seed_cols: &[usize],
    ) -> Result<Self> {
        let has_rts_row = rts != ReturnsToScale::Crs;
        let has_rts_slack = matches!(rts, ReturnsToScale::Nirs | ReturnsToScale::Ndrs);
        let p = m + s + usize::from(has_rts_row);
        let q = n + 1 + m + s + usize::from(has_rts_slack);

        let mut a_cols = vec![0.0_f64; p * q];
        let slack_in_start = n + 1;
        for r in 0..m {
            a_cols[(slack_in_start + r) * p + r] = 1.0;
        }
        let slack_out_start = slack_in_start + m;
        for k in 0..s {
            a_cols[(slack_out_start + k) * p + m + k] = -1.0;
        }
        if has_rts_slack {
            let col = slack_out_start + s;
            a_cols[col * p + m + s] = match rts {
                ReturnsToScale::Nirs => 1.0,
                ReturnsToScale::Ndrs => -1.0,
                ReturnsToScale::Crs | ReturnsToScale::Vrs => 0.0,
            };
        }

        let mut a_rows = vec![0.0_f64; p * q];
        for j in (n + 1)..q {
            for r in 0..p {
                a_rows[r * q + j] = a_cols[j * p + r];
            }
        }
        if has_rts_row {
            for j in 0..n {
                a_cols[j * p + m + s] = 1.0;
                a_rows[(m + s) * q + j] = 1.0;
            }
        }

        let mut c = vec![0.0_f64; q];
        c[n] = match orientation {
            Orientation::Input => 1.0,
            Orientation::Output => -1.0,
        };

        let mut seed_active = Vec::with_capacity(frontier_seed_cols.len() + (q - n));
        for &col in frontier_seed_cols {
            if col < n {
                seed_active.push(col);
            }
        }
        for col in (n + 1)..q {
            seed_active.push(col);
        }

        let mut ws = StandardSimplexWorkspace::new(p, q);
        ws.set_dea_pricing_structure(n, has_rts_row.then_some(m + s));
        let solver = SimplexSolver::with_config(simplex_config.clone())?;

        Ok(Self {
            n,
            m,
            s,
            p,
            q,
            orientation,
            rts,
            initialized: false,
            in_max: vec![0.0_f64; m],
            out_max: vec![0.0_f64; s],
            in_inv: vec![1.0_f64; m],
            out_inv: vec![1.0_f64; s],
            x_col_sq: vec![0.0_f64; n],
            y_col_sq: vec![0.0_f64; n],
            inv_norm_buf: vec![1.0_f64; q],
            a_cols,
            a_rows,
            radial_col: vec![0.0_f64; p],
            b_local: vec![0.0_f64; p],
            c,
            init_basis: vec![0usize; p],
            seed_active,
            ws,
            solver,
        })
    }

    /// Accelerated Stage 1 radial score evaluation of `(eval_x, eval_y)` against `(ref_x, ref_y)`
    /// into `out_scores[..n]` (`f64::NAN` if infeasible), supporting per-DMU optimal warm-start
    /// bases (`warm_bases`, flat `n * p`, automatically falling back to `self_init_basis` when
    /// infeasible in the perturbed pseudo-dataset) and per-replication pseudo-frontier active
    /// seeding (`priority_cols`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evaluate_into_warm(
        &mut self,
        eval_x: &[f64],
        eval_y: &[f64],
        ref_x: &[f64],
        ref_y: &[f64],
        ref_x_changed: bool,
        ref_y_changed: bool,
        warm_bases: Option<&[usize]>,
        priority_cols: Option<&[usize]>,
        out_scores: &mut [f64],
    ) -> Result<()> {
        let n = self.n;
        let m = self.m;
        let s = self.s;
        let p = self.p;
        let q = self.q;
        let need_x = !self.initialized || ref_x_changed;
        let need_y = !self.initialized || ref_y_changed;

        // 1. Compute reference scaling factors and update only modified reference side.
        if need_x {
            self.in_max.fill(0.0);
            for j in 0..n {
                let xr = &ref_x[j * m..(j + 1) * m];
                for r in 0..m {
                    if xr[r] > self.in_max[r] {
                        self.in_max[r] = xr[r];
                    }
                }
            }
            for r in 0..m {
                self.in_inv[r] = if self.in_max[r] > 0.0 {
                    1.0 / self.in_max[r]
                } else {
                    1.0
                };
            }
            for j in 0..n {
                let col_off = j * p;
                let xr = &ref_x[j * m..(j + 1) * m];
                let mut x_sq = 0.0_f64;
                for r in 0..m {
                    let v = xr[r] * self.in_inv[r];
                    self.a_cols[col_off + r] = v;
                    self.a_rows[r * q + j] = v;
                    x_sq += v * v;
                }
                self.x_col_sq[j] = x_sq;
            }
        }
        if need_y {
            self.out_max.fill(0.0);
            for j in 0..n {
                let yr = &ref_y[j * s..(j + 1) * s];
                for k in 0..s {
                    if yr[k] > self.out_max[k] {
                        self.out_max[k] = yr[k];
                    }
                }
            }
            for k in 0..s {
                self.out_inv[k] = if self.out_max[k] > 0.0 {
                    1.0 / self.out_max[k]
                } else {
                    1.0
                };
            }
            for j in 0..n {
                let col_off = j * p;
                let yr = &ref_y[j * s..(j + 1) * s];
                let mut y_sq = 0.0_f64;
                for k in 0..s {
                    let v = yr[k] * self.out_inv[k];
                    self.a_cols[col_off + m + k] = v;
                    self.a_rows[(m + k) * q + j] = v;
                    y_sq += v * v;
                }
                self.y_col_sq[j] = y_sq;
            }
        }
        self.initialized = true;

        // 2. Refresh column norms incrementally (reusing cached unchanged side) & seed active cache.
        let rts_sq = if self.rts != ReturnsToScale::Crs {
            1.0_f64
        } else {
            0.0_f64
        };
        for j in 0..n {
            let sq = self.x_col_sq[j] + self.y_col_sq[j] + rts_sq;
            self.inv_norm_buf[j] = if sq > 1e-24 { 1.0 / sq.sqrt() } else { 1.0 };
        }
        self.ws.set_col_norms_from_slice(q, &self.inv_norm_buf);
        let seed_slice = priority_cols.unwrap_or(&self.seed_active);
        self.ws
            .reset_active_cols(q, &self.a_cols, &self.c, seed_slice);

        let col_radial = n;
        let slack_in_start = n + 1;
        let slack_out_start = slack_in_start + m;

        // 3. Solve all N DMUs with zero heap allocations.
        for (i, out_slot) in out_scores.iter_mut().enumerate().take(n) {
            let x_eval = &eval_x[i * m..(i + 1) * m];
            let y_eval = &eval_y[i * s..(i + 1) * s];

            self.radial_col.fill(0.0);
            self.b_local.fill(0.0);

            let mut r0 = 0usize;
            let mut best_x = -1.0_f64;
            for r in 0..m {
                let v = x_eval[r] * self.in_inv[r];
                if v > best_x {
                    best_x = v;
                    r0 = r;
                }
                match self.orientation {
                    Orientation::Input => self.radial_col[r] = -v,
                    Orientation::Output => self.b_local[r] = v,
                }
            }
            let mut k0 = 0usize;
            let mut best_y = -1.0_f64;
            for k in 0..s {
                let v = y_eval[k] * self.out_inv[k];
                if v > best_y {
                    best_y = v;
                    k0 = k;
                }
                match self.orientation {
                    Orientation::Input => self.b_local[m + k] = v,
                    Orientation::Output => self.radial_col[m + k] = -v,
                }
            }
            if self.rts != ReturnsToScale::Crs {
                self.b_local[m + s] = 1.0;
            }

            // Try original-DEA optimal basis first (often 0-degeneracy, 1-3 pivots).
            if let Some(wb_all) = warm_bases {
                let wb = &wb_all[i * p..(i + 1) * p];
                if wb.iter().all(|&c_idx| c_idx < q) {
                    let warm = self.ws.solve_warm_basis_fast(
                        q,
                        &self.a_cols,
                        Some(&self.a_rows),
                        Some((col_radial, &self.radial_col)),
                        &self.b_local,
                        &self.c,
                        wb,
                        self.solver.config(),
                        true,
                        true,
                        None,
                    )?;
                    if warm.status == LpStatus::Optimal {
                        let score = match self.orientation {
                            Orientation::Input => warm.objective_value,
                            Orientation::Output => -warm.objective_value,
                        };
                        if score.is_finite() && score > 0.0 {
                            self.ws.promote_basis_to_active(n, &self.a_cols, &self.c);
                            *out_slot = score;
                            continue;
                        }
                    }
                }
            }

            let mut pos = 0usize;
            self.init_basis[pos] = col_radial;
            pos += 1;
            self.init_basis[pos] = i;
            pos += 1;
            match (self.orientation, self.rts) {
                (Orientation::Input, ReturnsToScale::Crs)
                | (Orientation::Output, ReturnsToScale::Crs) => {
                    for r in 0..m {
                        if r != r0 {
                            self.init_basis[pos] = slack_in_start + r;
                            pos += 1;
                        }
                    }
                    for k in 0..s {
                        if k != k0 {
                            self.init_basis[pos] = slack_out_start + k;
                            pos += 1;
                        }
                    }
                }
                (Orientation::Input, _) => {
                    for r in 0..m {
                        if r != r0 {
                            self.init_basis[pos] = slack_in_start + r;
                            pos += 1;
                        }
                    }
                    for k in 0..s {
                        self.init_basis[pos] = slack_out_start + k;
                        pos += 1;
                    }
                }
                (Orientation::Output, _) => {
                    for r in 0..m {
                        self.init_basis[pos] = slack_in_start + r;
                        pos += 1;
                    }
                    for k in 0..s {
                        if k != k0 {
                            self.init_basis[pos] = slack_out_start + k;
                            pos += 1;
                        }
                    }
                }
            }

            let analytic = DeaAnalyticBasis {
                is_input: self.orientation == Orientation::Input,
                has_rts_row: self.rts != ReturnsToScale::Crs,
                m,
                s,
                r0,
                k0,
                ref_col_idx: i,
            };
            let fast = self.ws.solve_warm_basis_fast(
                q,
                &self.a_cols,
                Some(&self.a_rows),
                Some((col_radial, &self.radial_col)),
                &self.b_local,
                &self.c,
                &self.init_basis,
                self.solver.config(),
                true,
                true,
                Some(analytic),
            )?;

            if fast.status == LpStatus::Optimal {
                let score = match self.orientation {
                    Orientation::Input => fast.objective_value,
                    Orientation::Output => -fast.objective_value,
                };
                if score.is_finite() && score > 0.0 {
                    self.ws.promote_basis_to_active(n, &self.a_cols, &self.c);
                    *out_slot = score;
                    continue;
                }
            }

            // Rare numerical fallback: full Two-Phase Revised Simplex with Ruiz equilibration.
            let lp = build_stage1_lp_from_slices(
                n,
                m,
                s,
                ref_x,
                ref_y,
                x_eval,
                y_eval,
                self.orientation,
                self.rts,
                &self.in_inv,
                &self.out_inv,
            )?;
            let sol = self.solver.solve(&lp)?;
            match sol.status {
                LpStatus::Optimal => {
                    *out_slot = if sol.objective_value.is_finite() && sol.objective_value > 0.0 {
                        sol.objective_value
                    } else {
                        f64::NAN
                    };
                }
                LpStatus::Infeasible | LpStatus::Unbounded => {
                    *out_slot = f64::NAN;
                }
                LpStatus::MaxIterations => {
                    return Err(BankdeaError::LpMaxIterations {
                        iterations: sol.iterations,
                        context: format!("Bootstrap Stage 1 DEA DMU {i}"),
                    });
                }
                LpStatus::NumericalFailure => {
                    return Err(BankdeaError::NumericalFailure(format!(
                        "Bootstrap Stage 1 DEA numerical failure at DMU {i}"
                    )));
                }
            }
        }

        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn build_stage1_lp_from_slices(
    n_ref: usize,
    m: usize,
    s: usize,
    x_ref: &[f64],
    y_ref: &[f64],
    x_eval: &[f64],
    y_eval: &[f64],
    orientation: Orientation,
    rts: ReturnsToScale,
    in_inv: &[f64],
    out_inv: &[f64],
) -> Result<LpProblem> {
    let n_vars = n_ref + 1;
    let col_radial = n_ref;

    let mut obj = vec![0.0_f64; n_vars];
    obj[col_radial] = 1.0;
    let sense = match orientation {
        Orientation::Input => LpSense::Minimize,
        Orientation::Output => LpSense::Maximize,
    };
    let mut lp = LpProblem::new(sense, obj)?;

    for r in 0..m {
        let mut row = vec![0.0_f64; n_vars];
        for j in 0..n_ref {
            row[j] = x_ref[j * m + r] * in_inv[r];
        }
        let rhs = match orientation {
            Orientation::Input => {
                row[col_radial] = -x_eval[r] * in_inv[r];
                0.0
            }
            Orientation::Output => x_eval[r] * in_inv[r],
        };
        lp.add_constraint(row, ConstraintSense::LessOrEqual, rhs)?;
    }

    for k in 0..s {
        let mut row = vec![0.0_f64; n_vars];
        for j in 0..n_ref {
            row[j] = y_ref[j * s + k] * out_inv[k];
        }
        let rhs = match orientation {
            Orientation::Input => y_eval[k] * out_inv[k],
            Orientation::Output => {
                row[col_radial] = -y_eval[k] * out_inv[k];
                0.0
            }
        };
        lp.add_constraint(row, ConstraintSense::GreaterOrEqual, rhs)?;
    }

    match rts {
        ReturnsToScale::Crs => {}
        ReturnsToScale::Vrs => {
            let mut row = vec![1.0_f64; n_vars];
            row[col_radial] = 0.0;
            lp.add_constraint(row, ConstraintSense::Equal, 1.0)?;
        }
        ReturnsToScale::Nirs => {
            let mut row = vec![1.0_f64; n_vars];
            row[col_radial] = 0.0;
            lp.add_constraint(row, ConstraintSense::LessOrEqual, 1.0)?;
        }
        ReturnsToScale::Ndrs => {
            let mut row = vec![1.0_f64; n_vars];
            row[col_radial] = 0.0;
            lp.add_constraint(row, ConstraintSense::GreaterOrEqual, 1.0)?;
        }
    }

    Ok(lp)
}

/// Fast Stage 1 radial score evaluation of `evaluated` against `reference` when
/// `reference` has the same number of DMUs and each DMU `i` is a positive radial scaling
/// of `reference[i]` (true for self-DEA and Simar-Wilson bootstrap pseudo-datasets!).
pub(crate) fn solve_stage1_scores_with_self_basis(
    evaluated: &DeaDataset,
    reference: &DeaDataset,
    orientation: Orientation,
    rts: ReturnsToScale,
    simplex_config: &SimplexConfig,
    num_threads: usize,
) -> Result<Vec<Option<f64>>> {
    let (scores, _, _) = solve_stage1_scores_and_bases_with_self_basis(
        evaluated,
        reference,
        orientation,
        rts,
        simplex_config,
        num_threads,
        false,
    )?;
    Ok(scores)
}

/// Variant returning optimal bases (flat `n * p`, stride `p`) when `capture_bases` is `true`,
/// enabling zero-degeneracy warm-starts across Simar-Wilson bootstrap replications.
pub(crate) fn solve_stage1_scores_and_bases_with_self_basis(
    evaluated: &DeaDataset,
    reference: &DeaDataset,
    orientation: Orientation,
    rts: ReturnsToScale,
    simplex_config: &SimplexConfig,
    num_threads: usize,
    capture_bases: bool,
) -> Result<(Vec<Option<f64>>, Vec<usize>, usize)> {
    let n = evaluated.n_dmus();
    if reference.n_dmus() != n
        || reference.n_inputs() != evaluated.n_inputs()
        || reference.n_outputs() != evaluated.n_outputs()
    {
        return Err(BankdeaError::DimensionMismatch {
            expected: n,
            actual: reference.n_dmus(),
            context: "solve_stage1_scores_with_self_basis",
        });
    }

    let template = ScaledStage1Template::from_reference(reference, orientation, rts);
    let p = template.p;
    let threads = resolve_num_threads(num_threads).min(n).max(1);
    let solver = SimplexSolver::with_config(simplex_config.clone())?;
    let mut out = vec![None; n];
    let mut bases = if capture_bases {
        vec![usize::MAX; n * p]
    } else {
        Vec::new()
    };
    let mut slack_seed: Vec<usize> = Vec::with_capacity(ACTIVE_CAP);
    if template.n_ref > 32 {
        let n_slacks = template.q - (template.n_ref + 1);
        let k_front = ACTIVE_CAP.saturating_sub(n_slacks).min(template.n_ref);
        for t in 0..k_front {
            slack_seed.push((t * template.n_ref) / k_front);
        }
    }
    slack_seed.extend((template.n_ref + 1)..template.q);

    if threads <= 1 || n < 8 {
        if !capture_bases && n >= 64 && p <= 32 && std::ptr::eq(evaluated, reference) {
            let m_in = reference.n_inputs();
            let s_out = reference.n_outputs();
            let mut hws =
                HullDeaWorkspace::new(n, m_in, s_out, orientation, rts, simplex_config, &[])?;
            let order: Vec<usize> = (0..n).collect();
            let mut scores = vec![f64::NAN; n];
            hws.evaluate_self_scaled_into(
                evaluated.inputs_slice(),
                evaluated.outputs_slice(),
                reference.inputs_slice(),
                reference.outputs_slice(),
                true,
                true,
                None,
                &order,
                if n >= 128 { 64 } else { 0 },
                None,
                None,
                &mut scores,
            )?;
            let out: Vec<Option<f64>> = scores
                .into_iter()
                .map(|v| (v.is_finite() && v > 0.0).then_some(v))
                .collect();
            return Ok((out, bases, p));
        }
        let mut radial_col = vec![0.0_f64; p];
        let mut b_local = vec![0.0_f64; p];
        let mut init_basis = vec![0usize; p];
        let mut ws = StandardSimplexWorkspace::new(p, template.q);
        ws.set_dea_pricing_structure(
            template.n_ref,
            (rts != ReturnsToScale::Crs).then_some(template.m + template.s),
        );
        ws.update_col_norms(template.q, &template.a_base);
        ws.reset_active_cols(template.q, &template.a_base, &template.c, &slack_seed);
        for (i, slot) in out.iter_mut().enumerate().take(n) {
            let b_out = if capture_bases {
                Some(&mut bases[i * p..(i + 1) * p])
            } else {
                None
            };
            *slot = solve_single_bootstrap_dmu(
                i,
                evaluated,
                reference,
                &template,
                &mut radial_col,
                &mut b_local,
                &mut init_basis,
                &mut ws,
                &solver,
                b_out,
            )?;
        }
        return Ok((out, bases, p));
    }

    let chunk_size = n.div_ceil(threads);
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(threads);
        if capture_bases {
            for (tid, (out_chunk, base_chunk)) in out
                .chunks_mut(chunk_size)
                .zip(bases.chunks_mut(chunk_size * p))
                .enumerate()
            {
                let start = tid * chunk_size;
                let template_ref = &template;
                let solver_ref = &solver;
                let slack_seed_ref = &slack_seed;
                handles.push(scope.spawn(move || -> Result<()> {
                    let mut radial_col = vec![0.0_f64; p];
                    let mut b_local = vec![0.0_f64; p];
                    let mut init_basis = vec![0usize; p];
                    let mut ws = StandardSimplexWorkspace::new(p, template_ref.q);
                    ws.set_dea_pricing_structure(
                        template_ref.n_ref,
                        (rts != ReturnsToScale::Crs).then_some(template_ref.m + template_ref.s),
                    );
                    ws.update_col_norms(template_ref.q, &template_ref.a_base);
                    ws.reset_active_cols(
                        template_ref.q,
                        &template_ref.a_base,
                        &template_ref.c,
                        slack_seed_ref,
                    );
                    for (offset, (slot, b_slot)) in out_chunk
                        .iter_mut()
                        .zip(base_chunk.chunks_exact_mut(p))
                        .enumerate()
                    {
                        *slot = solve_single_bootstrap_dmu(
                            start + offset,
                            evaluated,
                            reference,
                            template_ref,
                            &mut radial_col,
                            &mut b_local,
                            &mut init_basis,
                            &mut ws,
                            solver_ref,
                            Some(b_slot),
                        )?;
                    }
                    Ok(())
                }));
            }
        } else {
            for (tid, out_chunk) in out.chunks_mut(chunk_size).enumerate() {
                let start = tid * chunk_size;
                let template_ref = &template;
                let solver_ref = &solver;
                let slack_seed_ref = &slack_seed;
                handles.push(scope.spawn(move || -> Result<()> {
                    let mut radial_col = vec![0.0_f64; p];
                    let mut b_local = vec![0.0_f64; p];
                    let mut init_basis = vec![0usize; p];
                    let mut ws = StandardSimplexWorkspace::new(p, template_ref.q);
                    ws.set_dea_pricing_structure(
                        template_ref.n_ref,
                        (rts != ReturnsToScale::Crs).then_some(template_ref.m + template_ref.s),
                    );
                    ws.update_col_norms(template_ref.q, &template_ref.a_base);
                    ws.reset_active_cols(
                        template_ref.q,
                        &template_ref.a_base,
                        &template_ref.c,
                        slack_seed_ref,
                    );
                    for (offset, slot) in out_chunk.iter_mut().enumerate() {
                        *slot = solve_single_bootstrap_dmu(
                            start + offset,
                            evaluated,
                            reference,
                            template_ref,
                            &mut radial_col,
                            &mut b_local,
                            &mut init_basis,
                            &mut ws,
                            solver_ref,
                            None,
                        )?;
                    }
                    Ok(())
                }));
            }
        }
        for h in handles {
            match h.join() {
                Ok(res) => res?,
                Err(_) => {
                    return Err(BankdeaError::NumericalFailure(
                        "worker thread panicked during DEA solve".to_string(),
                    ));
                }
            }
        }
        Ok(())
    })?;

    Ok((out, bases, p))
}

#[allow(clippy::too_many_arguments)]
fn solve_single_bootstrap_dmu(
    i: usize,
    evaluated: &DeaDataset,
    reference: &DeaDataset,
    template: &ScaledStage1Template,
    radial_col: &mut [f64],
    b_local: &mut [f64],
    init_basis: &mut [usize],
    ws: &mut StandardSimplexWorkspace,
    solver: &SimplexSolver,
    basis_out: Option<&mut [usize]>,
) -> Result<Option<f64>> {
    let x_eval = evaluated.dmu_inputs(i)?;
    let y_eval = evaluated.dmu_outputs(i)?;
    template.fill_radial_col_and_rhs(radial_col, b_local, x_eval, y_eval);
    let analytic = template.build_self_init_basis(i, x_eval, y_eval, init_basis);

    // Every thread shares the exact same immutable deterministic active seed, so
    // `solve_stage1` is both fast (~3x vs full scan) and bit-identical across 1 vs N threads.
    let fast = ws.solve_warm_basis_fast(
        template.q,
        &template.a_base,
        Some(&template.a_rows_base),
        Some((template.n_ref, radial_col)),
        b_local,
        &template.c,
        init_basis,
        solver.config(),
        true,
        true,
        Some(analytic),
    )?;
    let is_self_eval = std::ptr::eq(evaluated, reference);
    if fast.status == LpStatus::Optimal {
        let mut score = match template.orientation {
            Orientation::Input => fast.objective_value,
            Orientation::Output => -fast.objective_value,
        };
        if score.is_finite() && score > 0.0 {
            if let Some(dst) = basis_out {
                dst.copy_from_slice(ws.basis());
            }
            if is_self_eval {
                score = clamp_self_score(score, template.orientation, solver.config().verify_tol);
            }
            return Ok(Some(score));
        }
    }

    // Fallback to full Two-Phase Revised Simplex with Ruiz equilibration.
    let lp = build_stage1_lp_problem(
        reference,
        x_eval,
        y_eval,
        template.orientation,
        template.rts,
        &template.in_inv,
        &template.out_inv,
    )?;
    let sol = solver.solve(&lp)?;
    match sol.status {
        LpStatus::Optimal => {
            let mut score = sol.objective_value;
            if is_self_eval {
                score = clamp_self_score(score, template.orientation, solver.config().verify_tol);
            }
            Ok(Some(score))
        }
        LpStatus::Infeasible | LpStatus::Unbounded => Ok(None),
        LpStatus::MaxIterations => Err(BankdeaError::LpMaxIterations {
            iterations: sol.iterations,
            context: format!("Stage 1 DEA DMU {i}"),
        }),
        LpStatus::NumericalFailure => Err(BankdeaError::NumericalFailure(format!(
            "Stage 1 DEA numerical failure at DMU {i}"
        ))),
    }
}

/// Solves two-stage CCR/BCC/NIRS/NDRS DEA across all DMUs in `dataset`.
pub fn solve_dea(dataset: &DeaDataset, config: &DeaConfig) -> Result<DeaResult> {
    validate_dea_config(config)?;
    let n = dataset.n_dmus();
    let m = dataset.n_inputs();
    let s = dataset.n_outputs();
    let solver = SimplexSolver::with_config(config.simplex.clone())?;
    let template = ScaledStage1Template::from_reference(dataset, config.orientation, config.rts);
    let stage2_tpl = if config.compute_slacks {
        Some(ScaledStage2Template::from_stage1(dataset, &template))
    } else {
        None
    };
    let threads = resolve_num_threads(config.num_threads).min(n).max(1);
    let mut slack_seed_s1: Vec<usize> = Vec::with_capacity(ACTIVE_CAP);
    if template.n_ref > 32 {
        let n_slacks = template.q - (template.n_ref + 1);
        let k_front = ACTIVE_CAP.saturating_sub(n_slacks).min(template.n_ref);
        for t in 0..k_front {
            slack_seed_s1.push((t * template.n_ref) / k_front);
        }
    }
    slack_seed_s1.extend((template.n_ref + 1)..template.q);
    let slack_seed_s2: Vec<usize> = stage2_tpl
        .as_ref()
        .map(|t| (n..t.q_struct).collect())
        .unwrap_or_default();

    struct DeaWorkerScratch {
        radial_col: Vec<f64>,
        b_local: Vec<f64>,
        init_basis: Vec<usize>,
        ws: StandardSimplexWorkspace,
        ws2: Option<StandardSimplexWorkspace>,
        b2_local: Vec<f64>,
        s2_init_basis: Vec<usize>,
    }

    impl DeaWorkerScratch {
        fn new(
            template: &ScaledStage1Template,
            stage2_tpl: Option<&ScaledStage2Template>,
            slack_seed_s1: &[usize],
            slack_seed_s2: &[usize],
        ) -> Self {
            let mut ws = StandardSimplexWorkspace::new(template.p, template.q);
            ws.set_dea_pricing_structure(
                template.n_ref,
                (template.rts != ReturnsToScale::Crs).then_some(template.m + template.s),
            );
            ws.update_col_norms(template.q, &template.a_base);
            ws.reset_active_cols(template.q, &template.a_base, &template.c, slack_seed_s1);
            let ws2 = stage2_tpl.map(|t| {
                let mut w = StandardSimplexWorkspace::new(t.p, t.q_total);
                w.set_dea_pricing_structure(
                    template.n_ref,
                    (t.rts != ReturnsToScale::Crs).then_some(t.m + t.s),
                );
                w.reset_active_cols(t.q_struct, &t.a_base, &t.c, slack_seed_s2);
                w
            });
            Self {
                radial_col: vec![0.0_f64; template.p],
                b_local: vec![0.0_f64; template.p],
                init_basis: vec![0usize; template.p],
                ws,
                ws2,
                b2_local: vec![0.0_f64; template.p],
                s2_init_basis: vec![0usize; template.p],
            }
        }
    }

    let solve_one_dmu = |i: usize, sc: &mut DeaWorkerScratch| -> Result<DeaDmuResult> {
        let x_eval = dataset.dmu_inputs(i)?;
        let y_eval = dataset.dmu_outputs(i)?;
        template.fill_radial_col_and_rhs(&mut sc.radial_col, &mut sc.b_local, x_eval, y_eval);
        let analytic = template.build_self_init_basis(i, x_eval, y_eval, &mut sc.init_basis);

        let fast = sc.ws.solve_warm_basis_fast(
            template.q,
            &template.a_base,
            Some(&template.a_rows_base),
            Some((template.n_ref, &sc.radial_col)),
            &sc.b_local,
            &template.c,
            &sc.init_basis,
            solver.config(),
            true,
            true,
            Some(analytic),
        )?;

        let mut fast_s1_ok = false;
        let (raw_score, input_multipliers, output_multipliers, rts_intercept, fallback_s1) =
            if fast.status == LpStatus::Optimal {
                fast_s1_ok = true;
                let score = match config.orientation {
                    Orientation::Input => fast.objective_value,
                    Orientation::Output => -fast.objective_value,
                };
                let pi = sc.ws.pi();
                let mut input_multipliers = vec![0.0_f64; m];
                for r in 0..m {
                    input_multipliers[r] = (-pi[r] * template.in_inv[r]).max(0.0);
                }
                let mut output_multipliers = vec![0.0_f64; s];
                for k in 0..s {
                    output_multipliers[k] = (pi[m + k] * template.out_inv[k]).max(0.0);
                }
                let rts_intercept = if config.rts == ReturnsToScale::Crs {
                    0.0
                } else {
                    -pi[m + s]
                };
                (
                    score,
                    input_multipliers,
                    output_multipliers,
                    rts_intercept,
                    None,
                )
            } else {
                let lp = build_stage1_lp_problem(
                    dataset,
                    x_eval,
                    y_eval,
                    config.orientation,
                    config.rts,
                    &template.in_inv,
                    &template.out_inv,
                )?;
                let sol = solver.solve(&lp)?;
                let s1 = match sol.status {
                    LpStatus::Optimal => extract_stage1_from_full_solution(
                        &sol,
                        dataset,
                        x_eval,
                        y_eval,
                        config.orientation,
                        config.rts,
                        &template.in_inv,
                        &template.out_inv,
                    ),
                    LpStatus::Infeasible => {
                        return Err(BankdeaError::LpInfeasible {
                            context: format!("Stage 1 DEA DMU {i}"),
                        });
                    }
                    LpStatus::Unbounded => {
                        return Err(BankdeaError::LpUnbounded {
                            context: format!("Stage 1 DEA DMU {i}"),
                        });
                    }
                    LpStatus::MaxIterations => {
                        return Err(BankdeaError::LpMaxIterations {
                            iterations: sol.iterations,
                            context: format!("Stage 1 DEA DMU {i}"),
                        });
                    }
                    LpStatus::NumericalFailure => {
                        return Err(BankdeaError::NumericalFailure(format!(
                            "Stage 1 DEA numerical failure at DMU {i}"
                        )));
                    }
                };
                (
                    s1.score,
                    s1.input_multipliers.clone(),
                    s1.output_multipliers.clone(),
                    s1.rts_intercept,
                    Some(s1),
                )
            };

        let score = clamp_self_score(raw_score, config.orientation, solver.config().verify_tol);

        let (input_slacks, output_slacks, input_targets, output_targets, peers) =
            if let (Some(tpl2), Some(ref mut w2)) = (stage2_tpl.as_ref(), sc.ws2.as_mut()) {
                tpl2.fill_rhs(&mut sc.b2_local, x_eval, y_eval, score);

                // Attempt zero-Phase-I warm-start of Stage 2 from Stage 1's optimal basis.
                let mut s2_done = false;
                if fast_s1_ok {
                    let b1 = sc.ws.basis();
                    let mut rad_slot: Option<usize> = None;
                    for (k, &var) in b1.iter().enumerate() {
                        if var == n {
                            rad_slot = Some(k);
                        } else {
                            sc.s2_init_basis[k] = if var < n { var } else { var - 1 };
                        }
                    }
                    if let Some(rs) = rad_slot {
                        // Pick a non-basic slack/surplus column for the radial slot.
                        let mut cand_slack: Option<usize> = None;
                        for slack_col in n..(n + m + s) {
                            let used = sc
                                .s2_init_basis
                                .iter()
                                .enumerate()
                                .any(|(k, &v)| k != rs && v == slack_col);
                            if !used {
                                cand_slack = Some(slack_col);
                                break;
                            }
                        }
                        if let Some(sc_col) = cand_slack {
                            sc.s2_init_basis[rs] = sc_col;
                            let out2_warm = w2.solve_warm_basis_fast(
                                tpl2.q_struct,
                                &tpl2.a_base[..tpl2.p * tpl2.q_struct],
                                Some(&tpl2.a_rows_struct),
                                None,
                                &sc.b2_local,
                                &tpl2.c,
                                &sc.s2_init_basis,
                                solver.config(),
                                true,
                                false,
                                None,
                            )?;
                            if out2_warm.status == LpStatus::Optimal {
                                w2.promote_basis_to_active(n, &tpl2.a_base, &tpl2.c);
                                s2_done = true;
                            }
                        }
                    }
                }

                if !s2_done {
                    let out2 = w2.solve_two_phase_flat(
                        tpl2.q_struct,
                        tpl2.q_total,
                        &tpl2.a_base,
                        Some(&tpl2.a_rows_struct),
                        None,
                        &sc.b2_local,
                        &tpl2.c,
                        &tpl2.init_basis,
                        solver.config(),
                        true,
                    )?;
                    if out2.status == LpStatus::Optimal {
                        w2.promote_basis_to_active(n, &tpl2.a_base, &tpl2.c);
                        s2_done = true;
                    }
                }

                if s2_done {
                    let mut s_in = vec![0.0_f64; m];
                    let mut s_out = vec![0.0_f64; s];
                    let b2 = w2.basis();
                    let xb2 = w2.x_b();
                    for (k, &var) in b2.iter().enumerate() {
                        let val = xb2[k].max(0.0);
                        if var >= n && var < n + m {
                            let r = var - n;
                            s_in[r] = val / tpl2.in_inv[r];
                        } else if var >= n + m && var < n + m + s {
                            let ok = var - (n + m);
                            s_out[ok] = val / tpl2.out_inv[ok];
                        }
                    }
                    let (in_tgt, out_tgt, peers) =
                        compute_targets_and_peers_from_basis(dataset, b2, xb2, config.peer_tol);
                    (s_in, s_out, in_tgt, out_tgt, peers)
                } else {
                    let (lambdas, s_in, s_out) = solve_stage2_slacks(
                        dataset,
                        i,
                        score,
                        config.orientation,
                        config.rts,
                        &solver,
                    )?;
                    let (in_tgt, out_tgt, peers) =
                        compute_targets_and_peers(dataset, &lambdas, config.peer_tol);
                    (s_in, s_out, in_tgt, out_tgt, peers)
                }
            } else if fast_s1_ok {
                let mut s_in = vec![0.0_f64; m];
                let mut s_out = vec![0.0_f64; s];
                let slack_in_start = n + 1;
                let slack_out_start = slack_in_start + m;
                let b1 = sc.ws.basis();
                let xb1 = sc.ws.x_b();
                for (k, &var) in b1.iter().enumerate() {
                    let val = xb1[k].max(0.0);
                    if var >= slack_in_start && var < slack_out_start {
                        let r = var - slack_in_start;
                        s_in[r] = val / template.in_inv[r];
                    } else if var >= slack_out_start && var < slack_out_start + s {
                        let ok = var - slack_out_start;
                        s_out[ok] = val / template.out_inv[ok];
                    }
                }
                let (in_tgt, out_tgt, peers) =
                    compute_targets_and_peers_from_basis(dataset, b1, xb1, config.peer_tol);
                (s_in, s_out, in_tgt, out_tgt, peers)
            } else if let Some(s1) = fallback_s1 {
                let (in_tgt, out_tgt, peers) =
                    compute_targets_and_peers(dataset, &s1.lambdas, config.peer_tol);
                (s1.input_slacks, s1.output_slacks, in_tgt, out_tgt, peers)
            } else {
                return Err(BankdeaError::NumericalFailure(format!(
                    "Stage 1 DEA missing solution at DMU {i}"
                )));
            };

        let total_slack = kahan_sum(&input_slacks) + kahan_sum(&output_slacks);
        let mut scaled_slack = 0.0_f64;
        for r in 0..m {
            scaled_slack += input_slacks[r] * template.in_inv[r];
        }
        for k in 0..s {
            scaled_slack += output_slacks[k] * template.out_inv[k];
        }
        let is_weakly_efficient = (score - 1.0).abs() <= config.efficiency_tol;
        let is_strongly_efficient = is_weakly_efficient && scaled_slack <= config.slack_tol;
        let shephard_distance = 1.0 / score;
        let inefficiency_delta = match config.orientation {
            Orientation::Input => 1.0 / score,
            Orientation::Output => score,
        };

        Ok(DeaDmuResult {
            dmu_index: i,
            dmu_id: dataset.dmu_ids()[i].clone(),
            score,
            shephard_distance,
            inefficiency_delta,
            is_weakly_efficient,
            is_strongly_efficient,
            input_slacks,
            output_slacks,
            total_slack,
            input_targets,
            output_targets,
            peers,
            input_multipliers,
            output_multipliers,
            rts_intercept,
            scale_efficiency: None,
            rts_classification: None,
        })
    };

    let mut dmus: Vec<DeaDmuResult> = if threads <= 1 || n < 4 {
        let mut sc = DeaWorkerScratch::new(
            &template,
            stage2_tpl.as_ref(),
            &slack_seed_s1,
            &slack_seed_s2,
        );
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(solve_one_dmu(i, &mut sc)?);
        }
        out
    } else {
        let chunk_size = n.div_ceil(threads);
        let mut buckets: Vec<Vec<DeaDmuResult>> = vec![Vec::new(); threads];
        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(threads);
            for (tid, bucket) in buckets.iter_mut().enumerate() {
                let start = tid * chunk_size;
                if start >= n {
                    continue;
                }
                let end = (start + chunk_size).min(n);
                let solve_ref = &solve_one_dmu;
                let template_ref = &template;
                let stage2_ref = &stage2_tpl;
                let s1_seed_ref = &slack_seed_s1;
                let s2_seed_ref = &slack_seed_s2;
                handles.push(scope.spawn(move || -> Result<()> {
                    let mut sc = DeaWorkerScratch::new(
                        template_ref,
                        stage2_ref.as_ref(),
                        s1_seed_ref,
                        s2_seed_ref,
                    );
                    bucket.reserve(end - start);
                    for i in start..end {
                        bucket.push(solve_ref(i, &mut sc)?);
                    }
                    Ok(())
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(res) => res?,
                    Err(_) => {
                        return Err(BankdeaError::NumericalFailure(
                            "worker thread panicked during solve_dea".to_string(),
                        ));
                    }
                }
            }
            Ok(())
        })?;
        let mut out = Vec::with_capacity(n);
        for b in buckets {
            out.extend(b);
        }
        out
    };

    if config.compute_rts_classification {
        let known_scores: Vec<f64> = dmus.iter().map(|d| d.score).collect();
        let scale_res = solve_scale_efficiency_with_known(
            dataset,
            config.orientation,
            config,
            Some((config.rts, &known_scores)),
        )?;
        for (dmu, se) in dmus.iter_mut().zip(scale_res.iter()) {
            dmu.scale_efficiency = Some(se.scale_efficiency);
            dmu.rts_classification = Some(se.rts);
        }
    }

    let scores: Vec<f64> = dmus.iter().map(|d| d.score).collect();
    let mean_score = kahan_sum(&scores) / (n as f64);
    let geometric_mean_score = geometric_mean(&scores)?;
    let n_weakly_efficient = dmus.iter().filter(|d| d.is_weakly_efficient).count();
    let n_strongly_efficient = dmus.iter().filter(|d| d.is_strongly_efficient).count();

    Ok(DeaResult {
        orientation: config.orientation,
        rts: config.rts,
        dmus,
        mean_score,
        geometric_mean_score,
        n_weakly_efficient,
        n_strongly_efficient,
    })
}

/// Evaluates Stage 1 radial Farrell scores of each DMU in `evaluated` against the
/// production frontier spanned by `reference` (used for cross-period Malmquist distance
/// functions and bootstrap pseudo-frontiers).
///
/// Returns `None` for any DMU whose cross-frontier LP is infeasible (e.g., under VRS
/// or semi-positive mixed-period evaluation).
pub fn solve_dea_against_reference(
    evaluated: &DeaDataset,
    reference: &DeaDataset,
    config: &DeaConfig,
) -> Result<Vec<Option<f64>>> {
    validate_dea_config(config)?;
    if evaluated.n_inputs() != reference.n_inputs() {
        return Err(BankdeaError::DimensionMismatch {
            expected: reference.n_inputs(),
            actual: evaluated.n_inputs(),
            context: "solve_dea_against_reference inputs",
        });
    }
    if evaluated.n_outputs() != reference.n_outputs() {
        return Err(BankdeaError::DimensionMismatch {
            expected: reference.n_outputs(),
            actual: evaluated.n_outputs(),
            context: "solve_dea_against_reference outputs",
        });
    }

    let n_eval = evaluated.n_dmus();
    let solver = SimplexSolver::with_config(config.simplex.clone())?;
    let template = ScaledStage1Template::from_reference(reference, config.orientation, config.rts);
    let p = template.p;
    let m = template.m;
    let s = template.s;
    let q_struct = template.q;
    let has_rts_row = config.rts != ReturnsToScale::Crs;
    let rts_needs_art = matches!(config.rts, ReturnsToScale::Vrs | ReturnsToScale::Ndrs);
    let n_art = s + usize::from(rts_needs_art);
    let q_total = q_struct + n_art;

    // Extend flat column-major template with unit artificial columns for Phase I.
    let mut a_two_phase = Vec::with_capacity(p * q_total);
    a_two_phase.extend_from_slice(&template.a_base);
    a_two_phase.resize(p * q_total, 0.0);
    let mut init_basis = vec![0usize; p];
    let slack_in_start = template.n_ref + 1;
    for (r, slot) in init_basis.iter_mut().enumerate().take(m) {
        *slot = slack_in_start + r;
    }
    for k in 0..s {
        let art_col = q_struct + k;
        a_two_phase[art_col * p + m + k] = 1.0;
        init_basis[m + k] = art_col;
    }
    if has_rts_row {
        if rts_needs_art {
            let art_col = q_struct + s;
            a_two_phase[art_col * p + m + s] = 1.0;
            init_basis[m + s] = art_col;
        } else {
            init_basis[m + s] = slack_in_start + m + s;
        }
    }

    let threads = resolve_num_threads(config.num_threads).min(n_eval).max(1);
    let mut out = vec![None; n_eval];
    let slack_seed: Vec<usize> = ((template.n_ref + 1)..q_struct).collect();

    let eval_one = |i: usize,
                    radial_col: &mut [f64],
                    b_local: &mut [f64],
                    warm_basis: &mut [usize],
                    ws: &mut StandardSimplexWorkspace|
     -> Result<Option<f64>> {
        let x_eval = evaluated.dmu_inputs(i)?;
        let y_eval = evaluated.dmu_outputs(i)?;
        template.fill_radial_col_and_rhs(radial_col, b_local, x_eval, y_eval);

        // Zero-Phase-I warm-start for CRS cross-frontier LPs (e.g., Malmquist mixed-period LPs).
        if config.rts == ReturnsToScale::Crs {
            let j0 = if i < template.n_ref { i } else { 0 };
            let x_ref_j0 = reference.dmu_inputs(j0)?;
            let y_ref_j0 = reference.dmu_outputs(j0)?;
            if let Some(analytic) =
                template.build_crs_cross_basis(j0, x_ref_j0, y_ref_j0, x_eval, y_eval, warm_basis)
            {
                let warm = ws.solve_warm_basis_fast(
                    q_struct,
                    &template.a_base,
                    Some(&template.a_rows_base),
                    Some((template.n_ref, radial_col)),
                    b_local,
                    &template.c,
                    warm_basis,
                    solver.config(),
                    true,
                    true,
                    Some(analytic),
                )?;
                if warm.status == LpStatus::Optimal {
                    let score = match config.orientation {
                        Orientation::Input => warm.objective_value,
                        Orientation::Output => -warm.objective_value,
                    };
                    if score.is_finite() && score > 0.0 {
                        ws.promote_basis_to_active(template.n_ref, &template.a_base, &template.c);
                        return Ok(Some(score));
                    }
                }
            }
        }

        let fast = ws.solve_two_phase_flat(
            q_struct,
            q_total,
            &a_two_phase,
            Some(&template.a_rows_base),
            Some((template.n_ref, radial_col)),
            b_local,
            &template.c,
            &init_basis,
            solver.config(),
            true,
        )?;
        if fast.status == LpStatus::Optimal {
            let score = match config.orientation {
                Orientation::Input => fast.objective_value,
                Orientation::Output => -fast.objective_value,
            };
            if score.is_finite() && score > 0.0 {
                ws.promote_basis_to_active(template.n_ref, &template.a_base, &template.c);
                return Ok(Some(score));
            }
        }

        // Exact fallback with Ruiz equilibration (guards ill-conditioned LPs against false infeasibility).
        let lp = build_stage1_lp_problem(
            reference,
            x_eval,
            y_eval,
            config.orientation,
            config.rts,
            &template.in_inv,
            &template.out_inv,
        )?;
        let sol = solver.solve(&lp)?;
        match sol.status {
            LpStatus::Optimal => {
                if sol.objective_value.is_finite() && sol.objective_value > 0.0 {
                    Ok(Some(sol.objective_value))
                } else {
                    Ok(None)
                }
            }
            LpStatus::Infeasible | LpStatus::Unbounded => Ok(None),
            LpStatus::MaxIterations => Err(BankdeaError::LpMaxIterations {
                iterations: sol.iterations,
                context: format!("cross-frontier DEA DMU {i}"),
            }),
            LpStatus::NumericalFailure => Err(BankdeaError::NumericalFailure(format!(
                "cross-frontier DEA numerical failure at DMU {i}"
            ))),
        }
    };

    if threads <= 1 || n_eval < 8 {
        let mut radial_col = vec![0.0_f64; p];
        let mut b_local = vec![0.0_f64; p];
        let mut warm_basis = vec![0usize; p];
        let mut ws = StandardSimplexWorkspace::new(p, q_total);
        ws.set_dea_pricing_structure(
            template.n_ref,
            (config.rts != ReturnsToScale::Crs).then_some(m + s),
        );
        ws.update_col_norms(q_struct, &template.a_base);
        ws.reset_active_cols(q_struct, &template.a_base, &template.c, &slack_seed);
        for (i, slot) in out.iter_mut().enumerate().take(n_eval) {
            *slot = eval_one(i, &mut radial_col, &mut b_local, &mut warm_basis, &mut ws)?;
        }
        return Ok(out);
    }

    let chunk_size = n_eval.div_ceil(threads);
    let template_ref = &template;
    let slack_seed_ref = &slack_seed;
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(threads);
        for (tid, out_chunk) in out.chunks_mut(chunk_size).enumerate() {
            let start = tid * chunk_size;
            let eval_ref = &eval_one;
            handles.push(scope.spawn(move || -> Result<()> {
                let mut radial_col = vec![0.0_f64; p];
                let mut b_local = vec![0.0_f64; p];
                let mut warm_basis = vec![0usize; p];
                let mut ws = StandardSimplexWorkspace::new(p, q_total);
                ws.set_dea_pricing_structure(
                    template_ref.n_ref,
                    (config.rts != ReturnsToScale::Crs).then_some(m + s),
                );
                ws.update_col_norms(q_struct, &template_ref.a_base);
                ws.reset_active_cols(
                    q_struct,
                    &template_ref.a_base,
                    &template_ref.c,
                    slack_seed_ref,
                );
                for (offset, slot) in out_chunk.iter_mut().enumerate() {
                    *slot = eval_ref(
                        start + offset,
                        &mut radial_col,
                        &mut b_local,
                        &mut warm_basis,
                        &mut ws,
                    )?;
                }
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(res) => res?,
                Err(_) => {
                    return Err(BankdeaError::NumericalFailure(
                        "worker thread panicked during solve_dea_against_reference".to_string(),
                    ));
                }
            }
        }
        Ok(())
    })?;

    Ok(out)
}

/// Computes CRS, VRS, and NIRS efficiency scores, scale efficiency $\text{SE}_i$,
/// and Färe–Grosskopf–Lovell returns-to-scale classification for every DMU.
pub fn solve_scale_efficiency(
    dataset: &DeaDataset,
    orientation: Orientation,
    config: &DeaConfig,
) -> Result<Vec<ScaleEfficiencyResult>> {
    solve_scale_efficiency_with_known(dataset, orientation, config, None)
}

fn solve_scale_efficiency_with_known(
    dataset: &DeaDataset,
    orientation: Orientation,
    config: &DeaConfig,
    known: Option<(ReturnsToScale, &[f64])>,
) -> Result<Vec<ScaleEfficiencyResult>> {
    validate_dea_config(config)?;
    let n = dataset.n_dmus();
    let get_scores = |rts: ReturnsToScale, label: &str| -> Result<Vec<f64>> {
        if let Some((known_rts, vals)) = known {
            if known_rts == rts && vals.len() == n {
                return Ok(vals.to_vec());
            }
        }
        let opt = solve_stage1_scores_with_self_basis(
            dataset,
            dataset,
            orientation,
            rts,
            &config.simplex,
            config.num_threads,
        )?;
        let mut out = Vec::with_capacity(n);
        for (i, v) in opt.into_iter().enumerate() {
            out.push(v.ok_or_else(|| BankdeaError::LpInfeasible {
                context: format!("{label} scale efficiency DMU {i}"),
            })?);
        }
        Ok(out)
    };

    let crs_scores = get_scores(ReturnsToScale::Crs, "CRS")?;
    let vrs_scores = get_scores(ReturnsToScale::Vrs, "VRS")?;
    let nirs_scores = get_scores(ReturnsToScale::Nirs, "NIRS")?;

    let ids = dataset.dmu_ids();
    let mut results = Vec::with_capacity(n);

    for i in 0..n {
        let crs = crs_scores[i];
        let vrs = vrs_scores[i];
        let nirs = nirs_scores[i];

        let raw_se = match orientation {
            Orientation::Input => crs / vrs,
            Orientation::Output => vrs / crs,
        };
        let scale_efficiency = raw_se.clamp(0.0, 1.0);

        let rts = if (scale_efficiency - 1.0).abs() <= config.rts_tol {
            RtsClassification::Constant
        } else if (vrs - nirs).abs() <= config.rts_tol {
            RtsClassification::Decreasing
        } else {
            RtsClassification::Increasing
        };

        results.push(ScaleEfficiencyResult {
            dmu_index: i,
            dmu_id: ids[i].clone(),
            crs_score: crs,
            vrs_score: vrs,
            nirs_score: nirs,
            scale_efficiency,
            rts,
        });
    }

    Ok(results)
}

/// Parametric Returns-to-Scale $F$-test diagnostics (Banker 1993, *Management Science*).
///
/// Tests $H_0: \text{CRS}$ against $H_1: \text{VRS}$ under both exponential and half-normal
/// inefficiency distribution assumptions on $\hat{\delta}_i - 1 \ge 0$.
#[derive(Debug, Clone)]
pub struct BankerRtsTestResult {
    /// Number of DMUs $N$.
    pub n_dmus: usize,
    /// Exponential inefficiency $F$-statistic $\sum(\hat{\delta}_i^{\text{CRS}} - 1) / \sum(\hat{\delta}_i^{\text{VRS}} - 1) \sim F_{2N, 2N}$.
    pub f_stat_exponential: f64,
    /// Degrees of freedom $(2N, 2N)$ for the exponential RTS test.
    pub df_exponential: (usize, usize),
    /// Upper-tail $p$-value for the exponential RTS test.
    pub p_value_exponential: f64,
    /// Half-normal inefficiency $F$-statistic $\sum(\hat{\delta}_i^{\text{CRS}} - 1)^2 / \sum(\hat{\delta}_i^{\text{VRS}} - 1)^2 \sim F_{N, N}$.
    pub f_stat_half_normal: f64,
    /// Degrees of freedom $(N, N)$ for the half-normal RTS test.
    pub df_half_normal: (usize, usize),
    /// Upper-tail $p$-value for the half-normal RTS test.
    pub p_value_half_normal: f64,
}

/// Computes Banker's (1993) parametric exponential and half-normal $F$-tests for
/// Constant vs. Variable Returns to Scale ($H_0: \text{CRS}$ vs $H_1: \text{VRS}$).
pub fn test_rts_banker(
    dataset: &DeaDataset,
    orientation: Orientation,
    config: &DeaConfig,
) -> Result<BankerRtsTestResult> {
    validate_dea_config(config)?;
    let n = dataset.n_dmus();
    if n < 2 {
        return Err(BankdeaError::InsufficientObservations {
            required: 2,
            actual: n,
            context: "test_rts_banker",
        });
    }
    // Banker (1993) requires only CRS and VRS radial efficiency scores (no NIRS needed).
    let crs_opt = solve_stage1_scores_with_self_basis(
        dataset,
        dataset,
        orientation,
        ReturnsToScale::Crs,
        &config.simplex,
        config.num_threads,
    )?;
    let vrs_opt = solve_stage1_scores_with_self_basis(
        dataset,
        dataset,
        orientation,
        ReturnsToScale::Vrs,
        &config.simplex,
        config.num_threads,
    )?;

    let mut crs_l1 = Vec::with_capacity(n);
    let mut vrs_l1 = Vec::with_capacity(n);
    let mut crs_l2 = Vec::with_capacity(n);
    let mut vrs_l2 = Vec::with_capacity(n);

    for i in 0..n {
        let crs_score = crs_opt[i].ok_or_else(|| BankdeaError::LpInfeasible {
            context: format!("Banker RTS CRS DMU {i}"),
        })?;
        let vrs_score = vrs_opt[i].ok_or_else(|| BankdeaError::LpInfeasible {
            context: format!("Banker RTS VRS DMU {i}"),
        })?;
        let d_crs = match orientation {
            Orientation::Input => (1.0 / crs_score - 1.0).max(0.0),
            Orientation::Output => (crs_score - 1.0).max(0.0),
        };
        let d_vrs = match orientation {
            Orientation::Input => (1.0 / vrs_score - 1.0).max(0.0),
            Orientation::Output => (vrs_score - 1.0).max(0.0),
        };
        crs_l1.push(d_crs);
        vrs_l1.push(d_vrs);
        crs_l2.push(d_crs * d_crs);
        vrs_l2.push(d_vrs * d_vrs);
    }

    let num_exp = kahan_sum(&crs_l1);
    let den_exp = kahan_sum(&vrs_l1);
    let f_stat_exponential = if den_exp > 1e-15 {
        (num_exp / den_exp).max(1.0)
    } else if num_exp <= 1e-15 {
        1.0
    } else {
        1e15
    };
    let p_value_exponential = f_dist_sf(f_stat_exponential, (2 * n) as f64, (2 * n) as f64)?;

    let num_hn = kahan_sum(&crs_l2);
    let den_hn = kahan_sum(&vrs_l2);
    let f_stat_half_normal = if den_hn > 1e-15 {
        (num_hn / den_hn).max(1.0)
    } else if num_hn <= 1e-15 {
        1.0
    } else {
        1e15
    };
    let p_value_half_normal = f_dist_sf(f_stat_half_normal, n as f64, n as f64)?;

    Ok(BankerRtsTestResult {
        n_dmus: n,
        f_stat_exponential,
        df_exponential: (2 * n, 2 * n),
        p_value_exponential,
        f_stat_half_normal,
        df_half_normal: (n, n),
        p_value_half_normal,
    })
}

/// Output of a two-group Monte Carlo permutation test on DEA efficiency scores.
#[derive(Debug, Clone)]
pub struct PermutationTestResult {
    /// Sample size of Group A (`group_b == false`).
    pub n_group_a: usize,
    /// Sample size of Group B (`group_b == true`).
    pub n_group_b: usize,
    /// Arithmetic mean score of Group A.
    pub mean_group_a: f64,
    /// Arithmetic mean score of Group B.
    pub mean_group_b: f64,
    /// Observed mean difference $\bar{s}_A - \bar{s}_B$.
    pub observed_diff: f64,
    /// Standard deviation of the null permutation difference distribution.
    pub permutation_std_err: f64,
    /// Exact finite-sample two-sided randomization $p$-value $(1 + \#\{|\Delta_b^*| \ge |\Delta_{\text{obs}}|\}) / (B + 1)$.
    pub p_value_two_sided: f64,
    /// Number of random permutations evaluated.
    pub permutations: usize,
}

/// Runs a deterministic two-sample randomization / permutation test comparing mean
/// DEA efficiency scores between Group A (`is_group_b[i] == false`) and Group B (`is_group_b[i] == true`).
pub fn permutation_test_group_efficiency(
    scores: &[f64],
    is_group_b: &[bool],
    permutations: usize,
    seed: u64,
) -> Result<PermutationTestResult> {
    if scores.len() != is_group_b.len() {
        return Err(BankdeaError::DimensionMismatch {
            expected: scores.len(),
            actual: is_group_b.len(),
            context: "permutation_test_group_efficiency",
        });
    }
    if permutations == 0 {
        return Err(BankdeaError::InvalidConfig(
            "permutations must be strictly positive".to_string(),
        ));
    }
    for &s in scores {
        if !s.is_finite() {
            return Err(BankdeaError::NonFiniteValue {
                context: "permutation_test_group_efficiency scores",
            });
        }
    }

    let n = scores.len();
    let n_b = is_group_b.iter().filter(|&&b| b).count();
    let n_a = n - n_b;
    if n_a == 0 || n_b == 0 {
        return Err(BankdeaError::InsufficientObservations {
            required: 1,
            actual: n_a.min(n_b),
            context: "permutation_test_group_efficiency subgroup count",
        });
    }

    let total_sum = kahan_sum(scores);
    let mut sum_b = 0.0_f64;
    let mut comp_b = 0.0_f64;
    for (&s, &flag) in scores.iter().zip(is_group_b.iter()) {
        if flag {
            let t = sum_b + s;
            if sum_b.abs() >= s.abs() {
                comp_b += (sum_b - t) + s;
            } else {
                comp_b += (s - t) + sum_b;
            }
            sum_b = t;
        }
    }
    sum_b += comp_b;
    let sum_a = total_sum - sum_b;
    let inv_na = 1.0 / (n_a as f64);
    let inv_nb = 1.0 / (n_b as f64);
    let mean_a = sum_a * inv_na;
    let mean_b = sum_b * inv_nb;
    let observed_diff = mean_a - mean_b;
    let abs_obs = observed_diff.abs() - 1e-15;

    let threads = resolve_num_threads(0).min(permutations / 256).max(1);
    let mut all_diffs = vec![0.0_f64; permutations];
    let mut extreme_count = 0usize;

    if threads <= 1 {
        let mut perm_scores = scores.to_vec();
        for (rep, diff_slot) in all_diffs.iter_mut().enumerate() {
            let mut rng = Xoshiro256StarStar::for_replication(seed, 0x5045_524D_5445_5354, rep);
            perm_scores.copy_from_slice(scores);
            rng.shuffle(&mut perm_scores)?;
            let perm_sum_b = kahan_sum(&perm_scores[..n_b]);
            let perm_sum_a = total_sum - perm_sum_b;
            let diff = perm_sum_a * inv_na - perm_sum_b * inv_nb;
            *diff_slot = diff;
            if diff.abs() >= abs_obs {
                extreme_count += 1;
            }
        }
    } else {
        let chunk_size = permutations.div_ceil(threads);
        let mut chunk_extremes = vec![0usize; threads];
        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(threads);
            for (tid, (diff_chunk, ext_slot)) in all_diffs
                .chunks_mut(chunk_size)
                .zip(chunk_extremes.iter_mut())
                .enumerate()
            {
                let start = tid * chunk_size;
                handles.push(scope.spawn(move || -> Result<()> {
                    let mut perm_scores = scores.to_vec();
                    let mut local_ext = 0usize;
                    for (offset, diff_slot) in diff_chunk.iter_mut().enumerate() {
                        let mut rng = Xoshiro256StarStar::for_replication(
                            seed,
                            0x5045_524D_5445_5354,
                            start + offset,
                        );
                        perm_scores.copy_from_slice(scores);
                        rng.shuffle(&mut perm_scores)?;
                        let perm_sum_b = kahan_sum(&perm_scores[..n_b]);
                        let perm_sum_a = total_sum - perm_sum_b;
                        let diff = perm_sum_a * inv_na - perm_sum_b * inv_nb;
                        *diff_slot = diff;
                        if diff.abs() >= abs_obs {
                            local_ext += 1;
                        }
                    }
                    *ext_slot = local_ext;
                    Ok(())
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(res) => res?,
                    Err(_) => {
                        return Err(BankdeaError::NumericalFailure(
                            "worker thread panicked during permutation test".to_string(),
                        ));
                    }
                }
            }
            Ok(())
        })?;
        extreme_count = chunk_extremes.into_iter().sum();
    }

    let mut acc = WelfordAccumulator::new();
    for &d in &all_diffs {
        acc.push(d);
    }

    let permutation_std_err = acc.sample_variance().unwrap_or(0.0).sqrt();
    let p_value_two_sided = ((extreme_count + 1) as f64) / ((permutations + 1) as f64);

    Ok(PermutationTestResult {
        n_group_a: n_a,
        n_group_b: n_b,
        mean_group_a: mean_a,
        mean_group_b: mean_b,
        observed_diff,
        permutation_std_err,
        p_value_two_sided,
        permutations,
    })
}
