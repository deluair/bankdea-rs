//! Färe, Grosskopf, Norris & Zhang (1994, AER) Malmquist Total Factor Productivity
//! index and its two-way ($\text{EC} \times \text{TC}$) and three-way VRS
//! ($\text{PEC} \times \text{SEC} \times \text{TC}$) decompositions.

use crate::data::PanelDeaDataset;
use crate::dea::{
    solve_dea_against_reference, solve_stage1_scores_with_self_basis, DeaConfig, Orientation,
    ReturnsToScale,
};
use crate::error::{BankdeaError, Result};
use crate::linalg::geometric_mean;
use crate::simplex::SimplexConfig;

/// Configuration for [`solve_malmquist`].
#[derive(Debug, Clone)]
pub struct MalmquistConfig {
    /// Orientation for distance functions (`Output` is FGNZ 1994 canonical; CRS TFP, EC,
    /// and TC are invariant to orientation, while VRS PEC/SEC depend on orientation).
    pub orientation: Orientation,
    /// Whether to compute the FGNZ (1994) three-way VRS decomposition into
    /// Pure Efficiency Change (`PEC`) and Scale Efficiency Change (`SEC`).
    pub decompose_vrs: bool,
    /// Worker thread count (`0` = automatic via `std::thread::available_parallelism`).
    pub num_threads: usize,
    /// Underlying Revised Simplex LP solver configuration.
    pub simplex: SimplexConfig,
}

impl Default for MalmquistConfig {
    fn default() -> Self {
        Self {
            orientation: Orientation::Output,
            decompose_vrs: true,
            num_threads: 0,
            simplex: SimplexConfig::default(),
        }
    }
}

/// Malmquist TFP components for a single DMU across an adjacent transition $t \to t+1$.
///
/// Values $> 1$ denote productivity/efficiency/technical progress; values $< 1$ denote regress.
#[derive(Debug, Clone)]
pub struct MalmquistDmuResult {
    /// Zero-based DMU index.
    pub dmu_index: usize,
    /// DMU identifier.
    pub dmu_id: String,
    /// `true` iff all required within-period and mixed-period LPs were feasible.
    pub is_feasible: bool,
    /// CRS within-period benchmark efficiency at $t$ ($D_{O,C}^t(t)$ or $\theta_C^t(t)$).
    pub d_t_t: f64,
    /// CRS within-period benchmark efficiency at $t+1$ ($D_{O,C}^{t+1}(t+1)$ or $\theta_C^{t+1}(t+1)$).
    pub d_t1_t1: f64,
    /// CRS mixed-period benchmark efficiency of period-$(t+1)$ DMU against period-$t$ frontier.
    pub d_t_t1: Option<f64>,
    /// CRS mixed-period benchmark efficiency of period-$t$ DMU against period-$(t+1)$ frontier.
    pub d_t1_t: Option<f64>,
    /// Efficiency Change ($\text{EC}$, catch-up effect).
    pub efficiency_change: Option<f64>,
    /// Technical Change ($\text{TC}$, frontier-shift effect).
    pub technical_change: Option<f64>,
    /// Malmquist Total Factor Productivity index ($M = \text{EC} \times \text{TC}$).
    pub tfp_change: Option<f64>,
    /// VRS Pure Technical Efficiency Change ($\text{PEC}$), when `decompose_vrs = true`.
    pub pure_efficiency_change: Option<f64>,
    /// Scale Efficiency Change ($\text{SEC} = \text{EC} / \text{PEC}$), when `decompose_vrs = true`.
    pub scale_efficiency_change: Option<f64>,
}

/// Period-transition summary for adjacent periods `from_period` $\to$ `to_period`.
#[derive(Debug, Clone)]
pub struct MalmquistPeriodResult {
    /// Label of starting period $t$.
    pub from_period: String,
    /// Label of ending period $t+1$.
    pub to_period: String,
    /// Per-DMU Malmquist decomposition results.
    pub dmus: Vec<MalmquistDmuResult>,
    /// Number of DMUs with all four CRS LPs feasible.
    pub n_feasible: usize,
    /// Number of DMUs with at least one infeasible mixed-period LP.
    pub n_infeasible: usize,
    /// Log-space geometric mean Efficiency Change across feasible DMUs.
    pub geom_mean_ec: f64,
    /// Log-space geometric mean Technical Change across feasible DMUs.
    pub geom_mean_tc: f64,
    /// Log-space geometric mean Malmquist TFP across feasible DMUs ($\overline{\text{EC}} \times \overline{\text{TC}}$).
    pub geom_mean_tfp: f64,
    /// Log-space geometric mean Pure Efficiency Change (when `decompose_vrs = true`).
    pub geom_mean_pec: Option<f64>,
    /// Log-space geometric mean Scale Efficiency Change (when `decompose_vrs = true`).
    pub geom_mean_sec: Option<f64>,
}

/// Full multi-period Malmquist TFP panel output across all $T - 1$ adjacent transitions.
#[derive(Debug, Clone)]
pub struct MalmquistResult {
    /// Orientation used.
    pub orientation: Orientation,
    /// Whether VRS PEC/SEC decomposition was computed.
    pub decompose_vrs: bool,
    /// Adjacent period transition results ($t \to t+1$ for $t = 0, \dots, T-2$).
    pub transitions: Vec<MalmquistPeriodResult>,
    /// Overall panel geometric mean Efficiency Change.
    pub overall_geom_mean_ec: f64,
    /// Overall panel geometric mean Technical Change.
    pub overall_geom_mean_tc: f64,
    /// Overall panel geometric mean Malmquist TFP.
    pub overall_geom_mean_tfp: f64,
    /// Overall panel geometric mean Pure Efficiency Change (when `decompose_vrs = true`).
    pub overall_geom_mean_pec: Option<f64>,
    /// Overall panel geometric mean Scale Efficiency Change (when `decompose_vrs = true`).
    pub overall_geom_mean_sec: Option<f64>,
}

#[inline]
fn farrell_to_benchmark(farrell_score: f64, orientation: Orientation) -> f64 {
    match orientation {
        // Input Farrell theta_C(t) in (0, 1]; larger = closer to frontier.
        Orientation::Input => farrell_score,
        // Output Shephard D_O = 1 / phi_C in (0, 1]; larger = closer to frontier.
        Orientation::Output => 1.0 / farrell_score,
    }
}

/// Computes the Färe–Grosskopf–Norris–Zhang (1994) Malmquist TFP index and its
/// decompositions across every adjacent period pair in `panel`.
pub fn solve_malmquist(
    panel: &PanelDeaDataset,
    config: &MalmquistConfig,
) -> Result<MalmquistResult> {
    let t_count = panel.n_periods();
    if t_count < 2 {
        return Err(BankdeaError::InsufficientObservations {
            required: 2,
            actual: t_count,
            context: "solve_malmquist periods",
        });
    }
    let n = panel.n_dmus();

    // 1. Cache within-period CRS benchmark efficiencies in a single flat `T * N` buffer.
    let mut crs_within = Vec::with_capacity(t_count * n);
    for t in 0..t_count {
        let ds = panel.period(t)?;
        let scores = solve_stage1_scores_with_self_basis(
            ds,
            ds,
            config.orientation,
            ReturnsToScale::Crs,
            &config.simplex,
            config.num_threads,
        )?;
        for (i, opt) in scores.into_iter().enumerate() {
            let s = opt.ok_or_else(|| BankdeaError::LpInfeasible {
                context: format!("Malmquist within-period CRS period {t} DMU {i}"),
            })?;
            crs_within.push(farrell_to_benchmark(s, config.orientation));
        }
    }

    // 2. Optionally cache within-period VRS benchmark efficiencies in a flat `T * N` buffer.
    let vrs_within: Option<Vec<f64>> = if config.decompose_vrs {
        let mut all_vrs = Vec::with_capacity(t_count * n);
        for t in 0..t_count {
            let ds = panel.period(t)?;
            let scores = solve_stage1_scores_with_self_basis(
                ds,
                ds,
                config.orientation,
                ReturnsToScale::Vrs,
                &config.simplex,
                config.num_threads,
            )?;
            for (i, opt) in scores.into_iter().enumerate() {
                let s = opt.ok_or_else(|| BankdeaError::LpInfeasible {
                    context: format!("Malmquist within-period VRS period {t} DMU {i}"),
                })?;
                all_vrs.push(farrell_to_benchmark(s, config.orientation));
            }
        }
        Some(all_vrs)
    } else {
        None
    };

    let cross_cfg = DeaConfig {
        orientation: config.orientation,
        rts: ReturnsToScale::Crs,
        compute_slacks: false,
        compute_rts_classification: false,
        num_threads: config.num_threads,
        simplex: config.simplex.clone(),
        ..DeaConfig::default()
    };

    let mut transitions = Vec::with_capacity(t_count - 1);
    let mut all_ec = Vec::new();
    let mut all_tc = Vec::new();
    let mut all_tfp = Vec::new();
    let mut all_pec = Vec::new();
    let mut all_sec = Vec::new();

    // 3. Solve mixed-period CRS LPs for each adjacent transition t -> t+1.
    for t in 0..(t_count - 1) {
        let ds_t = panel.period(t)?;
        let ds_t1 = panel.period(t + 1)?;
        let ids = ds_t.dmu_ids();

        // Period (t+1) DMUs evaluated against period t CRS frontier.
        let mixed_t_t1 = solve_dea_against_reference(ds_t1, ds_t, &cross_cfg)?;
        // Period t DMUs evaluated against period (t+1) CRS frontier.
        let mixed_t1_t = solve_dea_against_reference(ds_t, ds_t1, &cross_cfg)?;

        let mut dmus = Vec::with_capacity(n);
        let mut period_ec = Vec::new();
        let mut period_tc = Vec::new();
        let mut period_tfp = Vec::new();
        let mut period_pec = Vec::new();
        let mut period_sec = Vec::new();
        let mut n_feasible = 0usize;
        let mut n_infeasible = 0usize;

        for i in 0..n {
            let d_t_t = crs_within[t * n + i];
            let d_t1_t1 = crs_within[(t + 1) * n + i];
            let d_t_t1 = mixed_t_t1[i].map(|s| farrell_to_benchmark(s, config.orientation));
            let d_t1_t = mixed_t1_t[i].map(|s| farrell_to_benchmark(s, config.orientation));

            if let (Some(v_t_t1), Some(v_t1_t)) = (d_t_t1, d_t1_t) {
                if v_t_t1 > 0.0 && v_t_t1.is_finite() && v_t1_t > 0.0 && v_t1_t.is_finite() {
                    let ec = d_t1_t1 / d_t_t;
                    let tc = (v_t_t1 / d_t1_t1).sqrt() * (d_t_t / v_t1_t).sqrt();
                    let tfp = ec * tc;

                    let (pec, sec) = if let Some(ref vrs) = vrs_within {
                        let p = vrs[(t + 1) * n + i] / vrs[t * n + i];
                        let sc = ec / p;
                        period_pec.push(p);
                        period_sec.push(sc);
                        all_pec.push(p);
                        all_sec.push(sc);
                        (Some(p), Some(sc))
                    } else {
                        (None, None)
                    };

                    period_ec.push(ec);
                    period_tc.push(tc);
                    period_tfp.push(tfp);
                    all_ec.push(ec);
                    all_tc.push(tc);
                    all_tfp.push(tfp);
                    n_feasible += 1;

                    dmus.push(MalmquistDmuResult {
                        dmu_index: i,
                        dmu_id: ids[i].clone(),
                        is_feasible: true,
                        d_t_t,
                        d_t1_t1,
                        d_t_t1: Some(v_t_t1),
                        d_t1_t: Some(v_t1_t),
                        efficiency_change: Some(ec),
                        technical_change: Some(tc),
                        tfp_change: Some(tfp),
                        pure_efficiency_change: pec,
                        scale_efficiency_change: sec,
                    });
                    continue;
                }
            }

            n_infeasible += 1;
            dmus.push(MalmquistDmuResult {
                dmu_index: i,
                dmu_id: ids[i].clone(),
                is_feasible: false,
                d_t_t,
                d_t1_t1,
                d_t_t1,
                d_t1_t,
                efficiency_change: None,
                technical_change: None,
                tfp_change: None,
                pure_efficiency_change: None,
                scale_efficiency_change: None,
            });
        }

        if n_feasible == 0 {
            return Err(BankdeaError::LpInfeasible {
                context: format!(
                    "no feasible DMUs for Malmquist transition {} -> {}",
                    panel.period_labels()[t],
                    panel.period_labels()[t + 1]
                ),
            });
        }

        let geom_mean_ec = geometric_mean(&period_ec)?;
        let geom_mean_tc = geometric_mean(&period_tc)?;
        let geom_mean_tfp = geometric_mean(&period_tfp)?;
        let geom_mean_pec = if config.decompose_vrs {
            Some(geometric_mean(&period_pec)?)
        } else {
            None
        };
        let geom_mean_sec = if config.decompose_vrs {
            Some(geometric_mean(&period_sec)?)
        } else {
            None
        };

        transitions.push(MalmquistPeriodResult {
            from_period: panel.period_labels()[t].clone(),
            to_period: panel.period_labels()[t + 1].clone(),
            dmus,
            n_feasible,
            n_infeasible,
            geom_mean_ec,
            geom_mean_tc,
            geom_mean_tfp,
            geom_mean_pec,
            geom_mean_sec,
        });
    }

    let overall_geom_mean_ec = geometric_mean(&all_ec)?;
    let overall_geom_mean_tc = geometric_mean(&all_tc)?;
    let overall_geom_mean_tfp = geometric_mean(&all_tfp)?;
    let overall_geom_mean_pec = if config.decompose_vrs {
        Some(geometric_mean(&all_pec)?)
    } else {
        None
    };
    let overall_geom_mean_sec = if config.decompose_vrs {
        Some(geometric_mean(&all_sec)?)
    } else {
        None
    };

    Ok(MalmquistResult {
        orientation: config.orientation,
        decompose_vrs: config.decompose_vrs,
        transitions,
        overall_geom_mean_ec,
        overall_geom_mean_tc,
        overall_geom_mean_tfp,
        overall_geom_mean_pec,
        overall_geom_mean_sec,
    })
}
