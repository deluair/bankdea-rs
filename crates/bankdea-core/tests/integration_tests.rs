//! Comprehensive integration and property test suite for `bankdea-core`.
//!
//! Covers:
//! - Exact closed-form analytical solutions (DEA CCR/BCC/NIRS/NDRS, duality, RTS, Malmquist,
//!   Revised Simplex, linear algebra, special functions, bandwidth rules) to <= 1e-10.
//! - Central finite-difference verification of analytical gradients and Hessians
//!   (truncated normal MLE in interior and extreme-tail continued-fraction regimes, inverse Mills).
//! - Monte Carlo unbiasedness & confidence-interval coverage on synthetic DGPs.
//! - Numerical invariance (heterogeneous unit scaling, row permutation, multi-thread determinism).
//! - Edge cases & robustness (collinear/rank-deficient matrices, NaN/Inf rejection, tiny N,
//!   semi-positive / infeasible mixed-period LPs, extreme scales, invalid configs — zero panics).

use std::path::Path;

use bankdea_core::bootstrap::{
    select_bandwidth, simar_wilson_1998_bootstrap, simar_wilson_2002_rts_test, BandwidthMethod,
    BootstrapConfig,
};
use bankdea_core::data::{DeaDataset, EnvironmentalData, PanelDeaDataset};
use bankdea_core::dea::{
    permutation_test_group_efficiency, solve_dea, solve_dea_against_reference,
    solve_scale_efficiency, test_rts_banker, DeaConfig, Orientation, ReturnsToScale,
    RtsClassification,
};
use bankdea_core::io::{
    load_dea_dataset_from_csv, load_environmental_data_from_csv, load_panel_dataset_from_csv,
    parse_csv_str, read_csv, CsvStreamReader,
};
use bankdea_core::linalg::{
    chi2_cdf, chi2_inv_cdf, chi2_sf, dot_kahan, dot_unrolled, erfc_accurate, f_dist_cdf,
    f_dist_inv_cdf, f_dist_sf, geometric_mean, inv_mills_neg_deriv, inv_mills_ratio,
    jacobi_eigen_symmetric, kahan_sum, ln_beta, ln_gamma, log_sum_exp, mills_ratio,
    one_minus_inv_mills_neg_deriv, quantile_type7, regularized_incomplete_beta,
    regularized_lower_gamma, regularized_upper_gamma, std_normal_cdf, std_normal_inv_cdf,
    std_normal_log_cdf, std_normal_pdf, student_t_cdf, student_t_inv_cdf,
    student_t_two_sided_pvalue, CholeskyFactorization, DenseMatrix, LuFactorization,
    QrFactorization, WelfordAccumulator,
};
use bankdea_core::malmquist::{solve_malmquist, MalmquistConfig};
use bankdea_core::rng::{SplitMix64, Xoshiro256PlusPlus, Xoshiro256StarStar};
use bankdea_core::simplex::{
    ConstraintSense, LpProblem, LpSense, LpStatus, SimplexConfig, SimplexSolver,
};
use bankdea_core::trunc_reg::{
    cluster_robust_trunc_reg_inference, fit_left_truncated_normal_mle,
    simar_wilson_2007_algorithm1, simar_wilson_2007_algorithm2, truncated_normal_loglik_grad_hess,
    Algorithm1Config, Algorithm2Config, TruncRegConfig,
};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tol,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={:.3e} > tol={tol:.3e}",
        (actual - expected).abs()
    );
}

fn build_synthetic_banking_dgp(n: usize, seed: u64) -> (DeaDataset, EnvironmentalData) {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut ids = Vec::with_capacity(n);
    let mut inputs = Vec::with_capacity(n * 3);
    let mut outputs = Vec::with_capacity(n * 3);
    let mut z_data = Vec::with_capacity(n * 2);

    for i in 0..n {
        ids.push(format!("BANK_{:04}", i + 1));
        let z1 = rng.next_standard_normal();
        let z2 = rng.next_standard_normal();
        z_data.push(z1);
        z_data.push(z2);

        let mu_delta = 1.25 + 0.25 * z1 - 0.18 * z2;
        let delta = rng
            .next_left_truncated_normal(mu_delta, 0.20, 1.0)
            .expect("delta");

        let scale = (2.5 * rng.next_f64_unit() + 1.0).exp();
        let x1 = scale * (1.0 + 0.5 * rng.next_f64_unit());
        let x2 = 0.15 * scale * (1.0 + 0.4 * rng.next_f64_unit());
        let x3 = 0.05 * scale * (1.0 + 0.4 * rng.next_f64_unit());

        let eff = 1.0 / delta;
        let y1 = eff * (0.72 * x1 + 1.40 * x2) * (0.9 + 0.2 * rng.next_f64_unit());
        let y2 = eff * (0.32 * x1 + 0.85 * x2) * (0.9 + 0.2 * rng.next_f64_unit());
        let y3 = eff * (1.75 * x3 + 0.03 * x1) * (0.9 + 0.2 * rng.next_f64_unit());

        inputs.extend_from_slice(&[x1, x2, x3]);
        outputs.extend_from_slice(&[y1, y2, y3]);
    }

    let ds = DeaDataset::new(
        ids,
        vec!["deposits".into(), "equity".into(), "int_exp".into()],
        vec!["loans".into(), "other_ea".into(), "int_inc".into()],
        inputs,
        outputs,
    )
    .expect("synthetic ds");
    let raw_z = DenseMatrix::from_row_major(n, 2, z_data).expect("raw_z");
    let env =
        EnvironmentalData::with_intercept(vec!["z1".into(), "z2".into()], &raw_z).expect("env");
    (ds, env)
}

// ============================================================================
// Category A: Exact Closed-Form Analytical Solutions (checked to <= 1e-10)
// ============================================================================

#[test]
fn analytical_ccr_input_output_reciprocal_peers_and_slacks() {
    // 6 DMUs with 2 inputs, 1 output = 1.0:
    // A(2, 6), B(3, 3), C(6, 2) lie on the CCR frontier (theta = 1, zero slacks).
    // D(6, 6) projects onto B(3, 3) with theta = 0.5, zero slacks, peer B=1.0.
    // E(2, 9) has theta = 1.0 (cannot shrink x1 < 2) but s_2^- = 3.0 (projects to A(2, 6)).
    // F(6, 4) projects onto convex ray of B(3, 3) & C(6, 2): wait B=(3,3), C=(6,2);
    // for F(4.5, 5): 0.5*B + 0.5*C = (4.5, 2.5)? Let's check: for F(6, 4),
    // min theta s.t. 2 lA + 3 lB + 6 lC <= 6 theta, 6 lA + 3 lB + 2 lC <= 4 theta, sum l = 1 (CRS: sum >= 1)
    // Wait: at lB = 4/3, x = (4, 4) <= (6*2/3, 4*2/3)? Wait 6*(2/3)=4, 4*(2/3)=8/3 < 4.
    // Check lB = 2/3, lC = 1/3 => x = (2+2, 2+2/3) = (4, 8/3) => x/F = (4/6, 8/12) = (2/3, 2/3)!!
    // So DMU F(6, 4) has EXACT analytical CCR score theta = 2/3, peers B(2/3), C(1/3), zero slacks!
    let ds = DeaDataset::new(
        vec![
            "A".into(),
            "B".into(),
            "C".into(),
            "D".into(),
            "E".into(),
            "F".into(),
        ],
        vec!["x1".into(), "x2".into()],
        vec!["y".into()],
        vec![
            2.0, 6.0, // A
            3.0, 3.0, // B
            6.0, 2.0, // C
            6.0, 6.0, // D
            2.0, 9.0, // E
            6.0, 4.0, // F
        ],
        vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    )
    .expect("dataset");

    let res_in = solve_dea(
        &ds,
        &DeaConfig {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Crs,
            compute_slacks: true,
            ..DeaConfig::default()
        },
    )
    .expect("CCR input");

    let res_out = solve_dea(
        &ds,
        &DeaConfig {
            orientation: Orientation::Output,
            rts: ReturnsToScale::Crs,
            compute_slacks: true,
            ..DeaConfig::default()
        },
    )
    .expect("CCR output");

    let expected_scores = [1.0, 1.0, 1.0, 0.5, 1.0, 2.0 / 3.0];
    for (i, &exp) in expected_scores.iter().enumerate() {
        assert_close(res_in.dmus[i].score, exp, 1e-11, &format!("CCR in[{i}]"));
        assert_close(
            res_in.dmus[i].score * res_out.dmus[i].score,
            1.0,
            1e-11,
            &format!("CRS reciprocal[{i}]"),
        );
        assert_close(
            res_in.dmus[i].shephard_distance,
            1.0 / exp,
            1e-11,
            &format!("Shephard D_I[{i}]"),
        );
        assert_close(
            res_out.dmus[i].shephard_distance,
            exp,
            1e-11,
            &format!("Shephard D_O[{i}]"),
        );
    }

    // D(6,6) -> peer B with weight 1.0, targets (3, 3), zero slacks.
    assert_close(res_in.dmus[3].input_targets[0], 3.0, 1e-11, "D target x1");
    assert_close(res_in.dmus[3].input_targets[1], 3.0, 1e-11, "D target x2");
    assert_close(res_in.dmus[3].total_slack, 0.0, 1e-11, "D slack");
    assert_eq!(res_in.dmus[3].peers.len(), 1);
    assert_eq!(res_in.dmus[3].peers[0].dmu_id, "B");
    assert_close(res_in.dmus[3].peers[0].weight, 1.0, 1e-11, "D peer B");

    // E(2,9) -> weakly efficient (score=1) with input slack s2- = 3.0, NOT strongly efficient.
    assert!(res_in.dmus[4].is_weakly_efficient);
    assert!(!res_in.dmus[4].is_strongly_efficient);
    assert_close(res_in.dmus[4].input_slacks[0], 0.0, 1e-11, "E s1-");
    assert_close(res_in.dmus[4].input_slacks[1], 3.0, 1e-11, "E s2-");

    // F(6,4) -> score 2/3, peers B(2/3) and C(1/3), targets (4, 8/3), zero slacks.
    assert_close(res_in.dmus[5].input_targets[0], 4.0, 1e-11, "F target x1");
    assert_close(
        res_in.dmus[5].input_targets[1],
        8.0 / 3.0,
        1e-11,
        "F target x2",
    );
    assert_close(res_in.dmus[5].total_slack, 0.0, 1e-11, "F slack");
    assert_eq!(res_in.dmus[5].peers.len(), 2);
    assert_close(res_in.dmus[5].peers[0].weight, 2.0 / 3.0, 1e-11, "F peer B");
    assert_close(res_in.dmus[5].peers[1].weight, 1.0 / 3.0, 1e-11, "F peer C");
}

#[test]
fn analytical_bcc_vrs_nirs_ndrs_envelopment_hierarchy() {
    // 1 input, 1 output concave-then-linear production frontier:
    // P1: (x=1, y=1), P2: (x=3, y=5), P3: (x=7, y=7)
    // Eval E1: (x=2, y=2) -> VRS target on segment P1-P2: x* = 1 + (2-1)*(3-1)/(5-1) = 1.5 => theta_VRS = 0.75.
    // Under CRS, MPSS is P2(3, 5) with y/x = 5/3 => x_CRS* = 2 / (5/3) = 1.2 => theta_CRS = 0.6.
    // Under NIRS (sum lambda <= 1): can scale P2 down by lambda=2/5 => x_NIRS* = 1.2 => theta_NIRS = 0.6.
    // Under NDRS (sum lambda >= 1): sum >= 1 forces convex hull or expansion => x_NDRS* = 1.5 => theta_NDRS = 0.75.
    // Eval E2: (x=6, y=6) -> VRS target on segment P2-P3: x* = 3 + (6-5)*(7-3)/(7-5) = 5.0 => theta_VRS = 5/6.
    // Under NIRS: sum <= 1 -> matches VRS = 5/6.
    // Under NDRS: can scale P2 up by lambda=6/5 -> x_NDRS* = 3.6 => theta_NDRS = 3.6/6 = 0.6 = theta_CRS.
    let ds = DeaDataset::new(
        vec![
            "P1".into(),
            "P2".into(),
            "P3".into(),
            "E1".into(),
            "E2".into(),
        ],
        vec!["x".into()],
        vec!["y".into()],
        vec![1.0, 3.0, 7.0, 2.0, 6.0],
        vec![1.0, 5.0, 7.0, 2.0, 6.0],
    )
    .expect("ds");

    let solve = |rts| {
        solve_dea(
            &ds,
            &DeaConfig {
                orientation: Orientation::Input,
                rts,
                compute_slacks: true,
                ..DeaConfig::default()
            },
        )
        .expect("solve")
    };

    let crs = solve(ReturnsToScale::Crs);
    let vrs = solve(ReturnsToScale::Vrs);
    let nirs = solve(ReturnsToScale::Nirs);
    let ndrs = solve(ReturnsToScale::Ndrs);

    // E1 (index 3):
    assert_close(crs.dmus[3].score, 0.6, 1e-11, "E1 CRS");
    assert_close(nirs.dmus[3].score, 0.6, 1e-11, "E1 NIRS");
    assert_close(ndrs.dmus[3].score, 0.75, 1e-11, "E1 NDRS");
    assert_close(vrs.dmus[3].score, 0.75, 1e-11, "E1 VRS");

    // E2 (index 4):
    assert_close(crs.dmus[4].score, 0.6, 1e-11, "E2 CRS");
    assert_close(ndrs.dmus[4].score, 0.6, 1e-11, "E2 NDRS");
    assert_close(nirs.dmus[4].score, 5.0 / 6.0, 1e-11, "E2 NIRS");
    assert_close(vrs.dmus[4].score, 5.0 / 6.0, 1e-11, "E2 VRS");

    // Global inclusion hierarchy: theta_CRS <= theta_NIRS, theta_NDRS <= theta_VRS.
    for i in 0..ds.n_dmus() {
        assert!(crs.dmus[i].score <= nirs.dmus[i].score + 1e-11);
        assert!(crs.dmus[i].score <= ndrs.dmus[i].score + 1e-11);
        assert!(nirs.dmus[i].score <= vrs.dmus[i].score + 1e-11);
        assert!(ndrs.dmus[i].score <= vrs.dmus[i].score + 1e-11);
    }
}

#[test]
fn analytical_strong_duality_multipliers_all_rts_and_orientations() {
    let (ds, _) = build_synthetic_banking_dgp(18, 101);
    for rts in [
        ReturnsToScale::Crs,
        ReturnsToScale::Vrs,
        ReturnsToScale::Nirs,
        ReturnsToScale::Ndrs,
    ] {
        let res_in = solve_dea(
            &ds,
            &DeaConfig {
                orientation: Orientation::Input,
                rts,
                compute_slacks: false,
                ..DeaConfig::default()
            },
        )
        .expect("in");
        let res_out = solve_dea(
            &ds,
            &DeaConfig {
                orientation: Orientation::Output,
                rts,
                compute_slacks: false,
                ..DeaConfig::default()
            },
        )
        .expect("out");

        for i in 0..ds.n_dmus() {
            let x_i = ds.dmu_inputs(i).expect("x_i");
            let y_i = ds.dmu_outputs(i).expect("y_i");

            // Input multiplier duality: v^T x_i == 1, u^T y_i - u0 == theta_i,
            // and u^T y_j - v^T x_j - u0 <= 0 for all j.
            let d_in = &res_in.dmus[i];
            let vx = dot_kahan(&d_in.input_multipliers, x_i).expect("vx");
            let uy = dot_kahan(&d_in.output_multipliers, y_i).expect("uy");
            assert_close(vx, 1.0, 1e-10, "input dual norm");
            assert_close(
                uy - d_in.rts_intercept,
                d_in.score,
                1e-10,
                "input strong duality",
            );
            for j in 0..ds.n_dmus() {
                let x_j = ds.dmu_inputs(j).expect("x_j");
                let y_j = ds.dmu_outputs(j).expect("y_j");
                let margin = dot_kahan(&d_in.output_multipliers, y_j).expect("uyj")
                    - dot_kahan(&d_in.input_multipliers, x_j).expect("vxj")
                    - d_in.rts_intercept;
                assert!(margin <= 1e-10, "input dual feasibility margin={margin}");
            }

            // Output multiplier duality: u^T y_i == 1, v^T x_i + w0 == phi_i,
            // and v^T x_j - u^T y_j + w0 >= 0 for all j.
            let d_out = &res_out.dmus[i];
            let vx_o = dot_kahan(&d_out.input_multipliers, x_i).expect("vx_o");
            let uy_o = dot_kahan(&d_out.output_multipliers, y_i).expect("uy_o");
            assert_close(uy_o, 1.0, 1e-10, "output dual norm");
            assert_close(
                vx_o + d_out.rts_intercept,
                d_out.score,
                1e-10,
                "output strong duality",
            );
            for j in 0..ds.n_dmus() {
                let x_j = ds.dmu_inputs(j).expect("x_j");
                let y_j = ds.dmu_outputs(j).expect("y_j");
                let margin = dot_kahan(&d_out.input_multipliers, x_j).expect("vxj")
                    - dot_kahan(&d_out.output_multipliers, y_j).expect("uyj")
                    + d_out.rts_intercept;
                assert!(margin >= -1e-10, "output dual feasibility margin={margin}");
            }
        }
    }
}

#[test]
fn analytical_scale_efficiency_and_fgl_rts_classification() {
    // S-curve technology:
    // U0 (IRS): x=1, y=0.5 => VRS=1, CRS=0.25, SE=0.25
    // U1 (CRS/MPSS): x=2, y=4.0 => VRS=1, CRS=1.0, SE=1.0
    // U2 (DRS): x=6, y=6.0 => VRS=1, CRS=0.5, SE=0.5
    // U3 (inefficient IRS): x=1.5, y=1.0 => VRS_in = (1 + (1-0.5)/(4-0.5))/1.5 = (8/7)/1.5 = 16/21
    //   Wait: segment U0(1,0.5)-U1(2,4): x*(y=1) = 1 + 0.5/3.5 = 8/7 => theta_VRS = 8/7 / 1.5 = 16/21.
    //   theta_CRS = (1/2) / 1.5 = 1/3. SE = (1/3)/(16/21) = 7/16.
    let ds = DeaDataset::new(
        vec!["U0".into(), "U1".into(), "U2".into(), "U3".into()],
        vec!["x".into()],
        vec!["y".into()],
        vec![1.0, 2.0, 6.0, 1.5],
        vec![0.5, 4.0, 6.0, 1.0],
    )
    .expect("ds");

    let se_in = solve_scale_efficiency(&ds, Orientation::Input, &DeaConfig::default()).expect("in");
    assert_eq!(se_in[0].rts, RtsClassification::Increasing);
    assert_eq!(se_in[1].rts, RtsClassification::Constant);
    assert_eq!(se_in[2].rts, RtsClassification::Decreasing);
    assert_eq!(se_in[3].rts, RtsClassification::Increasing);

    assert_close(se_in[0].scale_efficiency, 0.25, 1e-11, "U0 SE");
    assert_close(se_in[1].scale_efficiency, 1.0, 1e-11, "U1 SE");
    assert_close(se_in[2].scale_efficiency, 0.5, 1e-11, "U2 SE");
    assert_close(se_in[3].vrs_score, 16.0 / 21.0, 1e-11, "U3 VRS");
    assert_close(se_in[3].crs_score, 1.0 / 3.0, 1e-11, "U3 CRS");
    assert_close(se_in[3].scale_efficiency, 7.0 / 16.0, 1e-11, "U3 SE");

    let se_out =
        solve_scale_efficiency(&ds, Orientation::Output, &DeaConfig::default()).expect("out");
    assert_eq!(se_out[0].rts, RtsClassification::Increasing);
    assert_eq!(se_out[1].rts, RtsClassification::Constant);
    assert_eq!(se_out[2].rts, RtsClassification::Decreasing);
    assert_eq!(se_out[3].rts, RtsClassification::Increasing);
}

#[test]
fn analytical_malmquist_pure_tech_progress_and_pure_catchup() {
    let ids: Vec<String> = vec!["B1".into(), "B2".into(), "B3".into(), "B4".into()];
    let in_names = vec!["x1".into(), "x2".into()];
    let out_names = vec!["y1".into(), "y2".into()];
    let x1 = vec![10.0, 2.0, 12.0, 5.0, 20.0, 4.0, 16.0, 6.0];
    let y1 = vec![8.0, 3.0, 9.0, 6.0, 12.0, 5.0, 8.0, 3.0];

    // Case 1: Uniform +20% Hicks-neutral technical progress (TC = 1.20, EC = 1.0, TFP = 1.20).
    let gamma = 1.20_f64;
    let y2_tech: Vec<f64> = y1.iter().map(|&v| v * gamma).collect();
    let p_tech = PanelDeaDataset::new(
        vec!["t0".into(), "t1".into()],
        vec![
            DeaDataset::new(
                ids.clone(),
                in_names.clone(),
                out_names.clone(),
                x1.clone(),
                y1.clone(),
            )
            .expect("d0"),
            DeaDataset::new(
                ids.clone(),
                in_names.clone(),
                out_names.clone(),
                x1.clone(),
                y2_tech,
            )
            .expect("d1"),
        ],
    )
    .expect("p_tech");

    let m_tech = solve_malmquist(&p_tech, &MalmquistConfig::default()).expect("m_tech");
    for d in &m_tech.transitions[0].dmus {
        assert_close(d.efficiency_change.expect("ec"), 1.0, 1e-11, "EC==1");
        assert_close(d.technical_change.expect("tc"), gamma, 1e-11, "TC==1.2");
        assert_close(d.tfp_change.expect("tfp"), gamma, 1e-11, "TFP==1.2");
    }

    // Case 2: Fixed frontier (B1, B2, B3 unchanged), inefficient B4 catches up by +25% output!
    let mut y2_catch = y1.clone();
    y2_catch[6] *= 1.25;
    y2_catch[7] *= 1.25;
    let p_catch = PanelDeaDataset::new(
        vec!["t0".into(), "t1".into()],
        vec![
            DeaDataset::new(
                ids.clone(),
                in_names.clone(),
                out_names.clone(),
                x1.clone(),
                y1,
            )
            .expect("c0"),
            DeaDataset::new(ids, in_names, out_names, x1, y2_catch).expect("c1"),
        ],
    )
    .expect("p_catch");

    let m_catch = solve_malmquist(&p_catch, &MalmquistConfig::default()).expect("m_catch");
    // B1..B3 unchanged: EC=1, TC=1, TFP=1.
    for d in m_catch.transitions[0].dmus.iter().take(3) {
        assert_close(d.efficiency_change.expect("ec"), 1.0, 1e-11, "frontier EC");
        assert_close(d.technical_change.expect("tc"), 1.0, 1e-11, "frontier TC");
        assert_close(d.tfp_change.expect("tfp"), 1.0, 1e-11, "frontier TFP");
    }
    // B4 caught up on fixed frontier: TC=1, EC=1.25, TFP=1.25.
    let d4 = &m_catch.transitions[0].dmus[3];
    assert_close(d4.technical_change.expect("tc4"), 1.0, 1e-11, "B4 TC==1");
    assert_close(
        d4.efficiency_change.expect("ec4"),
        1.25,
        1e-11,
        "B4 EC==1.25",
    );
    assert_close(d4.tfp_change.expect("tfp4"), 1.25, 1e-11, "B4 TFP==1.25");
}

#[test]
fn analytical_malmquist_orientation_invariance_and_three_way_identity() {
    let (ds1, _) = build_synthetic_banking_dgp(24, 303);
    // Construct period 2 with non-uniform growth across banks & variables.
    let mut rng = Xoshiro256PlusPlus::from_seed(304);
    let x2: Vec<f64> = ds1
        .inputs_slice()
        .iter()
        .map(|&v| v * (0.96 + 0.08 * rng.next_f64_unit()))
        .collect();
    let y2: Vec<f64> = ds1
        .outputs_slice()
        .iter()
        .map(|&v| v * (1.02 + 0.12 * rng.next_f64_unit()))
        .collect();
    let ds2 = DeaDataset::new(
        ds1.dmu_ids().to_vec(),
        ds1.input_names().to_vec(),
        ds1.output_names().to_vec(),
        x2,
        y2,
    )
    .expect("ds2");
    let panel =
        PanelDeaDataset::new(vec!["2024".into(), "2025".into()], vec![ds1, ds2]).expect("panel");

    let m_out = solve_malmquist(
        &panel,
        &MalmquistConfig {
            orientation: Orientation::Output,
            decompose_vrs: true,
            ..MalmquistConfig::default()
        },
    )
    .expect("m_out");
    let m_in = solve_malmquist(
        &panel,
        &MalmquistConfig {
            orientation: Orientation::Input,
            decompose_vrs: true,
            ..MalmquistConfig::default()
        },
    )
    .expect("m_in");

    let to = &m_out.transitions[0];
    let ti = &m_in.transitions[0];
    for (do_i, di_i) in to.dmus.iter().zip(ti.dmus.iter()) {
        assert_close(
            do_i.efficiency_change.expect("ec"),
            di_i.efficiency_change.expect("ec"),
            1e-10,
            "EC orientation invariance",
        );
        assert_close(
            do_i.technical_change.expect("tc"),
            di_i.technical_change.expect("tc"),
            1e-10,
            "TC orientation invariance",
        );
        assert_close(
            do_i.tfp_change.expect("tfp"),
            di_i.tfp_change.expect("tfp"),
            1e-10,
            "TFP orientation invariance",
        );
        let prod = do_i.pure_efficiency_change.expect("pec")
            * do_i.scale_efficiency_change.expect("sec")
            * do_i.technical_change.expect("tc");
        assert_close(prod, do_i.tfp_change.expect("tfp"), 1e-12, "PEC*SEC*TC");
    }

    assert_close(
        m_out.overall_geom_mean_tfp,
        m_out.overall_geom_mean_ec * m_out.overall_geom_mean_tc,
        1e-12,
        "overall geom mean 2-way",
    );
    assert_close(
        m_out.overall_geom_mean_tfp,
        m_out.overall_geom_mean_pec.expect("pec")
            * m_out.overall_geom_mean_sec.expect("sec")
            * m_out.overall_geom_mean_tc,
        1e-12,
        "overall geom mean 3-way",
    );
}

#[test]
fn analytical_revised_simplex_klee_minty_and_exact_duals() {
    let solver = SimplexSolver::new();

    // Klee-Minty deformed cube for d = 4 (worst-case pivot test for naive simplex):
    // max sum_{j=1}^4 10^{4-j} x_j
    // s.t. 2 sum_{j=1}^{i-1} 10^{i-j} x_j + x_i <= 100^{i-1}, i = 1..4, x >= 0.
    // Known exact optimum: x = (0, 0, 0, 100^3 = 1_000_000), obj = 1_000_000.
    let d = 4usize;
    let mut obj = Vec::with_capacity(d);
    for j in 0..d {
        obj.push(10.0_f64.powi((d - 1 - j) as i32));
    }
    let mut km = LpProblem::new(LpSense::Maximize, obj).expect("km");
    for i in 0..d {
        let mut row = vec![0.0_f64; d];
        for (j, slot) in row.iter_mut().enumerate().take(i) {
            *slot = 2.0 * 10.0_f64.powi((i - j) as i32);
        }
        row[i] = 1.0;
        let rhs = 100.0_f64.powi(i as i32);
        km.add_constraint(row, ConstraintSense::LessOrEqual, rhs)
            .expect("km row");
    }
    let sol = solver.solve(&km).expect("km solve");
    assert_eq!(sol.status, LpStatus::Optimal);
    assert_close(sol.objective_value, 1_000_000.0, 1e-9, "Klee-Minty obj");
    assert_close(sol.primal[0], 0.0, 1e-10, "km x0");
    assert_close(sol.primal[1], 0.0, 1e-10, "km x1");
    assert_close(sol.primal[2], 0.0, 1e-10, "km x2");
    assert_close(sol.primal[3], 1_000_000.0, 1e-9, "km x3");
    assert!(sol.duality_gap <= 1e-12 * (1.0 + sol.objective_value.abs()));
    assert_close(sol.dual[3], 1.0, 1e-10, "km dual[3]");
}

#[test]
fn analytical_linear_algebra_lu_qr_cholesky_jacobi() {
    // 1. 4x4 non-symmetric Vandermonde LU solve & inverse.
    let v = DenseMatrix::from_row_major(
        4,
        4,
        vec![
            1.0, 1.0, 1.0, 1.0, //
            1.0, 2.0, 4.0, 8.0, //
            1.0, 3.0, 9.0, 27.0, //
            1.0, 4.0, 16.0, 64.0,
        ],
    )
    .expect("v");
    let true_x = vec![1.0, -2.0, 3.0, -0.5];
    let rhs = v.mat_vec(&true_x).expect("rhs");
    let lu = LuFactorization::factorize(&v).expect("lu");
    // det(Vandermonde(1,2,3,4)) = (2-1)(3-1)(4-1)(3-2)(4-2)(4-3) = 1*2*3*1*2*1 = 12.
    assert_close(lu.determinant(), 12.0, 1e-11, "Vandermonde det");
    let x_hat = lu.solve(&rhs).expect("solve");
    for j in 0..4 {
        assert_close(x_hat[j], true_x[j], 1e-11, &format!("LU x[{j}]"));
    }

    // 2. Cholesky on 4x4 tridiagonal SPD matrix (eigenvalues 2 - 2 cos(k pi / 5)).
    let spd = DenseMatrix::from_row_major(
        4,
        4,
        vec![
            2.0, -1.0, 0.0, 0.0, //
            -1.0, 2.0, -1.0, 0.0, //
            0.0, -1.0, 2.0, -1.0, //
            0.0, 0.0, -1.0, 2.0,
        ],
    )
    .expect("spd");
    let chol = CholeskyFactorization::factorize(&spd).expect("chol");
    let inv = chol.inverse().expect("inv");
    let prod = spd.mat_mul(&inv).expect("prod");
    for i in 0..4 {
        for j in 0..4 {
            assert_close(
                prod.get(i, j).expect("get"),
                if i == j { 1.0 } else { 0.0 },
                1e-12,
                "SPD inv",
            );
        }
    }

    // Jacobi exact eigenvalues of 4x4 tridiagonal Toeplitz: 2 - 2*cos(k*pi/5), k=1..4.
    let eig = jacobi_eigen_symmetric(&spd).expect("jacobi");
    let mut expected_ev: Vec<f64> = (1..=4)
        .map(|k| 2.0 - 2.0 * ((k as f64) * std::f64::consts::PI / 5.0).cos())
        .collect();
    expected_ev.sort_by(|a, b| b.total_cmp(a));
    for j in 0..4 {
        assert_close(
            eig.eigenvalues[j],
            expected_ev[j],
            1e-12,
            &format!("eig[{j}]"),
        );
    }

    // 3. QR normal equations orthogonality: A^T (b - A x_hat) == 0.
    let a = DenseMatrix::from_row_major(
        5,
        3,
        vec![
            1.0, -1.0, 2.0, //
            1.0, 0.0, 1.0, //
            1.0, 1.0, 0.5, //
            1.0, 2.0, -1.0, //
            1.0, 3.0, 2.0,
        ],
    )
    .expect("a");
    let b = vec![2.0, 1.0, 3.5, 0.5, 5.0];
    let qr = QrFactorization::factorize(&a).expect("qr");
    let beta = qr.solve_least_squares(&b).expect("ls");
    let fitted = a.mat_vec(&beta).expect("fitted");
    let resid: Vec<f64> = b
        .iter()
        .zip(fitted.iter())
        .map(|(bi, fi)| bi - fi)
        .collect();
    let orth = a.xt_y(&resid).expect("orth");
    for (j, &val) in orth.iter().enumerate() {
        assert_close(val, 0.0, 1e-12, &format!("QR normal eq[{j}]"));
    }
}

#[test]
fn analytical_special_functions_and_summary_statistics() {
    let pi = std::f64::consts::PI;
    assert_close(erfc_accurate(0.0), 1.0, 1e-15, "erfc(0)");
    assert_close(std_normal_cdf(0.0), 0.5, 1e-15, "Phi(0)");
    assert_close(
        std_normal_pdf(0.0),
        1.0 / (2.0 * pi).sqrt(),
        1e-15,
        "phi(0)",
    );
    assert_close(
        std_normal_inv_cdf(0.975).expect("q975"),
        1.959_963_984_540_054,
        1e-13,
        "Phi^-1(0.975)",
    );
    assert_close(
        ln_gamma(5.0).expect("lg5"),
        24.0_f64.ln(),
        1e-14,
        "Gamma(5)=24",
    );
    assert_close(
        ln_beta(3.0, 4.0).expect("lb34"),
        (1.0 / 60.0_f64).ln(),
        1e-14,
        "B(3,4)",
    );
    assert_close(
        regularized_lower_gamma(1.0, 2.0).expect("g1")
            + regularized_upper_gamma(1.0, 2.0).expect("u1"),
        1.0,
        1e-14,
        "P+Q=1",
    );
    assert_close(
        regularized_incomplete_beta(0.5, 3.0, 3.0).expect("ib"),
        0.5,
        1e-14,
        "I_0.5(a,a)=0.5",
    );
    assert_close(
        chi2_cdf(2.0, 2.0).expect("c2"),
        1.0 - (-1.0_f64).exp(),
        1e-14,
        "chi2(2,2)",
    );
    assert_close(
        chi2_sf(4.0, 2.0).expect("s2"),
        (-2.0_f64).exp(),
        1e-14,
        "chi2_sf(4,2)",
    );
    assert_close(
        chi2_inv_cdf(0.95, 2.0).expect("ci2"),
        -2.0 * 0.05_f64.ln(),
        1e-12,
        "chi2_inv(0.95, 2)",
    );
    assert_close(
        student_t_cdf(1.0, 1.0).expect("t1"),
        0.75,
        1e-14,
        "Cauchy CDF(1)",
    );
    assert_close(
        student_t_inv_cdf(0.75, 1.0).expect("ti1"),
        1.0,
        1e-12,
        "Cauchy inv(0.75)",
    );
    assert_close(
        student_t_two_sided_pvalue(1.0, 1.0).expect("tp"),
        0.5,
        1e-13,
        "Cauchy 2-sided p(1)",
    );
    assert_close(
        f_dist_sf(5.0, 2.0, 10.0).expect("fsf"),
        2.0_f64.powf(-5.0),
        1e-14,
        "F(5;2,10) sf",
    );
    assert_close(
        f_dist_cdf(5.0, 2.0, 10.0).expect("fcdf"),
        1.0 - 2.0_f64.powf(-5.0),
        1e-14,
        "F(5;2,10) cdf",
    );
    assert_close(
        f_dist_inv_cdf(1.0 - 2.0_f64.powf(-5.0), 2.0, 10.0).expect("finv"),
        5.0,
        1e-12,
        "F_inv",
    );

    let mut q_arr = vec![10.0, 20.0, 30.0, 40.0, 50.0];
    assert_close(
        quantile_type7(&mut q_arr, 0.25).expect("q"),
        20.0,
        1e-15,
        "q25",
    );
    assert_close(kahan_sum(&[1e16, 1.0, -1e16, 2.0]), 3.0, 1e-12, "kahan_sum");
    assert_close(
        dot_unrolled(&[1.0, 2.0, 3.0, 4.0, 5.0], &[2.0, 1.0, 2.0, 1.0, 2.0]).expect("dot"),
        24.0,
        1e-14,
        "dot_unrolled",
    );
    assert_close(
        log_sum_exp(&[500.0, 500.0]).expect("lse"),
        500.0 + 2.0_f64.ln(),
        1e-12,
        "lse",
    );
    assert_close(
        geometric_mean(&[2.0, 8.0, 32.0]).expect("gm"),
        8.0,
        1e-14,
        "geom_mean",
    );
    let mut w = WelfordAccumulator::new();
    for &v in &[1.0, 2.0, 3.0, 4.0, 5.0] {
        w.push(v);
    }
    assert_close(w.mean().expect("mean"), 3.0, 1e-15, "welford mean");
    assert_close(w.sample_variance().expect("sv"), 2.5, 1e-15, "welford sv");
    assert_close(
        w.population_variance().expect("pv"),
        2.0,
        1e-15,
        "welford pv",
    );
}

#[test]
fn analytical_sw98_bandwidth_formulas() {
    // Equally spaced 5-point sample: [0.6, 0.7, 0.8, 0.9, 1.0]
    // mean = 0.8, sample variance = (0.04+0.01+0+0.01+0.04)/4 = 0.025 => sd = sqrt(0.025)
    // IQR(type 7) = 0.9 - 0.7 = 0.2 => IQR/1.34 = 0.2/1.34 < sqrt(0.025) = 0.15811...
    let scores = [0.6, 0.7, 0.8, 0.9, 1.0];
    let sd = 0.025_f64.sqrt();
    let iqr_s = 0.2 / 1.34;
    let exp_silv = 0.9 * sd.min(iqr_s) * 5.0_f64.powf(-0.2);
    let exp_norm = (4.0 / (3.0 * 5.0_f64)).powf(0.2) * sd;

    assert_close(
        select_bandwidth(&scores, BandwidthMethod::Silverman).expect("silv"),
        exp_silv,
        1e-13,
        "Silverman",
    );
    assert_close(
        select_bandwidth(&scores, BandwidthMethod::NormalReference).expect("norm"),
        exp_norm,
        1e-13,
        "NormalReference",
    );
    assert_close(
        select_bandwidth(&scores, BandwidthMethod::Fixed(0.042)).expect("fixed"),
        0.042,
        1e-15,
        "Fixed",
    );

    // Reflected sample: [0.6, 0.7, 0.8, 0.9, 1.0, 1.4, 1.3, 1.2, 1.1, 1.0] -> 10 points symmetric around 1.0.
    let h_ref = select_bandwidth(&scores, BandwidthMethod::SilvermanReflected).expect("ref");
    let h_sj = select_bandwidth(&scores, BandwidthMethod::SheatherJones).expect("sj");
    assert!(h_ref.is_finite() && h_ref > 0.0);
    assert!(h_sj.is_finite() && h_sj > 0.0);
}

// ============================================================================
// Category B: Finite-Difference Verification of Analytical Gradients & Hessians
// ============================================================================

#[test]
fn fd_verify_truncated_normal_gradient_and_hessian_interior() {
    // Non-trivial interior observations where a_i = (z_i^T beta - c) / sigma >= -5.
    let mut rng = Xoshiro256PlusPlus::from_seed(5150);
    let m = 40usize;
    let k = 3usize;
    let c = 1.0_f64;
    let true_beta = [1.4, 0.35, -0.25];
    let true_sigma = 0.30;

    let mut z_data = Vec::with_capacity(m * k);
    let mut y = Vec::with_capacity(m);
    for _ in 0..m {
        let z1 = rng.next_standard_normal();
        let z2 = rng.next_standard_normal();
        z_data.extend_from_slice(&[1.0, z1, z2]);
        let mu = true_beta[0] + true_beta[1] * z1 + true_beta[2] * z2;
        y.push(
            rng.next_left_truncated_normal(mu, true_sigma, c)
                .expect("draw"),
        );
    }
    let z = DenseMatrix::from_row_major(m, k, z_data).expect("z");

    // Evaluate away from the MLE so gradient is non-zero and curvature varies across entries.
    let beta_test = [1.20, 0.20, -0.10];
    let sigma_test = 0.40;
    let dim = k + 1;

    let (_ll0, grad_ana, hess_ana) =
        truncated_normal_loglik_grad_hess(&y, &z, c, &beta_test, sigma_test).expect("ana");

    let eval_ll_only = |params: &[f64]| -> f64 {
        truncated_normal_loglik_grad_hess(&y, &z, c, &params[..k], params[k])
            .expect("eval")
            .0
    };
    let eval_grad_only = |params: &[f64]| -> Vec<f64> {
        truncated_normal_loglik_grad_hess(&y, &z, c, &params[..k], params[k])
            .expect("eval")
            .1
    };

    let theta = [beta_test[0], beta_test[1], beta_test[2], sigma_test];
    let eps_g = 1e-6_f64;
    let eps_h = 1e-5_f64;

    // 1. Central finite-difference check of full gradient vector.
    for j in 0..dim {
        let mut p_plus = theta;
        let mut p_minus = theta;
        p_plus[j] += eps_g;
        p_minus[j] -= eps_g;
        let fd_gj = (eval_ll_only(&p_plus) - eval_ll_only(&p_minus)) / (2.0 * eps_g);
        assert_close(
            grad_ana[j],
            fd_gj,
            1e-6 * (1.0 + fd_gj.abs()),
            &format!("interior grad[{j}]"),
        );
    }

    // 2. Central finite-difference check of full (k+1)x(k+1) Hessian from both grad and 2nd-order ll.
    for j in 0..dim {
        let mut p_plus = theta;
        let mut p_minus = theta;
        p_plus[j] += eps_h;
        p_minus[j] -= eps_h;
        let g_plus = eval_grad_only(&p_plus);
        let g_minus = eval_grad_only(&p_minus);
        for l in 0..dim {
            let fd_h_jl = (g_plus[l] - g_minus[l]) / (2.0 * eps_h);
            let ana_h_jl = hess_ana.get(l, j).expect("hess");
            assert_close(
                ana_h_jl,
                fd_h_jl,
                1e-6 * (1.0 + fd_h_jl.abs()),
                &format!("interior hess({l}, {j})"),
            );
        }

        // Pure 2nd-order finite difference on scalar log-likelihood for diagonal curvature.
        let ll_p = eval_ll_only(&p_plus);
        let ll_0 = eval_ll_only(&theta);
        let ll_m = eval_ll_only(&p_minus);
        let fd2_jj = (ll_p - 2.0 * ll_0 + ll_m) / (eps_h * eps_h);
        assert_close(
            hess_ana.get(j, j).expect("h_jj"),
            fd2_jj,
            1e-4 * (1.0 + fd2_jj.abs()),
            &format!("interior 2nd-diff hess({j},{j})"),
        );
    }
}

#[test]
fn fd_verify_truncated_normal_gradient_and_hessian_extreme_tail() {
    // Force all observations into the extreme negative tail branch a_i = (z_i^T beta - c)/sigma < -5.
    // Specifically a_i in [-16, -6], exercising laplace_tail_cf continued-fraction algebra!
    let mut rng = Xoshiro256PlusPlus::from_seed(7788);
    let m = 25usize;
    let k = 2usize;
    let c = 1.0_f64;
    let beta_tail = [-1.5_f64, -0.4];
    let sigma_tail = 0.25_f64;

    let mut z_data = Vec::with_capacity(m * k);
    let mut y = Vec::with_capacity(m);
    for i in 0..m {
        let z1 = 0.5 + 0.1 * (i as f64);
        z_data.extend_from_slice(&[1.0, z1]);
        let mu = beta_tail[0] + beta_tail[1] * z1;
        // Verify we are strictly in the a_i < -5 regime: (-1.5 - 0.4*0.5 - 1.0)/0.25 = -10.8 < -5!
        let a_i = (mu - c) / sigma_tail;
        assert!(a_i < -6.0, "expected extreme tail a_i < -6, got {a_i}");
        y.push(
            rng.next_left_truncated_normal(mu, sigma_tail, c)
                .expect("tail draw"),
        );
    }
    let z = DenseMatrix::from_row_major(m, k, z_data).expect("z");

    let (_ll, grad_ana, hess_ana) =
        truncated_normal_loglik_grad_hess(&y, &z, c, &beta_tail, sigma_tail).expect("tail ana");

    let theta = [beta_tail[0], beta_tail[1], sigma_tail];
    let eps_g = 1e-6_f64;
    let eps_h = 1e-5_f64;

    for j in 0..3 {
        let mut pp = theta;
        let mut pm = theta;
        pp[j] += eps_g;
        pm[j] -= eps_g;
        let ll_p = truncated_normal_loglik_grad_hess(&y, &z, c, &pp[..k], pp[k])
            .expect("p")
            .0;
        let ll_m = truncated_normal_loglik_grad_hess(&y, &z, c, &pm[..k], pm[k])
            .expect("m")
            .0;
        let fd_g = (ll_p - ll_m) / (2.0 * eps_g);
        assert_close(
            grad_ana[j],
            fd_g,
            1e-5 * (1.0 + fd_g.abs()),
            &format!("tail grad[{j}]"),
        );

        let mut hp = theta;
        let mut hm = theta;
        hp[j] += eps_h;
        hm[j] -= eps_h;
        let gp = truncated_normal_loglik_grad_hess(&y, &z, c, &hp[..k], hp[k])
            .expect("hp")
            .1;
        let gm = truncated_normal_loglik_grad_hess(&y, &z, c, &hm[..k], hm[k])
            .expect("hm")
            .1;
        for l in 0..3 {
            let fd_h = (gp[l] - gm[l]) / (2.0 * eps_h);
            assert_close(
                hess_ana.get(l, j).expect("h"),
                fd_h,
                1e-5 * (1.0 + fd_h.abs()),
                &format!("tail hess({l},{j})"),
            );
        }
    }
}

#[test]
fn fd_verify_mle_covariance_inverse_and_score_zero_at_optimum() {
    let mut rng = Xoshiro256PlusPlus::from_seed(9001);
    let m = 120usize;
    let k = 3usize;
    let c = 1.0_f64;
    let mut z_data = Vec::with_capacity(m * k);
    let mut y = Vec::with_capacity(m);
    for _ in 0..m {
        let z1 = rng.next_standard_normal();
        let z2 = rng.next_standard_normal();
        z_data.extend_from_slice(&[1.0, z1, z2]);
        let mu = 1.3 + 0.3 * z1 - 0.2 * z2;
        y.push(rng.next_left_truncated_normal(mu, 0.25, c).expect("y"));
    }
    let z = DenseMatrix::from_row_major(m, k, z_data).expect("z");
    let mle = fit_left_truncated_normal_mle(&y, &z, &TruncRegConfig::default()).expect("mle");
    assert!(mle.converged);

    // 1. Check central-FD gradient at (beta_hat, sigma_hat) is zero.
    let mut theta = mle.beta.clone();
    theta.push(mle.sigma);
    let eps = 1e-6_f64;
    for j in 0..=k {
        let mut pp = theta.clone();
        let mut pm = theta.clone();
        pp[j] += eps;
        pm[j] -= eps;
        let ll_p = truncated_normal_loglik_grad_hess(&y, &z, c, &pp[..k], pp[k])
            .expect("p")
            .0;
        let ll_m = truncated_normal_loglik_grad_hess(&y, &z, c, &pm[..k], pm[k])
            .expect("m")
            .0;
        let fd_g = (ll_p - ll_m) / (2.0 * eps);
        assert!(fd_g.abs() < 1e-6, "MLE FD grad[{j}] = {fd_g} not zero");
    }

    // 2. Check mle.covariance^{-1} == -H_FD(beta_hat, sigma_hat).
    let neg_h_mle = LuFactorization::factorize(&mle.covariance)
        .expect("lu cov")
        .inverse()
        .expect("inv cov");
    let eps_h = 1e-5_f64;
    for j in 0..=k {
        let mut hp = theta.clone();
        let mut hm = theta.clone();
        hp[j] += eps_h;
        hm[j] -= eps_h;
        let gp = truncated_normal_loglik_grad_hess(&y, &z, c, &hp[..k], hp[k])
            .expect("hp")
            .1;
        let gm = truncated_normal_loglik_grad_hess(&y, &z, c, &hm[..k], hm[k])
            .expect("hm")
            .1;
        for (l, (&gpl, &gml)) in gp.iter().zip(gm.iter()).enumerate() {
            let neg_h_fd = -(gpl - gml) / (2.0 * eps_h);
            let neg_h_ana = neg_h_mle.get(l, j).expect("nh");
            assert_close(
                neg_h_ana,
                neg_h_fd,
                1e-5 * (1.0 + neg_h_fd.abs()),
                &format!("MLE cov^-1 vs -H_FD ({l},{j})"),
            );
        }
    }
}

#[test]
fn fd_verify_inverse_mills_and_log_cdf_derivatives() {
    let h = 1e-6_f64;
    for &a in &[-12.0, -5.5, -4.5, -1.5, 0.0, 1.5, 4.0] {
        // d/da ln Phi(a) == lambda(a)
        let d_log_cdf = (std_normal_log_cdf(a + h) - std_normal_log_cdf(a - h)) / (2.0 * h);
        let lam = inv_mills_ratio(a);
        assert_close(
            lam,
            d_log_cdf,
            1e-7 * (1.0 + lam.abs()),
            &format!("d/da ln Phi({a}) == lambda"),
        );

        // d/da lambda(a) == -kappa(a)
        let d_lam = (inv_mills_ratio(a + h) - inv_mills_ratio(a - h)) / (2.0 * h);
        let neg_kap = -inv_mills_neg_deriv(a);
        assert_close(
            neg_kap,
            d_lam,
            1e-6 * (1.0 + neg_kap.abs()),
            &format!("d/da lambda({a}) == -kappa"),
        );

        // 1 - kappa(a) == 1 + d/da lambda(a)
        let omk = one_minus_inv_mills_neg_deriv(a);
        assert_close(
            omk,
            1.0 + d_lam,
            1e-6 * (1.0 + omk.abs()),
            &format!("1 - kappa({a})"),
        );

        // Mills ratio identity R(-a) = 1 / lambda(a) for a < 0
        if a < 0.0 {
            assert_close(mills_ratio(-a) * lam, 1.0, 1e-13, "R(-a)*lam(a)==1");
        }
    }
}

// ============================================================================
// Category C: Monte Carlo Unbiasedness & Confidence-Interval Coverage Tests
// ============================================================================

#[test]
fn mc_truncated_normal_mle_unbiasedness_and_95_coverage() {
    let n_mc = 100usize;
    let m = 200usize;
    let true_beta = [1.45_f64, 0.35, -0.25];
    let true_sigma = 0.25_f64;
    let z_crit = 1.959_963_984_540_054_f64;

    let mut beta_accs = [
        WelfordAccumulator::new(),
        WelfordAccumulator::new(),
        WelfordAccumulator::new(),
    ];
    let mut sigma_acc = WelfordAccumulator::new();
    let mut cov_counts = [0usize; 4]; // beta[0..3] + sigma

    let cfg = TruncRegConfig::default();
    for rep in 0..n_mc {
        let mut rng = Xoshiro256PlusPlus::for_replication(2026_7777, 0x4D43, rep);
        let mut z_data = Vec::with_capacity(m * 3);
        let mut y = Vec::with_capacity(m);
        for _ in 0..m {
            let z1 = rng.next_standard_normal();
            let z2 = rng.next_standard_normal();
            z_data.extend_from_slice(&[1.0, z1, z2]);
            let mu = true_beta[0] + true_beta[1] * z1 + true_beta[2] * z2;
            y.push(
                rng.next_left_truncated_normal(mu, true_sigma, 1.0)
                    .expect("mc draw"),
            );
        }
        let z = DenseMatrix::from_row_major(m, 3, z_data).expect("z");
        let fit = fit_left_truncated_normal_mle(&y, &z, &cfg).expect("mc fit");
        assert!(fit.converged);

        for j in 0..3 {
            beta_accs[j].push(fit.beta[j]);
            let half = z_crit * fit.std_errors_beta[j];
            if (fit.beta[j] - half..=fit.beta[j] + half).contains(&true_beta[j]) {
                cov_counts[j] += 1;
            }
        }
        sigma_acc.push(fit.sigma);
        let half_s = z_crit * fit.std_error_sigma;
        if (fit.sigma - half_s..=fit.sigma + half_s).contains(&true_sigma) {
            cov_counts[3] += 1;
        }
    }

    // Check MC unbiasedness (mean estimate within 3.5 * MCSE of true parameter).
    for j in 0..3 {
        let mean_est = beta_accs[j].mean().expect("mean");
        let mc_se = (beta_accs[j].sample_variance().expect("var") / (n_mc as f64)).sqrt();
        assert!(
            (mean_est - true_beta[j]).abs() < 3.5 * mc_se.max(0.01),
            "MC bias check failed for beta[{j}]: mean={mean_est:.4}, true={:.4}, mc_se={mc_se:.4}",
            true_beta[j]
        );
    }
    let mean_sig = sigma_acc.mean().expect("sig mean");
    let mc_se_sig = (sigma_acc.sample_variance().expect("svar") / (n_mc as f64)).sqrt();
    assert!(
        (mean_sig - true_sigma).abs() < 3.5 * mc_se_sig.max(0.008),
        "MC bias check failed for sigma: mean={mean_sig:.4}, true={true_sigma:.4}"
    );

    // Check empirical 95% Wald CI coverage across all 4 parameters.
    for (idx, &cnt) in cov_counts.iter().enumerate() {
        let cov = (cnt as f64) / (n_mc as f64);
        assert!(
            (0.88..=0.99).contains(&cov),
            "95% CI coverage out of range for param[{idx}]: {cov:.3}"
        );
    }
}

#[test]
fn mc_sw98_bootstrap_bias_reduction_and_ci_coverage() {
    // 2-input 1-output CRS Cobb-Douglas DGP:
    // True technology T = {(x1, x2, y) : y <= x1^0.5 * x2^0.5}.
    // DMU i has y_i = theta_i * sqrt(x1 * x2) where theta_i = exp(-u_i), u_i ~ Exp(mean = 0.25).
    // By concavity & CRS of sqrt(x1*x2), true input Farrell efficiency is theta_i.
    let mut rng = Xoshiro256PlusPlus::from_seed(2026_9898);
    let n = 35usize;
    let mut ids = Vec::with_capacity(n);
    let mut inputs = Vec::with_capacity(n * 2);
    let mut outputs = Vec::with_capacity(n);
    let mut true_theta = Vec::with_capacity(n);

    for i in 0..n {
        ids.push(format!("U_{:02}", i + 1));
        let x1 = 10.0 + 90.0 * rng.next_f64_unit();
        let x2 = 10.0 + 90.0 * rng.next_f64_unit();
        let u = rng.next_gamma(1.0, 0.25).expect("exp");
        let th = (-u).exp();
        inputs.push(x1);
        inputs.push(x2);
        outputs.push((x1 * x2).sqrt() * th);
        true_theta.push(th);
    }
    let ds = DeaDataset::new(
        ids,
        vec!["x1".into(), "x2".into()],
        vec!["y".into()],
        inputs,
        outputs,
    )
    .expect("ds");

    let boot = simar_wilson_1998_bootstrap(
        &ds,
        &BootstrapConfig {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Crs,
            replications: 300,
            alpha: 0.05,
            bandwidth: BandwidthMethod::SilvermanReflected,
            seed: 2026_9898,
            num_threads: 2,
            simplex: SimplexConfig::default(),
        },
    )
    .expect("sw98");

    let mut raw_bias_sum = 0.0_f64;
    let mut bc_bias_sum = 0.0_f64;
    let mut covered = 0usize;
    for (d, &th_true) in boot.dmus.iter().zip(true_theta.iter()) {
        raw_bias_sum += d.original_score - th_true;
        bc_bias_sum += d.bias_corrected_score - th_true;
        if th_true >= d.ci_lower && th_true <= d.ci_upper {
            covered += 1;
        }
    }
    let mean_raw_bias = raw_bias_sum / (n as f64);
    let mean_bc_bias = bc_bias_sum / (n as f64);
    let coverage = (covered as f64) / (n as f64);

    assert!(
        mean_raw_bias > 0.0,
        "DEA finite-sample bias should be positive: {mean_raw_bias:.5}"
    );
    assert!(
        mean_bc_bias.abs() < mean_raw_bias.abs(),
        "SW98 bias correction must reduce bias: |bc|={:.5} >= |raw|={:.5}",
        mean_bc_bias.abs(),
        mean_raw_bias.abs()
    );
    assert!(
        coverage >= 0.80,
        "SW98 95% CI coverage too low: {coverage:.3}"
    );
}

#[test]
fn mc_sw07_algorithm2_slope_recovery_and_ci_consistency() {
    let (ds, env) = build_synthetic_banking_dgp(65, 2026_0702);
    let res = simar_wilson_2007_algorithm2(
        &ds,
        &env,
        &Algorithm2Config {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Vrs,
            l1_replications: 40,
            l2_replications: 150,
            alpha: 0.05,
            seed: 2026_0702,
            num_threads: 2,
            ..Algorithm2Config::default()
        },
    )
    .expect("sw07 alg2");

    assert!(res.stage1_mle.converged);
    assert!(res.stage2_mle.converged);
    assert!(res.l2_valid_replications >= 130);
    // True DGP has positive coefficient on z1 (+0.25) and negative coefficient on z2 (-0.18).
    assert!(
        res.coefficients[1].estimate > 0.05,
        "expected positive z1 slope, got {}",
        res.coefficients[1].estimate
    );
    assert!(
        res.coefficients[2].estimate < -0.02,
        "expected negative z2 slope, got {}",
        res.coefficients[2].estimate
    );
    for c in &res.coefficients {
        assert!(c.ci_lower < c.ci_upper);
        assert!(c.bootstrap_std_err > 0.0 && c.bootstrap_std_err.is_finite());
        assert!(c.p_value_two_sided > 0.0 && c.p_value_two_sided <= 1.0);
    }
}

#[test]
fn mc_rng_moments_truncated_normal_gamma_beta_student_t() {
    let mut rng_pp = Xoshiro256PlusPlus::from_seed(112233);
    let mut rng_ss = Xoshiro256StarStar::from_seed(445566);

    // 1. Left-truncated normal moments: X ~ N(2.0, 0.5^2) | X >= 2.5 => t = 1.0.
    let mu = 2.0;
    let sig = 0.5;
    let c = 2.5;
    let t = (c - mu) / sig;
    let theo_mean = mu + sig * inv_mills_ratio(-t);
    let theo_var = sig * sig * one_minus_inv_mills_neg_deriv(-t);

    let n_draws = 25_000usize;
    let mut acc_pp = WelfordAccumulator::new();
    let mut acc_ss = WelfordAccumulator::new();
    for _ in 0..n_draws {
        let x1 = rng_pp.next_left_truncated_normal(mu, sig, c).expect("pp");
        let x2 = rng_ss.next_left_truncated_normal(mu, sig, c).expect("ss");
        assert!(x1 >= c && x2 >= c);
        acc_pp.push(x1);
        acc_ss.push(x2);
    }
    let se = (theo_var / (n_draws as f64)).sqrt();
    assert!((acc_pp.mean().expect("m") - theo_mean).abs() < 4.5 * se);
    assert!((acc_ss.mean().expect("m") - theo_mean).abs() < 4.5 * se);

    // 2. Gamma(0.5, 2.0) (shape < 1 branch) -> mean = 1.0, var = 2.0; Beta(3, 2) -> mean = 0.6;
    //    Student-t(6) -> mean = 0, var = 6 / 4 = 1.5.
    let mut g_acc = WelfordAccumulator::new();
    let mut b_acc = WelfordAccumulator::new();
    let mut t_acc = WelfordAccumulator::new();
    for _ in 0..20_000 {
        g_acc.push(rng_pp.next_gamma(0.5, 2.0).expect("g"));
        b_acc.push(rng_pp.next_beta(3.0, 2.0).expect("b"));
        t_acc.push(rng_pp.next_student_t(6.0).expect("t"));
    }
    assert!((g_acc.mean().expect("gm") - 1.0).abs() < 0.05);
    assert!((b_acc.mean().expect("bm") - 0.6).abs() < 0.01);
    assert!(t_acc.mean().expect("tm").abs() < 0.05);
    assert!((t_acc.sample_variance().expect("tv") - 1.5).abs() < 0.12);

    // SplitMix64 distinct deterministic output check.
    let mut sm = SplitMix64::new(99);
    assert_ne!(sm.next_u64(), sm.next_u64());
}

// ============================================================================
// Category D: Numerical Invariance Tests (Scaling, Permutation, Multi-Thread)
// ============================================================================

#[test]
fn invariance_dea_column_unit_scaling() {
    let (ds, _) = build_synthetic_banking_dgp(30, 8181);
    let in_scales = [1e-4_f64, 1.0, 1e5];
    let out_scales = [1e3_f64, 1e-3, 100.0];

    let n = ds.n_dmus();
    let mut scaled_in = ds.inputs_slice().to_vec();
    let mut scaled_out = ds.outputs_slice().to_vec();
    for i in 0..n {
        for r in 0..3 {
            scaled_in[i * 3 + r] *= in_scales[r];
        }
        for k in 0..3 {
            scaled_out[i * 3 + k] *= out_scales[k];
        }
    }
    let ds_scaled = DeaDataset::new(
        ds.dmu_ids().to_vec(),
        ds.input_names().to_vec(),
        ds.output_names().to_vec(),
        scaled_in,
        scaled_out,
    )
    .expect("scaled");

    for rts in [ReturnsToScale::Crs, ReturnsToScale::Vrs] {
        for orientation in [Orientation::Input, Orientation::Output] {
            let cfg = DeaConfig {
                orientation,
                rts,
                compute_slacks: true,
                compute_rts_classification: true,
                ..DeaConfig::default()
            };
            let r1 = solve_dea(&ds, &cfg).expect("orig");
            let r2 = solve_dea(&ds_scaled, &cfg).expect("scaled");
            for i in 0..n {
                assert_close(
                    r1.dmus[i].score,
                    r2.dmus[i].score,
                    1e-10,
                    &format!("scale invariance score {rts:?} {orientation:?} {i}"),
                );
                assert_eq!(
                    r1.dmus[i].rts_classification, r2.dmus[i].rts_classification,
                    "RTS classification must be scale-invariant"
                );
                for r in 0..3 {
                    assert_close(
                        r2.dmus[i].input_slacks[r],
                        r1.dmus[i].input_slacks[r] * in_scales[r],
                        1e-6 * (1.0 + r2.dmus[i].input_slacks[r]),
                        "scaled input slack",
                    );
                }
            }
        }
    }
}

#[test]
fn invariance_dea_row_permutation() {
    let (ds, _) = build_synthetic_banking_dgp(32, 9191);
    let n = ds.n_dmus();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut rng = Xoshiro256StarStar::from_seed(4242);
    rng.shuffle(&mut perm).expect("shuffle");

    let mut p_ids = Vec::with_capacity(n);
    let mut p_in = Vec::with_capacity(n * 3);
    let mut p_out = Vec::with_capacity(n * 3);
    for &idx in &perm {
        p_ids.push(ds.dmu_ids()[idx].clone());
        p_in.extend_from_slice(ds.dmu_inputs(idx).expect("x"));
        p_out.extend_from_slice(ds.dmu_outputs(idx).expect("y"));
    }
    let ds_perm = DeaDataset::new(
        p_ids,
        ds.input_names().to_vec(),
        ds.output_names().to_vec(),
        p_in,
        p_out,
    )
    .expect("perm");

    let cfg = DeaConfig {
        orientation: Orientation::Input,
        rts: ReturnsToScale::Vrs,
        compute_slacks: true,
        compute_rts_classification: true,
        ..DeaConfig::default()
    };
    let r_orig = solve_dea(&ds, &cfg).expect("orig");
    let r_perm = solve_dea(&ds_perm, &cfg).expect("perm");

    for (pos, &orig_idx) in perm.iter().enumerate() {
        assert_close(
            r_perm.dmus[pos].score,
            r_orig.dmus[orig_idx].score,
            1e-11,
            &format!("perm score orig={orig_idx}"),
        );
        assert_close(
            r_perm.dmus[pos].total_slack,
            r_orig.dmus[orig_idx].total_slack,
            1e-9,
            &format!("perm slack orig={orig_idx}"),
        );
        assert_eq!(
            r_perm.dmus[pos].rts_classification,
            r_orig.dmus[orig_idx].rts_classification
        );
    }
}

#[test]
fn invariance_malmquist_scaling_and_row_permutation() {
    let (ds1, _) = build_synthetic_banking_dgp(20, 6161);
    let n = ds1.n_dmus();
    let ds2 = DeaDataset::new(
        ds1.dmu_ids().to_vec(),
        ds1.input_names().to_vec(),
        ds1.output_names().to_vec(),
        ds1.inputs_slice().iter().map(|&v| v * 1.03).collect(),
        ds1.outputs_slice().iter().map(|&v| v * 1.11).collect(),
    )
    .expect("ds2");

    // Permute rows and apply heterogeneous input/output unit scales.
    let mut perm: Vec<usize> = (0..n).collect();
    Xoshiro256StarStar::from_seed(77)
        .shuffle(&mut perm)
        .expect("shuffle");
    let in_scale = [0.01_f64, 100.0, 1000.0];
    let out_scale = [50.0_f64, 0.2, 5.0];

    let permute_scale = |ds: &DeaDataset| -> DeaDataset {
        let mut ids = Vec::with_capacity(n);
        let mut x = Vec::with_capacity(n * 3);
        let mut y = Vec::with_capacity(n * 3);
        for &idx in &perm {
            ids.push(ds.dmu_ids()[idx].clone());
            let xi = ds.dmu_inputs(idx).expect("x");
            let yi = ds.dmu_outputs(idx).expect("y");
            for r in 0..3 {
                x.push(xi[r] * in_scale[r]);
            }
            for k in 0..3 {
                y.push(yi[k] * out_scale[k]);
            }
        }
        DeaDataset::new(
            ids,
            ds.input_names().to_vec(),
            ds.output_names().to_vec(),
            x,
            y,
        )
        .expect("ps")
    };

    let p_orig = PanelDeaDataset::new(
        vec!["t0".into(), "t1".into()],
        vec![ds1.clone(), ds2.clone()],
    )
    .expect("p_orig");
    let p_mod = PanelDeaDataset::new(
        vec!["t0".into(), "t1".into()],
        vec![permute_scale(&ds1), permute_scale(&ds2)],
    )
    .expect("p_mod");

    let cfg = MalmquistConfig::default();
    let m1 = solve_malmquist(&p_orig, &cfg).expect("m1");
    let m2 = solve_malmquist(&p_mod, &cfg).expect("m2");

    assert_close(
        m1.overall_geom_mean_tfp,
        m2.overall_geom_mean_tfp,
        1e-11,
        "Malmquist geom mean TFP invariance",
    );
    for (pos, &orig_idx) in perm.iter().enumerate() {
        let a = &m1.transitions[0].dmus[orig_idx];
        let b = &m2.transitions[0].dmus[pos];
        assert_close(
            a.tfp_change.expect("a"),
            b.tfp_change.expect("b"),
            1e-11,
            "Malmquist DMU TFP invariance",
        );
        assert_close(
            a.efficiency_change.expect("aec"),
            b.efficiency_change.expect("bec"),
            1e-11,
            "Malmquist DMU EC invariance",
        );
        assert_close(
            a.technical_change.expect("atc"),
            b.technical_change.expect("btc"),
            1e-11,
            "Malmquist DMU TC invariance",
        );
    }
}

#[test]
fn invariance_trunc_reg_row_permutation_and_covariate_scaling() {
    let mut rng = Xoshiro256PlusPlus::from_seed(5544);
    let m = 80usize;
    let mut z_data = Vec::with_capacity(m * 3);
    let mut y = Vec::with_capacity(m);
    for _ in 0..m {
        let z1 = rng.next_standard_normal();
        let z2 = rng.next_standard_normal();
        z_data.extend_from_slice(&[1.0, z1, z2]);
        y.push(
            rng.next_left_truncated_normal(1.3 + 0.3 * z1 - 0.2 * z2, 0.25, 1.0)
                .expect("y"),
        );
    }
    let z = DenseMatrix::from_row_major(m, 3, z_data).expect("z");
    let fit1 = fit_left_truncated_normal_mle(&y, &z, &TruncRegConfig::default()).expect("fit1");

    // Permute rows and scale column 1 by 1000.0.
    let mut perm: Vec<usize> = (0..m).collect();
    Xoshiro256StarStar::from_seed(99)
        .shuffle(&mut perm)
        .expect("shuffle");
    let scale_c1 = 1000.0_f64;
    let mut y_p = Vec::with_capacity(m);
    let mut z_p_data = Vec::with_capacity(m * 3);
    for &idx in &perm {
        y_p.push(y[idx]);
        let r = z.row(idx).expect("row");
        z_p_data.extend_from_slice(&[r[0], r[1] * scale_c1, r[2]]);
    }
    let z_p = DenseMatrix::from_row_major(m, 3, z_p_data).expect("zp");
    let fit2 = fit_left_truncated_normal_mle(&y_p, &z_p, &TruncRegConfig::default()).expect("fit2");

    assert_close(fit1.log_likelihood, fit2.log_likelihood, 1e-10, "LL inv");
    assert_close(fit1.sigma, fit2.sigma, 1e-10, "sigma inv");
    assert_close(fit1.beta[0], fit2.beta[0], 1e-10, "beta0 inv");
    assert_close(fit1.beta[1], fit2.beta[1] * scale_c1, 1e-10, "beta1 scaled");
    assert_close(fit1.beta[2], fit2.beta[2], 1e-10, "beta2 inv");
    assert_close(fit1.aic, fit2.aic, 1e-10, "AIC inv");
    assert_close(fit1.bic, fit2.bic, 1e-10, "BIC inv");
}

#[test]
fn invariance_multithread_bit_exact_across_all_solvers() {
    let (ds, env) = build_synthetic_banking_dgp(30, 1212);
    let ds2 = DeaDataset::new(
        ds.dmu_ids().to_vec(),
        ds.input_names().to_vec(),
        ds.output_names().to_vec(),
        ds.inputs_slice().to_vec(),
        ds.outputs_slice().iter().map(|&v| v * 1.07).collect(),
    )
    .expect("ds2");
    let panel =
        PanelDeaDataset::new(vec!["p0".into(), "p1".into()], vec![ds.clone(), ds2]).expect("p");

    // 1. DEA 1 vs 4 threads.
    let dea1 = solve_dea(
        &ds,
        &DeaConfig {
            num_threads: 1,
            compute_slacks: true,
            compute_rts_classification: true,
            ..DeaConfig::default()
        },
    )
    .expect("dea1");
    let dea4 = solve_dea(
        &ds,
        &DeaConfig {
            num_threads: 4,
            compute_slacks: true,
            compute_rts_classification: true,
            ..DeaConfig::default()
        },
    )
    .expect("dea4");
    for i in 0..ds.n_dmus() {
        assert_eq!(dea1.dmus[i].score.to_bits(), dea4.dmus[i].score.to_bits());
        assert_eq!(
            dea1.dmus[i].total_slack.to_bits(),
            dea4.dmus[i].total_slack.to_bits()
        );
    }

    // 2. Malmquist 1 vs 4 threads.
    let m1 = solve_malmquist(
        &panel,
        &MalmquistConfig {
            num_threads: 1,
            ..MalmquistConfig::default()
        },
    )
    .expect("m1");
    let m4 = solve_malmquist(
        &panel,
        &MalmquistConfig {
            num_threads: 4,
            ..MalmquistConfig::default()
        },
    )
    .expect("m4");
    assert_eq!(
        m1.overall_geom_mean_tfp.to_bits(),
        m4.overall_geom_mean_tfp.to_bits()
    );

    // 3. SW98 Bootstrap 1 vs 4 threads.
    let b1 = simar_wilson_1998_bootstrap(
        &ds,
        &BootstrapConfig {
            replications: 60,
            num_threads: 1,
            seed: 4444,
            ..BootstrapConfig::default()
        },
    )
    .expect("b1");
    let b4 = simar_wilson_1998_bootstrap(
        &ds,
        &BootstrapConfig {
            replications: 60,
            num_threads: 4,
            seed: 4444,
            ..BootstrapConfig::default()
        },
    )
    .expect("b4");
    for i in 0..ds.n_dmus() {
        assert_eq!(
            b1.dmus[i].bias_corrected_score.to_bits(),
            b4.dmus[i].bias_corrected_score.to_bits()
        );
    }

    // 4. SW02 RTS bootstrap test 1 vs 4 threads.
    let r1 = simar_wilson_2002_rts_test(
        &ds,
        ReturnsToScale::Crs,
        &BootstrapConfig {
            replications: 40,
            num_threads: 1,
            seed: 5555,
            ..BootstrapConfig::default()
        },
    )
    .expect("r1");
    let r4 = simar_wilson_2002_rts_test(
        &ds,
        ReturnsToScale::Crs,
        &BootstrapConfig {
            replications: 40,
            num_threads: 4,
            seed: 5555,
            ..BootstrapConfig::default()
        },
    )
    .expect("r4");
    assert_eq!(
        r1.p_value_ratio_of_sums.to_bits(),
        r4.p_value_ratio_of_sums.to_bits()
    );

    // 5. SW07 Alg #1 and Alg #2 1 vs 4 threads.
    let a1_1 = simar_wilson_2007_algorithm1(
        &ds,
        &env,
        &Algorithm1Config {
            replications: 60,
            num_threads: 1,
            seed: 6666,
            ..Algorithm1Config::default()
        },
    )
    .expect("a1_1");
    let a1_4 = simar_wilson_2007_algorithm1(
        &ds,
        &env,
        &Algorithm1Config {
            replications: 60,
            num_threads: 4,
            seed: 6666,
            ..Algorithm1Config::default()
        },
    )
    .expect("a1_4");
    for j in 0..3 {
        assert_eq!(
            a1_1.coefficients[j].ci_lower.to_bits(),
            a1_4.coefficients[j].ci_lower.to_bits()
        );
    }

    let a2_1 = simar_wilson_2007_algorithm2(
        &ds,
        &env,
        &Algorithm2Config {
            l1_replications: 20,
            l2_replications: 60,
            num_threads: 1,
            seed: 7777,
            ..Algorithm2Config::default()
        },
    )
    .expect("a2_1");
    let a2_4 = simar_wilson_2007_algorithm2(
        &ds,
        &env,
        &Algorithm2Config {
            l1_replications: 20,
            l2_replications: 60,
            num_threads: 4,
            seed: 7777,
            ..Algorithm2Config::default()
        },
    )
    .expect("a2_4");
    for j in 0..3 {
        assert_eq!(
            a2_1.coefficients[j].estimate.to_bits(),
            a2_4.coefficients[j].estimate.to_bits()
        );
        assert_eq!(
            a2_1.coefficients[j].ci_upper.to_bits(),
            a2_4.coefficients[j].ci_upper.to_bits()
        );
    }
}

// ============================================================================
// Category E: Edge Cases, Degeneracy & Robustness (ZERO panics!)
// ============================================================================

#[test]
fn edge_nan_inf_negative_zero_rejection_datasets() {
    // NaN / Inf / negative / zero-sum DMUs in DeaDataset:
    assert!(DeaDataset::new(vec![], vec!["x".into()], vec!["y".into()], vec![], vec![]).is_err());
    assert!(DeaDataset::new(
        vec!["A".into()],
        vec!["x".into()],
        vec!["y".into()],
        vec![f64::NAN],
        vec![1.0]
    )
    .is_err());
    assert!(DeaDataset::new(
        vec!["A".into()],
        vec!["x".into()],
        vec!["y".into()],
        vec![1.0],
        vec![f64::INFINITY]
    )
    .is_err());
    assert!(DeaDataset::new(
        vec!["A".into()],
        vec!["x".into()],
        vec!["y".into()],
        vec![-1.0],
        vec![1.0]
    )
    .is_err());
    assert!(DeaDataset::new(
        vec!["A".into()],
        vec!["x1".into(), "x2".into()],
        vec!["y".into()],
        vec![0.0, 0.0],
        vec![1.0]
    )
    .is_err());
    assert!(DeaDataset::new(
        vec!["A".into()],
        vec!["x".into()],
        vec!["y".into()],
        vec![1.0],
        vec![0.0]
    )
    .is_err());

    let valid_ds = DeaDataset::new(
        vec!["A".into(), "B".into()],
        vec!["x1".into(), "x2".into()],
        vec!["y".into()],
        vec![1.0, 0.0, 2.0, 1.0],
        vec![1.0, 1.0],
    )
    .expect("valid semi-positive");
    // validate_strictly_positive must reject the 0.0 entry cleanly.
    assert!(valid_ds.validate_strictly_positive().is_err());

    // Unbalanced panel rejections:
    let ds_other = DeaDataset::new(
        vec!["B".into(), "A".into()],
        vec!["x1".into(), "x2".into()],
        vec!["y".into()],
        vec![2.0, 1.0, 1.0, 0.0],
        vec![1.0, 1.0],
    )
    .expect("other");
    assert!(PanelDeaDataset::new(vec!["t0".into()], vec![valid_ds.clone()]).is_err());
    assert!(PanelDeaDataset::new(
        vec!["t0".into(), "t1".into()],
        vec![valid_ds.clone(), ds_other]
    )
    .is_err());

    // EnvironmentalData & DenseMatrix & LpProblem NaN/Inf rejection:
    let bad_mat = DenseMatrix::from_row_major(2, 1, vec![1.0, f64::NAN]).expect("mat");
    assert!(EnvironmentalData::new(vec!["z".into()], bad_mat, false).is_err());
    assert!(LpProblem::new(LpSense::Minimize, vec![f64::INFINITY]).is_err());
    let mut lp = LpProblem::new(LpSense::Minimize, vec![1.0]).expect("lp");
    assert!(lp
        .add_constraint(vec![1.0], ConstraintSense::LessOrEqual, f64::NAN)
        .is_err());

    // Truncated normal MLE rejections (NaN, y < c, insufficient obs):
    let z_ok = DenseMatrix::from_row_major(4, 2, vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0])
        .expect("z_ok");
    assert!(fit_left_truncated_normal_mle(
        &[1.2, f64::NAN, 1.4, 1.5],
        &z_ok,
        &TruncRegConfig::default()
    )
    .is_err());
    assert!(fit_left_truncated_normal_mle(
        &[0.9, 1.2, 1.4, 1.5],
        &z_ok,
        &TruncRegConfig::default()
    )
    .is_err());
    let z_tiny = DenseMatrix::from_row_major(3, 2, vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0]).expect("zt");
    assert!(
        fit_left_truncated_normal_mle(&[1.1, 1.2, 1.3], &z_tiny, &TruncRegConfig::default())
            .is_err()
    );

    // Permutation test & bandwidth NaN rejections:
    assert!(permutation_test_group_efficiency(&[f64::NAN, 0.8], &[false, true], 10, 1).is_err());
    assert!(select_bandwidth(&[0.8, f64::INFINITY], BandwidthMethod::Silverman).is_err());
}

#[test]
fn edge_collinear_rank_deficient_covariates_and_duplicate_dmus() {
    // 1. Duplicate / collinear DMUs in DEA must solve cleanly (all score 1.0 or shared frontier).
    let dup_ds = DeaDataset::new(
        vec!["D1".into(), "D2".into(), "D3".into(), "D4".into()],
        vec!["x1".into(), "x2".into()],
        vec!["y".into()],
        vec![
            2.0, 4.0, // D1
            2.0, 4.0, // D2 exact duplicate of D1
            4.0, 2.0, // D3
            3.0, 3.0, // D4 exact convex combo 0.5*D1 + 0.5*D3
        ],
        vec![1.0, 1.0, 1.0, 1.0],
    )
    .expect("dup_ds");

    for rts in [
        ReturnsToScale::Crs,
        ReturnsToScale::Vrs,
        ReturnsToScale::Nirs,
        ReturnsToScale::Ndrs,
    ] {
        let res = solve_dea(
            &dup_ds,
            &DeaConfig {
                orientation: Orientation::Input,
                rts,
                compute_slacks: true,
                ..DeaConfig::default()
            },
        )
        .expect("collinear DMUs DEA");
        for d in &res.dmus {
            assert_close(d.score, 1.0, 1e-11, "collinear DMU score == 1");
        }
    }

    // 2. Exact rank-deficient covariate matrix Z in QR, Cholesky, LU, and TruncReg MLE -> clean Err.
    let z_rank_def = DenseMatrix::from_row_major(
        6,
        3,
        vec![
            1.0, 1.0, 2.0, // col2 = col0 + col1
            1.0, 2.0, 3.0, //
            1.0, 3.0, 4.0, //
            1.0, 4.0, 5.0, //
            1.0, 5.0, 6.0, //
            1.0, 6.0, 7.0,
        ],
    )
    .expect("z_rank_def");
    assert!(QrFactorization::factorize(&z_rank_def).is_err());
    let ztz = z_rank_def.xt_x().expect("xt_x");
    assert!(CholeskyFactorization::factorize(&ztz).is_err());
    assert!(fit_left_truncated_normal_mle(
        &[1.2, 1.4, 1.3, 1.6, 1.5, 1.8],
        &z_rank_def,
        &TruncRegConfig::default()
    )
    .is_err());
}

#[test]
fn edge_tiny_n_single_and_two_dmus() {
    // N = 1 single-DMU dataset across all RTS and orientations.
    let ds1 = DeaDataset::new(
        vec!["SOLO".into()],
        vec!["x1".into(), "x2".into()],
        vec!["y".into()],
        vec![5.0, 3.0],
        vec![2.0],
    )
    .expect("ds1");

    for rts in [
        ReturnsToScale::Crs,
        ReturnsToScale::Vrs,
        ReturnsToScale::Nirs,
        ReturnsToScale::Ndrs,
    ] {
        for orientation in [Orientation::Input, Orientation::Output] {
            let res = solve_dea(
                &ds1,
                &DeaConfig {
                    orientation,
                    rts,
                    compute_slacks: true,
                    compute_rts_classification: true,
                    ..DeaConfig::default()
                },
            )
            .expect("N=1 DEA");
            assert_close(res.dmus[0].score, 1.0, 1e-12, "N=1 score");
            assert_close(res.dmus[0].total_slack, 0.0, 1e-12, "N=1 slack");
            assert!(res.dmus[0].is_strongly_efficient);
            assert_eq!(
                res.dmus[0].rts_classification,
                Some(RtsClassification::Constant)
            );
        }
    }

    // Banker RTS test requires N >= 2.
    assert!(test_rts_banker(&ds1, Orientation::Input, &DeaConfig::default()).is_err());

    // N = 1, T = 2 Malmquist.
    let ds1_t1 = DeaDataset::new(
        vec!["SOLO".into()],
        vec!["x1".into(), "x2".into()],
        vec!["y".into()],
        vec![5.0, 3.0],
        vec![2.2],
    )
    .expect("ds1_t1");
    let panel1 =
        PanelDeaDataset::new(vec!["t0".into(), "t1".into()], vec![ds1, ds1_t1]).expect("p1");
    let m1 = solve_malmquist(&panel1, &MalmquistConfig::default()).expect("N=1 Malmquist");
    assert_close(m1.overall_geom_mean_tfp, 1.1, 1e-11, "N=1 Malmquist TFP");

    // N = 2 identical-efficiency DMUs in SW98 bootstrap (zero variance / bandwidth == 0 fallback).
    let ds2 = DeaDataset::new(
        vec!["A".into(), "B".into()],
        vec!["x".into()],
        vec!["y".into()],
        vec![1.0, 2.0],
        vec![1.0, 2.0],
    )
    .expect("ds2");
    let sw2 = simar_wilson_1998_bootstrap(
        &ds2,
        &BootstrapConfig {
            replications: 10,
            num_threads: 1,
            ..BootstrapConfig::default()
        },
    )
    .expect("N=2 SW98 zero-var");
    assert_close(sw2.dmus[0].bias_corrected_score, 1.0, 1e-12, "N=2 bc");
}

#[test]
fn edge_semi_positive_data_and_malmquist_infeasible_mixed_period() {
    // Period 0: neither DMU produces output y2 (both have y2 = 0.0).
    // Period 1: DMU B produces y2 = 5.0 > 0 -> mixed-period LP evaluating B(t+1) against t0 is infeasible!
    // DMU A keeps y2 = 0.0 -> all LPs feasible for A.
    let ids = vec!["A".into(), "B".into()];
    let in_names = vec!["x".into()];
    let out_names = vec!["y1".into(), "y2".into()];

    let p0 = DeaDataset::new(
        ids.clone(),
        in_names.clone(),
        out_names.clone(),
        vec![1.0, 2.0],
        vec![1.0, 0.0, 2.0, 0.0],
    )
    .expect("p0");
    let p1 = DeaDataset::new(
        ids.clone(),
        in_names.clone(),
        out_names.clone(),
        vec![1.0, 2.0],
        vec![1.2, 0.0, 2.0, 5.0],
    )
    .expect("p1");

    // Cross-frontier evaluation directly confirms None for B and Some for A.
    let cross = solve_dea_against_reference(
        &p1,
        &p0,
        &DeaConfig {
            orientation: Orientation::Output,
            rts: ReturnsToScale::Crs,
            ..DeaConfig::default()
        },
    )
    .expect("cross");
    assert!(cross[0].is_some());
    assert!(cross[1].is_none());

    let panel_partial =
        PanelDeaDataset::new(vec!["t0".into(), "t1".into()], vec![p0.clone(), p1]).expect("pp");
    let malm = solve_malmquist(&panel_partial, &MalmquistConfig::default()).expect("partial malm");
    assert_eq!(malm.transitions[0].n_feasible, 1);
    assert_eq!(malm.transitions[0].n_infeasible, 1);
    assert!(malm.transitions[0].dmus[0].is_feasible);
    assert!(!malm.transitions[0].dmus[1].is_feasible);
    assert!(malm.transitions[0].dmus[1].tfp_change.is_none());
    assert_close(malm.overall_geom_mean_tfp, 1.2, 1e-11, "feasible DMU A TFP");

    // If ALL DMUs are infeasible in mixed-period, solve_malmquist returns clean Err(LpInfeasible).
    let p1_all_bad = DeaDataset::new(
        ids,
        in_names,
        out_names,
        vec![1.0, 2.0],
        vec![1.0, 3.0, 2.0, 5.0],
    )
    .expect("p1_bad");
    let panel_all_bad =
        PanelDeaDataset::new(vec!["t0".into(), "t1".into()], vec![p0, p1_all_bad]).expect("pbad");
    assert!(solve_malmquist(&panel_all_bad, &MalmquistConfig::default()).is_err());
}

#[test]
fn edge_extreme_scale_ratios_and_boundary_trunc_reg() {
    // 1. DEA spanning 10^7 magnitude across DMUs (Ruiz equilibration stress test).
    let ds_wide = DeaDataset::new(
        vec!["MICRO".into(), "SMALL".into(), "MEGA".into(), "GIGA".into()],
        vec!["deposits".into(), "equity".into()],
        vec!["loans".into(), "int_inc".into()],
        vec![
            1.0, 0.1, //
            100.0, 10.0, //
            1.0e5, 1.0e4, //
            1.0e7, 1.0e6,
        ],
        vec![
            0.8, 0.05, //
            90.0, 6.0, //
            1.0e5, 7.0e3, //
            8.0e6, 5.0e5,
        ],
    )
    .expect("wide");
    let res_wide = solve_dea(
        &ds_wide,
        &DeaConfig {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Crs,
            compute_slacks: true,
            ..DeaConfig::default()
        },
    )
    .expect("wide DEA");
    assert_close(res_wide.dmus[2].score, 1.0, 1e-11, "MEGA CRS == 1");
    assert_close(res_wide.dmus[0].score, 0.8, 1e-10, "MICRO CRS == 0.8");
    assert_close(res_wide.dmus[3].score, 0.8, 1e-10, "GIGA CRS == 0.8");

    // 2. Truncated normal MLE with non-standard large truncation point c = 50.0, small sigma = 0.02,
    //    and observations arbitrarily close to the boundary c + 1e-7.
    let mut rng = Xoshiro256PlusPlus::from_seed(332211);
    let m = 80usize;
    let c = 50.0_f64;
    let mut z_data = Vec::with_capacity(m * 2);
    let mut y = Vec::with_capacity(m);
    for i in 0..m {
        let z1 = rng.next_standard_normal();
        z_data.extend_from_slice(&[1.0, z1]);
        if i == 0 {
            y.push(c + 1e-7);
        } else {
            let mu = 50.03 + 0.015 * z1;
            y.push(rng.next_left_truncated_normal(mu, 0.02, c).expect("y"));
        }
    }
    let z = DenseMatrix::from_row_major(m, 2, z_data).expect("z");
    let fit = fit_left_truncated_normal_mle(
        &y,
        &z,
        &TruncRegConfig {
            truncation_point: c,
            ..TruncRegConfig::default()
        },
    )
    .expect("extreme trunc fit");
    assert!(fit.converged);
    assert!(fit.log_likelihood.is_finite());
    assert!(fit.sigma > 0.0 && fit.sigma < 0.1);
}

#[test]
fn edge_invalid_configs_and_boundary_probabilities() {
    let (ds, env) = build_synthetic_banking_dgp(12, 555);

    // Invalid BootstrapConfig values:
    assert!(simar_wilson_1998_bootstrap(
        &ds,
        &BootstrapConfig {
            replications: 1,
            ..BootstrapConfig::default()
        }
    )
    .is_err());
    for bad_alpha in [0.0, 1.0, -0.05, 1.05, f64::NAN] {
        assert!(simar_wilson_1998_bootstrap(
            &ds,
            &BootstrapConfig {
                replications: 10,
                alpha: bad_alpha,
                ..BootstrapConfig::default()
            }
        )
        .is_err());
    }
    assert!(select_bandwidth(&[0.5, 0.8], BandwidthMethod::Fixed(0.0)).is_err());
    assert!(select_bandwidth(&[0.5, 0.8], BandwidthMethod::Fixed(-0.1)).is_err());
    assert!(select_bandwidth(&[0.5], BandwidthMethod::Silverman).is_err());

    // Invalid SW02 null_rts (VRS cannot be null against VRS):
    assert!(simar_wilson_2002_rts_test(
        &ds,
        ReturnsToScale::Vrs,
        &BootstrapConfig {
            replications: 10,
            ..BootstrapConfig::default()
        }
    )
    .is_err());

    // Invalid SW07 Algorithm1 / Algorithm2 configs & dimension mismatch:
    let (ds_big, _) = build_synthetic_banking_dgp(15, 556);
    assert!(simar_wilson_2007_algorithm1(&ds_big, &env, &Algorithm1Config::default()).is_err());
    assert!(simar_wilson_2007_algorithm2(&ds_big, &env, &Algorithm2Config::default()).is_err());
    assert!(simar_wilson_2007_algorithm1(
        &ds,
        &env,
        &Algorithm1Config {
            replications: 1,
            ..Algorithm1Config::default()
        }
    )
    .is_err());
    assert!(simar_wilson_2007_algorithm2(
        &ds,
        &env,
        &Algorithm2Config {
            l1_replications: 1,
            l2_replications: 10,
            ..Algorithm2Config::default()
        }
    )
    .is_err());

    // Invalid SimplexConfig:
    assert!(SimplexSolver::with_config(SimplexConfig {
        feasibility_tol: 0.0,
        ..SimplexConfig::default()
    })
    .is_err());
    assert!(SimplexSolver::with_config(SimplexConfig {
        max_iterations: 0,
        ..SimplexConfig::default()
    })
    .is_err());

    // Invalid quantile & inverse CDF boundary probabilities:
    for p in [-0.1, 0.0, 1.0, 1.1, f64::NAN] {
        assert!(std_normal_inv_cdf(p).is_err());
        assert!(chi2_inv_cdf(p, 2.0).is_err());
        assert!(student_t_inv_cdf(p, 2.0).is_err());
        assert!(f_dist_inv_cdf(p, 2.0, 5.0).is_err());
    }
    assert!(quantile_type7(&mut [1.0, 2.0], -0.01).is_err());
    assert!(quantile_type7(&mut [1.0, 2.0], 1.01).is_err());
}

#[test]
fn edge_cluster_robust_and_csv_error_handling() {
    let (ds, env) = build_synthetic_banking_dgp(30, 8888);
    let dea = solve_dea(&ds, &DeaConfig::default()).expect("dea");
    let interior: Vec<usize> = (0..ds.n_dmus())
        .filter(|&i| dea.dmus[i].inefficiency_delta > 1.0 + 1e-9)
        .collect();
    let y_int: Vec<f64> = interior
        .iter()
        .map(|&i| dea.dmus[i].inefficiency_delta)
        .collect();
    let mut z_data = Vec::with_capacity(interior.len() * 3);
    for &i in &interior {
        z_data.extend_from_slice(env.matrix().row(i).expect("row"));
    }
    let z_int = DenseMatrix::from_row_major(interior.len(), 3, z_data).expect("z_int");
    let fit =
        fit_left_truncated_normal_mle(&y_int, &z_int, &TruncRegConfig::default()).expect("fit");

    // 1 single cluster must return InsufficientObservations error.
    let single_cluster = vec!["ONLY_ONE".to_string(); interior.len()];
    assert!(
        cluster_robust_trunc_reg_inference(&fit, &y_int, &z_int, &single_cluster, 1.0).is_err()
    );

    // Mismatched cluster length must return DimensionMismatch error.
    assert!(cluster_robust_trunc_reg_inference(
        &fit,
        &y_int,
        &z_int,
        &["A".to_string(), "B".to_string()],
        1.0
    )
    .is_err());

    // CSV error handling: empty, unterminated quote, jagged columns, bad float:
    assert!(parse_csv_str("").is_err());
    assert!(CsvStreamReader::from_str_slice("a,b\n\"unterminated,2\n")
        .expect("hdr")
        .next_record()
        .is_err());
    assert!(parse_csv_str("a,b\n1,2,3\n").is_err());

    let bad_path = std::env::temp_dir().join(format!("bankdea_bad_csv_{}.csv", std::process::id()));
    std::fs::write(&bad_path, "dmu_id,period,x1,y1\nB1,2024,not_a_float,1.0\n").expect("write");
    assert!(load_dea_dataset_from_csv(&bad_path, "dmu_id", &["x1"], &["y1"]).is_err());
    assert!(load_environmental_data_from_csv(&bad_path, &["x1"], true).is_err());
    assert!(load_panel_dataset_from_csv(&bad_path, "dmu_id", "period", &["x1"], &["y1"]).is_err());
    let _ = std::fs::remove_file(&bad_path);
}

#[test]
fn empirical_parity_or_real_fdic_dataset_end_to_end() {
    // Validates the full econometric pipeline on the workspace parity dataset (derived from real FDIC Call Reports).
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");
    let parity_csv = ws_root.join("benchmarks/data/parity.csv");
    assert!(
        parity_csv.exists(),
        "expected parity.csv at {}",
        parity_csv.display()
    );

    let table = read_csv(&parity_csv).expect("read parity.csv");
    assert!(table.rows().len() >= 200);

    let in_cols = ["total_deposits", "total_equity", "interest_expense"];
    let out_cols = ["total_loans_net", "other_earning_assets", "interest_income"];
    let cov_cols = [
        "log_total_assets",
        "tier1_leverage_ratio_pct",
        "loans_to_assets",
    ];

    let panel = load_panel_dataset_from_csv(&parity_csv, "dmu_id", "period", &in_cols, &out_cols)
        .expect("panel");
    assert_eq!(panel.n_periods(), 2);
    assert_eq!(panel.n_dmus(), 100);

    let ds0 = panel.period(0).expect("period 0");
    let ccr = solve_dea(
        ds0,
        &DeaConfig {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Crs,
            compute_slacks: true,
            ..DeaConfig::default()
        },
    )
    .expect("ccr");
    let bcc = solve_dea(
        ds0,
        &DeaConfig {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Vrs,
            compute_slacks: true,
            compute_rts_classification: true,
            ..DeaConfig::default()
        },
    )
    .expect("bcc");

    assert!(ccr.mean_score > 0.3 && ccr.mean_score < 1.0);
    assert!(bcc.mean_score >= ccr.mean_score - 1e-12);

    let malm = solve_malmquist(&panel, &MalmquistConfig::default()).expect("malmquist");
    assert_eq!(malm.transitions[0].n_feasible, 100);
    assert_close(
        malm.overall_geom_mean_tfp,
        malm.overall_geom_mean_ec * malm.overall_geom_mean_tc,
        1e-12,
        "parity TFP == EC * TC",
    );

    let sw98 = simar_wilson_1998_bootstrap(
        ds0,
        &BootstrapConfig {
            replications: 50,
            seed: 2026_0101,
            num_threads: 2,
            ..BootstrapConfig::default()
        },
    )
    .expect("sw98");
    assert!(sw98.mean_bias_corrected_score < sw98.mean_original_score);

    // Slice period-0 rows into a temporary CSV to verify load_environmental_data_from_csv directly.
    let mut p0_rows = vec![table.headers().join(",")];
    let p_col = table.column_index("period").expect("period col");
    let p0_label = panel.period_labels()[0].as_str();
    for r in table.rows() {
        if r[p_col] == p0_label {
            p0_rows.push(r.join(","));
        }
    }
    let tmp_p0 = std::env::temp_dir().join(format!("bankdea_parity_p0_{}.csv", std::process::id()));
    std::fs::write(&tmp_p0, p0_rows.join("\n")).expect("write tmp_p0");
    let env0 = load_environmental_data_from_csv(&tmp_p0, &cov_cols, true).expect("env0");
    let _ = std::fs::remove_file(&tmp_p0);

    let sw07 = simar_wilson_2007_algorithm2(
        ds0,
        &env0,
        &Algorithm2Config {
            l1_replications: 20,
            l2_replications: 50,
            seed: 2026_0101,
            num_threads: 2,
            ..Algorithm2Config::default()
        },
    )
    .expect("sw07");
    assert!(sw07.stage2_mle.converged);
}

// ============================================================================
// Category F: Stage 7 Adversarial PhD Reviewer 2 Regression Tests
// ============================================================================

#[test]
fn reviewer2_extreme_negative_tail_laplace_cf_and_large_df_distributions() {
    // 1. Laplace CF must have zero TINY pollution even at a = -1e30 (x = 1e30).
    for &x in &[10.0_f64, 1e4, 1e12, 1e20, 1e30] {
        let a = -x;
        let lam = inv_mills_ratio(a);
        let mr = mills_ratio(x);
        let omk = one_minus_inv_mills_neg_deriv(a);
        assert!(lam.is_finite() && mr.is_finite() && omk.is_finite());
        assert_close(mr * lam, 1.0, 1e-13, &format!("R(x)*lam(-x) at x={x:e}"));
        // Asymptotic expansion: 1 - kappa(-x) = 1/x^2 - 6/x^4 + ...
        if x >= 1e4 {
            assert_close(
                omk * x * x,
                1.0,
                1e-6,
                &format!("x^2*(1-kappa(-x)) at x={x:e}"),
            );
        }
    }

    // 2. chi2_inv_cdf must NOT overflow Gamma(a) for large df >= 350 and extreme left-tail p.
    let q_ext = chi2_inv_cdf(1e-12, 400.0).expect("chi2_inv large df extreme left tail");
    assert!(q_ext.is_finite() && q_ext > 0.0);
    assert_close(
        chi2_cdf(q_ext, 400.0).expect("back"),
        1e-12,
        1e-14,
        "chi2_inv(1e-12, 400)",
    );

    // 3. Large-df F and chi2 survival functions (Banker RTS on N=2500 -> df=5000,5000).
    let sf_f_mid = f_dist_sf(1.0, 5_000.0, 5_000.0).expect("F(1; 5000, 5000)");
    assert_close(sf_f_mid, 0.5, 1e-13, "symmetric F(1; 5000, 5000) == 0.5");
    let sf_chi_big = chi2_sf(10_000.0, 10_000.0).expect("chi2_sf(10000, 10000)");
    let cdf_chi_big = chi2_cdf(10_000.0, 10_000.0).expect("chi2_cdf(10000, 10000)");
    assert_close(sf_chi_big + cdf_chi_big, 1.0, 1e-13, "chi2 P+Q at df=10000");
    assert!(
        (sf_chi_big - 0.5).abs() < 0.01,
        "chi2(10000, 10000) ~ 0.5, got {sf_chi_big}"
    );
}

#[test]
fn reviewer2_trunc_reg_extreme_covariate_scaling_1e8_and_nested_lr_guard() {
    // 1. Scale covariate 1 by 1e8 and covariate 2 by 1e-5: QR-orthonormalized Newton & covariance
    //    must preserve exact log-likelihood, sigma, scaled betas, SEs, HC1 robust SEs, and LR stat.
    let mut rng = Xoshiro256PlusPlus::from_seed(2026_1229);
    let m = 100usize;
    let mut z_base_data = Vec::with_capacity(m * 3);
    let mut z_scaled_data = Vec::with_capacity(m * 3);
    let mut y = Vec::with_capacity(m);
    let s1 = 1e8_f64;
    let s2 = 1e-5_f64;
    for _ in 0..m {
        let z1 = rng.next_standard_normal();
        let z2 = rng.next_standard_normal();
        z_base_data.extend_from_slice(&[1.0, z1, z2]);
        z_scaled_data.extend_from_slice(&[1.0, z1 * s1, z2 * s2]);
        y.push(
            rng.next_left_truncated_normal(1.35 + 0.30 * z1 - 0.22 * z2, 0.22, 1.0)
                .expect("draw"),
        );
    }
    let z_base = DenseMatrix::from_row_major(m, 3, z_base_data).expect("zb");
    let z_scaled = DenseMatrix::from_row_major(m, 3, z_scaled_data).expect("zs");

    let f_base = fit_left_truncated_normal_mle(&y, &z_base, &TruncRegConfig::default()).expect("b");
    let f_scaled =
        fit_left_truncated_normal_mle(&y, &z_scaled, &TruncRegConfig::default()).expect("s");

    assert!(f_base.converged && f_scaled.converged);
    assert_close(
        f_base.log_likelihood,
        f_scaled.log_likelihood,
        1e-10,
        "1e8 LL inv",
    );
    assert_close(f_base.sigma, f_scaled.sigma, 1e-10, "1e8 sigma inv");
    assert_close(f_base.beta[0], f_scaled.beta[0], 1e-10, "1e8 beta0");
    assert_close(f_base.beta[1], f_scaled.beta[1] * s1, 1e-10, "1e8 beta1");
    assert_close(f_base.beta[2], f_scaled.beta[2] * s2, 1e-10, "1e8 beta2");
    assert_close(
        f_base.std_errors_beta[1],
        f_scaled.std_errors_beta[1] * s1,
        1e-9,
        "1e8 SE beta1",
    );
    assert_close(
        f_base.robust_std_errors_beta[1],
        f_scaled.robust_std_errors_beta[1] * s1,
        1e-9,
        "1e8 robust SE beta1",
    );
    assert_close(
        f_base.lr_statistic.expect("lr base"),
        f_scaled.lr_statistic.expect("lr scaled"),
        1e-9,
        "1e8 LR stat",
    );

    // 2. Design matrix WITHOUT intercept in col(Z) must return None for omnibus LR test.
    let mut z_no_int_data = Vec::with_capacity(m * 2);
    for i in 0..m {
        let r = z_base.row(i).expect("r");
        z_no_int_data.extend_from_slice(&[r[1], r[2]]);
    }
    let z_no_int = DenseMatrix::from_row_major(m, 2, z_no_int_data).expect("zni");
    let f_no_int =
        fit_left_truncated_normal_mle(&y, &z_no_int, &TruncRegConfig::default()).expect("fni");
    assert!(f_no_int.lr_statistic.is_none());
    assert!(f_no_int.lr_p_value.is_none());

    // 3. Full set of mutually exclusive dummies (no explicit column of 1s, but d0 + d1 == 1)
    //    DOES span 1_m, so omnibus LR test must be computed.
    let mut z_dum_data = Vec::with_capacity(m * 3);
    for i in 0..m {
        let d0 = if i % 2 == 0 { 1.0 } else { 0.0 };
        let d1 = 1.0 - d0;
        let r = z_base.row(i).expect("r");
        z_dum_data.extend_from_slice(&[d0, d1, r[1]]);
    }
    let z_dum = DenseMatrix::from_row_major(m, 3, z_dum_data).expect("zd");
    let f_dum = fit_left_truncated_normal_mle(&y, &z_dum, &TruncRegConfig::default()).expect("fd");
    assert!(f_dum.lr_statistic.is_some());
    assert!(f_dum.lr_p_value.is_some());
}

#[test]
fn reviewer2_nan_configs_and_numeric_panel_period_order() {
    let (ds, _) = build_synthetic_banking_dgp(10, 4242);

    // NaN tolerances must be rejected cleanly (not bypassed by IEEE-754 NaN <= 0.0 == false).
    assert!(SimplexSolver::with_config(SimplexConfig {
        feasibility_tol: f64::NAN,
        ..SimplexConfig::default()
    })
    .is_err());
    assert!(solve_dea(
        &ds,
        &DeaConfig {
            slack_tol: f64::NAN,
            ..DeaConfig::default()
        }
    )
    .is_err());
    let z_ok = DenseMatrix::from_row_major(4, 1, vec![1.0, 1.0, 1.0, 1.0]).expect("z");
    assert!(fit_left_truncated_normal_mle(
        &[1.1, 1.2, 1.3, 1.4],
        &z_ok,
        &TruncRegConfig {
            grad_tol: f64::NAN,
            ..TruncRegConfig::default()
        }
    )
    .is_err());

    // Numeric period labels 1, 2, 10 must sort numerically as ["1", "2", "10"], not ["1", "10", "2"].
    let tmp_panel =
        std::env::temp_dir().join(format!("bankdea_num_periods_{}.csv", std::process::id()));
    let csv = "dmu_id,period,x1,y1\n\
               B1,10,1.0,2.0\nB2,10,2.0,3.0\n\
               B1,2,1.0,1.5\nB2,2,2.0,2.5\n\
               B1,1,1.0,1.0\nB2,1,2.0,2.0\n";
    std::fs::write(&tmp_panel, csv).expect("write");
    let panel = load_panel_dataset_from_csv(&tmp_panel, "dmu_id", "period", &["x1"], &["y1"])
        .expect("panel");
    let _ = std::fs::remove_file(&tmp_panel);
    assert_eq!(panel.period_labels(), &["1", "2", "10"]);
}

#[test]
fn reviewer2_extreme_tail_hessian_zero_cancellation() {
    // At x = -a = 1e6 and 1e8, naive (x*omk - h1) and (x*h1 - x^2*omk) suffer catastrophic
    // cancellation (~60-72% error at x=1e8). Verify exact leading asymptotics using h1*h2*(h3-h1):
    // For single obs at y = c = 1.0 (d = 0), z = [1.0], sigma = 1.0, beta = [1 - x]:
    //   H_{beta,sigma} = +t_cf / sigma^2  ~ 4 / x^3
    //   H_{sigma,sigma} = (1 + x*h1 + x*t_cf) / sigma^2 ~ 2 + 2/x^2
    // Wait: in (beta, sigma) coordinates at d = 0, sigma = 1:
    //   H_{beta,eta} = +t_cf, g_eta = -1 - x*h1, H_{eta,eta} = +x*t_cf
    //   => H_{beta,sigma} = H_{beta,eta} / sigma = +t_cf ~ 4 / x^3
    //   => H_{sigma,sigma} = (H_{eta,eta} - g_eta) / sigma^2 = 1 + x*h1 + x*t_cf
    for &x in &[1e4_f64, 1e6_f64, 1e8_f64] {
        let z = DenseMatrix::from_row_major(1, 1, vec![1.0]).expect("z");
        let y = [1.0];
        let beta = [1.0 - x];
        let sigma = 1.0;
        let (ll, grad, hess) =
            truncated_normal_loglik_grad_hess(&y, &z, 1.0, &beta, sigma).expect("eval");
        assert!(ll.is_finite());
        assert!(grad.iter().all(|v| v.is_finite()));

        // Exact asymptotic: H_{beta,sigma} = +4/x^3 * (1 + O(1/x^2))
        let h_bs = hess.get(0, 1).expect("h_bs");
        let expected_h_bs = 4.0 / (x * x * x);
        let rel_bs = (h_bs - expected_h_bs).abs() / expected_h_bs;
        assert!(
            rel_bs < 20.0 / (x * x) + 1e-12,
            "H_bs cancellation at x={x:e}: got {h_bs:.15e}, expected ~{expected_h_bs:.15e} (rel={rel_bs:.3e})"
        );

        // Exact asymptotic: H_{sigma,sigma} = (1 + x*h1 + x*t_cf) / sigma^2 = 2 + 2/x^2 + O(1/x^4)
        let h_ss = hess.get(1, 1).expect("h_ss");
        let expected_h_ss = 2.0 + 2.0 / (x * x);
        assert_close(h_ss, expected_h_ss, 20.0 / (x * x * x * x) + 1e-14, "H_ss");
    }

    // Verify finite-difference exactness of H_{beta,sigma} and H_{sigma,sigma} at x = 1e4 with d > 0.
    let z = DenseMatrix::from_row_major(1, 1, vec![1.0]).expect("z");
    let y = [1.25];
    let beta = [1.0 - 1e4];
    let sigma = 1.0;
    let (_, _, hess) = truncated_normal_loglik_grad_hess(&y, &z, 1.0, &beta, sigma).expect("eval");
    let eps = 1e-5;
    let (_, g_p, _) =
        truncated_normal_loglik_grad_hess(&y, &z, 1.0, &beta, sigma + eps).expect("gp");
    let (_, g_m, _) =
        truncated_normal_loglik_grad_hess(&y, &z, 1.0, &beta, sigma - eps).expect("gm");
    let fd_h_ss = (g_p[1] - g_m[1]) / (2.0 * eps);
    assert!(
        (hess.get(1, 1).expect("hss") - fd_h_ss).abs() / fd_h_ss.abs() < 1e-8,
        "FD H_ss mismatch at x=1e4: analytic={}, fd={fd_h_ss}",
        hess.get(1, 1).expect("hss")
    );
}

#[test]
fn reviewer2_qr_column_scale_invariance_and_extreme_t_quantile() {
    // 1. Heterogeneous column scales spanning 16 orders of magnitude (1e12 vs 1e-4) must NOT
    //    be falsely rejected as rank-deficient by QrFactorization.
    let m = 25usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(98765);
    let mut z_base_data = Vec::with_capacity(m * 3);
    let mut z_scaled_data = Vec::with_capacity(m * 3);
    let mut y = Vec::with_capacity(m);
    for _ in 0..m {
        let x1 = rng.next_standard_normal();
        let x2 = rng.next_standard_normal();
        z_base_data.extend_from_slice(&[1.0, x1, x2]);
        z_scaled_data.extend_from_slice(&[1.0, x1 * 1e12, x2 * 1e-4]);
        let mu = 1.4 + 0.25 * x1 - 0.15 * x2;
        y.push(rng.next_left_truncated_normal(mu, 0.2, 1.0).expect("y"));
    }
    let z_base = DenseMatrix::from_row_major(m, 3, z_base_data).expect("zb");
    let z_scaled = DenseMatrix::from_row_major(m, 3, z_scaled_data).expect("zs");

    let fit_base =
        fit_left_truncated_normal_mle(&y, &z_base, &TruncRegConfig::default()).expect("fit_base");
    let fit_scaled = fit_left_truncated_normal_mle(&y, &z_scaled, &TruncRegConfig::default())
        .expect("fit_scaled");
    assert!(fit_scaled.converged);
    assert_close(
        fit_scaled.log_likelihood,
        fit_base.log_likelihood,
        1e-10,
        "LL scale invariance",
    );
    assert_close(fit_scaled.beta[0], fit_base.beta[0], 1e-10, "beta0");
    assert_close(fit_scaled.beta[1] * 1e12, fit_base.beta[1], 1e-10, "beta1");
    assert_close(fit_scaled.beta[2] * 1e-4, fit_base.beta[2], 1e-10, "beta2");
    assert_close(fit_scaled.sigma, fit_base.sigma, 1e-10, "sigma");

    // 2. Extreme left-tail Student-t quantile (p = 1e-17 where 1.0 - p rounds to 1.0) must succeed.
    let t_extreme = student_t_inv_cdf(1e-17, 10.0).expect("extreme left tail t_inv");
    assert!(t_extreme.is_finite() && t_extreme < -50.0);
    let pv_back = 0.5 * student_t_two_sided_pvalue(t_extreme, 10.0).expect("pv");
    assert!((pv_back - 1e-17).abs() / 1e-17 < 1e-8);

    // 3. cluster_robust_trunc_reg_inference rejects observations below truncation_point.
    let clusters: Vec<String> = (0..m).map(|i| format!("G{}", i % 5)).collect();
    let mut y_bad = y.clone();
    y_bad[0] = 0.5;
    assert!(
        cluster_robust_trunc_reg_inference(&fit_base, &y_bad, &z_base, &clusters, 1.0).is_err()
    );
}
