use std::collections::HashMap;
use std::path::Path;

use bankdea_core::bootstrap::{
    select_bandwidth, simar_wilson_1998_bootstrap, simar_wilson_2002_rts_test, BandwidthMethod,
    BootstrapConfig,
};
use bankdea_core::data::{DeaDataset, EnvironmentalData, PanelDeaDataset};
use bankdea_core::dea::{
    permutation_test_group_efficiency, solve_dea, solve_scale_efficiency, test_rts_banker,
    DeaConfig, Orientation, ReturnsToScale, RtsClassification,
};
use bankdea_core::io::{
    load_dea_dataset_from_csv, load_environmental_data_from_csv, load_panel_dataset_from_csv,
    parse_csv_str, read_csv, to_json_compact, to_json_pretty, write_csv, CsvStreamReader, CsvTable,
    JsonValue,
};
use bankdea_core::linalg::{
    chi2_cdf, chi2_inv_cdf, chi2_sf, dot_kahan, erfc_accurate, f_dist_cdf, f_dist_inv_cdf,
    f_dist_sf, geometric_mean, inv_mills_neg_deriv, inv_mills_ratio, jacobi_eigen_symmetric,
    kahan_sum, ln_beta, ln_gamma, log_sum_exp, mills_ratio, one_minus_inv_mills_neg_deriv,
    quantile_type7, regularized_incomplete_beta, regularized_lower_gamma, regularized_upper_gamma,
    std_normal_cdf, std_normal_inv_cdf, std_normal_log_cdf, std_normal_pdf, student_t_cdf,
    student_t_inv_cdf, student_t_two_sided_pvalue, CholeskyFactorization, DenseMatrix,
    LuFactorization, QrFactorization, WelfordAccumulator,
};
use bankdea_core::malmquist::{solve_malmquist, MalmquistConfig};
use bankdea_core::rng::{Xoshiro256PlusPlus, Xoshiro256StarStar};
use bankdea_core::simplex::{
    ConstraintSense, LpProblem, LpSense, LpStatus, SimplexConfig, SimplexSolver,
};
use bankdea_core::trunc_reg::{
    cluster_robust_trunc_reg_inference, fit_left_truncated_normal_mle,
    simar_wilson_2007_algorithm1, simar_wilson_2007_algorithm2, Algorithm1Config, Algorithm2Config,
    TruncRegConfig,
};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tol,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={:.3e} > tol={tol:.3e}",
        (actual - expected).abs()
    );
}

#[test]
fn test_linalg_lu_cholesky_and_matrix_ops() {
    // 3x3 non-symmetric invertible matrix.
    let a =
        DenseMatrix::from_row_major(3, 3, vec![2.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 2.0])
            .expect("valid matrix");
    let b = vec![1.0, 0.0, 1.0];

    let lu = LuFactorization::factorize(&a).expect("LU factorize");
    assert_close(lu.determinant(), 4.0, 1e-13, "det");
    let x = lu.solve(&b).expect("LU solve");
    // Exact solution: [1, 1, 1]
    for (i, &xi) in x.iter().enumerate() {
        assert_close(xi, 1.0, 1e-13, &format!("x[{i}]"));
    }

    // Non-symmetric transpose solve test:
    let m =
        DenseMatrix::from_row_major(3, 3, vec![3.0, 2.0, -1.0, 2.0, -2.0, 4.0, -1.0, 0.5, -1.0])
            .expect("m");
    let rhs = vec![1.0, -2.0, 0.0];
    let lu_m = LuFactorization::factorize(&m).expect("lu_m");
    let x_m = lu_m.solve(&rhs).expect("solve");
    let ax = m.mat_vec(&x_m).expect("mat_vec");
    for i in 0..3 {
        assert_close(ax[i], rhs[i], 1e-13, "Ax == b");
    }
    let y_m = lu_m.solve_transpose(&rhs).expect("solve_transpose");
    let mty = m.xt_y(&y_m).expect("xt_y");
    for i in 0..3 {
        assert_close(mty[i], rhs[i], 1e-13, "A^T y == b");
    }

    let inv_m = lu_m.inverse().expect("inverse");
    let prod = m.mat_mul(&inv_m).expect("mat_mul");
    for i in 0..3 {
        for j in 0..3 {
            let target = if i == j { 1.0 } else { 0.0 };
            assert_close(prod.get(i, j).expect("get"), target, 1e-13, "M * M^-1 == I");
        }
    }

    // Cholesky on SPD matrix a.
    let chol = CholeskyFactorization::factorize(&a).expect("Cholesky");
    let xc = chol.solve(&b).expect("Cholesky solve");
    for &val in xc.iter().take(3) {
        assert_close(val, 1.0, 1e-13, "Cholesky x");
    }
    let inv_a = chol.inverse().expect("Cholesky inv");
    let a_inv_a = a.mat_mul(&inv_a).expect("a * a^-1");
    for i in 0..3 {
        for j in 0..3 {
            let target = if i == j { 1.0 } else { 0.0 };
            assert_close(a_inv_a.get(i, j).expect("get"), target, 1e-13, "A A^-1");
        }
    }

    // Gram matrix symmetry check.
    let g = m.xt_x().expect("xt_x");
    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(g.get(i, j).expect("g"), g.get(j, i).expect("g sym"));
        }
    }
}

#[test]
fn test_special_functions_and_extreme_tails() {
    // erfc & Phi precision checks.
    assert_close(erfc_accurate(0.0), 1.0, 1e-15, "erfc(0)");
    assert_close(
        erfc_accurate(1.0),
        0.157_299_207_050_285_13,
        1e-14,
        "erfc(1)",
    );
    assert_close(
        erfc_accurate(3.0),
        2.209_049_699_858_544e-5,
        1e-16,
        "erfc(3)",
    );
    assert_close(
        erfc_accurate(5.0),
        1.537_459_794_428_035e-12,
        1e-24,
        "erfc(5)",
    );
    assert_close(std_normal_cdf(0.0), 0.5, 1e-15, "Phi(0)");
    assert_close(
        std_normal_cdf(1.959_963_984_540_054),
        0.975,
        1e-14,
        "Phi(1.96)",
    );

    // Inverse CDF roundtrip across extreme & central probabilities.
    for &p in &[
        1e-12,
        1e-6,
        0.001,
        0.025,
        0.25,
        0.5,
        0.75,
        0.975,
        0.999,
        1.0 - 1e-12,
    ] {
        let z = std_normal_inv_cdf(p).expect("inv_cdf");
        let p_back = std_normal_cdf(z);
        assert_close(p_back, p, 1e-13, &format!("Phi(Phi^-1({p}))"));
    }

    // Continuity of log_cdf, inv_mills_ratio, and 1 - kappa across the -5.0 boundary.
    let left_log = std_normal_log_cdf(-5.000_001);
    let right_log = std_normal_log_cdf(-4.999_999);
    assert_close(left_log, right_log, 2e-5, "log_cdf continuity at -5");

    let left_lam = inv_mills_ratio(-5.000_001);
    let right_lam = inv_mills_ratio(-4.999_999);
    assert_close(left_lam, right_lam, 2e-5, "inv_mills continuity at -5");

    // Extreme negative tails: must remain finite, positive, and free of NaN/underflow.
    for &a in &[-10.0, -50.0, -500.0, -5000.0] {
        let lcdf = std_normal_log_cdf(a);
        let lam = inv_mills_ratio(a);
        let kap = inv_mills_neg_deriv(a);
        let omk = one_minus_inv_mills_neg_deriv(a);
        let mr = mills_ratio(-a);
        assert!(lcdf.is_finite() && lcdf < 0.0, "lcdf finite at {a}");
        assert!(lam.is_finite() && lam > -a, "lambda(-x) > x at {a}");
        assert!(kap > 0.0 && kap <= 1.0, "kappa in (0, 1] at {a}");
        assert!(omk > 0.0 && omk < 1.0, "1 - kappa strictly positive at {a}");
        assert_close(mr * lam, 1.0, 1e-13, "R(x) * lambda(-x) == 1");
        // Asymptotic check: 1 - kappa(-x) ~ 1/x^2
        let x = -a;
        let rel = (omk * x * x - 1.0).abs();
        assert!(rel < 10.0 / (x * x) + 1e-3, "asymptotic 1-kappa at {a}");
    }

    // Verify std_normal_pdf(0) = 1 / sqrt(2 pi).
    assert_close(
        std_normal_pdf(0.0),
        1.0 / (2.0 * std::f64::consts::PI).sqrt(),
        1e-14,
        "phi(0)",
    );

    // Quantile Type 7 (exact match with R quantile(c(1,2,3,4,5), c(0.25, 0.5, 0.75), type=7)).
    let mut vals = vec![5.0, 1.0, 4.0, 2.0, 3.0];
    assert_close(
        quantile_type7(&mut vals, 0.25).expect("q25"),
        2.0,
        1e-15,
        "q25",
    );
    assert_close(
        quantile_type7(&mut vals, 0.50).expect("q50"),
        3.0,
        1e-15,
        "q50",
    );
    assert_close(
        quantile_type7(&mut vals, 0.75).expect("q75"),
        4.0,
        1e-15,
        "q75",
    );

    // Compensated sums & Welford.
    assert_close(kahan_sum(&[1e16, 1.0, -1e16, 1.0]), 2.0, 1e-12, "kahan");
    assert_close(
        dot_kahan(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).expect("dot"),
        32.0,
        1e-14,
        "dot",
    );
    assert_close(
        log_sum_exp(&[1000.0, 1000.0]).expect("lse"),
        1000.0 + 2.0_f64.ln(),
        1e-12,
        "lse",
    );
    assert_close(
        geometric_mean(&[1.0, 4.0, 16.0]).expect("gm"),
        4.0,
        1e-14,
        "gm",
    );

    let mut w = WelfordAccumulator::new();
    for &x in &[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] {
        w.push(x);
    }
    assert_close(w.mean().expect("mean"), 5.0, 1e-15, "welford mean");
    assert_close(
        w.population_variance().expect("pvar"),
        4.0,
        1e-15,
        "welford pop var",
    );
    assert_close(
        w.sample_variance().expect("svar"),
        32.0 / 7.0,
        1e-14,
        "welford sample var",
    );
}

#[test]
fn test_rng_left_truncated_normal_and_distributions() {
    let mut rng = Xoshiro256PlusPlus::from_seed(42);

    // Check left-truncated standard normal across negative, zero, and extreme positive cutoffs.
    for &t in &[-1.5, 0.0, 1.5, 4.0, 10.0] {
        let mut acc = WelfordAccumulator::new();
        let n_draws = 25_000;
        for _ in 0..n_draws {
            let z = rng.next_left_truncated_std_normal(t).expect("trunc draw");
            assert!(z >= t, "draw {z} < lower_bound {t}");
            acc.push(z);
        }
        // Theoretical E[Z | Z >= t] = lambda(-t), Var[Z | Z >= t] = 1 - kappa(-t).
        let theo_mean = inv_mills_ratio(-t);
        let theo_var = one_minus_inv_mills_neg_deriv(-t);
        let se_mean = (theo_var / (n_draws as f64)).sqrt();
        assert!(
            (acc.mean().expect("mean") - theo_mean).abs() < 5.0 * se_mean,
            "trunc normal mean mismatch at t={t}: sample={}, theo={theo_mean}",
            acc.mean().expect("mean")
        );
    }

    // Check Gamma(3, 2) mean = 6, var = 12.
    let mut g_acc = WelfordAccumulator::new();
    for _ in 0..20_000 {
        g_acc.push(rng.next_gamma(3.0, 2.0).expect("gamma"));
    }
    assert!((g_acc.mean().expect("gmean") - 6.0).abs() < 0.15);

    // Check Beta(2, 5) mean = 2/7.
    let mut b_acc = WelfordAccumulator::new();
    for _ in 0..20_000 {
        let v = rng.next_beta(2.0, 5.0).expect("beta");
        assert!(v > 0.0 && v < 1.0);
        b_acc.push(v);
    }
    assert!((b_acc.mean().expect("bmean") - 2.0 / 7.0).abs() < 0.01);

    // Check Dirichlet sums to 1.
    let d = rng.next_dirichlet(&[1.0, 2.0, 3.0]).expect("dirichlet");
    assert_close(kahan_sum(&d), 1.0, 1e-14, "dirichlet sum");
}

#[test]
fn test_simplex_standard_degeneracy_infeasible_unbounded_and_large_p() {
    let solver = SimplexSolver::new();

    // 1. Standard maximization LP: max 3x1 + 5x2 s.t. x1 <= 4, 2x2 <= 12, 3x1 + 2x2 <= 18.
    // Optimal: x1 = 2, x2 = 6, obj = 36.
    let mut lp = LpProblem::new(LpSense::Maximize, vec![3.0, 5.0]).expect("lp");
    lp.add_constraint(vec![1.0, 0.0], ConstraintSense::LessOrEqual, 4.0)
        .expect("c1");
    lp.add_constraint(vec![0.0, 2.0], ConstraintSense::LessOrEqual, 12.0)
        .expect("c2");
    lp.add_constraint(vec![3.0, 2.0], ConstraintSense::LessOrEqual, 18.0)
        .expect("c3");
    let sol = solver.solve(&lp).expect("solve");
    assert_eq!(sol.status, LpStatus::Optimal);
    assert_close(sol.objective_value, 36.0, 1e-11, "obj");
    assert_close(sol.primal[0], 2.0, 1e-11, "x1");
    assert_close(sol.primal[1], 6.0, 1e-11, "x2");
    assert!(sol.duality_gap < 1e-11);

    // 2. Beale's classic cycling LP (tests Bland's anti-cycling safeguard).
    // min -0.75 x1 + 20 x2 - 0.5 x3 + 6 x4
    // s.t. 0.25 x1 - 8 x2 - x3 + 9 x4 <= 0
    //      0.5  x1 - 12 x2 - 0.5 x3 + 3 x4 <= 0
    //      x3 <= 1
    // Optimal: x1 = 1, x2 = 0, x3 = 1, x4 = 0, obj = -1.25.
    let mut beale = LpProblem::new(LpSense::Minimize, vec![-0.75, 20.0, -0.5, 6.0]).expect("beale");
    beale
        .add_constraint(
            vec![0.25, -8.0, -1.0, 9.0],
            ConstraintSense::LessOrEqual,
            0.0,
        )
        .expect("b1");
    beale
        .add_constraint(
            vec![0.5, -12.0, -0.5, 3.0],
            ConstraintSense::LessOrEqual,
            0.0,
        )
        .expect("b2");
    beale
        .add_constraint(vec![0.0, 0.0, 1.0, 0.0], ConstraintSense::LessOrEqual, 1.0)
        .expect("b3");
    let bsol = solver.solve(&beale).expect("beale solve");
    assert_eq!(bsol.status, LpStatus::Optimal);
    assert_close(bsol.objective_value, -1.25, 1e-10, "beale obj");

    // 3. Infeasible LP: x1 + x2 <= 1 and x1 + x2 >= 2.
    let mut inf = LpProblem::new(LpSense::Minimize, vec![1.0, 1.0]).expect("inf");
    inf.add_constraint(vec![1.0, 1.0], ConstraintSense::LessOrEqual, 1.0)
        .expect("i1");
    inf.add_constraint(vec![1.0, 1.0], ConstraintSense::GreaterOrEqual, 2.0)
        .expect("i2");
    let isol = solver.solve(&inf).expect("inf solve");
    assert_eq!(isol.status, LpStatus::Infeasible);

    // 4. Unbounded LP: max x1 + x2 s.t. x1 - x2 <= 1.
    let mut unb = LpProblem::new(LpSense::Maximize, vec![1.0, 1.0]).expect("unb");
    unb.add_constraint(vec![1.0, -1.0], ConstraintSense::LessOrEqual, 1.0)
        .expect("u1");
    let usol = solver.solve(&unb).expect("unb solve");
    assert_eq!(usol.status, LpStatus::Unbounded);

    // 5. Large constraint count p = 40 (> 32) exercising PFI eta-updates.
    let n_vars = 40usize;
    let obj = vec![1.0; n_vars];
    let mut big = LpProblem::new(LpSense::Maximize, obj).expect("big");
    for i in 0..n_vars {
        let mut row = vec![0.0; n_vars];
        row[i] = 1.0;
        if i + 1 < n_vars {
            row[i + 1] = 0.5;
        }
        big.add_constraint(row, ConstraintSense::LessOrEqual, 1.5)
            .expect("row");
    }
    let big_sol = solver.solve(&big).expect("big solve");
    assert_eq!(big_sol.status, LpStatus::Optimal);
    assert!(big_sol.primal_residual < 1e-10);
    assert!(big_sol.duality_gap < 1e-10);
}

#[test]
fn test_dea_textbook_ccr_bcc_slacks_duality_and_rts() {
    // Classic 5-DMU single-output, two-input DEA problem with known exact analytic solution:
    // DMU A: x=(2, 5), y=1  (CRS eff = 1, VRS eff = 1, CRS)
    // DMU B: x=(3, 2), y=1  (CRS eff = 1, VRS eff = 1, CRS)
    // DMU C: x=(6, 1), y=1  (CRS eff = 1, VRS eff = 1, CRS)
    // DMU D: x=(6, 4), y=1  (projects onto B: x_B=(3,2) => theta = 0.5, zero slack)
    // DMU E: x=(2, 8), y=1  (weakly efficient on vertical segment above A: theta=1, s_2^- = 3!)
    let ds = DeaDataset::new(
        vec!["A".into(), "B".into(), "C".into(), "D".into(), "E".into()],
        vec!["x1".into(), "x2".into()],
        vec!["y".into()],
        vec![2.0, 5.0, 3.0, 2.0, 6.0, 1.0, 6.0, 4.0, 2.0, 8.0],
        vec![1.0, 1.0, 1.0, 1.0, 1.0],
    )
    .expect("dataset");

    // Input-oriented CCR (CRS) with Stage 2 slacks.
    let cfg_crs = DeaConfig {
        orientation: Orientation::Input,
        rts: ReturnsToScale::Crs,
        compute_slacks: true,
        compute_rts_classification: true,
        ..DeaConfig::default()
    };
    let res_crs = solve_dea(&ds, &cfg_crs).expect("solve CRS");

    assert_close(res_crs.dmus[0].score, 1.0, 1e-12, "A score");
    assert_close(res_crs.dmus[1].score, 1.0, 1e-12, "B score");
    assert_close(res_crs.dmus[2].score, 1.0, 1e-12, "C score");
    assert_close(res_crs.dmus[3].score, 0.5, 1e-12, "D score");
    assert_close(res_crs.dmus[4].score, 1.0, 1e-12, "E score");

    // DMU E must be weakly efficient (score=1) but NOT strongly efficient (input 2 slack = 3.0).
    assert!(res_crs.dmus[4].is_weakly_efficient);
    assert!(!res_crs.dmus[4].is_strongly_efficient);
    assert_close(res_crs.dmus[4].input_slacks[0], 0.0, 1e-10, "E s1-");
    assert_close(res_crs.dmus[4].input_slacks[1], 3.0, 1e-10, "E s2-");
    assert_eq!(res_crs.n_weakly_efficient, 4);
    assert_eq!(res_crs.n_strongly_efficient, 3);

    // Exact CRS reciprocal identity: theta_CRS == 1 / phi_CRS.
    let cfg_out_crs = DeaConfig {
        orientation: Orientation::Output,
        rts: ReturnsToScale::Crs,
        compute_slacks: true,
        ..DeaConfig::default()
    };
    let res_out_crs = solve_dea(&ds, &cfg_out_crs).expect("solve Output CRS");
    for i in 0..ds.n_dmus() {
        assert_close(
            res_crs.dmus[i].score,
            1.0 / res_out_crs.dmus[i].score,
            1e-11,
            &format!("CRS reciprocal DMU {i}"),
        );
        // Verify Stage 1 strong duality:
        // Input: u^T y_i - u_0 == theta_i and v^T x_i == 1.
        let x_i = ds.dmu_inputs(i).expect("x");
        let y_i = ds.dmu_outputs(i).expect("y");
        let vx = dot_kahan(&res_crs.dmus[i].input_multipliers, x_i).expect("vx");
        let uy = dot_kahan(&res_crs.dmus[i].output_multipliers, y_i).expect("uy");
        assert_close(vx, 1.0, 1e-9, "input dual norm");
        assert_close(
            uy - res_crs.dmus[i].rts_intercept,
            res_crs.dmus[i].score,
            1e-9,
            "input strong duality",
        );

        // Output: v^T x_i + w_0 == phi_i and u^T y_i == 1.
        let vx_o = dot_kahan(&res_out_crs.dmus[i].input_multipliers, x_i).expect("vx_o");
        let uy_o = dot_kahan(&res_out_crs.dmus[i].output_multipliers, y_i).expect("uy_o");
        assert_close(uy_o, 1.0, 1e-9, "output dual norm");
        assert_close(
            vx_o + res_out_crs.dmus[i].rts_intercept,
            res_out_crs.dmus[i].score,
            1e-9,
            "output strong duality",
        );
    }

    // RTS classification test (1 input, 1 output S-curve):
    // DMU0: x=1, y=0.5  -> IRS (small, y/x = 0.5 < MPSS 1.0)
    // DMU1: x=2, y=2.0  -> CRS / MPSS (y/x = 1.0)
    // DMU2: x=5, y=3.5  -> DRS (large, y/x = 0.7 < MPSS 1.0)
    let rts_ds = DeaDataset::new(
        vec!["Small".into(), "MPSS".into(), "Large".into()],
        vec!["x".into()],
        vec!["y".into()],
        vec![1.0, 2.0, 5.0],
        vec![0.5, 2.0, 3.5],
    )
    .expect("rts_ds");

    let se_in =
        solve_scale_efficiency(&rts_ds, Orientation::Input, &DeaConfig::default()).expect("se_in");
    assert_eq!(se_in[0].rts, RtsClassification::Increasing);
    assert_eq!(se_in[1].rts, RtsClassification::Constant);
    assert_eq!(se_in[2].rts, RtsClassification::Decreasing);
    assert_close(se_in[0].scale_efficiency, 0.5, 1e-11, "Small SE");
    assert_close(se_in[1].scale_efficiency, 1.0, 1e-11, "MPSS SE");
    assert_close(se_in[2].scale_efficiency, 0.7, 1e-11, "Large SE");

    let se_out = solve_scale_efficiency(&rts_ds, Orientation::Output, &DeaConfig::default())
        .expect("se_out");
    assert_eq!(se_out[0].rts, RtsClassification::Increasing);
    assert_eq!(se_out[1].rts, RtsClassification::Constant);
    assert_eq!(se_out[2].rts, RtsClassification::Decreasing);
}

#[test]
fn test_malmquist_exact_technical_change_and_decompositions() {
    // Period 1 dataset (4 DMUs, 2 inputs, 2 outputs).
    let ids: Vec<String> = (1..=4).map(|i| format!("B{i}")).collect();
    let in_names = vec!["deposits".into(), "equity".into()];
    let out_names = vec!["loans".into(), "securities".into()];
    let x1 = vec![10.0, 2.0, 12.0, 5.0, 20.0, 4.0, 15.0, 6.0];
    let y1 = vec![8.0, 3.0, 9.0, 6.0, 12.0, 5.0, 10.0, 4.0];

    // Period 2: uniform Hicks-neutral technical progress of +15% on all outputs!
    let growth = 1.15_f64;
    let y2: Vec<f64> = y1.iter().map(|&v| v * growth).collect();

    let ds1 = DeaDataset::new(
        ids.clone(),
        in_names.clone(),
        out_names.clone(),
        x1.clone(),
        y1,
    )
    .expect("ds1");
    let ds2 = DeaDataset::new(ids, in_names, out_names, x1, y2).expect("ds2");
    let panel =
        PanelDeaDataset::new(vec!["2024".into(), "2025".into()], vec![ds1, ds2]).expect("panel");

    let res_out = solve_malmquist(
        &panel,
        &MalmquistConfig {
            orientation: Orientation::Output,
            decompose_vrs: true,
            ..MalmquistConfig::default()
        },
    )
    .expect("malm out");
    let res_in = solve_malmquist(
        &panel,
        &MalmquistConfig {
            orientation: Orientation::Input,
            decompose_vrs: true,
            ..MalmquistConfig::default()
        },
    )
    .expect("malm in");

    let tr_o = &res_out.transitions[0];
    let tr_i = &res_in.transitions[0];
    assert_eq!(tr_o.n_feasible, 4);
    assert_eq!(tr_o.n_infeasible, 0);

    for i in 0..4 {
        let do_i = &tr_o.dmus[i];
        let di_i = &tr_i.dmus[i];
        assert_close(do_i.efficiency_change.expect("ec"), 1.0, 1e-11, "EC==1");
        assert_close(
            do_i.technical_change.expect("tc"),
            growth,
            1e-11,
            "TC==1.15",
        );
        assert_close(do_i.tfp_change.expect("tfp"), growth, 1e-11, "TFP==1.15");
        // CRS Malmquist orientation invariance:
        assert_close(
            do_i.tfp_change.expect("o"),
            di_i.tfp_change.expect("i"),
            1e-11,
            "TFP orientation invariance",
        );
        // Three-way VRS identity: TFP == PEC * SEC * TC.
        let prod = do_i.pure_efficiency_change.expect("pec")
            * do_i.scale_efficiency_change.expect("sec")
            * do_i.technical_change.expect("tc");
        assert_close(
            prod,
            do_i.tfp_change.expect("tfp"),
            1e-12,
            "PEC*SEC*TC==TFP",
        );
    }

    assert_close(
        tr_o.geom_mean_tfp,
        tr_o.geom_mean_ec * tr_o.geom_mean_tc,
        1e-13,
        "panel geom mean identity",
    );
}

fn build_synthetic_banking_dataset(n: usize, seed: u64) -> (DeaDataset, EnvironmentalData) {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut ids = Vec::with_capacity(n);
    let mut inputs = Vec::with_capacity(n * 3);
    let mut outputs = Vec::with_capacity(n * 3);
    let mut z_data = Vec::with_capacity(n * 2);

    // True DGP: inefficiency delta_i = 1.1 + 0.25 * z1 - 0.15 * z2 + eps_i >= 1.
    for i in 0..n {
        ids.push(format!("BANK_{:04}", i + 1));
        let z1 = rng.next_standard_normal();
        let z2 = rng.next_standard_normal();
        z_data.push(z1);
        z_data.push(z2);

        let mu_delta = 1.25 + 0.20 * z1 - 0.15 * z2;
        let delta = rng
            .next_left_truncated_normal(mu_delta, 0.20, 1.0)
            .expect("delta");

        // Scale spanning 3 orders of magnitude like real banks.
        let scale = (3.0 * rng.next_f64_unit() + 1.0).exp();
        let x1 = scale * (1.0 + 0.5 * rng.next_f64_unit());
        let x2 = 0.12 * scale * (1.0 + 0.4 * rng.next_f64_unit());
        let x3 = 0.04 * scale * (1.0 + 0.4 * rng.next_f64_unit());

        // Frontier outputs scaled down by true inefficiency 1 / delta.
        let eff = 1.0 / delta;
        let y1 = eff * (0.7 * x1 + 1.5 * x2) * (0.9 + 0.2 * rng.next_f64_unit());
        let y2 = eff * (0.3 * x1 + 0.8 * x2) * (0.9 + 0.2 * rng.next_f64_unit());
        let y3 = eff * (1.8 * x3 + 0.03 * x1) * (0.9 + 0.2 * rng.next_f64_unit());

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

#[test]
fn test_simar_wilson_1998_bootstrap_and_thread_invariance() {
    let (ds, _) = build_synthetic_banking_dataset(30, 777);

    // Test all bandwidth selectors on real DEA scores.
    let dea = solve_dea(
        &ds,
        &DeaConfig {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Vrs,
            compute_slacks: false,
            ..DeaConfig::default()
        },
    )
    .expect("dea");
    let scores: Vec<f64> = dea.dmus.iter().map(|d| d.score).collect();
    for method in [
        BandwidthMethod::Silverman,
        BandwidthMethod::SilvermanReflected,
        BandwidthMethod::NormalReference,
        BandwidthMethod::SheatherJones,
        BandwidthMethod::Fixed(0.05),
    ] {
        let h = select_bandwidth(&scores, method).expect("bandwidth");
        assert!(h.is_finite() && h > 0.0, "bandwidth {method:?} = {h}");
    }

    // Verify bit-for-bit reproducibility across 1 vs 4 threads.
    let cfg_1 = BootstrapConfig {
        orientation: Orientation::Input,
        rts: ReturnsToScale::Vrs,
        replications: 80,
        alpha: 0.05,
        bandwidth: BandwidthMethod::SilvermanReflected,
        seed: 2026_1228,
        num_threads: 1,
        simplex: SimplexConfig::default(),
    };
    let mut cfg_4 = cfg_1.clone();
    cfg_4.num_threads = 4;

    let res_1 = simar_wilson_1998_bootstrap(&ds, &cfg_1).expect("sw98 1t");
    let res_4 = simar_wilson_1998_bootstrap(&ds, &cfg_4).expect("sw98 4t");

    assert_eq!(
        res_1.bandwidth_used.to_bits(),
        res_4.bandwidth_used.to_bits()
    );
    for i in 0..ds.n_dmus() {
        assert_eq!(
            res_1.dmus[i].bias_corrected_score.to_bits(),
            res_4.dmus[i].bias_corrected_score.to_bits(),
            "thread invariance mismatch at DMU {i}"
        );
        assert_eq!(
            res_1.dmus[i].ci_lower.to_bits(),
            res_4.dmus[i].ci_lower.to_bits()
        );
        assert_eq!(
            res_1.dmus[i].ci_upper.to_bits(),
            res_4.dmus[i].ci_upper.to_bits()
        );
        // Input orientation bias should be >= 0 (frontier inner-approximation overestimates efficiency).
        assert!(
            res_1.dmus[i].bias >= -1e-6,
            "unexpected negative bias {} for input DMU {i}",
            res_1.dmus[i].bias
        );
        assert!(res_1.dmus[i].ci_lower <= res_1.dmus[i].ci_upper);
    }
    assert!(res_1.mean_bias_corrected_score < res_1.mean_original_score);
}

#[test]
fn test_truncated_normal_mle_recovery_and_sw07_algorithms() {
    // 1. Direct truncated normal MLE parameter recovery on synthetic DGP (M = 400).
    let m = 400usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(12345);
    let true_beta = [1.35, 0.40, -0.30];
    let true_sigma = 0.25;
    let mut z_data = Vec::with_capacity(m * 3);
    let mut y = Vec::with_capacity(m);
    for _ in 0..m {
        let z1 = rng.next_standard_normal();
        let z2 = rng.next_standard_normal();
        z_data.extend_from_slice(&[1.0, z1, z2]);
        let mu = true_beta[0] + true_beta[1] * z1 + true_beta[2] * z2;
        y.push(
            rng.next_left_truncated_normal(mu, true_sigma, 1.0)
                .expect("draw"),
        );
    }
    let z = DenseMatrix::from_row_major(m, 3, z_data).expect("z");
    let mle = fit_left_truncated_normal_mle(&y, &z, &TruncRegConfig::default()).expect("mle");
    assert!(
        mle.converged,
        "MLE failed to converge: grad={}",
        mle.grad_norm
    );
    assert!(mle.grad_norm < 1e-9);
    assert_eq!(mle.dof, m - 4);
    for j in 0..3 {
        assert!(
            (mle.beta[j] - true_beta[j]).abs() < 3.5 * mle.std_errors_beta[j],
            "beta[{j}] est={} vs true={}, se={}",
            mle.beta[j],
            true_beta[j],
            mle.std_errors_beta[j]
        );
    }
    assert!(
        (mle.sigma - true_sigma).abs() < 3.5 * mle.std_error_sigma,
        "sigma est={} vs true={}, se={}",
        mle.sigma,
        true_sigma,
        mle.std_error_sigma
    );

    // 2. End-to-end Simar & Wilson (2007) Algorithm #1 & Algorithm #2 + thread invariance.
    let (ds, env) = build_synthetic_banking_dataset(45, 999);

    let alg1 = simar_wilson_2007_algorithm1(
        &ds,
        &env,
        &Algorithm1Config {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Vrs,
            replications: 100,
            alpha: 0.05,
            seed: 2026_0201,
            num_threads: 4,
            ..Algorithm1Config::default()
        },
    )
    .expect("alg1");
    assert!(alg1.mle.converged);
    assert!(alg1.valid_replications >= 95);
    assert_eq!(alg1.coefficients.len(), 3);

    let cfg2_1t = Algorithm2Config {
        orientation: Orientation::Input,
        rts: ReturnsToScale::Vrs,
        l1_replications: 30,
        l2_replications: 100,
        alpha: 0.05,
        seed: 2026_0202,
        num_threads: 1,
        ..Algorithm2Config::default()
    };
    let mut cfg2_4t = cfg2_1t.clone();
    cfg2_4t.num_threads = 4;

    let alg2_1 = simar_wilson_2007_algorithm2(&ds, &env, &cfg2_1t).expect("alg2 1t");
    let alg2_4 = simar_wilson_2007_algorithm2(&ds, &env, &cfg2_4t).expect("alg2 4t");

    assert!(alg2_1.stage2_mle.converged);
    assert_eq!(alg2_1.n_stage2_used, ds.n_dmus());
    for j in 0..3 {
        assert_eq!(
            alg2_1.coefficients[j].estimate.to_bits(),
            alg2_4.coefficients[j].estimate.to_bits(),
            "Alg #2 thread invariance beta[{j}]"
        );
        assert_eq!(
            alg2_1.coefficients[j].ci_lower.to_bits(),
            alg2_4.coefficients[j].ci_lower.to_bits()
        );
        assert!(alg2_1.coefficients[j].ci_lower <= alg2_1.coefficients[j].ci_upper);
        assert!(
            alg2_1.coefficients[j].p_value_two_sided > 0.0
                && alg2_1.coefficients[j].p_value_two_sided <= 1.0
        );
    }
}

#[test]
fn test_csv_and_json_io_roundtrip() {
    let raw = "\u{feff}dmu_id,period,x1,y1,z1\r\n\"Bank, \"\"One\"\"\",2024,10.5,8.2,1.1\r\nBankTwo,2024,12.0,9.5,2.2\nBankTwo,2025,11.5,10.0,2.3\n\"Bank, \"\"One\"\"\",2025,10.0,9.0,1.2\n";
    let table = parse_csv_str(raw).expect("parse csv");
    assert_eq!(table.headers(), &["dmu_id", "period", "x1", "y1", "z1"]);
    assert_eq!(table.rows().len(), 4);
    assert_eq!(table.rows()[0][0], "Bank, \"One\"");

    let tmp_path = std::env::temp_dir().join("bankdea_io_roundtrip_test.csv");
    write_csv(&tmp_path, &table).expect("write csv");
    let reread = read_csv(&tmp_path).expect("reread csv");
    assert_eq!(reread.rows(), table.rows());

    let panel = load_panel_dataset_from_csv(&tmp_path, "dmu_id", "period", &["x1"], &["y1"])
        .expect("load panel");
    assert_eq!(panel.n_periods(), 2);
    assert_eq!(panel.n_dmus(), 2);
    assert_eq!(panel.period_labels(), &["2024", "2025"]);

    // Single-period slice.
    let single_table =
        CsvTable::new(table.headers().to_vec(), table.rows()[0..2].to_vec()).expect("single");
    let single_path = std::env::temp_dir().join("bankdea_io_single_test.csv");
    write_csv(&single_path, &single_table).expect("write single");
    let ds = load_dea_dataset_from_csv(&single_path, "dmu_id", &["x1"], &["y1"]).expect("load ds");
    assert_eq!(ds.n_dmus(), 2);
    let env = load_environmental_data_from_csv(&single_path, &["z1"], true).expect("load env");
    assert_eq!(env.n_covariates(), 2);

    let _ = std::fs::remove_file(&tmp_path);
    let _ = std::fs::remove_file(&single_path);

    let jv = JsonValue::Object(vec![
        ("name".into(), JsonValue::String("a\"b".into())),
        ("score".into(), JsonValue::Number(0.875)),
        ("nan".into(), JsonValue::Number(f64::NAN)),
    ]);
    assert_eq!(
        to_json_compact(&jv),
        "{\"name\":\"a\\\"b\",\"score\":0.875,\"nan\":null}"
    );
    assert!(to_json_pretty(&jv).contains('\n'));
}

#[test]
fn test_real_fdic_call_reports_empirical_pipeline() {
    let real_csv = Path::new("/tmp/rust-econ-fleet/real_data/fdic_call_reports_real.csv");
    if !real_csv.exists() {
        return;
    }

    let table = read_csv(real_csv).expect("read real FDIC CSV");
    let idx_id = table.column_index("idrssd").expect("idrssd");
    let idx_date = table.column_index("report_date").expect("report_date");
    let idx_assets = table.column_index("total_assets").expect("total_assets");
    let idx_dep = table
        .column_index("total_deposits")
        .expect("total_deposits");
    let idx_eq = table.column_index("total_equity").expect("total_equity");
    let idx_loans = table
        .column_index("total_loans_net")
        .expect("total_loans_net");
    let idx_ii = table
        .column_index("interest_income")
        .expect("interest_income");
    let idx_ie = table
        .column_index("interest_expense")
        .expect("interest_expense");
    let idx_t1 = table
        .column_index("tier1_leverage_ratio_pct")
        .expect("tier1_leverage_ratio_pct");

    // Extract 2024-12-31 cross-section and 2025-12-31 for balanced 2-period panel.
    type BankObs2024 = ([f64; 3], [f64; 3], [f64; 3]);
    type BankObs2025 = ([f64; 3], [f64; 3]);
    let mut rows_2024: HashMap<String, BankObs2024> = HashMap::new();
    let mut rows_2025: HashMap<String, BankObs2025> = HashMap::new();

    for row in table.rows() {
        let date = row[idx_date].trim();
        if date != "2024-12-31" && date != "2025-12-31" {
            continue;
        }
        let Ok(assets) = row[idx_assets].trim().parse::<f64>() else {
            continue;
        };
        let Ok(dep) = row[idx_dep].trim().parse::<f64>() else {
            continue;
        };
        let Ok(eq) = row[idx_eq].trim().parse::<f64>() else {
            continue;
        };
        let Ok(loans) = row[idx_loans].trim().parse::<f64>() else {
            continue;
        };
        let Ok(ii) = row[idx_ii].trim().parse::<f64>() else {
            continue;
        };
        let Ok(ie) = row[idx_ie].trim().parse::<f64>() else {
            continue;
        };
        let Ok(t1) = row[idx_t1].trim().parse::<f64>() else {
            continue;
        };
        let other_ea = assets - loans;
        if dep > 0.0
            && eq > 0.0
            && ie > 0.0
            && loans > 0.0
            && other_ea > 0.0
            && ii > 0.0
            && assets > 0.0
            && t1.is_finite()
        {
            let id = row[idx_id].trim().to_string();
            let x = [dep, eq, ie];
            let y = [loans, other_ea, ii];
            if date == "2024-12-31" {
                let z = [assets.ln(), t1, loans / assets];
                rows_2024.insert(id, (x, y, z));
            } else {
                rows_2025.insert(id, (x, y));
            }
        }
    }

    assert_eq!(rows_2024.len(), 183, "verified 2024-12-31 FDIC bank slice");

    let mut ids_24: Vec<String> = rows_2024.keys().cloned().collect();
    ids_24.sort();
    let mut x_24 = Vec::with_capacity(ids_24.len() * 3);
    let mut y_24 = Vec::with_capacity(ids_24.len() * 3);
    let mut z_24 = Vec::with_capacity(ids_24.len() * 3);
    for id in &ids_24 {
        let (x, y, z) = rows_2024[id];
        x_24.extend_from_slice(&x);
        y_24.extend_from_slice(&y);
        z_24.extend_from_slice(&z);
    }

    let ds_24 = DeaDataset::new(
        ids_24.clone(),
        vec![
            "total_deposits".into(),
            "total_equity".into(),
            "interest_expense".into(),
        ],
        vec![
            "total_loans_net".into(),
            "other_earning_assets".into(),
            "interest_income".into(),
        ],
        x_24,
        y_24,
    )
    .expect("FDIC 2024 ds");

    let ccr_res = solve_dea(
        &ds_24,
        &DeaConfig {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Crs,
            compute_slacks: true,
            compute_rts_classification: false,
            ..DeaConfig::default()
        },
    )
    .expect("FDIC CCR DEA with Stage 2 slacks");
    assert!(ccr_res.mean_score > 0.4 && ccr_res.mean_score < 1.0);
    assert!(ccr_res.n_strongly_efficient >= 5);

    let vrs_res = solve_dea(
        &ds_24,
        &DeaConfig {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Vrs,
            compute_slacks: true,
            compute_rts_classification: true,
            ..DeaConfig::default()
        },
    )
    .expect("FDIC VRS DEA");
    assert!(vrs_res.mean_score > 0.4 && vrs_res.mean_score < 1.0);
    assert!(vrs_res.n_strongly_efficient >= 5);

    // Balanced 2024-12-31 -> 2025-12-31 panel (173 banks).
    let mut common_ids: Vec<String> = ids_24
        .into_iter()
        .filter(|id| rows_2025.contains_key(id))
        .collect();
    common_ids.sort();
    assert_eq!(
        common_ids.len(),
        173,
        "verified 2024->2025 balanced FDIC panel"
    );

    let mut p1_x = Vec::with_capacity(common_ids.len() * 3);
    let mut p1_y = Vec::with_capacity(common_ids.len() * 3);
    let mut p2_x = Vec::with_capacity(common_ids.len() * 3);
    let mut p2_y = Vec::with_capacity(common_ids.len() * 3);
    for id in &common_ids {
        let (x1, y1, _) = rows_2024[id];
        let (x2, y2) = rows_2025[id];
        p1_x.extend_from_slice(&x1);
        p1_y.extend_from_slice(&y1);
        p2_x.extend_from_slice(&x2);
        p2_y.extend_from_slice(&y2);
    }
    let in_names = vec![
        "total_deposits".into(),
        "total_equity".into(),
        "interest_expense".into(),
    ];
    let out_names = vec![
        "total_loans_net".into(),
        "other_earning_assets".into(),
        "interest_income".into(),
    ];
    let panel = PanelDeaDataset::new(
        vec!["2024-12-31".into(), "2025-12-31".into()],
        vec![
            DeaDataset::new(
                common_ids.clone(),
                in_names.clone(),
                out_names.clone(),
                p1_x,
                p1_y,
            )
            .expect("p1"),
            DeaDataset::new(common_ids, in_names, out_names, p2_x, p2_y).expect("p2"),
        ],
    )
    .expect("FDIC panel");

    let malm = solve_malmquist(&panel, &MalmquistConfig::default()).expect("FDIC Malmquist");
    let tr = &malm.transitions[0];
    assert_eq!(tr.n_feasible, 173);
    assert_close(
        tr.geom_mean_tfp,
        tr.geom_mean_ec * tr.geom_mean_tc,
        1e-13,
        "FDIC Malmquist TFP == EC * TC",
    );

    // Simar-Wilson (1998) bootstrap & Simar-Wilson (2007) Algorithm #2 on real 183 FDIC banks.
    let sw98 = simar_wilson_1998_bootstrap(
        &ds_24,
        &BootstrapConfig {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Vrs,
            replications: 50,
            alpha: 0.05,
            bandwidth: BandwidthMethod::SilvermanReflected,
            seed: 2026_1228,
            num_threads: 0,
            simplex: SimplexConfig::default(),
        },
    )
    .expect("FDIC SW98");
    assert!(sw98.mean_bias_corrected_score < sw98.mean_original_score);

    let raw_z = DenseMatrix::from_row_major(ds_24.n_dmus(), 3, z_24).expect("raw_z");
    let env_24 = EnvironmentalData::with_intercept(
        vec![
            "log_total_assets".into(),
            "tier1_leverage_ratio_pct".into(),
            "loans_to_assets".into(),
        ],
        &raw_z,
    )
    .expect("env_24");
    let sw07 = simar_wilson_2007_algorithm2(
        &ds_24,
        &env_24,
        &Algorithm2Config {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Vrs,
            l1_replications: 20,
            l2_replications: 80,
            alpha: 0.05,
            seed: 2026_1228,
            num_threads: 0,
            ..Algorithm2Config::default()
        },
    )
    .expect("FDIC SW07 Alg #2");
    assert!(sw07.stage2_mle.converged);
    assert!(sw07.l2_valid_replications >= 70);
}

#[test]
fn test_qr_jacobi_and_statistical_distributions_1e12() {
    // 1. Householder QR least-squares on overdetermined 6x3 Vandermonde design.
    // Exact polynomial y = 2.5 - 1.25 x + 0.5 x^2 at x = -2, -1, 0, 1, 2, 3.
    let xs = [-2.0_f64, -1.0, 0.0, 1.0, 2.0, 3.0];
    let mut a_data = Vec::with_capacity(18);
    let mut y = Vec::with_capacity(6);
    for &x in &xs {
        a_data.extend_from_slice(&[1.0, x, x * x]);
        y.push(2.5 - 1.25 * x + 0.5 * x * x);
    }
    let a = DenseMatrix::from_row_major(6, 3, a_data).expect("vandermonde");
    let qr = QrFactorization::factorize(&a).expect("qr");
    let beta = qr.solve_least_squares(&y).expect("qr solve");
    assert_close(beta[0], 2.5, 1e-13, "qr beta0");
    assert_close(beta[1], -1.25, 1e-13, "qr beta1");
    assert_close(beta[2], 0.5, 1e-13, "qr beta2");

    // Rank-deficient matrix check: col 2 == col 0 + col 1.
    let rank_def = DenseMatrix::from_row_major(
        4,
        3,
        vec![
            1.0, 2.0, 3.0, //
            2.0, 1.0, 3.0, //
            3.0, 4.0, 7.0, //
            4.0, 0.0, 4.0,
        ],
    )
    .expect("rank_def");
    assert!(QrFactorization::factorize(&rank_def).is_err());

    // 2. Symmetric Jacobi eigensolver: verify A = V Lambda V^T and V^T V = I to < 1e-13.
    let sym = DenseMatrix::from_row_major(
        4,
        4,
        vec![
            5.0, 2.0, -1.0, 0.5, //
            2.0, 4.0, 1.5, -0.5, //
            -1.0, 1.5, 6.0, 1.0, //
            0.5, -0.5, 1.0, 3.0,
        ],
    )
    .expect("sym");
    let eig = jacobi_eigen_symmetric(&sym).expect("jacobi");
    assert!(eig.eigenvalues.windows(2).all(|w| w[0] >= w[1]));
    let vtv = eig.eigenvectors.xt_x().expect("V^T V");
    for i in 0..4 {
        for j in 0..4 {
            let target = if i == j { 1.0 } else { 0.0 };
            assert_close(vtv.get(i, j).expect("vtv"), target, 1e-13, "V^T V == I");
        }
    }
    let mut lam_mat = DenseMatrix::zeros(4, 4).expect("lam");
    for (i, &ev) in eig.eigenvalues.iter().enumerate().take(4) {
        lam_mat.set(i, i, ev).expect("set lam");
    }
    let vt = eig.eigenvectors.transpose().expect("V^T");
    let recon = eig
        .eigenvectors
        .mat_mul(&lam_mat)
        .expect("V L")
        .mat_mul(&vt)
        .expect("V L V^T");
    for i in 0..4 {
        for j in 0..4 {
            assert_close(
                recon.get(i, j).expect("recon"),
                sym.get(i, j).expect("sym"),
                1e-13,
                "A == V Lambda V^T",
            );
        }
    }

    // 3. Gamma & Beta exact closed-form identities (< 1e-13).
    let pi = std::f64::consts::PI;
    assert_close(ln_gamma(1.0).expect("lg1"), 0.0, 1e-14, "ln_gamma(1)");
    assert_close(
        ln_gamma(0.5).expect("lg0.5"),
        0.5 * pi.ln(),
        1e-14,
        "ln_gamma(0.5)",
    );
    assert_close(
        ln_gamma(0.25).expect("lg0.25") + ln_gamma(0.75).expect("lg0.75"),
        (pi * 2.0_f64.sqrt()).ln(),
        1e-14,
        "Euler reflection at 1/4",
    );
    assert_close(
        ln_gamma(6.0).expect("lg6"),
        120.0_f64.ln(),
        1e-14,
        "ln_gamma(6)",
    );
    assert_close(
        ln_beta(2.0, 3.0).expect("lb"),
        (1.0_f64 / 12.0).ln(),
        1e-14,
        "ln_beta(2,3)",
    );

    for &x in &[0.15_f64, 1.0, 3.5, 12.0, 40.0] {
        let p = regularized_lower_gamma(2.5, x).expect("P");
        let q = regularized_upper_gamma(2.5, x).expect("Q");
        assert_close(p + q, 1.0, 1e-14, "P + Q == 1");
    }
    assert_close(
        regularized_incomplete_beta(0.3, 2.5, 4.5).expect("ib1")
            + regularized_incomplete_beta(0.7, 4.5, 2.5).expect("ib2"),
        1.0,
        1e-14,
        "I_x(a,b) + I_{1-x}(b,a) == 1",
    );

    // 4. Chi-squared exact closed-form & quantile roundtrips (< 1e-12).
    for &x in &[0.2_f64, 2.0, 10.0, 50.0, 100.0] {
        // df = 2: SF(x; 2) == exp(-x/2) even in deep tail x = 100!
        let sf2 = chi2_sf(x, 2.0).expect("chi2_sf2");
        let exact2 = (-0.5 * x).exp();
        assert_close(sf2 / exact2, 1.0, 1e-13, "chi2_sf df=2 relative");
        assert_close(
            chi2_cdf(x, 2.0).expect("chi2_cdf2"),
            1.0 - exact2,
            1e-13,
            "chi2_cdf df=2",
        );

        // df = 1: SF(x; 1) == erfc(sqrt(x/2))
        let sf1 = chi2_sf(x, 1.0).expect("chi2_sf1");
        let exact1 = erfc_accurate((0.5 * x).sqrt());
        if exact1 > 0.0 {
            assert_close(sf1 / exact1, 1.0, 1e-12, "chi2_sf df=1 relative");
        }
    }
    assert_close(
        chi2_inv_cdf(0.95, 1.0).expect("chi2_95_1"),
        3.841_458_820_694_124,
        1e-12,
        "chi2_inv_cdf(0.95, 1)",
    );
    assert_close(
        chi2_inv_cdf(0.95, 2.0).expect("chi2_95_2"),
        -2.0 * 0.05_f64.ln(),
        1e-12,
        "chi2_inv_cdf(0.95, 2)",
    );
    for &df in &[1.0_f64, 3.0, 10.0, 35.0] {
        for &p in &[0.01_f64, 0.25, 0.5, 0.95, 0.999] {
            let q = chi2_inv_cdf(p, df).expect("q_chi2");
            assert_close(
                chi2_cdf(q, df).expect("back"),
                p,
                1e-12,
                "chi2 inv roundtrip",
            );
        }
    }

    // 5. Student-t exact closed-form (df=1 Cauchy, df=2) & quantile roundtrips (< 1e-12).
    for &t in &[-4.0_f64, -1.5, 0.0, 0.8, 3.5, 12.0] {
        let exact_t1 = 0.5 + t.atan() / pi;
        assert_close(
            student_t_cdf(t, 1.0).expect("t1"),
            exact_t1,
            1e-13,
            "t_cdf df=1",
        );
        let exact_t2 = 0.5 * (1.0 + t / (2.0 + t * t).sqrt());
        assert_close(
            student_t_cdf(t, 2.0).expect("t2"),
            exact_t2,
            1e-13,
            "t_cdf df=2",
        );
    }
    assert_close(
        student_t_inv_cdf(0.975, 1.0).expect("t975_1"),
        (0.475 * pi).tan(),
        1e-11,
        "Cauchy 97.5% quantile",
    );
    for &df in &[2.0_f64, 5.0, 30.0, 120.0] {
        for &p in &[0.005_f64, 0.025, 0.25, 0.5, 0.75, 0.975, 0.995] {
            let q = student_t_inv_cdf(p, df).expect("t_inv");
            assert_close(
                student_t_cdf(q, df).expect("t_back"),
                p,
                1e-12,
                "t inv roundtrip",
            );
        }
    }

    // 6. Fisher-F exact identities (F(t^2; 1, nu) == 1 - p_two_sided_t(t, nu); d1=2 closed form).
    for &t in &[0.5_f64, 1.96, 4.5] {
        for &nu in &[3.0_f64, 15.0, 60.0] {
            let p_t = student_t_two_sided_pvalue(t, nu).expect("pt");
            let p_f = f_dist_sf(t * t, 1.0, nu).expect("pf");
            assert_close(p_t, p_f, 1e-13, "t^2 == F(1, nu) survival");
        }
    }
    for &f_val in &[0.4_f64, 1.8, 7.5] {
        let exact_sf = (1.0 + 2.0 * f_val / 10.0).powf(-5.0);
        assert_close(
            f_dist_sf(f_val, 2.0, 10.0).expect("fsf"),
            exact_sf,
            1e-13,
            "F(2,10) sf",
        );
        assert_close(
            f_dist_cdf(f_val, 2.0, 10.0).expect("fcdf"),
            1.0 - exact_sf,
            1e-13,
            "F(2,10) cdf",
        );
    }
    for &(d1, d2) in &[(2.0, 10.0), (5.0, 30.0), (20.0, 20.0)] {
        for &p in &[0.05_f64, 0.5, 0.95, 0.99] {
            let q = f_dist_inv_cdf(p, d1, d2).expect("finv");
            assert_close(
                f_dist_cdf(q, d1, d2).expect("fback"),
                p,
                1e-12,
                "F inv roundtrip",
            );
        }
    }
}

#[test]
fn test_xoshiro256_star_star_and_simplex_redundant_equalities() {
    // 1. Xoshiro256StarStar moments, Box-Muller, truncated normal, chi2, and permutation shuffle.
    let mut rng = Xoshiro256StarStar::from_seed(2026_1229);
    let mut z_acc = WelfordAccumulator::new();
    let mut c_acc = WelfordAccumulator::new();
    for _ in 0..20_000 {
        z_acc.push(rng.next_standard_normal());
        c_acc.push(rng.next_chi_squared(4.0).expect("chi2"));
    }
    assert!(z_acc.mean().expect("zm").abs() < 0.03);
    assert!((z_acc.sample_variance().expect("zv") - 1.0).abs() < 0.04);
    assert!((c_acc.mean().expect("cm") - 4.0).abs() < 0.12);

    let mut perm = vec![0, 1, 2, 3, 4, 5, 6, 7];
    rng.shuffle(&mut perm).expect("shuffle");
    let mut sorted = perm.clone();
    sorted.sort();
    assert_eq!(sorted, vec![0, 1, 2, 3, 4, 5, 6, 7]);

    // 2. Simplex redundant equality constraints where artificial variable sits in slot k != r_star!
    // min 2*x1 + 3*x2 + x3
    // s.t. x1 = 1
    //      x2 + x3 = 2
    //      x2 + x3 = 2   (exact duplicate equality!)
    //      2*x1 + x2 + x3 = 4 (linear combination of row 0 and row 1!)
    // Optimal: x1 = 1, x2 = 0, x3 = 2, obj = 4.0.
    let solver = SimplexSolver::new();
    let mut lp = LpProblem::new(LpSense::Minimize, vec![2.0, 3.0, 1.0]).expect("lp");
    lp.add_constraint(vec![1.0, 0.0, 0.0], ConstraintSense::Equal, 1.0)
        .expect("r0");
    lp.add_constraint(vec![0.0, 1.0, 1.0], ConstraintSense::Equal, 2.0)
        .expect("r1");
    lp.add_constraint(vec![0.0, 1.0, 1.0], ConstraintSense::Equal, 2.0)
        .expect("r2");
    lp.add_constraint(vec![2.0, 1.0, 1.0], ConstraintSense::Equal, 4.0)
        .expect("r3");
    let sol = solver.solve(&lp).expect("redundant solve");
    assert_eq!(sol.status, LpStatus::Optimal);
    assert_close(sol.objective_value, 4.0, 1e-11, "redundant obj");
    assert_close(sol.primal[0], 1.0, 1e-11, "x1 == 1");
    assert_close(sol.primal[1], 0.0, 1e-11, "x2 == 0");
    assert_close(sol.primal[2], 2.0, 1e-11, "x3 == 2");
}

#[test]
fn test_rts_hypothesis_tests_sandwich_cluster_and_streaming_io() {
    // 1. Strongly concave VRS technology: y = x^0.4 + noise -> rejects H0: CRS!
    let mut rng = Xoshiro256StarStar::from_seed(888);
    let n = 40usize;
    let mut ids = Vec::with_capacity(n);
    let mut inputs = Vec::with_capacity(n);
    let mut outputs = Vec::with_capacity(n);
    for i in 0..n {
        ids.push(format!("U_{:02}", i + 1));
        let x = 1.0 + 25.0 * (i as f64) / ((n - 1) as f64);
        let eff = 0.85 + 0.15 * rng.next_f64_unit();
        let y = eff * x.powf(0.45);
        inputs.push(x);
        outputs.push(y);
    }
    let vrs_ds =
        DeaDataset::new(ids, vec!["x".into()], vec!["y".into()], inputs, outputs).expect("vrs_ds");

    // Banker (1993) parametric F-test must strongly reject CRS (p < 0.01).
    let banker =
        test_rts_banker(&vrs_ds, Orientation::Input, &DeaConfig::default()).expect("banker");
    assert!(banker.f_stat_exponential > 1.5);
    assert!(banker.p_value_exponential < 0.01);
    assert!(banker.p_value_half_normal < 0.01);

    // Simar & Wilson (2002) bootstrap RTS test + thread invariance (1 vs 4 threads).
    let b_cfg1 = BootstrapConfig {
        orientation: Orientation::Input,
        rts: ReturnsToScale::Crs,
        replications: 80,
        alpha: 0.05,
        bandwidth: BandwidthMethod::SilvermanReflected,
        seed: 2026_0505,
        num_threads: 1,
        simplex: SimplexConfig::default(),
    };
    let mut b_cfg4 = b_cfg1.clone();
    b_cfg4.num_threads = 4;

    let sw02_1 =
        simar_wilson_2002_rts_test(&vrs_ds, ReturnsToScale::Crs, &b_cfg1).expect("sw02 1t");
    let sw02_4 =
        simar_wilson_2002_rts_test(&vrs_ds, ReturnsToScale::Crs, &b_cfg4).expect("sw02 4t");
    assert_eq!(
        sw02_1.p_value_ratio_of_sums.to_bits(),
        sw02_4.p_value_ratio_of_sums.to_bits()
    );
    assert!(
        sw02_1.p_value_ratio_of_sums < 0.05,
        "SW02 should reject CRS on concave DGP, got p={}",
        sw02_1.p_value_ratio_of_sums
    );

    // 2. Group permutation test on efficiency scores.
    let scores = vec![
        0.95, 0.92, 0.96, 0.91, 0.94, 0.93, 0.97, 0.90, // Group A (high efficiency)
        0.62, 0.65, 0.58, 0.64, 0.60, 0.63, 0.59, 0.61, // Group B (low efficiency)
    ];
    let flags = vec![
        false, false, false, false, false, false, false, false, //
        true, true, true, true, true, true, true, true,
    ];
    let perm_res =
        permutation_test_group_efficiency(&scores, &flags, 1_999, 4242).expect("perm test");
    assert!(perm_res.observed_diff > 0.30);
    assert!(perm_res.p_value_two_sided < 0.002);

    // 3. Truncated regression sandwich, Wald, LR test, AIC/BIC, and cluster-robust SEs.
    let (ds100, env100) = build_synthetic_banking_dataset(100, 202_699);
    let dea100 = solve_dea(
        &ds100,
        &DeaConfig {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Vrs,
            compute_slacks: true,
            compute_rts_classification: true,
            ..DeaConfig::default()
        },
    )
    .expect("dea100");
    assert_eq!(dea100.dmus.len(), 100);

    let interior: Vec<usize> = (0..100)
        .filter(|&i| dea100.dmus[i].inefficiency_delta > 1.0 + 1e-9)
        .collect();
    let y_int: Vec<f64> = interior
        .iter()
        .map(|&i| dea100.dmus[i].inefficiency_delta)
        .collect();
    let mut z_int_data = Vec::with_capacity(interior.len() * 3);
    let mut clusters = Vec::with_capacity(interior.len());
    for (idx, &i) in interior.iter().enumerate() {
        z_int_data.extend_from_slice(env100.matrix().row(i).expect("row"));
        clusters.push(format!("STATE_{:02}", idx % 12));
    }
    let z_int = DenseMatrix::from_row_major(interior.len(), 3, z_int_data).expect("z_int");
    let fit =
        fit_left_truncated_normal_mle(&y_int, &z_int, &TruncRegConfig::default()).expect("fit100");
    assert!(fit.converged);
    assert!(fit.aic.is_finite() && fit.bic.is_finite() && fit.bic > fit.aic);
    assert!(fit.lr_statistic.expect("lr") >= 0.0);
    let lr_p = fit.lr_p_value.expect("lr_p");
    assert!((0.0..=1.0).contains(&lr_p));
    for j in 0..3 {
        assert!(fit.robust_std_errors_beta[j].is_finite() && fit.robust_std_errors_beta[j] > 0.0);
        assert!(fit.p_values_beta[j] >= 0.0 && fit.p_values_beta[j] <= 1.0);
        assert!(fit.robust_p_values_beta[j] >= 0.0 && fit.robust_p_values_beta[j] <= 1.0);
    }

    let cl = cluster_robust_trunc_reg_inference(&fit, &y_int, &z_int, &clusters, 1.0)
        .expect("cluster SE");
    assert_eq!(cl.n_clusters, 12);
    for j in 0..3 {
        assert!(cl.std_errors_beta[j].is_finite() && cl.std_errors_beta[j] > 0.0);
        assert!(cl.p_values_beta[j] >= 0.0 && cl.p_values_beta[j] <= 1.0);
    }

    // 4. Streaming CSV reader with multi-line quoted strings, i64, and f64 typed columns.
    let csv_sample = "idrssd,bank_name,total_assets\n1001,\"First\nNational, \"\"Main\"\"\",125000.5\n1002,Community Bank,48200.25\n";
    let mut stream = CsvStreamReader::from_str_slice(csv_sample).expect("stream");
    assert_eq!(stream.headers(), &["idrssd", "bank_name", "total_assets"]);
    let r1 = stream.next_record().expect("rec1").expect("some1");
    assert_eq!(r1.get_i64(0, "idrssd").expect("i64"), 1001);
    assert_eq!(r1.get_str(1).expect("str"), "First\nNational, \"Main\"");
    assert_close(
        r1.get_f64(2, "total_assets").expect("f64"),
        125_000.5,
        1e-12,
        "f64",
    );
    let r2 = stream.next_record().expect("rec2").expect("some2");
    assert_eq!(r2.get_i64(0, "idrssd").expect("i64"), 1002);
    assert!(stream.next_record().expect("eof").is_none());

    let tbl = parse_csv_str(csv_sample).expect("tbl");
    assert_eq!(tbl.column_i64("idrssd").expect("col_i64"), vec![1001, 1002]);
    assert_eq!(
        tbl.column_f64("total_assets").expect("col_f64"),
        vec![125_000.5, 48_200.25]
    );
    assert_eq!(
        tbl.column_strings("bank_name").expect("col_str")[1],
        "Community Bank"
    );
}

#[test]
fn test_blocked_dense_linalg_over_64x64() {
    let mut rng = Xoshiro256PlusPlus::from_seed(2026_1229);

    // 1. Blocked mat_mul (97 x 83) * (83 x 71) vs naive Kahan reference.
    let (m, k, n) = (97usize, 83usize, 71usize);
    let a_data: Vec<f64> = (0..m * k).map(|_| rng.next_standard_normal()).collect();
    let b_data: Vec<f64> = (0..k * n).map(|_| rng.next_standard_normal()).collect();
    let a = DenseMatrix::from_row_major(m, k, a_data.clone()).expect("a");
    let b = DenseMatrix::from_row_major(k, n, b_data.clone()).expect("b");
    let c = a.mat_mul(&b).expect("blocked mat_mul");
    let mut max_mm_err = 0.0_f64;
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0_f64;
            for r in 0..k {
                sum += a_data[i * k + r] * b_data[r * n + j];
            }
            let err = (c.get(i, j).expect("c") - sum).abs();
            if err > max_mm_err {
                max_mm_err = err;
            }
        }
    }
    assert!(
        max_mm_err <= 1e-11,
        "blocked mat_mul max err {max_mm_err:.3e} > 1e-11"
    );

    // 2. Blocked transpose (97 x 83).
    let at = a.transpose().expect("blocked transpose");
    assert_eq!(at.nrows(), k);
    assert_eq!(at.ncols(), m);
    for i in 0..m {
        for j in 0..k {
            assert_eq!(at.get(j, i).expect("at"), a.get(i, j).expect("a"));
        }
    }

    // 3. Blocked xt_x (97 x 83 -> 83 x 83) vs A^T * A.
    let gram = a.xt_x().expect("blocked xt_x");
    let gram_ref = at.mat_mul(&a).expect("at * a");
    let mut max_gram_err = 0.0_f64;
    for i in 0..k {
        for j in 0..k {
            let gij = gram.get(i, j).expect("gij");
            let gji = gram.get(j, i).expect("gji");
            assert_eq!(gij, gji, "xt_x must be bitwise symmetric");
            let err = (gij - gram_ref.get(i, j).expect("ref")).abs();
            if err > max_gram_err {
                max_gram_err = err;
            }
        }
    }
    assert!(
        max_gram_err <= 1e-11,
        "blocked xt_x max err {max_gram_err:.3e} > 1e-11"
    );

    // 4. Blocked Cholesky on 97 x 97 SPD matrix (A^T A + 5 I).
    let sq_n = 97usize;
    let sq_raw: Vec<f64> = (0..sq_n * sq_n)
        .map(|_| rng.next_standard_normal() * 0.1)
        .collect();
    let sq_mat = DenseMatrix::from_row_major(sq_n, sq_n, sq_raw).expect("sq_mat");
    let mut spd = sq_mat.xt_x().expect("sq xt_x");
    for i in 0..sq_n {
        let cur = spd.get(i, i).expect("diag");
        spd.set(i, i, cur + 5.0).expect("set diag");
    }
    let rhs: Vec<f64> = (0..sq_n).map(|_| rng.next_standard_normal()).collect();
    let chol = CholeskyFactorization::factorize(&spd).expect("blocked cholesky");
    let x_chol = chol.solve(&rhs).expect("chol solve");
    let ax_chol = spd.mat_vec(&x_chol).expect("spd * x_chol");
    let mut max_chol_res = 0.0_f64;
    for i in 0..sq_n {
        max_chol_res = max_chol_res.max((ax_chol[i] - rhs[i]).abs());
    }
    assert!(
        max_chol_res <= 1e-11,
        "blocked cholesky residual {max_chol_res:.3e} > 1e-11"
    );

    // 5. Blocked LU on non-symmetric 97 x 97 well-conditioned matrix.
    let mut ns_data: Vec<f64> = (0..sq_n * sq_n)
        .map(|_| rng.next_standard_normal() * 0.1)
        .collect();
    for i in 0..sq_n {
        ns_data[i * sq_n + i] += 4.0;
    }
    let ns_mat = DenseMatrix::from_row_major(sq_n, sq_n, ns_data).expect("ns_mat");
    let lu = LuFactorization::factorize(&ns_mat).expect("blocked lu");
    let x_lu = lu.solve(&rhs).expect("lu solve");
    let ax_lu = ns_mat.mat_vec(&x_lu).expect("ns * x_lu");
    let mut max_lu_res = 0.0_f64;
    for i in 0..sq_n {
        max_lu_res = max_lu_res.max((ax_lu[i] - rhs[i]).abs());
    }
    assert!(
        max_lu_res <= 1e-11,
        "blocked LU solve residual {max_lu_res:.3e} > 1e-11"
    );
    let xt_lu = lu.solve_transpose(&rhs).expect("lu solve_transpose");
    let atx_lu = ns_mat.xt_y(&xt_lu).expect("ns^T * xt_lu");
    let mut max_lut_res = 0.0_f64;
    for i in 0..sq_n {
        max_lut_res = max_lut_res.max((atx_lu[i] - rhs[i]).abs());
    }
    assert!(
        max_lut_res <= 1e-11,
        "blocked LU transpose solve residual {max_lut_res:.3e} > 1e-11"
    );

    // 6. Blocked Compact-WY QR on tall 131 x 73 matrix: verify Q^T Q = I, Q R = A, and LS solve.
    let (qm, qn) = (131usize, 73usize);
    let q_src: Vec<f64> = (0..qm * qn).map(|_| rng.next_standard_normal()).collect();
    let a_qr = DenseMatrix::from_row_major(qm, qn, q_src).expect("a_qr");
    let qr = QrFactorization::factorize(&a_qr).expect("blocked qr");
    let q_mat = qr.q_matrix().expect("q_matrix");
    let r_mat = qr.r_matrix().expect("r_matrix");
    let qtq = q_mat.xt_x().expect("qtq");
    let mut max_orth_err = 0.0_f64;
    for i in 0..qn {
        for j in 0..qn {
            let target = if i == j { 1.0 } else { 0.0 };
            max_orth_err = max_orth_err.max((qtq.get(i, j).expect("qtq") - target).abs());
        }
    }
    assert!(
        max_orth_err <= 1e-11,
        "blocked QR orthogonality err {max_orth_err:.3e} > 1e-11"
    );

    let qr_prod = q_mat.mat_mul(&r_mat).expect("Q * R");
    let mut max_recon_err = 0.0_f64;
    for i in 0..qm {
        for j in 0..qn {
            max_recon_err = max_recon_err
                .max((qr_prod.get(i, j).expect("qr") - a_qr.get(i, j).expect("a")).abs());
        }
    }
    assert!(
        max_recon_err <= 1e-11,
        "blocked QR reconstruction err {max_recon_err:.3e} > 1e-11"
    );

    let true_beta: Vec<f64> = (0..qn).map(|_| rng.next_standard_normal()).collect();
    let y_exact = a_qr.mat_vec(&true_beta).expect("A * beta");
    let beta_ls = qr.solve_least_squares(&y_exact).expect("qr ls");
    let mut max_ls_err = 0.0_f64;
    for j in 0..qn {
        max_ls_err = max_ls_err.max((beta_ls[j] - true_beta[j]).abs());
    }
    assert!(
        max_ls_err <= 1e-11,
        "blocked QR least-squares err {max_ls_err:.3e} > 1e-11"
    );
}
