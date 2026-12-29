//! Pure base Rust exact two-phase Revised Simplex linear program solver.
//!
//! Designed for DEA's tall-and-wide structure ($p = m + s + 1 \ll q = N + m + s + 1$):
//! maintains a $p \times p$ LU basis factorization, supports Ruiz $\ell_\infty$
//! row-column equilibration, Harris two-pass ratio test, Bland's smallest-index
//! anti-cycling fallback, and post-solve primal/dual/strong-duality residual checks.

use crate::error::{BankdeaError, Result};
use crate::linalg::{axpy_neg_fast4, axpy_pos_fast4, dot_fast4, LuFactorization};

/// Objective optimization sense of a linear program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LpSense {
    /// Minimize $c^\top z$.
    Minimize,
    /// Maximize $c^\top z$.
    Maximize,
}

/// Relational operator for a linear constraint row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintSense {
    /// $a^\top z \le b$.
    LessOrEqual,
    /// $a^\top z \ge b$.
    GreaterOrEqual,
    /// $a^\top z = b$.
    Equal,
}

/// Termination status of [`SimplexSolver::solve`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LpStatus {
    /// Verified primal-feasible, dual-feasible, strong-duality-checked optimum.
    Optimal,
    /// No feasible vector $z \ge 0$ satisfies all constraints.
    Infeasible,
    /// Objective improves without bound along an extreme ray.
    Unbounded,
    /// Solver reached [`SimplexConfig::max_iterations`] prior to optimality.
    MaxIterations,
    /// Post-solve residual or factorization check failed numerical tolerances.
    NumericalFailure,
}

/// Tunable tolerances and safeguards for the two-phase Revised Simplex solver.
#[derive(Debug, Clone)]
pub struct SimplexConfig {
    /// Primal feasibility tolerance $\epsilon_{\text{feas}}$ (default `1e-10`).
    pub feasibility_tol: f64,
    /// Reduced-cost optimality tolerance $\epsilon_{\text{opt}}$ (default `1e-10`).
    pub optimality_tol: f64,
    /// Minimum pivot denominator magnitude $\epsilon_{\text{piv}}$ (default `1e-11`).
    pub pivot_tol: f64,
    /// Post-solve primal/dual/duality-gap verification tolerance (default `1e-8`).
    pub verify_tol: f64,
    /// Maximum pivot iterations across Phase I + Phase II (default `10_000`).
    pub max_iterations: usize,
    /// Consecutive degenerate pivots before activating Bland's anti-cycling rule (default `12`).
    pub stall_limit: usize,
    /// Whether to apply Ruiz $\ell_\infty$ row-column equilibration before solving (default `true`).
    pub use_equilibration: bool,
    /// Number of Ruiz equilibration passes (default `8`).
    pub equilibration_iters: usize,
    /// Pivot interval between full $p \times p$ LU basis refactorizations (default `25`).
    pub refactor_frequency: usize,
}

impl Default for SimplexConfig {
    fn default() -> Self {
        Self {
            feasibility_tol: 1e-10,
            optimality_tol: 1e-10,
            pivot_tol: 1e-11,
            verify_tol: 1e-8,
            max_iterations: 10_000,
            stall_limit: 12,
            use_equilibration: true,
            equilibration_iters: 8,
            refactor_frequency: 25,
        }
    }
}

/// Linear program specification with non-negative decision variables $z \ge 0$.
///
/// Stores constraints in row-major dense format and converts internally to
/// column-major standard equality form $A z = b, z \ge 0$ with slack/surplus/artificial
/// columns during solve.
#[derive(Debug, Clone)]
pub struct LpProblem {
    /// Optimization sense (minimize or maximize).
    pub sense: LpSense,
    /// Objective cost coefficients $c \in \mathbb{R}^{n_{\text{vars}}}$.
    pub objective: Vec<f64>,
    /// Row-major constraint coefficients (`constraints[row]` has length `n_vars`).
    pub constraints: Vec<Vec<f64>>,
    /// Relational sense per constraint row.
    pub constraint_senses: Vec<ConstraintSense>,
    /// Right-hand-side vector $b \in \mathbb{R}^{n_{\text{constraints}}}$.
    pub rhs: Vec<f64>,
}

impl LpProblem {
    /// Creates an empty [`LpProblem`] with given `sense` and `objective` vector.
    pub fn new(sense: LpSense, objective: Vec<f64>) -> Result<Self> {
        if objective.is_empty() {
            return Err(BankdeaError::EmptyDataset);
        }
        if objective.iter().any(|v| !v.is_finite()) {
            return Err(BankdeaError::NonFiniteValue {
                context: "LpProblem::new objective",
            });
        }
        Ok(Self {
            sense,
            objective,
            constraints: Vec::new(),
            constraint_senses: Vec::new(),
            rhs: Vec::new(),
        })
    }

    /// Appends one linear constraint row to the problem.
    pub fn add_constraint(
        &mut self,
        coeffs: Vec<f64>,
        sense: ConstraintSense,
        rhs: f64,
    ) -> Result<()> {
        if coeffs.len() != self.objective.len() {
            return Err(BankdeaError::DimensionMismatch {
                expected: self.objective.len(),
                actual: coeffs.len(),
                context: "LpProblem::add_constraint",
            });
        }
        if !rhs.is_finite() || coeffs.iter().any(|v| !v.is_finite()) {
            return Err(BankdeaError::NonFiniteValue {
                context: "LpProblem::add_constraint",
            });
        }
        self.constraints.push(coeffs);
        self.constraint_senses.push(sense);
        self.rhs.push(rhs);
        Ok(())
    }

    /// Number of original structural decision variables.
    pub fn n_vars(&self) -> usize {
        self.objective.len()
    }

    /// Number of linear constraint rows.
    pub fn n_constraints(&self) -> usize {
        self.constraints.len()
    }
}

/// Full primal-dual solution and verification diagnostics from [`SimplexSolver`].
#[derive(Debug, Clone)]
pub struct LpSolution {
    /// Termination status.
    pub status: LpStatus,
    /// Optimal objective value $c^\top z^*$ (in original problem sense).
    pub objective_value: f64,
    /// Optimal primal decision vector $z^*$ for the original structural variables.
    pub primal: Vec<f64>,
    /// Optimal dual multipliers (shadow prices) $\pi^*$ corresponding to constraint rows.
    pub dual: Vec<f64>,
    /// Reduced costs $\bar{c}^*$ for original structural variables.
    pub reduced_costs: Vec<f64>,
    /// Final basic variable indices in the augmented standard-form LP.
    pub basis: Vec<usize>,
    /// Total simplex pivot iterations executed (Phase I + Phase II).
    pub iterations: usize,
    /// Pivot iterations executed during Phase I feasibility.
    pub phase1_iterations: usize,
    /// Maximum primal constraint residual $\|A z^* - b\|_\infty$.
    pub primal_residual: f64,
    /// Maximum dual feasibility violation.
    pub dual_residual: f64,
    /// Absolute strong duality gap $|c^\top z^* - b^\top \pi^*|$.
    pub duality_gap: f64,
}

/// Pure base Rust two-phase Revised Simplex solver.
#[derive(Debug, Clone)]
pub struct SimplexSolver {
    config: SimplexConfig,
}

impl Default for SimplexSolver {
    fn default() -> Self {
        Self::new()
    }
}

impl SimplexSolver {
    /// Creates a solver with default [`SimplexConfig`].
    pub fn new() -> Self {
        Self {
            config: SimplexConfig::default(),
        }
    }

    /// Creates a solver with custom [`SimplexConfig`].
    pub fn with_config(config: SimplexConfig) -> Result<Self> {
        if !config.feasibility_tol.is_finite()
            || config.feasibility_tol <= 0.0
            || !config.optimality_tol.is_finite()
            || config.optimality_tol <= 0.0
            || !config.pivot_tol.is_finite()
            || config.pivot_tol <= 0.0
            || !config.verify_tol.is_finite()
            || config.verify_tol <= 0.0
            || config.max_iterations == 0
        {
            return Err(BankdeaError::InvalidConfig(
                "simplex tolerances must be finite and strictly positive, and max_iterations > 0"
                    .to_string(),
            ));
        }
        Ok(Self { config })
    }

    /// Returns the active [`SimplexConfig`].
    pub fn config(&self) -> &SimplexConfig {
        &self.config
    }

    /// Solves a linear program via two-phase Revised Simplex.
    pub fn solve(&self, problem: &LpProblem) -> Result<LpSolution> {
        let sol = self.solve_internal(problem, self.config.use_equilibration)?;
        if sol.status == LpStatus::NumericalFailure && self.config.use_equilibration {
            let fallback = self.solve_internal(problem, false)?;
            if fallback.status == LpStatus::Optimal {
                return Ok(fallback);
            }
        }
        Ok(sol)
    }

    fn solve_internal(&self, problem: &LpProblem, equilibrate: bool) -> Result<LpSolution> {
        let n_orig = problem.n_vars();
        let p_orig = problem.n_constraints();
        if n_orig == 0 {
            return Err(BankdeaError::EmptyDataset);
        }
        if problem.constraints.len() != p_orig
            || problem.constraint_senses.len() != p_orig
            || problem.rhs.len() != p_orig
        {
            return Err(BankdeaError::DimensionMismatch {
                expected: p_orig,
                actual: problem.rhs.len(),
                context: "LpProblem internal consistency",
            });
        }

        let obj_sign = match problem.sense {
            LpSense::Minimize => 1.0_f64,
            LpSense::Maximize => -1.0_f64,
        };

        // Degenerate case: zero constraints (only z >= 0).
        if p_orig == 0 {
            for &cj in &problem.objective {
                if obj_sign * cj < -self.config.optimality_tol {
                    return Ok(empty_status_solution(LpStatus::Unbounded, n_orig, 0, 0, 0));
                }
            }
            return Ok(LpSolution {
                status: LpStatus::Optimal,
                objective_value: 0.0,
                primal: vec![0.0; n_orig],
                dual: Vec::new(),
                reduced_costs: problem.objective.iter().map(|&c| obj_sign * c).collect(),
                basis: Vec::new(),
                iterations: 0,
                phase1_iterations: 0,
                primal_residual: 0.0,
                dual_residual: 0.0,
                duality_gap: 0.0,
            });
        }

        // Convert to standard equality form: min c_std^T z s.t. A_std z = b_std, z >= 0, b_std >= 0.
        let mut row_signs = vec![1.0_f64; p_orig];
        let mut b_std = vec![0.0_f64; p_orig];
        let mut std_senses = Vec::with_capacity(p_orig);
        let mut n_slacks = 0usize;

        for r in 0..p_orig {
            if problem.constraints[r].len() != n_orig {
                return Err(BankdeaError::DimensionMismatch {
                    expected: n_orig,
                    actual: problem.constraints[r].len(),
                    context: "LpProblem constraint row length",
                });
            }
            let rhs = problem.rhs[r];
            let (sgn, sense) = if rhs < 0.0 {
                (
                    -1.0_f64,
                    match problem.constraint_senses[r] {
                        ConstraintSense::LessOrEqual => ConstraintSense::GreaterOrEqual,
                        ConstraintSense::GreaterOrEqual => ConstraintSense::LessOrEqual,
                        ConstraintSense::Equal => ConstraintSense::Equal,
                    },
                )
            } else {
                (1.0_f64, problem.constraint_senses[r])
            };
            row_signs[r] = sgn;
            b_std[r] = sgn * rhs;
            std_senses.push(sense);
            if sense != ConstraintSense::Equal {
                n_slacks += 1;
            }
        }

        let q_struct = n_orig + n_slacks;
        let mut a_std_cols = vec![0.0_f64; p_orig * q_struct];
        for r in 0..p_orig {
            let sgn = row_signs[r];
            let row = &problem.constraints[r];
            for j in 0..n_orig {
                a_std_cols[j * p_orig + r] = sgn * row[j];
            }
        }

        let mut c_std = vec![0.0_f64; q_struct];
        for j in 0..n_orig {
            c_std[j] = obj_sign * problem.objective[j];
        }

        let mut slack_basis_col: Vec<Option<usize>> = vec![None; p_orig];
        let mut next_col = n_orig;
        for (r, &sense) in std_senses.iter().enumerate() {
            match sense {
                ConstraintSense::LessOrEqual => {
                    a_std_cols[next_col * p_orig + r] = 1.0;
                    slack_basis_col[r] = Some(next_col);
                    next_col += 1;
                }
                ConstraintSense::GreaterOrEqual => {
                    a_std_cols[next_col * p_orig + r] = -1.0;
                    next_col += 1;
                }
                ConstraintSense::Equal => {}
            }
        }

        // Apply Ruiz L-infinity equilibration if enabled.
        let mut d_r = vec![1.0_f64; p_orig];
        let mut d_c = vec![1.0_f64; q_struct];
        let mut a_scaled = a_std_cols.clone();
        if equilibrate && self.config.equilibration_iters > 0 {
            ruiz_equilibrate(
                p_orig,
                q_struct,
                &mut a_scaled,
                &mut d_r,
                &mut d_c,
                self.config.equilibration_iters,
            );
        }

        let mut b_scaled = vec![0.0_f64; p_orig];
        for r in 0..p_orig {
            b_scaled[r] = d_r[r] * b_std[r];
        }
        let mut c_scaled = vec![0.0_f64; q_struct];
        for j in 0..q_struct {
            c_scaled[j] = d_c[j] * c_std[j];
        }

        // Build Phase I auxiliary problem with artificial variables for rows lacking a +e_r slack.
        let mut art_rows = Vec::new();
        for (r, slot) in slack_basis_col.iter().enumerate() {
            if slot.is_none() {
                art_rows.push(r);
            }
        }
        let n_art = art_rows.len();
        let q_total = q_struct + n_art;

        let mut a_work = Vec::with_capacity(p_orig * q_total);
        a_work.extend_from_slice(&a_scaled);
        a_work.resize(p_orig * q_total, 0.0);

        let mut basis = vec![0usize; p_orig];
        let mut is_basic = vec![false; q_total];
        let mut art_idx = 0usize;
        for r in 0..p_orig {
            if let Some(sc) = slack_basis_col[r] {
                basis[r] = sc;
                is_basic[sc] = true;
            } else {
                let col = q_struct + art_idx;
                a_work[col * p_orig + r] = 1.0;
                basis[r] = col;
                is_basic[col] = true;
                art_idx += 1;
            }
        }

        let mut ws = SimplexScratch::new(p_orig);
        let mut phase1_iters = 0usize;
        let mut total_iters = 0usize;
        let mut active_rows: Vec<usize> = (0..p_orig).collect();
        let mut p_cur = p_orig;

        // Phase I (only if artificial variables were added).
        if n_art > 0 {
            let mut c_p1 = vec![0.0_f64; q_total];
            for v in c_p1.iter_mut().take(q_total).skip(q_struct) {
                *v = 1.0;
            }
            let p1_status = run_revised_simplex(
                p_cur,
                q_total,
                &a_work,
                &b_scaled,
                &c_p1,
                &mut basis,
                &mut is_basic,
                &self.config,
                self.config.max_iterations,
                &mut ws,
            )?;
            phase1_iters = p1_status.1;
            total_iters += p1_status.1;

            match p1_status.0 {
                KernelStatus::Optimal => {}
                KernelStatus::MaxIterations => {
                    return Ok(empty_status_solution(
                        LpStatus::MaxIterations,
                        n_orig,
                        p_orig,
                        total_iters,
                        phase1_iters,
                    ));
                }
                KernelStatus::Unbounded | KernelStatus::NumericalFailure => {
                    return Ok(empty_status_solution(
                        LpStatus::NumericalFailure,
                        n_orig,
                        p_orig,
                        total_iters,
                        phase1_iters,
                    ));
                }
            }

            let mut art_sum = 0.0_f64;
            for k in 0..p_cur {
                if basis[k] >= q_struct {
                    art_sum += ws.x_b[k].max(0.0);
                }
            }
            let b_inf = vec_inf_norm(&b_scaled);
            if art_sum > self.config.feasibility_tol * (1.0 + b_inf) * 10.0 {
                return Ok(empty_status_solution(
                    LpStatus::Infeasible,
                    n_orig,
                    p_orig,
                    total_iters,
                    phase1_iters,
                ));
            }

            // Drive any degenerate (zero-valued) artificial variables out of the basis.
            let mut rows_to_drop: Vec<usize> = Vec::new();
            let mut basis_slots_to_drop: Vec<usize> = Vec::new();
            factorize_basis_into(p_cur, &a_work, None, &basis, &mut ws.b_mat, &mut ws.lu)?;
            let mut e_vec = vec![0.0_f64; p_cur];
            let mut rho = vec![0.0_f64; p_cur];

            for k in 0..p_cur {
                if basis[k] >= q_struct {
                    e_vec.fill(0.0);
                    e_vec[k] = 1.0;
                    ws.lu
                        .solve_transpose_into(&e_vec, &mut ws.btran_work, &mut rho)?;

                    let mut best_j: Option<usize> = None;
                    let mut best_piv = self.config.pivot_tol;
                    for j in 0..q_struct {
                        if is_basic[j] {
                            continue;
                        }
                        let col = &a_work[j * p_cur..(j + 1) * p_cur];
                        let val = dot_fast4(&rho, col);
                        let av = val.abs();
                        if av > best_piv {
                            best_piv = av;
                            best_j = Some(j);
                        }
                    }

                    if let Some(j_enter) = best_j {
                        let old_art = basis[k];
                        is_basic[old_art] = false;
                        is_basic[j_enter] = true;
                        basis[k] = j_enter;
                        factorize_basis_into(
                            p_cur,
                            &a_work,
                            None,
                            &basis,
                            &mut ws.b_mat,
                            &mut ws.lu,
                        )?;
                    } else {
                        // Artificial column basis[k] is a unit vector e_{r_star}; drop constraint
                        // row r_star (which is linearly dependent on the remaining rows) and basis
                        // slot k so the reduced (p-1)x(p-1) basis preserves |det(B)| > 0.
                        let art_col = basis[k];
                        let art_slice = &a_work[art_col * p_cur..(art_col + 1) * p_cur];
                        let mut r_star = k;
                        for (r, &v) in art_slice.iter().enumerate() {
                            if v.abs() > 0.5 {
                                r_star = r;
                                break;
                            }
                        }
                        rows_to_drop.push(r_star);
                        basis_slots_to_drop.push(k);
                    }
                }
            }

            // Drop linearly redundant rows that could not pivot out an artificial variable.
            if !rows_to_drop.is_empty() {
                let mut keep_row = vec![true; p_cur];
                for &r_drop in &rows_to_drop {
                    keep_row[r_drop] = false;
                }
                let mut keep_slot = vec![true; p_cur];
                for &k_drop in &basis_slots_to_drop {
                    keep_slot[k_drop] = false;
                }
                let new_p = keep_row.iter().filter(|&&b| b).count();
                if new_p == 0 {
                    // All constraints were redundant.
                    for &cj in &c_scaled {
                        if cj < -self.config.optimality_tol {
                            return Ok(empty_status_solution(
                                LpStatus::Unbounded,
                                n_orig,
                                p_orig,
                                total_iters,
                                phase1_iters,
                            ));
                        }
                    }
                    return Ok(LpSolution {
                        status: LpStatus::Optimal,
                        objective_value: 0.0,
                        primal: vec![0.0; n_orig],
                        dual: vec![0.0; p_orig],
                        reduced_costs: problem.objective.iter().map(|&c| obj_sign * c).collect(),
                        basis: Vec::new(),
                        iterations: total_iters,
                        phase1_iterations: phase1_iters,
                        primal_residual: 0.0,
                        dual_residual: 0.0,
                        duality_gap: 0.0,
                    });
                }

                let mut new_a = vec![0.0_f64; new_p * q_struct];
                let mut new_b = Vec::with_capacity(new_p);
                let mut new_basis = Vec::with_capacity(new_p);
                let mut new_active_rows = Vec::with_capacity(new_p);

                let mut rr = 0usize;
                for r in 0..p_cur {
                    if keep_row[r] {
                        new_b.push(b_scaled[r]);
                        new_active_rows.push(active_rows[r]);
                        for j in 0..q_struct {
                            new_a[j * new_p + rr] = a_work[j * p_cur + r];
                        }
                        rr += 1;
                    }
                }
                for (k, &var) in basis.iter().enumerate() {
                    if keep_slot[k] {
                        new_basis.push(var);
                    } else if var < q_total {
                        is_basic[var] = false;
                    }
                }
                p_cur = new_p;
                a_work = new_a;
                b_scaled = new_b;
                basis = new_basis;
                active_rows = new_active_rows;
                is_basic.truncate(q_struct);
                ws = SimplexScratch::new(p_cur);
            } else {
                // Truncate artificial columns before Phase II.
                a_work.truncate(p_cur * q_struct);
                is_basic.truncate(q_struct);
            }
        } else {
            // No artificials added; a_work already has q_struct columns.
            a_work.truncate(p_cur * q_struct);
            is_basic.truncate(q_struct);
        }

        // Phase II: optimize original objective on structural + slack/surplus columns.
        let remaining_iters = self.config.max_iterations.saturating_sub(total_iters);
        let p2_status = run_revised_simplex(
            p_cur,
            q_struct,
            &a_work,
            &b_scaled,
            &c_scaled,
            &mut basis,
            &mut is_basic,
            &self.config,
            remaining_iters,
            &mut ws,
        )?;
        total_iters += p2_status.1;

        match p2_status.0 {
            KernelStatus::Optimal => {}
            KernelStatus::Unbounded => {
                return Ok(empty_status_solution(
                    LpStatus::Unbounded,
                    n_orig,
                    p_orig,
                    total_iters,
                    phase1_iters,
                ));
            }
            KernelStatus::MaxIterations => {
                return Ok(empty_status_solution(
                    LpStatus::MaxIterations,
                    n_orig,
                    p_orig,
                    total_iters,
                    phase1_iters,
                ));
            }
            KernelStatus::NumericalFailure => {
                return Ok(empty_status_solution(
                    LpStatus::NumericalFailure,
                    n_orig,
                    p_orig,
                    total_iters,
                    phase1_iters,
                ));
            }
        }

        // Recover unscaled standard-form primal z_std and dual pi_std.
        let mut z_std = vec![0.0_f64; q_struct];
        for (k, &var) in basis.iter().enumerate() {
            if var < q_struct {
                z_std[var] = (d_c[var] * ws.x_b[k]).max(0.0);
            }
        }
        let mut pi_std = vec![0.0_f64; p_orig];
        for (k, &orig_row) in active_rows.iter().enumerate() {
            pi_std[orig_row] = d_r[orig_row] * ws.pi[k];
        }

        // Post-solve verification on original unscaled standard form.
        let mut primal_residual = 0.0_f64;
        for r in 0..p_orig {
            let mut lhs = 0.0_f64;
            let mut comp = 0.0_f64;
            for j in 0..q_struct {
                let zj = z_std[j];
                if zj != 0.0 {
                    let prod = a_std_cols[j * p_orig + r] * zj;
                    let t = lhs + prod;
                    if lhs.abs() >= prod.abs() {
                        comp += (lhs - t) + prod;
                    } else {
                        comp += (prod - t) + lhs;
                    }
                    lhs = t;
                }
            }
            let res = ((lhs + comp) - b_std[r]).abs();
            if res > primal_residual {
                primal_residual = res;
            }
        }

        let mut dual_residual = 0.0_f64;
        let mut reduced_costs = vec![0.0_f64; n_orig];
        for j in 0..q_struct {
            let mut pi_a = 0.0_f64;
            let mut comp = 0.0_f64;
            for r in 0..p_orig {
                let prod = pi_std[r] * a_std_cols[j * p_orig + r];
                let t = pi_a + prod;
                if pi_a.abs() >= prod.abs() {
                    comp += (pi_a - t) + prod;
                } else {
                    comp += (prod - t) + pi_a;
                }
                pi_a = t;
            }
            let rc = c_std[j] - (pi_a + comp);
            if j < n_orig {
                reduced_costs[j] = rc;
            }
            if rc < 0.0 && (-rc) > dual_residual {
                dual_residual = -rc;
            }
        }

        let mut primal_obj_std = 0.0_f64;
        let mut primal_abs_sum = 0.0_f64;
        for j in 0..q_struct {
            let term = c_std[j] * z_std[j];
            primal_obj_std += term;
            primal_abs_sum += term.abs();
        }
        let mut dual_obj_std = 0.0_f64;
        let mut dual_abs_sum = 0.0_f64;
        for r in 0..p_orig {
            let term = b_std[r] * pi_std[r];
            dual_obj_std += term;
            dual_abs_sum += term.abs();
        }
        let duality_gap = (primal_obj_std - dual_obj_std).abs();

        let a_norm = vec_inf_norm(&a_std_cols);
        let b_norm = vec_inf_norm(&b_std);
        let c_norm = vec_inf_norm(&c_std);
        let pi_norm = vec_inf_norm(&pi_std);
        let obj_scale = primal_abs_sum.max(dual_abs_sum);

        let primal_ok = primal_residual <= self.config.verify_tol * (1.0 + b_norm);
        let dual_ok =
            dual_residual <= self.config.verify_tol * (1.0 + c_norm + a_norm.max(1.0) * pi_norm);
        let gap_ok = duality_gap <= self.config.verify_tol * (1.0 + obj_scale);

        let dual_orig: Vec<f64> = (0..p_orig)
            .map(|r| obj_sign * row_signs[r] * pi_std[r])
            .collect();

        let status = if primal_ok && dual_ok && gap_ok && primal_obj_std.is_finite() {
            LpStatus::Optimal
        } else {
            LpStatus::NumericalFailure
        };

        Ok(LpSolution {
            status,
            objective_value: obj_sign * primal_obj_std,
            primal: z_std[..n_orig].to_vec(),
            dual: dual_orig,
            reduced_costs,
            basis,
            iterations: total_iters,
            phase1_iterations: phase1_iters,
            primal_residual,
            dual_residual,
            duality_gap,
        })
    }
}

/// Maximum packed active-column candidate capacity for L1-resident SIMD partial pricing.
/// Sized at 128 so `6 * 128 * 8 = 6 KiB` stays L1d-resident even with 2 SMT threads per core.
pub(crate) const ACTIVE_CAP: usize = 128;

/// Reusable zero-allocation workspace for solving batches of standard-form LPs sharing
/// a flat column-major constraint matrix layout (used internally by DEA, Malmquist, and bootstrap).
pub(crate) struct StandardSimplexWorkspace {
    p: usize,
    scratch: SimplexScratch,
    basis: Vec<usize>,
    is_basic: Vec<bool>,
    c_phase1: Vec<f64>,
    e_vec: Vec<f64>,
    rho: Vec<f64>,
    /// Optional active-column candidate list for exact two-level partial pricing.
    active_cols: Vec<usize>,
    /// Active lambda columns (`col < zero_cost_prefix`) packed into `active_rows_lam` (`p_scan x ACTIVE_CAP`).
    active_lam_cols: Vec<usize>,
    /// Remaining active columns (radial / slack / non-zero-cost) checked in a tiny scalar tail.
    active_extra_cols: Vec<usize>,
    in_active: Vec<bool>,
    /// Rotating eviction cursor into `active_lam_cols` for dynamic frontier adaptation.
    active_evict_cursor: usize,
    /// Packed row-major mirror (`p_scan x ACTIVE_CAP`) of `active_lam_cols` for L1-resident SIMD pricing.
    active_rows_lam: Vec<f64>,
    /// Column inverse L2 norms (`ACTIVE_CAP`) corresponding to `active_lam_cols`.
    active_lam_inv_norm: Vec<f64>,
    /// Maximum inverse L2 norm across `active_lam_cols` for exact branchless pruning.
    active_lam_max_inv_norm: f64,
    /// Prefix length `0..zero_cost_prefix` whose objective cost `c[j]` is identically `0.0`.
    zero_cost_prefix: usize,
    /// Optional row index where every column `0..zero_cost_prefix` equals `1.0` (VRS/NIRS/NDRS convexity row).
    unit_row: Option<usize>,
    /// Column inverse L2 norms (`q`) for scale-invariant full pricing.
    col_inv_norm: Vec<f64>,
    /// Maximum inverse L2 norm across `0..zero_cost_prefix` for exact branchless pruning.
    lam_max_inv_norm: f64,
    /// Optional cached full-pricing `active_cap` override.
    active_cap: usize,
}

/// Precomputed closed-form inverse descriptor for DEA `self_init_basis` and `crs_cross_basis`
/// (`p <= 32`), eliminating initial `p x p` LU factorization and `p` forward/back solves.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DeaAnalyticBasis {
    pub is_input: bool,
    pub has_rts_row: bool,
    pub m: usize,
    pub s: usize,
    pub r0: usize,
    pub k0: usize,
    pub ref_col_idx: usize,
}

/// Fills `inv_b` (`p x p` row-major) and `x_b` (`p`) analytically for a DEA self/cross basis.
/// Returns `false` if any pivot denominator is tiny/non-finite so caller falls back to LU.
#[inline]
pub(crate) fn init_dea_basis_inv_and_xb(
    spec: DeaAnalyticBasis,
    p: usize,
    a_cols: &[f64],
    radial_col: &[f64],
    b: &[f64],
    inv_b: &mut [f64],
    x_b: &mut [f64],
) -> bool {
    let m = spec.m;
    let s = spec.s;
    let r0 = spec.r0;
    let k0 = spec.k0;
    let ref_col = &a_cols[spec.ref_col_idx * p..(spec.ref_col_idx + 1) * p];
    inv_b[..p * p].fill(0.0);

    match (spec.is_input, spec.has_rts_row) {
        (true, true) => {
            let rts_row = m + s;
            let gamma = -radial_col[r0];
            if !gamma.is_finite() || gamma <= 1e-12 {
                return false;
            }
            let inv_g = 1.0 / gamma;
            let t0 = ref_col[r0] * inv_g;
            if !t0.is_finite() {
                return false;
            }
            inv_b[r0] = -inv_g;
            inv_b[rts_row] = t0;
            inv_b[p + rts_row] = 1.0;

            let z1 = b[rts_row];
            let z0 = t0 * z1 - inv_g * b[r0];
            x_b[0] = z0;
            x_b[1] = z1;

            let mut pos = 2usize;
            for r in 0..m {
                if r != r0 {
                    let row = &mut inv_b[pos * p..(pos + 1) * p];
                    let rad_r = radial_col[r];
                    let ref_r = ref_col[r];
                    row[r] = 1.0;
                    row[r0] = rad_r * inv_g;
                    row[rts_row] = -rad_r * t0 - ref_r;
                    x_b[pos] = b[r] - rad_r * z0 - ref_r * z1;
                    pos += 1;
                }
            }
            for k in 0..s {
                let row = &mut inv_b[pos * p..(pos + 1) * p];
                let ref_k = ref_col[m + k];
                row[m + k] = -1.0;
                row[rts_row] = ref_k;
                x_b[pos] = ref_k * z1 - b[m + k];
                pos += 1;
            }
        }
        (false, true) => {
            let rts_row = m + s;
            let gamma = -radial_col[m + k0];
            if !gamma.is_finite() || gamma <= 1e-12 {
                return false;
            }
            let inv_g = 1.0 / gamma;
            let t0 = ref_col[m + k0] * inv_g;
            if !t0.is_finite() {
                return false;
            }
            inv_b[m + k0] = -inv_g;
            inv_b[rts_row] = t0;
            inv_b[p + rts_row] = 1.0;

            let z1 = b[rts_row];
            let z0 = t0 * z1 - inv_g * b[m + k0];
            x_b[0] = z0;
            x_b[1] = z1;

            let mut pos = 2usize;
            for r in 0..m {
                let row = &mut inv_b[pos * p..(pos + 1) * p];
                let ref_r = ref_col[r];
                row[r] = 1.0;
                row[rts_row] = -ref_r;
                x_b[pos] = b[r] - ref_r * z1;
                pos += 1;
            }
            for k in 0..s {
                if k != k0 {
                    let row = &mut inv_b[pos * p..(pos + 1) * p];
                    let rad_k = radial_col[m + k];
                    let ref_k = ref_col[m + k];
                    row[m + k] = -1.0;
                    row[m + k0] = -rad_k * inv_g;
                    row[rts_row] = rad_k * t0 + ref_k;
                    x_b[pos] = rad_k * z0 + ref_k * z1 - b[m + k];
                    pos += 1;
                }
            }
        }
        (true, false) => {
            let gamma = -radial_col[r0];
            let beta = ref_col[m + k0];
            if !gamma.is_finite() || gamma <= 1e-12 || !beta.is_finite() || beta <= 1e-12 {
                return false;
            }
            let inv_g = 1.0 / gamma;
            let inv_b0 = 1.0 / beta;
            let t0 = ref_col[r0] * inv_g * inv_b0;
            if !t0.is_finite() {
                return false;
            }
            inv_b[r0] = -inv_g;
            inv_b[m + k0] = t0;
            inv_b[p + m + k0] = inv_b0;

            let z1 = inv_b0 * b[m + k0];
            let z0 = t0 * b[m + k0] - inv_g * b[r0];
            x_b[0] = z0;
            x_b[1] = z1;

            let mut pos = 2usize;
            for r in 0..m {
                if r != r0 {
                    let row = &mut inv_b[pos * p..(pos + 1) * p];
                    let rad_r = radial_col[r];
                    let ref_r = ref_col[r];
                    row[r] = 1.0;
                    row[r0] = rad_r * inv_g;
                    row[m + k0] = -rad_r * t0 - ref_r * inv_b0;
                    x_b[pos] = b[r] - rad_r * z0 - ref_r * z1;
                    pos += 1;
                }
            }
            for k in 0..s {
                if k != k0 {
                    let row = &mut inv_b[pos * p..(pos + 1) * p];
                    let ref_k = ref_col[m + k];
                    row[m + k] = -1.0;
                    row[m + k0] = ref_k * inv_b0;
                    x_b[pos] = ref_k * z1 - b[m + k];
                    pos += 1;
                }
            }
        }
        (false, false) => {
            let gamma = -radial_col[m + k0];
            let alpha = ref_col[r0];
            if !gamma.is_finite() || gamma <= 1e-12 || !alpha.is_finite() || alpha <= 1e-12 {
                return false;
            }
            let inv_g = 1.0 / gamma;
            let inv_a = 1.0 / alpha;
            let t0 = ref_col[m + k0] * inv_g * inv_a;
            if !t0.is_finite() {
                return false;
            }
            inv_b[m + k0] = -inv_g;
            inv_b[r0] = t0;
            inv_b[p + r0] = inv_a;

            let z1 = inv_a * b[r0];
            let z0 = t0 * b[r0] - inv_g * b[m + k0];
            x_b[0] = z0;
            x_b[1] = z1;

            let mut pos = 2usize;
            for r in 0..m {
                if r != r0 {
                    let row = &mut inv_b[pos * p..(pos + 1) * p];
                    let ref_r = ref_col[r];
                    row[r] = 1.0;
                    row[r0] = -ref_r * inv_a;
                    x_b[pos] = b[r] - ref_r * z1;
                    pos += 1;
                }
            }
            for k in 0..s {
                if k != k0 {
                    let row = &mut inv_b[pos * p..(pos + 1) * p];
                    let rad_k = radial_col[m + k];
                    let ref_k = ref_col[m + k];
                    row[m + k] = -1.0;
                    row[m + k0] = -rad_k * inv_g;
                    row[r0] = rad_k * t0 + ref_k * inv_a;
                    x_b[pos] = rad_k * z0 + ref_k * z1 - b[m + k];
                    pos += 1;
                }
            }
        }
    }

    inv_b[..p * p].iter().all(|v| v.is_finite()) && x_b[..p].iter().all(|v| v.is_finite())
}

/// Zero-allocation stack outcome of a fast standard-form simplex solve inside [`StandardSimplexWorkspace`].
///
/// When `status == LpStatus::Optimal`, optimal basis indices, basic primal values, and dual multipliers
/// reside directly in `ws.basis()`, `ws.x_b()`, and `ws.pi()` without heap cloning.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FastLpOutcome {
    pub status: LpStatus,
    pub objective_value: f64,
}

impl StandardSimplexWorkspace {
    pub(crate) fn new(p: usize, max_cols: usize) -> Self {
        Self {
            p,
            scratch: SimplexScratch::new(p),
            basis: vec![0usize; p],
            is_basic: vec![false; max_cols],
            c_phase1: vec![0.0_f64; max_cols],
            e_vec: vec![0.0_f64; p],
            rho: vec![0.0_f64; p],
            active_cols: Vec::with_capacity(ACTIVE_CAP),
            active_lam_cols: Vec::with_capacity(ACTIVE_CAP),
            active_extra_cols: Vec::with_capacity(32),
            in_active: vec![false; max_cols],
            active_evict_cursor: 0,
            active_rows_lam: vec![0.0_f64; p * ACTIVE_CAP],
            active_lam_inv_norm: vec![1.0_f64; ACTIVE_CAP],
            active_lam_max_inv_norm: 1.0,
            zero_cost_prefix: 0,
            unit_row: None,
            col_inv_norm: vec![1.0_f64; max_cols],
            lam_max_inv_norm: 1.0,
            active_cap: ACTIVE_CAP,
        }
    }

    /// Declares DEA Stage 1 structure so pricing folds `unit_row` (convexity row of all `1.0`s)
    /// into the threshold and skips `c[j]` loads across the zero-cost lambda prefix `0..n_lambda`.
    pub(crate) fn set_dea_pricing_structure(&mut self, n_lambda: usize, unit_row: Option<usize>) {
        self.zero_cost_prefix = n_lambda;
        self.unit_row = unit_row;
    }

    /// Computes per-column inverse L2 norms for scale-invariant steepest-direction pricing.
    pub(crate) fn update_col_norms(&mut self, q: usize, a_cols: &[f64]) {
        if self.col_inv_norm.len() < q {
            self.col_inv_norm.resize(q, 1.0);
        }
        let p = self.p;
        let mut max_lam = 0.0_f64;
        for j in 0..q {
            let col = &a_cols[j * p..(j + 1) * p];
            let sq = dot_fast4(col, col);
            let inv = if sq > 1e-24 { 1.0 / sq.sqrt() } else { 1.0 };
            self.col_inv_norm[j] = inv;
            if j < self.zero_cost_prefix && inv > max_lam {
                max_lam = inv;
            }
        }
        self.lam_max_inv_norm = if max_lam > 0.0 { max_lam } else { 1.0 };
    }

    /// Updates per-column inverse L2 norms directly from precomputed slice `inv_norms[..q]`,
    /// avoiding redundant `y` inner products when only `ref_x` changed in bootstrap loops.
    pub(crate) fn set_col_norms_from_slice(&mut self, q: usize, inv_norms: &[f64]) {
        if self.col_inv_norm.len() < q {
            self.col_inv_norm.resize(q, 1.0);
        }
        self.col_inv_norm[..q].copy_from_slice(&inv_norms[..q]);
        let mut max_lam = 0.0_f64;
        let n_lam = self.zero_cost_prefix.min(q);
        for &inv in &self.col_inv_norm[..n_lam] {
            if inv > max_lam {
                max_lam = inv;
            }
        }
        self.lam_max_inv_norm = if max_lam > 0.0 { max_lam } else { 1.0 };
    }

    #[inline]
    fn push_active_col(&mut self, col: usize, a_cols: &[f64]) {
        let p = self.p;
        self.in_active[col] = true;
        self.active_cols.push(col);
        if col < self.zero_cost_prefix {
            let slot = self.active_lam_cols.len();
            self.active_lam_cols.push(col);
            let src = &a_cols[col * p..(col + 1) * p];
            let p_scan = if self.unit_row == Some(p - 1) {
                p - 1
            } else {
                p
            };
            for r in 0..p_scan {
                self.active_rows_lam[r * ACTIVE_CAP + slot] = src[r];
            }
            let inv = self.col_inv_norm.get(col).copied().unwrap_or(1.0);
            self.active_lam_inv_norm[slot] = inv;
            if inv > self.active_lam_max_inv_norm {
                self.active_lam_max_inv_norm = inv;
            }
        } else {
            self.active_extra_cols.push(col);
        }
    }

    #[inline]
    fn admit_lam_col_dynamic(&mut self, col: usize, a_cols: &[f64]) {
        if col >= self.zero_cost_prefix || col >= self.in_active.len() || self.in_active[col] {
            return;
        }
        let max_lam_slots = self
            .active_cap
            .min(ACTIVE_CAP)
            .saturating_sub(self.active_extra_cols.len());
        if max_lam_slots == 0 {
            return;
        }
        if self.active_lam_cols.len() < max_lam_slots {
            self.push_active_col(col, a_cols);
            return;
        }
        let slot = self.active_evict_cursor % self.active_lam_cols.len();
        self.active_evict_cursor = self.active_evict_cursor.wrapping_add(1);
        let old_col = self.active_lam_cols[slot];
        if old_col < self.in_active.len() {
            self.in_active[old_col] = false;
        }
        self.in_active[col] = true;
        self.active_lam_cols[slot] = col;
        let p = self.p;
        let src = &a_cols[col * p..(col + 1) * p];
        let p_scan = if self.unit_row == Some(p - 1) {
            p - 1
        } else {
            p
        };
        for (r, &v) in src.iter().enumerate().take(p_scan) {
            self.active_rows_lam[r * ACTIVE_CAP + slot] = v;
        }
        let inv = self.col_inv_norm.get(col).copied().unwrap_or(1.0);
        let old_inv = self.active_lam_inv_norm[slot];
        self.active_lam_inv_norm[slot] = inv;
        if inv > self.active_lam_max_inv_norm {
            self.active_lam_max_inv_norm = inv;
        } else if old_inv >= self.active_lam_max_inv_norm {
            let mut m = 0.0_f64;
            for &x in &self.active_lam_inv_norm[..self.active_lam_cols.len()] {
                if x > m {
                    m = x;
                }
            }
            self.active_lam_max_inv_norm = if m > 0.0 { m } else { 1.0 };
        }
    }

    /// Resets and seeds the packed L1-resident active-column candidate set for exact two-level partial pricing.
    ///
    /// Partial pricing never approximates optimality: simplex only terminates after a full
    /// pricing scan over all `0..q` columns confirms every reduced cost is `>= -opt_tol`.
    pub(crate) fn reset_active_cols(
        &mut self,
        q: usize,
        a_cols: &[f64],
        _c: &[f64],
        seed_cols: &[usize],
    ) {
        if self.in_active.len() < q {
            self.in_active.resize(q, false);
        }
        for &col in &self.active_lam_cols {
            if col < self.in_active.len() {
                self.in_active[col] = false;
            }
        }
        for &col in &self.active_extra_cols {
            if col < self.in_active.len() {
                self.in_active[col] = false;
            }
        }
        self.active_cols.clear();
        self.active_lam_cols.clear();
        self.active_extra_cols.clear();
        self.active_evict_cursor = 0;
        self.active_lam_max_inv_norm = 0.0;
        let cap = self.active_cap.min(ACTIVE_CAP);
        for &col in seed_cols {
            if col < q && !self.in_active[col] && self.active_cols.len() < cap {
                self.push_active_col(col, a_cols);
            }
        }
        if self.active_lam_max_inv_norm <= 0.0 {
            self.active_lam_max_inv_norm = 1.0;
        }
    }

    /// Promotes optimal-basis columns `< max_col` into the packed L1-resident active candidate set,
    /// using rotating eviction once the cache reaches `ACTIVE_CAP` so active peers stay fresh.
    pub(crate) fn promote_basis_to_active(&mut self, max_col: usize, a_cols: &[f64], _c: &[f64]) {
        let p = self.p;
        let cap = self.active_cap.min(ACTIVE_CAP);
        for k in 0..p {
            let col = self.basis[k];
            if col < max_col && col < self.in_active.len() && !self.in_active[col] {
                if col < self.zero_cost_prefix {
                    self.admit_lam_col_dynamic(col, a_cols);
                } else if self.active_cols.len() < cap {
                    self.push_active_col(col, a_cols);
                }
            }
        }
    }

    #[inline(always)]
    pub(crate) fn basis(&self) -> &[usize] {
        &self.basis[..self.p]
    }

    #[inline(always)]
    pub(crate) fn x_b(&self) -> &[f64] {
        &self.scratch.x_b[..self.p]
    }

    #[inline(always)]
    pub(crate) fn pi(&self) -> &[f64] {
        &self.scratch.pi[..self.p]
    }

    fn verify_current_solution(
        &self,
        a_cols: &[f64],
        override_col: Option<(usize, &[f64])>,
        b: &[f64],
        c: &[f64],
        config: &SimplexConfig,
    ) -> FastLpOutcome {
        let p = self.p;
        let x_b = &self.scratch.x_b[..p];
        let pi = &self.scratch.pi[..p];
        let xb_inf = vec_inf_norm(x_b);
        let b_inf = vec_inf_norm(&b[..p]);
        let neg_lim = -config.verify_tol * (1.0 + xb_inf);

        let mut obj_p = 0.0_f64;
        let mut obj_p_abs = 0.0_f64;
        for k in 0..p {
            let var = self.basis[k];
            let val = x_b[k];
            if val < neg_lim || !val.is_finite() {
                return FastLpOutcome {
                    status: LpStatus::NumericalFailure,
                    objective_value: f64::NAN,
                };
            }
            let term = c[var] * val.max(0.0);
            obj_p += term;
            obj_p_abs += term.abs();
        }
        // O(p^2) primal residual check ||B x_B - b||_inf on the active basis.
        let mut primal_res = 0.0_f64;
        for r in 0..p {
            let mut lhs = 0.0_f64;
            for k in 0..p {
                let val = x_b[k].max(0.0);
                if val != 0.0 {
                    let col = get_col(self.basis[k], p, a_cols, override_col);
                    lhs += col[r] * val;
                }
            }
            let err = (lhs - b[r]).abs();
            if err > primal_res {
                primal_res = err;
            }
        }
        if !primal_res.is_finite() || primal_res > config.verify_tol * (1.0 + b_inf) {
            return FastLpOutcome {
                status: LpStatus::NumericalFailure,
                objective_value: f64::NAN,
            };
        }

        let mut obj_d = 0.0_f64;
        let mut obj_d_abs = 0.0_f64;
        for r in 0..p {
            let term = b[r] * pi[r];
            obj_d += term;
            obj_d_abs += term.abs();
        }
        let gap = (obj_p - obj_d).abs();
        let obj_scale = obj_p_abs.max(obj_d_abs);
        if !obj_p.is_finite() || gap > config.verify_tol * (1.0 + obj_scale) {
            return FastLpOutcome {
                status: LpStatus::NumericalFailure,
                objective_value: f64::NAN,
            };
        }
        FastLpOutcome {
            status: LpStatus::Optimal,
            objective_value: obj_p,
        }
    }

    /// Accelerated warm-start solve using optional shared read-only row-major `a_rows`
    /// (for 4-wide vertical SIMD full pricing), optional single-column override `override_col`
    /// (eliminating per-thread matrix cloning in multi-threaded DEA), optional analytic
    /// closed-form initial basis inverse `analytic_basis`, and optional packed two-level
    /// exact active-column candidate pricing.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_warm_basis_fast(
        &mut self,
        q: usize,
        a_cols: &[f64],
        a_rows: Option<&[f64]>,
        override_col: Option<(usize, &[f64])>,
        b: &[f64],
        c: &[f64],
        init_basis: &[usize],
        config: &SimplexConfig,
        use_active_pricing: bool,
        use_col_norms: bool,
        analytic_basis: Option<DeaAnalyticBasis>,
    ) -> Result<FastLpOutcome> {
        let p = self.p;
        if self.is_basic.len() < q {
            self.is_basic.resize(q, false);
        }
        self.is_basic[..q].fill(false);
        for (k, &col) in init_basis.iter().enumerate().take(p) {
            self.basis[k] = col;
            self.is_basic[col] = true;
        }

        let active_opt = if use_active_pricing && q > 32 && !self.active_cols.is_empty() {
            Some(ActiveCacheView {
                lam_cols: &self.active_lam_cols,
                extra_cols: &self.active_extra_cols,
                rows_lam: &self.active_rows_lam,
                lam_inv_norm: &self.active_lam_inv_norm,
                lam_max_inv_norm: self.active_lam_max_inv_norm,
                zero_cost_prefix: self.zero_cost_prefix,
                unit_row: self.unit_row,
            })
        } else {
            None
        };
        let norm_opt = if use_col_norms && self.col_inv_norm.len() >= q {
            Some(&self.col_inv_norm[..q])
        } else {
            None
        };

        let (kstatus, _iters) = run_revised_simplex_core(
            p,
            q,
            a_cols,
            a_rows,
            override_col,
            b,
            c,
            &mut self.basis,
            &mut self.is_basic[..q],
            config,
            config.max_iterations,
            &mut self.scratch,
            active_opt,
            norm_opt,
            self.zero_cost_prefix,
            self.unit_row,
            self.lam_max_inv_norm,
            analytic_basis,
        )?;

        Ok(match kstatus {
            KernelStatus::Optimal => {
                self.verify_current_solution(a_cols, override_col, b, c, config)
            }
            KernelStatus::Unbounded => FastLpOutcome {
                status: LpStatus::Unbounded,
                objective_value: f64::NEG_INFINITY,
            },
            KernelStatus::MaxIterations => FastLpOutcome {
                status: LpStatus::MaxIterations,
                objective_value: f64::NAN,
            },
            KernelStatus::NumericalFailure => FastLpOutcome {
                status: LpStatus::NumericalFailure,
                objective_value: f64::NAN,
            },
        })
    }

    /// Solves a flat column-major standard-form LP $\min c^\top z$ s.t. $A z = b, z \ge 0$ (`b >= 0`)
    /// using Two-Phase Revised Simplex with zero heap allocations.
    ///
    /// `a_cols` must have capacity `p * (q_struct + n_art)` where columns `q_struct..q_total`
    /// already contain `+e_r` unit artificial columns for rows without a `+e_r` slack in `slack_basis_col`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_two_phase_flat(
        &mut self,
        q_struct: usize,
        q_total: usize,
        a_cols: &[f64],
        a_rows_struct: Option<&[f64]>,
        override_col: Option<(usize, &[f64])>,
        b: &[f64],
        c: &[f64],
        init_basis: &[usize],
        config: &SimplexConfig,
        use_active_pricing: bool,
    ) -> Result<FastLpOutcome> {
        let p = self.p;
        if self.is_basic.len() < q_total {
            self.is_basic.resize(q_total, false);
        }
        if self.c_phase1.len() < q_total {
            self.c_phase1.resize(q_total, 0.0);
        }
        self.is_basic[..q_total].fill(false);
        for (k, &col) in init_basis.iter().enumerate().take(p) {
            self.basis[k] = col;
            self.is_basic[col] = true;
        }

        let mut total_iters = 0usize;
        if q_total > q_struct {
            self.c_phase1[..q_struct].fill(0.0);
            self.c_phase1[q_struct..q_total].fill(1.0);
            let (p1_status, p1_iters) = run_revised_simplex_core(
                p,
                q_total,
                a_cols,
                None,
                override_col,
                b,
                &self.c_phase1[..q_total],
                &mut self.basis,
                &mut self.is_basic[..q_total],
                config,
                config.max_iterations,
                &mut self.scratch,
                None,
                None,
                0,
                None,
                1.0,
                None,
            )?;
            total_iters += p1_iters;
            match p1_status {
                KernelStatus::Optimal => {}
                KernelStatus::MaxIterations => {
                    return Ok(FastLpOutcome {
                        status: LpStatus::MaxIterations,
                        objective_value: f64::NAN,
                    });
                }
                KernelStatus::Unbounded | KernelStatus::NumericalFailure => {
                    return Ok(FastLpOutcome {
                        status: LpStatus::NumericalFailure,
                        objective_value: f64::NAN,
                    });
                }
            }

            let mut art_sum = 0.0_f64;
            for k in 0..p {
                if self.basis[k] >= q_struct {
                    art_sum += self.scratch.x_b[k].max(0.0);
                }
            }
            let b_inf = vec_inf_norm(&b[..p]);
            if art_sum > config.feasibility_tol * (1.0 + b_inf) * 10.0 {
                return Ok(FastLpOutcome {
                    status: LpStatus::Infeasible,
                    objective_value: f64::NAN,
                });
            }

            // Pivot out any zero-valued artificial variables remaining in basis.
            if factorize_basis_into(
                p,
                a_cols,
                override_col,
                &self.basis,
                &mut self.scratch.b_mat,
                &mut self.scratch.lu,
            )
            .is_err()
            {
                return Ok(FastLpOutcome {
                    status: LpStatus::NumericalFailure,
                    objective_value: f64::NAN,
                });
            }
            for k in 0..p {
                if self.basis[k] >= q_struct {
                    self.e_vec.fill(0.0);
                    self.e_vec[k] = 1.0;
                    if self
                        .scratch
                        .lu
                        .solve_transpose_into(
                            &self.e_vec,
                            &mut self.scratch.btran_work,
                            &mut self.rho,
                        )
                        .is_err()
                    {
                        return Ok(FastLpOutcome {
                            status: LpStatus::NumericalFailure,
                            objective_value: f64::NAN,
                        });
                    }
                    let mut best_j: Option<usize> = None;
                    let mut best_piv = config.pivot_tol;
                    for j in 0..q_struct {
                        if self.is_basic[j] {
                            continue;
                        }
                        let col = get_col(j, p, a_cols, override_col);
                        let av = dot_fast4(&self.rho, col).abs();
                        if av > best_piv {
                            best_piv = av;
                            best_j = Some(j);
                        }
                    }
                    if let Some(j_enter) = best_j {
                        let old_art = self.basis[k];
                        self.is_basic[old_art] = false;
                        self.is_basic[j_enter] = true;
                        self.basis[k] = j_enter;
                        if factorize_basis_into(
                            p,
                            a_cols,
                            override_col,
                            &self.basis,
                            &mut self.scratch.b_mat,
                            &mut self.scratch.lu,
                        )
                        .is_err()
                        {
                            return Ok(FastLpOutcome {
                                status: LpStatus::NumericalFailure,
                                objective_value: f64::NAN,
                            });
                        }
                    } else {
                        return Ok(FastLpOutcome {
                            status: LpStatus::NumericalFailure,
                            objective_value: f64::NAN,
                        });
                    }
                }
            }
        }

        let active_opt = if use_active_pricing && q_struct > 32 && !self.active_cols.is_empty() {
            Some(ActiveCacheView {
                lam_cols: &self.active_lam_cols,
                extra_cols: &self.active_extra_cols,
                rows_lam: &self.active_rows_lam,
                lam_inv_norm: &self.active_lam_inv_norm,
                lam_max_inv_norm: self.active_lam_max_inv_norm,
                zero_cost_prefix: self.zero_cost_prefix,
                unit_row: self.unit_row,
            })
        } else {
            None
        };

        let rem = config.max_iterations.saturating_sub(total_iters);
        let (p2_status, _p2_iters) = run_revised_simplex_core(
            p,
            q_struct,
            &a_cols[..p * q_struct],
            a_rows_struct,
            override_col,
            b,
            c,
            &mut self.basis,
            &mut self.is_basic[..q_struct],
            config,
            rem,
            &mut self.scratch,
            active_opt,
            None,
            self.zero_cost_prefix,
            self.unit_row,
            self.lam_max_inv_norm,
            None,
        )?;

        Ok(match p2_status {
            KernelStatus::Optimal => {
                self.verify_current_solution(&a_cols[..p * q_struct], override_col, b, c, config)
            }
            KernelStatus::Unbounded => FastLpOutcome {
                status: LpStatus::Unbounded,
                objective_value: f64::NEG_INFINITY,
            },
            KernelStatus::MaxIterations => FastLpOutcome {
                status: LpStatus::MaxIterations,
                objective_value: f64::NAN,
            },
            KernelStatus::NumericalFailure => FastLpOutcome {
                status: LpStatus::NumericalFailure,
                objective_value: f64::NAN,
            },
        })
    }
}

struct ActiveCacheView<'a> {
    lam_cols: &'a [usize],
    extra_cols: &'a [usize],
    rows_lam: &'a [f64],
    lam_inv_norm: &'a [f64],
    lam_max_inv_norm: f64,
    zero_cost_prefix: usize,
    unit_row: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KernelStatus {
    Optimal,
    Unbounded,
    MaxIterations,
    NumericalFailure,
}

pub(crate) struct SimplexScratch {
    pub(crate) lu: LuFactorization,
    pub(crate) b_mat: Vec<f64>,
    /// Explicit row-major basis inverse $B^{-1}$ (`p * p`) for fast Sherman-Morrison rank-1 updates (`p <= 32`).
    pub(crate) inv_b: Vec<f64>,
    pub(crate) inv_e: Vec<f64>,
    pub(crate) inv_col: Vec<f64>,
    pub(crate) pi_check: Vec<f64>,
    pub(crate) c_b: Vec<f64>,
    pub(crate) pi: Vec<f64>,
    pub(crate) btran_work: Vec<f64>,
    pub(crate) btran_w: Vec<f64>,
    pub(crate) d: Vec<f64>,
    pub(crate) x_b: Vec<f64>,
    /// Flat PFI eta leave-row indices for `p > 32`.
    eta_rows: Vec<usize>,
    /// Flat contiguous PFI eta columns (`eta_rows.len() * p`) for `p > 32` (zero inner `Vec`s).
    eta_cols: Vec<f64>,
}

impl SimplexScratch {
    pub(crate) fn new(p: usize) -> Self {
        Self {
            lu: LuFactorization::empty_with_capacity(p),
            b_mat: vec![0.0; p * p],
            inv_b: vec![0.0; p * p],
            inv_e: vec![0.0; p],
            inv_col: vec![0.0; p],
            pi_check: vec![0.0; p],
            c_b: vec![0.0; p],
            pi: vec![0.0; p],
            btran_work: vec![0.0; p],
            btran_w: vec![0.0; p],
            d: vec![0.0; p],
            x_b: vec![0.0; p],
            eta_rows: Vec::with_capacity(32),
            eta_cols: Vec::with_capacity(32 * p),
        }
    }

    #[inline(always)]
    fn clear_etas(&mut self) {
        self.eta_rows.clear();
        self.eta_cols.clear();
    }
}

#[inline(always)]
fn get_col<'a>(
    col_idx: usize,
    p: usize,
    a_cols: &'a [f64],
    override_col: Option<(usize, &'a [f64])>,
) -> &'a [f64] {
    if let Some((ov_idx, ov_slice)) = override_col {
        if col_idx == ov_idx {
            return ov_slice;
        }
    }
    &a_cols[col_idx * p..(col_idx + 1) * p]
}

fn empty_status_solution(
    status: LpStatus,
    n_orig: usize,
    p_orig: usize,
    iterations: usize,
    phase1_iterations: usize,
) -> LpSolution {
    LpSolution {
        status,
        objective_value: f64::NAN,
        primal: vec![0.0; n_orig],
        dual: vec![0.0; p_orig],
        reduced_costs: vec![0.0; n_orig],
        basis: Vec::new(),
        iterations,
        phase1_iterations,
        primal_residual: f64::NAN,
        dual_residual: f64::NAN,
        duality_gap: f64::NAN,
    }
}

pub(crate) fn vec_inf_norm(v: &[f64]) -> f64 {
    let mut m = 0.0_f64;
    for &x in v {
        let ax = x.abs();
        if ax > m {
            m = ax;
        }
    }
    m
}

fn ruiz_equilibrate(
    p: usize,
    q: usize,
    a_cols: &mut [f64],
    d_r: &mut [f64],
    d_c: &mut [f64],
    max_iters: usize,
) {
    let mut row_max = vec![0.0_f64; p];
    let mut col_max = vec![0.0_f64; q];
    for _ in 0..max_iters {
        row_max.fill(0.0);
        for j in 0..q {
            let col = &a_cols[j * p..(j + 1) * p];
            for r in 0..p {
                let av = col[r].abs();
                if av > row_max[r] {
                    row_max[r] = av;
                }
            }
        }
        let mut max_row_dev = 0.0_f64;
        for r in 0..p {
            let rn = row_max[r];
            if rn > 0.0 {
                let dev = (1.0 - rn).abs();
                if dev > max_row_dev {
                    max_row_dev = dev;
                }
                let scale = 1.0 / rn.sqrt();
                d_r[r] *= scale;
                for j in 0..q {
                    a_cols[j * p + r] *= scale;
                }
            }
        }

        let mut max_col_dev = 0.0_f64;
        for j in 0..q {
            let col = &mut a_cols[j * p..(j + 1) * p];
            let mut cn = 0.0_f64;
            for &v in col.iter() {
                let av = v.abs();
                if av > cn {
                    cn = av;
                }
            }
            col_max[j] = cn;
            if cn > 0.0 {
                let dev = (1.0 - cn).abs();
                if dev > max_col_dev {
                    max_col_dev = dev;
                }
                let scale = 1.0 / cn.sqrt();
                d_c[j] *= scale;
                for v in col.iter_mut() {
                    *v *= scale;
                }
            }
        }

        if max_row_dev < 1e-6 && max_col_dev < 1e-6 {
            break;
        }
    }
}

pub(crate) fn factorize_basis_into(
    p: usize,
    a_cols: &[f64],
    override_col: Option<(usize, &[f64])>,
    basis: &[usize],
    b_mat: &mut [f64],
    lu: &mut LuFactorization,
) -> Result<()> {
    for (k, &col_idx) in basis.iter().enumerate().take(p) {
        let col = get_col(col_idx, p, a_cols, override_col);
        for r in 0..p {
            b_mat[r * p + k] = col[r];
        }
    }
    lu.factorize_slice_into(p, b_mat)
}

/// Builds the explicit row-major inverse $B^{-1}$ directly from the current LU factor
/// inside `ws` with zero heap allocations.
pub(crate) fn rebuild_inv_b_from_lu(p: usize, ws: &mut SimplexScratch) -> Result<()> {
    ws.inv_e.fill(0.0);
    for j in 0..p {
        ws.inv_e[j] = 1.0;
        ws.lu.solve_into(&ws.inv_e, &mut ws.inv_col)?;
        ws.inv_e[j] = 0.0;
        for i in 0..p {
            ws.inv_b[i * p + j] = ws.inv_col[i];
        }
    }
    Ok(())
}

/// Computes $d = B^{-1} a_{\text{enter}}$ for row-major $B^{-1}$ (`p x p`).
#[inline]
pub(crate) fn ftran_from_inv_b(p: usize, inv_b: &[f64], col: &[f64], d: &mut [f64]) {
    match p {
        6 => {
            let [a0, a1, a2, a3, a4, a5] = [col[0], col[1], col[2], col[3], col[4], col[5]];
            for i in 0..6 {
                let r = &inv_b[i * 6..i * 6 + 6];
                d[i] =
                    ((r[0] * a0 + r[1] * a1) + (r[2] * a2 + r[3] * a3)) + (r[4] * a4 + r[5] * a5);
            }
        }
        7 => {
            let [a0, a1, a2, a3, a4, a5, a6] =
                [col[0], col[1], col[2], col[3], col[4], col[5], col[6]];
            for i in 0..7 {
                let r = &inv_b[i * 7..i * 7 + 7];
                d[i] = ((r[0] * a0 + r[1] * a1) + (r[2] * a2 + r[3] * a3))
                    + ((r[4] * a4 + r[5] * a5) + r[6] * a6);
            }
        }
        8 => {
            let [a0, a1, a2, a3, a4, a5, a6, a7] = [
                col[0], col[1], col[2], col[3], col[4], col[5], col[6], col[7],
            ];
            for i in 0..8 {
                let r = &inv_b[i * 8..i * 8 + 8];
                d[i] = ((r[0] * a0 + r[1] * a1) + (r[2] * a2 + r[3] * a3))
                    + ((r[4] * a4 + r[5] * a5) + (r[6] * a6 + r[7] * a7));
            }
        }
        _ => {
            for (i, slot) in d.iter_mut().enumerate().take(p) {
                *slot = dot_fast4(&inv_b[i * p..(i + 1) * p], col);
            }
        }
    }
}

/// Computes $\pi = (c_B^\top B^{-1})^\top$ with zero-skipping so single-nonzero DEA cost
/// vectors execute as a single contiguous row copy/negation.
#[inline]
pub(crate) fn btran_from_inv_b(
    p: usize,
    inv_b: &[f64],
    basis: &[usize],
    c: &[f64],
    pi: &mut [f64],
) {
    let mut initialized = false;
    for (k, &col_idx) in basis.iter().enumerate().take(p) {
        let ck = c[col_idx];
        if ck == 0.0 {
            continue;
        }
        let row = &inv_b[k * p..(k + 1) * p];
        if !initialized {
            if ck == 1.0 {
                pi[..p].copy_from_slice(row);
            } else if ck == -1.0 {
                for (dst, &src) in pi[..p].iter_mut().zip(row.iter()) {
                    *dst = -src;
                }
            } else {
                for (dst, &src) in pi[..p].iter_mut().zip(row.iter()) {
                    *dst = ck * src;
                }
            }
            initialized = true;
        } else if ck == 1.0 {
            for (dst, &src) in pi[..p].iter_mut().zip(row.iter()) {
                *dst += src;
            }
        } else if ck == -1.0 {
            for (dst, &src) in pi[..p].iter_mut().zip(row.iter()) {
                *dst -= src;
            }
        } else {
            axpy_pos_fast4(ck, row, &mut pi[..p]);
        }
    }
    if !initialized {
        pi[..p].fill(0.0);
    }
}

/// Applies Sherman-Morrison rank-1 inverse update to row-major $B^{-1}$ after pivoting
/// column `enter` into basis position `leave_row`.
#[inline]
pub(crate) fn sherman_morrison_update_inv_b(
    p: usize,
    inv_b: &mut [f64],
    d: &[f64],
    leave_row: usize,
) {
    let inv_piv = 1.0 / d[leave_row];
    let r_off = leave_row * p;
    for v in &mut inv_b[r_off..r_off + p] {
        *v *= inv_piv;
    }
    let (upper, lower) = inv_b.split_at_mut(r_off);
    let (row_r, below) = lower.split_at_mut(p);
    match p {
        6 => {
            let [r0, r1, r2, r3, r4, r5] =
                [row_r[0], row_r[1], row_r[2], row_r[3], row_r[4], row_r[5]];
            for i in 0..leave_row {
                let di = d[i];
                if di != 0.0 {
                    let row = &mut upper[i * 6..i * 6 + 6];
                    row[0] -= di * r0;
                    row[1] -= di * r1;
                    row[2] -= di * r2;
                    row[3] -= di * r3;
                    row[4] -= di * r4;
                    row[5] -= di * r5;
                }
            }
            for (i, &di) in d.iter().enumerate().take(6).skip(leave_row + 1) {
                if di != 0.0 {
                    let bi = (i - leave_row - 1) * 6;
                    let row = &mut below[bi..bi + 6];
                    row[0] -= di * r0;
                    row[1] -= di * r1;
                    row[2] -= di * r2;
                    row[3] -= di * r3;
                    row[4] -= di * r4;
                    row[5] -= di * r5;
                }
            }
        }
        7 => {
            let [r0, r1, r2, r3, r4, r5, r6] = [
                row_r[0], row_r[1], row_r[2], row_r[3], row_r[4], row_r[5], row_r[6],
            ];
            for i in 0..leave_row {
                let di = d[i];
                if di != 0.0 {
                    let row = &mut upper[i * 7..i * 7 + 7];
                    row[0] -= di * r0;
                    row[1] -= di * r1;
                    row[2] -= di * r2;
                    row[3] -= di * r3;
                    row[4] -= di * r4;
                    row[5] -= di * r5;
                    row[6] -= di * r6;
                }
            }
            for (i, &di) in d.iter().enumerate().take(7).skip(leave_row + 1) {
                if di != 0.0 {
                    let bi = (i - leave_row - 1) * 7;
                    let row = &mut below[bi..bi + 7];
                    row[0] -= di * r0;
                    row[1] -= di * r1;
                    row[2] -= di * r2;
                    row[3] -= di * r3;
                    row[4] -= di * r4;
                    row[5] -= di * r5;
                    row[6] -= di * r6;
                }
            }
        }
        8 => {
            let [r0, r1, r2, r3, r4, r5, r6, r7] = [
                row_r[0], row_r[1], row_r[2], row_r[3], row_r[4], row_r[5], row_r[6], row_r[7],
            ];
            for i in 0..leave_row {
                let di = d[i];
                if di != 0.0 {
                    let row = &mut upper[i * 8..i * 8 + 8];
                    row[0] -= di * r0;
                    row[1] -= di * r1;
                    row[2] -= di * r2;
                    row[3] -= di * r3;
                    row[4] -= di * r4;
                    row[5] -= di * r5;
                    row[6] -= di * r6;
                    row[7] -= di * r7;
                }
            }
            for (i, &di) in d.iter().enumerate().take(8).skip(leave_row + 1) {
                if di != 0.0 {
                    let bi = (i - leave_row - 1) * 8;
                    let row = &mut below[bi..bi + 8];
                    row[0] -= di * r0;
                    row[1] -= di * r1;
                    row[2] -= di * r2;
                    row[3] -= di * r3;
                    row[4] -= di * r4;
                    row[5] -= di * r5;
                    row[6] -= di * r6;
                    row[7] -= di * r7;
                }
            }
        }
        _ => {
            for i in 0..leave_row {
                let di = d[i];
                if di != 0.0 {
                    axpy_neg_fast4(di, row_r, &mut upper[i * p..(i + 1) * p]);
                }
            }
            for (i, &di) in d.iter().enumerate().take(p).skip(leave_row + 1) {
                if di != 0.0 {
                    let bi = (i - leave_row - 1) * p;
                    axpy_neg_fast4(di, row_r, &mut below[bi..bi + p]);
                }
            }
        }
    }
}

fn apply_ftran(
    p: usize,
    lu: &LuFactorization,
    eta_rows: &[usize],
    eta_cols: &[f64],
    rhs: &[f64],
    out: &mut [f64],
) -> Result<()> {
    lu.solve_into(rhs, out)?;
    for (idx, &r) in eta_rows.iter().enumerate() {
        let ecol = &eta_cols[idx * p..(idx + 1) * p];
        let piv = ecol[r];
        let alpha = out[r] / piv;
        if !alpha.is_finite() {
            return Err(BankdeaError::SingularMatrix {
                context: "PFI FTRAN",
            });
        }
        axpy_neg_fast4(alpha, ecol, out);
        out[r] = alpha;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_btran(
    p: usize,
    lu: &LuFactorization,
    eta_rows: &[usize],
    eta_cols: &[f64],
    c_b: &[f64],
    w_buf: &mut [f64],
    work: &mut [f64],
    pi: &mut [f64],
) -> Result<()> {
    if eta_rows.is_empty() {
        return lu.solve_transpose_into(c_b, work, pi);
    }
    w_buf.copy_from_slice(c_b);
    for (idx, &r) in eta_rows.iter().enumerate().rev() {
        let ecol = &eta_cols[idx * p..(idx + 1) * p];
        let piv = ecol[r];
        let full_dot = dot_fast4(ecol, w_buf);
        let sum = w_buf[r] - (full_dot - piv * w_buf[r]);
        let val = sum / piv;
        if !val.is_finite() {
            return Err(BankdeaError::SingularMatrix {
                context: "PFI BTRAN",
            });
        }
        w_buf[r] = val;
    }
    lu.solve_transpose_into(w_buf, work, pi)
}

#[allow(clippy::too_many_arguments)]
fn run_revised_simplex(
    p: usize,
    q: usize,
    a_cols: &[f64],
    b: &[f64],
    c: &[f64],
    basis: &mut [usize],
    is_basic: &mut [bool],
    config: &SimplexConfig,
    max_iters: usize,
    ws: &mut SimplexScratch,
) -> Result<(KernelStatus, usize)> {
    run_revised_simplex_core(
        p, q, a_cols, None, None, b, c, basis, is_basic, config, max_iters, ws, None, None, 0,
        None, 1.0, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_revised_simplex_core(
    p: usize,
    q: usize,
    a_cols: &[f64],
    a_rows: Option<&[f64]>,
    override_col: Option<(usize, &[f64])>,
    b: &[f64],
    c: &[f64],
    basis: &mut [usize],
    is_basic: &mut [bool],
    config: &SimplexConfig,
    max_iters: usize,
    ws: &mut SimplexScratch,
    active: Option<ActiveCacheView<'_>>,
    col_inv_norm: Option<&[f64]>,
    zero_cost_prefix: usize,
    unit_row: Option<usize>,
    lam_max_inv_norm: f64,
    analytic_basis: Option<DeaAnalyticBasis>,
) -> Result<(KernelStatus, usize)> {
    ws.clear_etas();
    let use_explicit_inv = p <= 32;
    let mut inv_updates = 0usize;

    let b_inf = vec_inf_norm(&b[..p]);
    let feas_tol = config.feasibility_tol * (1.0 + b_inf);
    let neg_clamp = -100.0 * feas_tol;

    let analytic_ok = if use_explicit_inv {
        if let (Some(spec), Some((_, rad_col))) = (analytic_basis, override_col) {
            init_dea_basis_inv_and_xb(
                spec,
                p,
                a_cols,
                rad_col,
                &b[..p],
                &mut ws.inv_b,
                &mut ws.x_b,
            )
        } else {
            false
        }
    } else {
        false
    };
    if !analytic_ok {
        if factorize_basis_into(p, a_cols, override_col, basis, &mut ws.b_mat, &mut ws.lu).is_err()
        {
            return Ok((KernelStatus::NumericalFailure, 0));
        }
        if ws.lu.solve_into(&b[..p], &mut ws.x_b).is_err() {
            return Ok((KernelStatus::NumericalFailure, 0));
        }
        // Check primal feasibility BEFORE rebuilding explicit B^-1 (skips wasted p x p solves
        // when a warm-start basis is infeasible in a perturbed bootstrap pseudo-dataset).
        for v in ws.x_b.iter_mut() {
            if *v < 0.0 && *v >= neg_clamp {
                *v = 0.0;
            } else if *v < neg_clamp {
                return Ok((KernelStatus::NumericalFailure, 0));
            }
        }
        if use_explicit_inv && rebuild_inv_b_from_lu(p, ws).is_err() {
            return Ok((KernelStatus::NumericalFailure, 0));
        }
    } else {
        for v in ws.x_b.iter_mut() {
            if *v < 0.0 && *v >= neg_clamp {
                *v = 0.0;
            } else if *v < neg_clamp {
                return Ok((KernelStatus::NumericalFailure, 0));
            }
        }
    }

    let c_inf = vec_inf_norm(&c[..q]);
    let refactor_freq = config.refactor_frequency.max(1);
    let mut stall_count = 0usize;
    let mut iters = 0usize;

    loop {
        // 1. BTRAN: solve B^T pi = c_B.
        if use_explicit_inv {
            btran_from_inv_b(p, &ws.inv_b, basis, c, &mut ws.pi);
        } else {
            for k in 0..p {
                ws.c_b[k] = c[basis[k]];
            }
            if apply_btran(
                p,
                &ws.lu,
                &ws.eta_rows,
                &ws.eta_cols,
                &ws.c_b,
                &mut ws.btran_w,
                &mut ws.btran_work,
                &mut ws.pi,
            )
            .is_err()
            {
                if !ws.eta_rows.is_empty() {
                    ws.clear_etas();
                    if factorize_basis_into(
                        p,
                        a_cols,
                        override_col,
                        basis,
                        &mut ws.b_mat,
                        &mut ws.lu,
                    )
                    .is_err()
                        || ws.lu.solve_into(&b[..p], &mut ws.x_b).is_err()
                        || ws
                            .lu
                            .solve_transpose_into(&ws.c_b, &mut ws.btran_work, &mut ws.pi)
                            .is_err()
                    {
                        return Ok((KernelStatus::NumericalFailure, iters));
                    }
                } else {
                    return Ok((KernelStatus::NumericalFailure, iters));
                }
            }
        }

        // 2. Pricing: find entering non-basic column with negative reduced cost.
        let pi_slice = &ws.pi[..p];
        let pi_inf = vec_inf_norm(pi_slice);
        let opt_tol = config.optimality_tol * (1.0 + c_inf.max(pi_inf));
        let use_bland = stall_count >= config.stall_limit;

        let mut enter_col: Option<usize> = None;

        if use_bland {
            if let Some(rows) = a_rows {
                enter_col = price_bland_fast_rows(
                    p,
                    q,
                    rows,
                    c,
                    pi_slice,
                    is_basic,
                    opt_tol,
                    override_col,
                    zero_cost_prefix,
                    unit_row,
                );
            } else {
                for j in 0..q {
                    if is_basic[j] {
                        continue;
                    }
                    let col = get_col(j, p, a_cols, override_col);
                    let rc = c[j] - dot_fast4(pi_slice, col);
                    if rc < -opt_tol {
                        enter_col = Some(j);
                        break;
                    }
                }
            }
        } else {
            let mut best_score = 0.0_f64;
            // Level-1 exact L1-resident SIMD candidate-list pricing.
            if let Some(ref act) = active {
                price_active_rows_simd(
                    p,
                    act,
                    a_cols,
                    override_col,
                    c,
                    pi_slice,
                    is_basic,
                    opt_tol,
                    col_inv_norm,
                    &mut best_score,
                    &mut enter_col,
                );
            }

            // Level-2 full pricing pass (always required before optimality is declared).
            if enter_col.is_none() {
                if let Some(rows) = a_rows {
                    if let Some(norms) = col_inv_norm {
                        price_rows_normalized(
                            p,
                            q,
                            rows,
                            c,
                            norms,
                            pi_slice,
                            is_basic,
                            opt_tol,
                            override_col,
                            zero_cost_prefix,
                            unit_row,
                            lam_max_inv_norm,
                            &mut best_score,
                            &mut enter_col,
                        );
                    } else {
                        let mut best_rc = -opt_tol;
                        price_dantzig_fast_rows(
                            p,
                            q,
                            rows,
                            c,
                            pi_slice,
                            is_basic,
                            override_col,
                            zero_cost_prefix,
                            unit_row,
                            &mut best_rc,
                            &mut enter_col,
                        );
                    }
                } else {
                    let mut best_rc = -opt_tol;
                    price_dantzig_fast(
                        p,
                        q,
                        a_cols,
                        override_col,
                        c,
                        pi_slice,
                        is_basic,
                        &mut best_rc,
                        &mut enter_col,
                    );
                }
            }
        }

        let Some(enter_j) = enter_col else {
            if use_explicit_inv {
                if inv_updates > 0 {
                    // Fresh LU verification of x_b and pi after rank-1 updates.
                    if factorize_basis_into(
                        p,
                        a_cols,
                        override_col,
                        basis,
                        &mut ws.b_mat,
                        &mut ws.lu,
                    )
                    .is_err()
                        || ws.lu.solve_into(&b[..p], &mut ws.x_b).is_err()
                    {
                        return Ok((KernelStatus::NumericalFailure, iters));
                    }
                    for v in ws.x_b.iter_mut() {
                        if *v < 0.0 && *v >= neg_clamp {
                            *v = 0.0;
                        } else if *v < neg_clamp {
                            return Ok((KernelStatus::NumericalFailure, iters));
                        }
                    }
                    for k in 0..p {
                        ws.c_b[k] = c[basis[k]];
                    }
                    if ws
                        .lu
                        .solve_transpose_into(&ws.c_b, &mut ws.btran_work, &mut ws.pi_check)
                        .is_err()
                    {
                        return Ok((KernelStatus::NumericalFailure, iters));
                    }
                    let mut pi_drift = 0.0_f64;
                    for r in 0..p {
                        let d = (ws.pi_check[r] - ws.pi[r]).abs();
                        if d > pi_drift {
                            pi_drift = d;
                        }
                    }
                    ws.pi.copy_from_slice(&ws.pi_check);
                    inv_updates = 0;
                    if pi_drift > 1e-12 * (1.0 + pi_inf) {
                        if rebuild_inv_b_from_lu(p, ws).is_err() {
                            return Ok((KernelStatus::NumericalFailure, iters));
                        }
                        continue;
                    }
                }
                return Ok((KernelStatus::Optimal, iters));
            }
            // If we used PFI eta updates, do one fresh refactorization check before claiming optimal.
            if !ws.eta_rows.is_empty() {
                ws.clear_etas();
                if factorize_basis_into(p, a_cols, override_col, basis, &mut ws.b_mat, &mut ws.lu)
                    .is_err()
                    || ws.lu.solve_into(&b[..p], &mut ws.x_b).is_err()
                {
                    return Ok((KernelStatus::NumericalFailure, iters));
                }
                continue;
            }
            return Ok((KernelStatus::Optimal, iters));
        };

        if iters >= max_iters {
            return Ok((KernelStatus::MaxIterations, iters));
        }

        // 3. FTRAN: solve B d = a_enter.
        let col_enter = get_col(enter_j, p, a_cols, override_col);
        if use_explicit_inv {
            ftran_from_inv_b(p, &ws.inv_b, col_enter, &mut ws.d);
        } else if apply_ftran(p, &ws.lu, &ws.eta_rows, &ws.eta_cols, col_enter, &mut ws.d).is_err()
        {
            return Ok((KernelStatus::NumericalFailure, iters));
        }

        // 4. Ratio test (Harris two-pass in standard mode, Bland smallest-index under stall).
        let mut d_max = 0.0_f64;
        for &dk in &ws.d {
            if dk > d_max {
                d_max = dk;
            }
        }
        if d_max <= config.pivot_tol {
            // Verify with fresh LU before declaring unbounded.
            if use_explicit_inv && inv_updates > 0 {
                inv_updates = 0;
                if factorize_basis_into(p, a_cols, override_col, basis, &mut ws.b_mat, &mut ws.lu)
                    .is_err()
                    || ws.lu.solve_into(&b[..p], &mut ws.x_b).is_err()
                    || rebuild_inv_b_from_lu(p, ws).is_err()
                {
                    return Ok((KernelStatus::NumericalFailure, iters));
                }
                continue;
            }
            if !ws.eta_rows.is_empty() {
                ws.clear_etas();
                if factorize_basis_into(p, a_cols, override_col, basis, &mut ws.b_mat, &mut ws.lu)
                    .is_err()
                    || ws.lu.solve_into(&b[..p], &mut ws.x_b).is_err()
                {
                    return Ok((KernelStatus::NumericalFailure, iters));
                }
                continue;
            }
            return Ok((KernelStatus::Unbounded, iters));
        }

        let leave_row = if use_bland {
            let mut min_ratio = f64::INFINITY;
            for k in 0..p {
                let dk = ws.d[k];
                if dk > config.pivot_tol {
                    let ratio = ws.x_b[k].max(0.0) / dk;
                    if ratio < min_ratio {
                        min_ratio = ratio;
                    }
                }
            }
            let tie_tol = 1e-12 * (1.0 + min_ratio);
            let mut chosen = 0usize;
            let mut best_var = usize::MAX;
            for k in 0..p {
                let dk = ws.d[k];
                if dk > config.pivot_tol {
                    let ratio = ws.x_b[k].max(0.0) / dk;
                    if ratio <= min_ratio + tie_tol && basis[k] < best_var {
                        best_var = basis[k];
                        chosen = k;
                    }
                }
            }
            chosen
        } else if use_explicit_inv {
            // Single-pass Harris (1973) two-pass ratio test caching x_b[k]/d[k] on the stack
            // to eliminate redundant f64 divisions per simplex pivot (p <= 32).
            let mut ratios = [0.0_f64; 32];
            let mut theta_max = f64::INFINITY;
            for k in 0..p {
                let dk = ws.d[k];
                if dk > config.pivot_tol {
                    let xk = ws.x_b[k].max(0.0);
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
                let dk = ws.d[k];
                if dk > config.pivot_tol && ratios[k] <= theta_max && dk > best_piv {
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
                        if ws.d[k] > config.pivot_tol && ratios[k] < best_ratio {
                            best_ratio = ratios[k];
                            best_k = k;
                        }
                    }
                    best_k
                }
            }
        } else {
            // Harris (1973) two-pass ratio test (scale-consistent feasibility tolerance).
            let mut theta_max = f64::INFINITY;
            for k in 0..p {
                let dk = ws.d[k];
                if dk > config.pivot_tol {
                    let relaxed = (ws.x_b[k].max(0.0) + feas_tol) / dk;
                    if relaxed < theta_max {
                        theta_max = relaxed;
                    }
                }
            }
            let mut chosen: Option<usize> = None;
            let mut best_piv = 0.0_f64;
            for k in 0..p {
                let dk = ws.d[k];
                if dk > config.pivot_tol {
                    let ratio = ws.x_b[k].max(0.0) / dk;
                    if ratio <= theta_max && dk > best_piv {
                        best_piv = dk;
                        chosen = Some(k);
                    }
                }
            }
            match chosen {
                Some(k) => k,
                None => {
                    let mut best_k = 0usize;
                    let mut best_ratio = f64::INFINITY;
                    for k in 0..p {
                        let dk = ws.d[k];
                        if dk > config.pivot_tol {
                            let ratio = ws.x_b[k].max(0.0) / dk;
                            if ratio < best_ratio {
                                best_ratio = ratio;
                                best_k = k;
                            }
                        }
                    }
                    best_k
                }
            }
        };

        // 5. Basis update.
        let piv = ws.d[leave_row];
        let step = (ws.x_b[leave_row] / piv).max(0.0);
        let leaving_var = basis[leave_row];
        is_basic[leaving_var] = false;
        is_basic[enter_j] = true;
        basis[leave_row] = enter_j;
        iters += 1;

        if step <= feas_tol {
            stall_count += 1;
        } else {
            stall_count = 0;
        }

        if use_explicit_inv {
            let can_rank1 = inv_updates + 1 < refactor_freq
                && piv > 1e-4 * d_max
                && piv > config.pivot_tol * 1e3;
            if can_rank1 {
                sherman_morrison_update_inv_b(p, &mut ws.inv_b, &ws.d, leave_row);
                for k in 0..p {
                    if k == leave_row {
                        ws.x_b[k] = step;
                    } else {
                        ws.x_b[k] = (ws.x_b[k] - step * ws.d[k]).max(0.0);
                    }
                }
                inv_updates += 1;
            } else {
                inv_updates = 0;
                if factorize_basis_into(p, a_cols, override_col, basis, &mut ws.b_mat, &mut ws.lu)
                    .is_err()
                    || ws.lu.solve_into(&b[..p], &mut ws.x_b).is_err()
                    || rebuild_inv_b_from_lu(p, ws).is_err()
                {
                    return Ok((KernelStatus::NumericalFailure, iters));
                }
                for v in ws.x_b.iter_mut() {
                    if *v < 0.0 && *v >= neg_clamp {
                        *v = 0.0;
                    } else if *v < neg_clamp {
                        return Ok((KernelStatus::NumericalFailure, iters));
                    }
                }
            }
        } else if ws.eta_rows.len() + 1 >= refactor_freq {
            ws.clear_etas();
            if factorize_basis_into(p, a_cols, override_col, basis, &mut ws.b_mat, &mut ws.lu)
                .is_err()
                || ws.lu.solve_into(&b[..p], &mut ws.x_b).is_err()
            {
                return Ok((KernelStatus::NumericalFailure, iters));
            }
            for v in ws.x_b.iter_mut() {
                if *v < 0.0 && *v >= neg_clamp {
                    *v = 0.0;
                } else if *v < neg_clamp {
                    return Ok((KernelStatus::NumericalFailure, iters));
                }
            }
        } else {
            for k in 0..p {
                if k == leave_row {
                    ws.x_b[k] = step;
                } else {
                    ws.x_b[k] = (ws.x_b[k] - step * ws.d[k]).max(0.0);
                }
            }
            ws.eta_rows.push(leave_row);
            ws.eta_cols.extend_from_slice(&ws.d);
        }
    }
}

/// Exact row-major Bland pricing over `a_rows` (`p x q`) returning the smallest non-basic
/// index with reduced cost `< -opt_tol` (folding `unit_row` and skipping `c[]` on `0..n_lam`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn price_bland_fast_rows(
    p: usize,
    q: usize,
    a_rows: &[f64],
    c: &[f64],
    pi: &[f64],
    is_basic: &[bool],
    opt_tol: f64,
    override_col: Option<(usize, &[f64])>,
    zero_cost_prefix: usize,
    unit_row: Option<usize>,
) -> Option<usize> {
    let ov_idx = override_col.map(|(i, _)| i).unwrap_or(usize::MAX);
    let n_lam = zero_cost_prefix.min(q);
    let fold_unit = n_lam > 0 && unit_row == Some(p - 1);
    let p_scan = if fold_unit { p - 1 } else { p };
    let pi_rts = if fold_unit { pi[p - 1] } else { 0.0 };
    let thresh = opt_tol - pi_rts;
    let n4 = (n_lam / 4) * 4;

    if n_lam > 0 {
        match p_scan {
            6 => {
                let [p0, p1, p2, p3, p4, p5] = [pi[0], pi[1], pi[2], pi[3], pi[4], pi[5]];
                let r0 = &a_rows[0..n_lam];
                let r1 = &a_rows[q..q + n_lam];
                let r2 = &a_rows[2 * q..2 * q + n_lam];
                let r3 = &a_rows[3 * q..3 * q + n_lam];
                let r4 = &a_rows[4 * q..4 * q + n_lam];
                let r5 = &a_rows[5 * q..5 * q + n_lam];
                let mut j = 0usize;
                while j < n4 {
                    let mut d = [0.0_f64; 4];
                    for (lane, slot) in d.iter_mut().enumerate() {
                        let l = j + lane;
                        *slot = ((p0 * r0[l] + p1 * r1[l]) + (p2 * r2[l] + p3 * r3[l]))
                            + (p4 * r4[l] + p5 * r5[l]);
                    }
                    if d[0].max(d[1]).max(d[2].max(d[3])) > thresh {
                        for (lane, &dl) in d.iter().enumerate() {
                            let col = j + lane;
                            if dl > thresh && !is_basic[col] && col != ov_idx {
                                return Some(col);
                            }
                        }
                    }
                    j += 4;
                }
                for col in n4..n_lam {
                    let dl = ((p0 * r0[col] + p1 * r1[col]) + (p2 * r2[col] + p3 * r3[col]))
                        + (p4 * r4[col] + p5 * r5[col]);
                    if dl > thresh && !is_basic[col] && col != ov_idx {
                        return Some(col);
                    }
                }
            }
            _ => {
                let mut j = 0usize;
                while j < n4 {
                    let mut d = [0.0_f64; 4];
                    for (r, &pr) in pi.iter().enumerate().take(p_scan) {
                        if pr != 0.0 {
                            let row = &a_rows[r * q + j..r * q + j + 4];
                            d[0] += pr * row[0];
                            d[1] += pr * row[1];
                            d[2] += pr * row[2];
                            d[3] += pr * row[3];
                        }
                    }
                    if d[0].max(d[1]).max(d[2].max(d[3])) > thresh {
                        for (lane, &dl) in d.iter().enumerate() {
                            let col = j + lane;
                            if dl > thresh && !is_basic[col] && col != ov_idx {
                                return Some(col);
                            }
                        }
                    }
                    j += 4;
                }
                for col in n4..n_lam {
                    let mut dl = 0.0_f64;
                    for (r, &pr) in pi.iter().enumerate().take(p_scan) {
                        if pr != 0.0 {
                            dl += pr * a_rows[r * q + col];
                        }
                    }
                    if dl > thresh && !is_basic[col] && col != ov_idx {
                        return Some(col);
                    }
                }
            }
        }
    }

    let neg_tol = -opt_tol;
    for col in n_lam..q {
        if is_basic[col] {
            continue;
        }
        let d = if let Some((ov_j, ov_col)) = override_col {
            if col == ov_j {
                dot_fast4(pi, ov_col)
            } else {
                let mut acc = 0.0_f64;
                for (r, &pr) in pi.iter().enumerate().take(p) {
                    if pr != 0.0 {
                        acc += pr * a_rows[r * q + col];
                    }
                }
                acc
            }
        } else {
            let mut acc = 0.0_f64;
            for (r, &pr) in pi.iter().enumerate().take(p) {
                if pr != 0.0 {
                    acc += pr * a_rows[r * q + col];
                }
            }
            acc
        };
        if c[col] - d < neg_tol {
            return Some(col);
        }
    }
    None
}

/// Level-1 L1-resident 8-wide branchless-max-gated SIMD pricing over packed row-major active
/// lambda columns (`zero_cost_prefix`), folding `unit_row` into the gate and eliminating `c[]` loads.
#[allow(clippy::too_many_arguments)]
#[inline]
fn price_active_rows_simd(
    p: usize,
    act: &ActiveCacheView<'_>,
    a_cols: &[f64],
    override_col: Option<(usize, &[f64])>,
    c: &[f64],
    pi: &[f64],
    is_basic: &[bool],
    opt_tol: f64,
    col_inv_norm: Option<&[f64]>,
    best_score: &mut f64,
    enter_col: &mut Option<usize>,
) {
    let k_lam = act.lam_cols.len();
    let k8 = (k_lam / 8) * 8;
    let a_rows = act.rows_lam;
    let inv_n = act.lam_inv_norm;
    let normalized = col_inv_norm.is_some();
    let fold_unit = act.zero_cost_prefix > 0 && act.unit_row == Some(p - 1);
    let p_scan = if fold_unit { p - 1 } else { p };
    let pi_rts = if fold_unit { pi[p - 1] } else { 0.0 };
    let max_inv = act.lam_max_inv_norm.max(1e-12);
    let inv_max_inv = 1.0 / max_inv;
    let mut best = *best_score;
    let mut best_j = *enter_col;
    let mut gate = if !normalized {
        (-best).max(opt_tol) - pi_rts
    } else if best < 0.0 {
        opt_tol.max((-best) * inv_max_inv * (1.0 - 1e-12)) - pi_rts
    } else {
        opt_tol - pi_rts
    };

    // Invariant: gate >= thresh_min = opt_tol - pi_rts, so $dl > gate implies $dl > thresh_min.
    macro_rules! check_lam_hit {
        ($l:expr, $dl:expr) => {
            if $dl > gate {
                let col = act.lam_cols[$l];
                if !is_basic[col] {
                    if normalized {
                        let sc = -($dl + pi_rts) * inv_n[$l];
                        if sc < best {
                            best = sc;
                            best_j = Some(col);
                            gate = opt_tol.max((-best) * inv_max_inv * (1.0 - 1e-12)) - pi_rts;
                        }
                    } else {
                        let sc = -($dl + pi_rts);
                        if sc < best {
                            best = sc;
                            best_j = Some(col);
                            gate = $dl;
                        }
                    }
                }
            }
        };
    }

    if k_lam > 0 {
        macro_rules! scan_act_8wide {
            ($($r_idx:expr),+ ; $dot_expr:expr ; $($v:ident, $pvar:ident, $rsl:ident, $csl:ident, $tsl:ident),+) => {{
                $(
                    let $pvar = pi[$r_idx];
                    let $rsl = &a_rows[$r_idx * ACTIVE_CAP..$r_idx * ACTIVE_CAP + k_lam];
                    let ($csl, $tsl) = $rsl.as_chunks::<8>();
                )+
                for ci in 0..(k_lam / 8) {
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
                            check_lam_hit!(base + lane, dl);
                        }
                    }
                }
                for lane in 0..(k_lam - k8) {
                    let dl = $dot_expr($($pvar, $tsl[lane]),+);
                    check_lam_hit!(k8 + lane, dl);
                }
            }};
        }

        match p_scan {
            4 => scan_act_8wide!(
                0, 1, 2, 3;
                |p0: f64, v0: f64, p1: f64, v1: f64, p2: f64, v2: f64, p3: f64, v3: f64| {
                    (p0 * v0 + p1 * v1) + (p2 * v2 + p3 * v3)
                };
                v0, p0, r0, c0, t0,
                v1, p1, r1, c1, t1,
                v2, p2, r2, c2, t2,
                v3, p3, r3, c3, t3
            ),
            5 => scan_act_8wide!(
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
            6 => scan_act_8wide!(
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
            7 => scan_act_8wide!(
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
            8 => scan_act_8wide!(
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
                let mut idx = 0usize;
                while idx < k8 {
                    let mut d = [0.0_f64; 8];
                    for (r, &pr) in pi.iter().enumerate().take(p_scan) {
                        if pr != 0.0 {
                            let row = &a_rows[r * ACTIVE_CAP + idx..r * ACTIVE_CAP + idx + 8];
                            for lane in 0..8 {
                                d[lane] += pr * row[lane];
                            }
                        }
                    }
                    let m0 = d[0].max(d[1]).max(d[2].max(d[3]));
                    let m1 = d[4].max(d[5]).max(d[6].max(d[7]));
                    if m0.max(m1) > gate {
                        for (lane, &dl) in d.iter().enumerate() {
                            check_lam_hit!(idx + lane, dl);
                        }
                    }
                    idx += 8;
                }
                for l in k8..k_lam {
                    let mut dl = 0.0_f64;
                    for (r, &pr) in pi.iter().enumerate().take(p_scan) {
                        if pr != 0.0 {
                            dl += pr * a_rows[r * ACTIVE_CAP + l];
                        }
                    }
                    check_lam_hit!(l, dl);
                }
            }
        }
    }

    let neg_tol = -opt_tol;
    if !act.extra_cols.is_empty() {
        for &col in act.extra_cols {
            if !is_basic[col] {
                let col_slice = get_col(col, p, a_cols, override_col);
                let val = c[col] - dot_fast4(pi, col_slice);
                if val < neg_tol {
                    let sc = if let Some(norms) = col_inv_norm {
                        val * norms[col]
                    } else {
                        val
                    };
                    if sc < best {
                        best = sc;
                        best_j = Some(col);
                    }
                }
            }
        }
    }

    *best_score = best;
    *enter_col = best_j;
}

/// 8-wide branchless-max-gated SIMD scale-invariant steepest-direction pricing over row-major `a_rows` (`p x q`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn price_rows_normalized(
    p: usize,
    q: usize,
    a_rows: &[f64],
    c: &[f64],
    inv_norm: &[f64],
    pi: &[f64],
    is_basic: &[bool],
    opt_tol: f64,
    override_col: Option<(usize, &[f64])>,
    zero_cost_prefix: usize,
    unit_row: Option<usize>,
    lam_max_inv_norm: f64,
    best_score: &mut f64,
    enter_col: &mut Option<usize>,
) {
    let neg_tol = -opt_tol;
    let ov_idx = override_col.map(|(i, _)| i).unwrap_or(usize::MAX);
    let mut best = *best_score;
    let mut best_j = *enter_col;

    let n_lam = zero_cost_prefix.min(q);
    if n_lam > 0 {
        let fold_unit = unit_row == Some(p - 1);
        let p_scan = if fold_unit { p - 1 } else { p };
        let pi_rts = if fold_unit { pi[p - 1] } else { 0.0 };
        let max_inv = lam_max_inv_norm.max(1e-12);
        let inv_max_inv = 1.0 / max_inv;
        let thresh_min = opt_tol - pi_rts;
        let mut gate = if best < 0.0 {
            opt_tol.max((-best) * inv_max_inv * (1.0 - 1e-12)) - pi_rts
        } else {
            thresh_min
        };
        let n8 = (n_lam / 8) * 8;

        // Invariant: gate >= thresh_min = opt_tol - pi_rts, so $dl > gate implies $dl > thresh_min.
        macro_rules! check_lam {
            ($col:expr, $dl:expr) => {
                if $dl > gate && !is_basic[$col] && $col != ov_idx {
                    let sc = -($dl + pi_rts) * inv_norm[$col];
                    if sc < best {
                        best = sc;
                        best_j = Some($col);
                        gate = opt_tol.max((-best) * inv_max_inv * (1.0 - 1e-12)) - pi_rts;
                    }
                }
            };
        }

        macro_rules! scan_full_8wide {
            ($($r_idx:expr),+ ; $dot_expr:expr ; $($v:ident, $pvar:ident, $rsl:ident, $csl:ident, $tsl:ident),+) => {{
                $(
                    let $pvar = pi[$r_idx];
                    let $rsl = &a_rows[$r_idx * q..$r_idx * q + n_lam];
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
            4 => scan_full_8wide!(
                0, 1, 2, 3;
                |p0: f64, v0: f64, p1: f64, v1: f64, p2: f64, v2: f64, p3: f64, v3: f64| {
                    (p0 * v0 + p1 * v1) + (p2 * v2 + p3 * v3)
                };
                v0, p0, r0, c0, t0,
                v1, p1, r1, c1, t1,
                v2, p2, r2, c2, t2,
                v3, p3, r3, c3, t3
            ),
            5 => scan_full_8wide!(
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
            6 => scan_full_8wide!(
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
            7 => scan_full_8wide!(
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
            8 => scan_full_8wide!(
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
                            let row = &a_rows[r * q + j..r * q + j + 8];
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
                            dl += pr * a_rows[r * q + col];
                        }
                    }
                    check_lam!(col, dl);
                }
            }
        }
    }

    // Remaining columns n_lam..q (general path if n_lam == 0, else ~7 radial/slack columns).
    let rem_len = q - n_lam;
    let rem4 = n_lam + (rem_len / 4) * 4;
    let mut j = n_lam;
    while j < rem4 {
        let mut d = [0.0_f64; 4];
        for (r, &pr) in pi.iter().enumerate().take(p) {
            if pr != 0.0 {
                let row = &a_rows[r * q + j..r * q + j + 4];
                d[0] += pr * row[0];
                d[1] += pr * row[1];
                d[2] += pr * row[2];
                d[3] += pr * row[3];
            }
        }
        for (lane, &dl) in d.iter().enumerate() {
            let col = j + lane;
            let val = c[col] - dl;
            if val < neg_tol && !is_basic[col] && col != ov_idx {
                let sc = val * inv_norm[col];
                if sc < best {
                    best = sc;
                    best_j = Some(col);
                }
            }
        }
        j += 4;
    }
    for col in rem4..q {
        if !is_basic[col] && col != ov_idx {
            let mut d = 0.0_f64;
            for (r, &pr) in pi.iter().enumerate().take(p) {
                if pr != 0.0 {
                    d += pr * a_rows[r * q + col];
                }
            }
            let val = c[col] - d;
            if val < neg_tol {
                let sc = val * inv_norm[col];
                if sc < best {
                    best = sc;
                    best_j = Some(col);
                }
            }
        }
    }

    if let Some((ov_j, ov_col)) = override_col {
        if ov_j < q && !is_basic[ov_j] {
            let val = c[ov_j] - dot_fast4(pi, ov_col);
            if val < neg_tol {
                let sq = dot_fast4(ov_col, ov_col);
                let sc = if sq > 1e-24 { val / sq.sqrt() } else { val };
                if sc < best {
                    best = sc;
                    best_j = Some(ov_j);
                }
            }
        }
    }

    *best_score = best;
    *enter_col = best_j;
}

/// 4-column unrolled Dantzig pricing over column-major `a_cols` (`p * q`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn price_dantzig_fast(
    p: usize,
    q: usize,
    a_cols: &[f64],
    override_col: Option<(usize, &[f64])>,
    c: &[f64],
    pi: &[f64],
    is_basic: &[bool],
    best_rc: &mut f64,
    enter_col: &mut Option<usize>,
) {
    let ov_idx = override_col.map(|(i, _)| i).unwrap_or(usize::MAX);
    let mut best = *best_rc;
    let mut best_j = *enter_col;

    match p {
        6 => {
            let [p0, p1, p2, p3, p4, p5] = [pi[0], pi[1], pi[2], pi[3], pi[4], pi[5]];
            let blocks = q / 4;
            for b in 0..blocks {
                let j0 = b * 4;
                let base = j0 * 6;
                let s = &a_cols[base..base + 24];
                let d0 =
                    ((p0 * s[0] + p1 * s[1]) + (p2 * s[2] + p3 * s[3])) + p4 * s[4] + p5 * s[5];
                let d1 =
                    ((p0 * s[6] + p1 * s[7]) + (p2 * s[8] + p3 * s[9])) + p4 * s[10] + p5 * s[11];
                let d2 = ((p0 * s[12] + p1 * s[13]) + (p2 * s[14] + p3 * s[15]))
                    + p4 * s[16]
                    + p5 * s[17];
                let d3 = ((p0 * s[18] + p1 * s[19]) + (p2 * s[20] + p3 * s[21]))
                    + p4 * s[22]
                    + p5 * s[23];
                let r0 = c[j0] - d0;
                let r1 = c[j0 + 1] - d1;
                let r2 = c[j0 + 2] - d2;
                let r3 = c[j0 + 3] - d3;
                if r0 < best && !is_basic[j0] && j0 != ov_idx {
                    best = r0;
                    best_j = Some(j0);
                }
                if r1 < best && !is_basic[j0 + 1] && j0 + 1 != ov_idx {
                    best = r1;
                    best_j = Some(j0 + 1);
                }
                if r2 < best && !is_basic[j0 + 2] && j0 + 2 != ov_idx {
                    best = r2;
                    best_j = Some(j0 + 2);
                }
                if r3 < best && !is_basic[j0 + 3] && j0 + 3 != ov_idx {
                    best = r3;
                    best_j = Some(j0 + 3);
                }
            }
            for j in (blocks * 4)..q {
                let s = &a_cols[j * 6..j * 6 + 6];
                let d = ((p0 * s[0] + p1 * s[1]) + (p2 * s[2] + p3 * s[3])) + p4 * s[4] + p5 * s[5];
                let r = c[j] - d;
                if r < best && !is_basic[j] && j != ov_idx {
                    best = r;
                    best_j = Some(j);
                }
            }
        }
        7 => {
            let [p0, p1, p2, p3, p4, p5, p6] = [pi[0], pi[1], pi[2], pi[3], pi[4], pi[5], pi[6]];
            let blocks = q / 4;
            for b in 0..blocks {
                let j0 = b * 4;
                let base = j0 * 7;
                let s = &a_cols[base..base + 28];
                let d0 = ((p0 * s[0] + p1 * s[1]) + (p2 * s[2] + p3 * s[3]))
                    + p4 * s[4]
                    + p5 * s[5]
                    + p6 * s[6];
                let d1 = ((p0 * s[7] + p1 * s[8]) + (p2 * s[9] + p3 * s[10]))
                    + p4 * s[11]
                    + p5 * s[12]
                    + p6 * s[13];
                let d2 = ((p0 * s[14] + p1 * s[15]) + (p2 * s[16] + p3 * s[17]))
                    + p4 * s[18]
                    + p5 * s[19]
                    + p6 * s[20];
                let d3 = ((p0 * s[21] + p1 * s[22]) + (p2 * s[23] + p3 * s[24]))
                    + p4 * s[25]
                    + p5 * s[26]
                    + p6 * s[27];
                let r0 = c[j0] - d0;
                let r1 = c[j0 + 1] - d1;
                let r2 = c[j0 + 2] - d2;
                let r3 = c[j0 + 3] - d3;
                if r0 < best && !is_basic[j0] && j0 != ov_idx {
                    best = r0;
                    best_j = Some(j0);
                }
                if r1 < best && !is_basic[j0 + 1] && j0 + 1 != ov_idx {
                    best = r1;
                    best_j = Some(j0 + 1);
                }
                if r2 < best && !is_basic[j0 + 2] && j0 + 2 != ov_idx {
                    best = r2;
                    best_j = Some(j0 + 2);
                }
                if r3 < best && !is_basic[j0 + 3] && j0 + 3 != ov_idx {
                    best = r3;
                    best_j = Some(j0 + 3);
                }
            }
            for j in (blocks * 4)..q {
                let s = &a_cols[j * 7..j * 7 + 7];
                let d = ((p0 * s[0] + p1 * s[1]) + (p2 * s[2] + p3 * s[3]))
                    + p4 * s[4]
                    + p5 * s[5]
                    + p6 * s[6];
                let r = c[j] - d;
                if r < best && !is_basic[j] && j != ov_idx {
                    best = r;
                    best_j = Some(j);
                }
            }
        }
        8 => {
            let [p0, p1, p2, p3, p4, p5, p6, p7] =
                [pi[0], pi[1], pi[2], pi[3], pi[4], pi[5], pi[6], pi[7]];
            let blocks = q / 4;
            for b in 0..blocks {
                let j0 = b * 4;
                let base = j0 * 8;
                let s = &a_cols[base..base + 32];
                let d0 = ((p0 * s[0] + p1 * s[1]) + (p2 * s[2] + p3 * s[3]))
                    + ((p4 * s[4] + p5 * s[5]) + (p6 * s[6] + p7 * s[7]));
                let d1 = ((p0 * s[8] + p1 * s[9]) + (p2 * s[10] + p3 * s[11]))
                    + ((p4 * s[12] + p5 * s[13]) + (p6 * s[14] + p7 * s[15]));
                let d2 = ((p0 * s[16] + p1 * s[17]) + (p2 * s[18] + p3 * s[19]))
                    + ((p4 * s[20] + p5 * s[21]) + (p6 * s[22] + p7 * s[23]));
                let d3 = ((p0 * s[24] + p1 * s[25]) + (p2 * s[26] + p3 * s[27]))
                    + ((p4 * s[28] + p5 * s[29]) + (p6 * s[30] + p7 * s[31]));
                let r0 = c[j0] - d0;
                let r1 = c[j0 + 1] - d1;
                let r2 = c[j0 + 2] - d2;
                let r3 = c[j0 + 3] - d3;
                if r0 < best && !is_basic[j0] && j0 != ov_idx {
                    best = r0;
                    best_j = Some(j0);
                }
                if r1 < best && !is_basic[j0 + 1] && j0 + 1 != ov_idx {
                    best = r1;
                    best_j = Some(j0 + 1);
                }
                if r2 < best && !is_basic[j0 + 2] && j0 + 2 != ov_idx {
                    best = r2;
                    best_j = Some(j0 + 2);
                }
                if r3 < best && !is_basic[j0 + 3] && j0 + 3 != ov_idx {
                    best = r3;
                    best_j = Some(j0 + 3);
                }
            }
            for j in (blocks * 4)..q {
                let s = &a_cols[j * 8..j * 8 + 8];
                let d = ((p0 * s[0] + p1 * s[1]) + (p2 * s[2] + p3 * s[3]))
                    + ((p4 * s[4] + p5 * s[5]) + (p6 * s[6] + p7 * s[7]));
                let r = c[j] - d;
                if r < best && !is_basic[j] && j != ov_idx {
                    best = r;
                    best_j = Some(j);
                }
            }
        }
        _ => {
            for j in 0..q {
                if j == ov_idx {
                    continue;
                }
                let col = &a_cols[j * p..(j + 1) * p];
                let rc = c[j] - dot_fast4(pi, col);
                if rc < best && !is_basic[j] {
                    best = rc;
                    best_j = Some(j);
                }
            }
        }
    }

    if let Some((ov_j, ov_col)) = override_col {
        if ov_j < q && !is_basic[ov_j] {
            let rc = c[ov_j] - dot_fast4(pi, ov_col);
            if rc < best {
                best = rc;
                best_j = Some(ov_j);
            }
        }
    }

    *best_rc = best;
    *enter_col = best_j;
}

/// 8-wide branchless-max-gated SIMD Dantzig pricing over row-major `a_rows` (`p x q`).
///
/// Each row slice `&a_rows[r * q..(r + 1) * q]` is contiguous in column index `j`,
/// folding `unit_row` into the gate and skipping `c[]` loads on the zero-cost lambda prefix.
#[allow(clippy::too_many_arguments)]
#[inline]
fn price_dantzig_fast_rows(
    p: usize,
    q: usize,
    a_rows: &[f64],
    c: &[f64],
    pi: &[f64],
    is_basic: &[bool],
    override_col: Option<(usize, &[f64])>,
    zero_cost_prefix: usize,
    unit_row: Option<usize>,
    best_rc: &mut f64,
    enter_col: &mut Option<usize>,
) {
    let ov_idx = override_col.map(|(i, _)| i).unwrap_or(usize::MAX);
    let mut best = *best_rc;
    let mut best_j = *enter_col;

    let n_lam = zero_cost_prefix.min(q);
    if n_lam > 0 {
        let fold_unit = unit_row == Some(p - 1);
        let p_scan = if fold_unit { p - 1 } else { p };
        let pi_rts = if fold_unit { pi[p - 1] } else { 0.0 };
        let mut gate = (-best) - pi_rts;
        let n8 = (n_lam / 8) * 8;

        match p_scan {
            6 => {
                let [p0, p1, p2, p3, p4, p5] = [pi[0], pi[1], pi[2], pi[3], pi[4], pi[5]];
                let r0 = &a_rows[0..n_lam];
                let r1 = &a_rows[q..q + n_lam];
                let r2 = &a_rows[2 * q..2 * q + n_lam];
                let r3 = &a_rows[3 * q..3 * q + n_lam];
                let r4 = &a_rows[4 * q..4 * q + n_lam];
                let r5 = &a_rows[5 * q..5 * q + n_lam];
                let (c0, t0) = r0.as_chunks::<8>();
                let (c1, t1) = r1.as_chunks::<8>();
                let (c2, t2) = r2.as_chunks::<8>();
                let (c3, t3) = r3.as_chunks::<8>();
                let (c4, t4) = r4.as_chunks::<8>();
                let (c5, t5) = r5.as_chunks::<8>();
                for (ci, (((((v0, v1), v2), v3), v4), v5)) in c0
                    .iter()
                    .zip(c1.iter())
                    .zip(c2.iter())
                    .zip(c3.iter())
                    .zip(c4.iter())
                    .zip(c5.iter())
                    .enumerate()
                {
                    let mut d = [0.0_f64; 8];
                    for lane in 0..8 {
                        d[lane] = ((p0 * v0[lane] + p1 * v1[lane])
                            + (p2 * v2[lane] + p3 * v3[lane]))
                            + (p4 * v4[lane] + p5 * v5[lane]);
                    }
                    let m0 = d[0].max(d[1]).max(d[2].max(d[3]));
                    let m1 = d[4].max(d[5]).max(d[6].max(d[7]));
                    if m0.max(m1) > gate {
                        let base = ci * 8;
                        for (lane, &dl) in d.iter().enumerate() {
                            if dl > gate {
                                let col = base + lane;
                                if !is_basic[col] && col != ov_idx {
                                    gate = dl;
                                    best = -(dl + pi_rts);
                                    best_j = Some(col);
                                }
                            }
                        }
                    }
                }
                for (lane, (((((&v0, &v1), &v2), &v3), &v4), &v5)) in t0
                    .iter()
                    .zip(t1.iter())
                    .zip(t2.iter())
                    .zip(t3.iter())
                    .zip(t4.iter())
                    .zip(t5.iter())
                    .enumerate()
                {
                    let dl = ((p0 * v0 + p1 * v1) + (p2 * v2 + p3 * v3)) + (p4 * v4 + p5 * v5);
                    let col = n8 + lane;
                    if dl > gate && !is_basic[col] && col != ov_idx {
                        gate = dl;
                        best = -(dl + pi_rts);
                        best_j = Some(col);
                    }
                }
            }
            _ => {
                let mut j = 0usize;
                while j < n8 {
                    let mut d = [0.0_f64; 8];
                    for (r, &pr) in pi.iter().enumerate().take(p_scan) {
                        if pr != 0.0 {
                            let row = &a_rows[r * q + j..r * q + j + 8];
                            for lane in 0..8 {
                                d[lane] += pr * row[lane];
                            }
                        }
                    }
                    let m0 = d[0].max(d[1]).max(d[2].max(d[3]));
                    let m1 = d[4].max(d[5]).max(d[6].max(d[7]));
                    if m0.max(m1) > gate {
                        for (lane, &dl) in d.iter().enumerate() {
                            if dl > gate {
                                let col = j + lane;
                                if !is_basic[col] && col != ov_idx {
                                    gate = dl;
                                    best = -(dl + pi_rts);
                                    best_j = Some(col);
                                }
                            }
                        }
                    }
                    j += 8;
                }
                for col in n8..n_lam {
                    let mut dl = 0.0_f64;
                    for (r, &pr) in pi.iter().enumerate().take(p_scan) {
                        if pr != 0.0 {
                            dl += pr * a_rows[r * q + col];
                        }
                    }
                    if dl > gate && !is_basic[col] && col != ov_idx {
                        gate = dl;
                        best = -(dl + pi_rts);
                        best_j = Some(col);
                    }
                }
            }
        }
    }

    let rem_len = q - n_lam;
    let rem4 = n_lam + (rem_len / 4) * 4;
    let mut j = n_lam;
    while j < rem4 {
        let mut d = [0.0_f64; 4];
        for (r, &pr) in pi.iter().enumerate().take(p) {
            if pr != 0.0 {
                let row = &a_rows[r * q + j..r * q + j + 4];
                d[0] += pr * row[0];
                d[1] += pr * row[1];
                d[2] += pr * row[2];
                d[3] += pr * row[3];
            }
        }
        for (lane, &dl) in d.iter().enumerate() {
            let col = j + lane;
            let val = c[col] - dl;
            if val < best && !is_basic[col] && col != ov_idx {
                best = val;
                best_j = Some(col);
            }
        }
        j += 4;
    }
    for col in rem4..q {
        if !is_basic[col] && col != ov_idx {
            let mut d = 0.0_f64;
            for (r, &pr) in pi.iter().enumerate().take(p) {
                if pr != 0.0 {
                    d += pr * a_rows[r * q + col];
                }
            }
            let val = c[col] - d;
            if val < best {
                best = val;
                best_j = Some(col);
            }
        }
    }

    if let Some((ov_j, ov_col)) = override_col {
        if ov_j < q && !is_basic[ov_j] {
            let val = c[ov_j] - dot_fast4(pi, ov_col);
            if val < best {
                best = val;
                best_j = Some(ov_j);
            }
        }
    }

    *best_rc = best;
    *enter_col = best_j;
}
