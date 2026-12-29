//! Pure base Rust exact two-phase Revised Simplex linear program solver.
//!
//! Designed for DEA's tall-and-wide structure ($p = m + s + 1 \ll q = N + m + s + 1$):
//! maintains a $p \times p$ LU basis factorization, supports Ruiz $\ell_\infty$
//! row-column equilibration, Harris two-pass ratio test, Bland's smallest-index
//! anti-cycling fallback, and post-solve primal/dual/strong-duality residual checks.

use crate::error::{BankdeaError, Result};
use crate::linalg::{axpy_neg_fast4, dot_fast4, LuFactorization};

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
            factorize_basis_into(p_cur, &a_work, &basis, &mut ws.b_mat, &mut ws.lu)?;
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
                        factorize_basis_into(p_cur, &a_work, &basis, &mut ws.b_mat, &mut ws.lu)?;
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
    in_active: Vec<bool>,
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
            active_cols: Vec::with_capacity(max_cols.min(256)),
            in_active: vec![false; max_cols],
        }
    }

    /// Resets and seeds the active-column candidate set for exact two-level partial pricing.
    ///
    /// Partial pricing never approximates optimality: simplex only terminates after a full
    /// pricing scan over all `0..q` columns confirms every reduced cost is `>= -opt_tol`.
    pub(crate) fn reset_active_cols(&mut self, q: usize, seed_cols: &[usize]) {
        if self.in_active.len() < q {
            self.in_active.resize(q, false);
        }
        for &c in &self.active_cols {
            if c < self.in_active.len() {
                self.in_active[c] = false;
            }
        }
        self.active_cols.clear();
        for &col in seed_cols {
            if col < q && !self.in_active[col] {
                self.in_active[col] = true;
                self.active_cols.push(col);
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
                    lhs += a_cols[self.basis[k] * p + r] * val;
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

    /// Accelerated warm-start solve using optional row-major `a_rows` (for 4-wide vertical
    /// SIMD full pricing) and optional two-level exact active-column candidate pricing.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_warm_basis_fast(
        &mut self,
        q: usize,
        a_cols: &[f64],
        a_rows: Option<&[f64]>,
        b: &[f64],
        c: &[f64],
        init_basis: &[usize],
        config: &SimplexConfig,
        use_active_pricing: bool,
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

        let active_opt = if use_active_pricing && q > 32 {
            if self.in_active.len() < q {
                self.in_active.resize(q, false);
            }
            Some((&mut self.active_cols, &mut self.in_active[..q]))
        } else {
            None
        };

        let (kstatus, _iters) = run_revised_simplex_core(
            p,
            q,
            a_cols,
            a_rows,
            b,
            c,
            &mut self.basis,
            &mut self.is_basic[..q],
            config,
            config.max_iterations,
            &mut self.scratch,
            active_opt,
        )?;

        Ok(match kstatus {
            KernelStatus::Optimal => self.verify_current_solution(a_cols, b, c, config),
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
        b: &[f64],
        c: &[f64],
        init_basis: &[usize],
        config: &SimplexConfig,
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
            let (p1_status, p1_iters) = run_revised_simplex(
                p,
                q_total,
                a_cols,
                b,
                &self.c_phase1[..q_total],
                &mut self.basis,
                &mut self.is_basic[..q_total],
                config,
                config.max_iterations,
                &mut self.scratch,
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
                        let col = &a_cols[j * p..(j + 1) * p];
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

        let rem = config.max_iterations.saturating_sub(total_iters);
        let (p2_status, _p2_iters) = run_revised_simplex_core(
            p,
            q_struct,
            &a_cols[..p * q_struct],
            a_rows_struct,
            b,
            c,
            &mut self.basis,
            &mut self.is_basic[..q_struct],
            config,
            rem,
            &mut self.scratch,
            None,
        )?;

        Ok(match p2_status {
            KernelStatus::Optimal => {
                self.verify_current_solution(&a_cols[..p * q_struct], b, c, config)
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KernelStatus {
    Optimal,
    Unbounded,
    MaxIterations,
    NumericalFailure,
}

struct SimplexScratch {
    lu: LuFactorization,
    b_mat: Vec<f64>,
    c_b: Vec<f64>,
    pi: Vec<f64>,
    btran_work: Vec<f64>,
    btran_w: Vec<f64>,
    d: Vec<f64>,
    x_b: Vec<f64>,
    /// Flat PFI eta leave-row indices for `p > 32`.
    eta_rows: Vec<usize>,
    /// Flat contiguous PFI eta columns (`eta_rows.len() * p`) for `p > 32` (zero inner `Vec`s).
    eta_cols: Vec<f64>,
}

impl SimplexScratch {
    fn new(p: usize) -> Self {
        Self {
            lu: LuFactorization::empty_with_capacity(p),
            b_mat: vec![0.0; p * p],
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

fn vec_inf_norm(v: &[f64]) -> f64 {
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

fn factorize_basis_into(
    p: usize,
    a_cols: &[f64],
    basis: &[usize],
    b_mat: &mut [f64],
    lu: &mut LuFactorization,
) -> Result<()> {
    for (k, &col_idx) in basis.iter().enumerate().take(p) {
        let col = &a_cols[col_idx * p..(col_idx + 1) * p];
        for r in 0..p {
            b_mat[r * p + k] = col[r];
        }
    }
    lu.factorize_slice_into(p, b_mat)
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
        p, q, a_cols, None, b, c, basis, is_basic, config, max_iters, ws, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_revised_simplex_core(
    p: usize,
    q: usize,
    a_cols: &[f64],
    a_rows: Option<&[f64]>,
    b: &[f64],
    c: &[f64],
    basis: &mut [usize],
    is_basic: &mut [bool],
    config: &SimplexConfig,
    max_iters: usize,
    ws: &mut SimplexScratch,
    mut active: Option<(&mut Vec<usize>, &mut [bool])>,
) -> Result<(KernelStatus, usize)> {
    ws.clear_etas();
    if factorize_basis_into(p, a_cols, basis, &mut ws.b_mat, &mut ws.lu).is_err() {
        return Ok((KernelStatus::NumericalFailure, 0));
    }
    if ws.lu.solve_into(&b[..p], &mut ws.x_b).is_err() {
        return Ok((KernelStatus::NumericalFailure, 0));
    }

    let b_inf = vec_inf_norm(&b[..p]);
    let feas_tol = config.feasibility_tol * (1.0 + b_inf);
    let neg_clamp = -100.0 * feas_tol;
    for v in ws.x_b.iter_mut() {
        if *v < 0.0 && *v >= neg_clamp {
            *v = 0.0;
        } else if *v < neg_clamp {
            return Ok((KernelStatus::NumericalFailure, 0));
        }
    }

    let c_inf = vec_inf_norm(&c[..q]);
    let use_direct_lu = p <= 32;
    let refactor_freq = config.refactor_frequency.max(1);
    let mut stall_count = 0usize;
    let mut iters = 0usize;

    loop {
        // 1. BTRAN: solve B^T pi = c_B.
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
                if factorize_basis_into(p, a_cols, basis, &mut ws.b_mat, &mut ws.lu).is_err()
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

        // 2. Pricing: find entering non-basic column with negative reduced cost.
        let pi_slice = &ws.pi[..p];
        let pi_inf = vec_inf_norm(pi_slice);
        let opt_tol = config.optimality_tol * (1.0 + c_inf.max(pi_inf));
        let use_bland = stall_count >= config.stall_limit;

        let mut enter_col: Option<usize> = None;
        let mut best_rc = -opt_tol;

        if use_bland {
            for j in 0..q {
                if is_basic[j] {
                    continue;
                }
                let col = &a_cols[j * p..(j + 1) * p];
                let rc = c[j] - dot_fast4(pi_slice, col);
                if rc < -opt_tol {
                    enter_col = Some(j);
                    break;
                }
            }
        } else {
            // Level-1 exact candidate-list pricing (when active list is populated).
            if let Some((ref active_cols, _)) = active {
                if !active_cols.is_empty() {
                    price_dantzig_active(
                        p,
                        a_cols,
                        c,
                        pi_slice,
                        is_basic,
                        active_cols,
                        &mut best_rc,
                        &mut enter_col,
                    );
                }
            }

            // Level-2 full pricing pass (always required before optimality is declared).
            if enter_col.is_none() {
                if let Some(rows) = a_rows {
                    price_dantzig_fast_rows(
                        p,
                        q,
                        rows,
                        c,
                        pi_slice,
                        is_basic,
                        &mut best_rc,
                        &mut enter_col,
                    );
                } else {
                    price_dantzig_fast(
                        p,
                        q,
                        a_cols,
                        c,
                        pi_slice,
                        is_basic,
                        &mut best_rc,
                        &mut enter_col,
                    );
                }
                if let (Some(j_new), Some((ref mut active_cols, ref mut in_active))) =
                    (enter_col, active.as_mut())
                {
                    if j_new < in_active.len() && !in_active[j_new] {
                        in_active[j_new] = true;
                        active_cols.push(j_new);
                    }
                }
            }
        }

        let Some(enter_j) = enter_col else {
            // If we used PFI eta updates, do one fresh refactorization check before claiming optimal.
            if !ws.eta_rows.is_empty() {
                ws.clear_etas();
                if factorize_basis_into(p, a_cols, basis, &mut ws.b_mat, &mut ws.lu).is_err()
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
        let col_enter = &a_cols[enter_j * p..(enter_j + 1) * p];
        if apply_ftran(p, &ws.lu, &ws.eta_rows, &ws.eta_cols, col_enter, &mut ws.d).is_err() {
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
            // Verify with fresh LU if eta-file is non-empty before declaring unbounded.
            if !ws.eta_rows.is_empty() {
                ws.clear_etas();
                if factorize_basis_into(p, a_cols, basis, &mut ws.b_mat, &mut ws.lu).is_err()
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
        let step = (ws.x_b[leave_row] / ws.d[leave_row]).max(0.0);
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

        if use_direct_lu || ws.eta_rows.len() + 1 >= refactor_freq {
            ws.clear_etas();
            if factorize_basis_into(p, a_cols, basis, &mut ws.b_mat, &mut ws.lu).is_err()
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

/// Level-1 active-column candidate pricing over column-major `a_cols`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn price_dantzig_active(
    p: usize,
    a_cols: &[f64],
    c: &[f64],
    pi: &[f64],
    is_basic: &[bool],
    active_cols: &[usize],
    best_rc: &mut f64,
    enter_col: &mut Option<usize>,
) {
    let mut best = *best_rc;
    let mut best_j = *enter_col;

    match p {
        6 => {
            let [p0, p1, p2, p3, p4, p5] = [pi[0], pi[1], pi[2], pi[3], pi[4], pi[5]];
            for &j in active_cols {
                let col = &a_cols[j * 6..j * 6 + 6];
                let dot = ((p0 * col[0] + p1 * col[1]) + (p2 * col[2] + p3 * col[3]))
                    + p4 * col[4]
                    + p5 * col[5];
                let rc = c[j] - dot;
                if rc < best && !is_basic[j] {
                    best = rc;
                    best_j = Some(j);
                }
            }
        }
        7 => {
            let [p0, p1, p2, p3, p4, p5, p6] = [pi[0], pi[1], pi[2], pi[3], pi[4], pi[5], pi[6]];
            for &j in active_cols {
                let col = &a_cols[j * 7..j * 7 + 7];
                let dot = ((p0 * col[0] + p1 * col[1]) + (p2 * col[2] + p3 * col[3]))
                    + p4 * col[4]
                    + p5 * col[5]
                    + p6 * col[6];
                let rc = c[j] - dot;
                if rc < best && !is_basic[j] {
                    best = rc;
                    best_j = Some(j);
                }
            }
        }
        8 => {
            let [p0, p1, p2, p3, p4, p5, p6, p7] =
                [pi[0], pi[1], pi[2], pi[3], pi[4], pi[5], pi[6], pi[7]];
            for &j in active_cols {
                let col = &a_cols[j * 8..j * 8 + 8];
                let dot = ((p0 * col[0] + p1 * col[1]) + (p2 * col[2] + p3 * col[3]))
                    + ((p4 * col[4] + p5 * col[5]) + (p6 * col[6] + p7 * col[7]));
                let rc = c[j] - dot;
                if rc < best && !is_basic[j] {
                    best = rc;
                    best_j = Some(j);
                }
            }
        }
        _ => {
            for &j in active_cols {
                let col = &a_cols[j * p..(j + 1) * p];
                let rc = c[j] - dot_fast4(pi, col);
                if rc < best && !is_basic[j] {
                    best = rc;
                    best_j = Some(j);
                }
            }
        }
    }

    *best_rc = best;
    *enter_col = best_j;
}

/// 4-column unrolled Dantzig pricing over column-major `a_cols` (`p * q`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn price_dantzig_fast(
    p: usize,
    q: usize,
    a_cols: &[f64],
    c: &[f64],
    pi: &[f64],
    is_basic: &[bool],
    best_rc: &mut f64,
    enter_col: &mut Option<usize>,
) {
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
                if r0 < best && !is_basic[j0] {
                    best = r0;
                    best_j = Some(j0);
                }
                if r1 < best && !is_basic[j0 + 1] {
                    best = r1;
                    best_j = Some(j0 + 1);
                }
                if r2 < best && !is_basic[j0 + 2] {
                    best = r2;
                    best_j = Some(j0 + 2);
                }
                if r3 < best && !is_basic[j0 + 3] {
                    best = r3;
                    best_j = Some(j0 + 3);
                }
            }
            for j in (blocks * 4)..q {
                let s = &a_cols[j * 6..j * 6 + 6];
                let d = ((p0 * s[0] + p1 * s[1]) + (p2 * s[2] + p3 * s[3])) + p4 * s[4] + p5 * s[5];
                let r = c[j] - d;
                if r < best && !is_basic[j] {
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
                if r0 < best && !is_basic[j0] {
                    best = r0;
                    best_j = Some(j0);
                }
                if r1 < best && !is_basic[j0 + 1] {
                    best = r1;
                    best_j = Some(j0 + 1);
                }
                if r2 < best && !is_basic[j0 + 2] {
                    best = r2;
                    best_j = Some(j0 + 2);
                }
                if r3 < best && !is_basic[j0 + 3] {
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
                if r < best && !is_basic[j] {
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
                if r0 < best && !is_basic[j0] {
                    best = r0;
                    best_j = Some(j0);
                }
                if r1 < best && !is_basic[j0 + 1] {
                    best = r1;
                    best_j = Some(j0 + 1);
                }
                if r2 < best && !is_basic[j0 + 2] {
                    best = r2;
                    best_j = Some(j0 + 2);
                }
                if r3 < best && !is_basic[j0 + 3] {
                    best = r3;
                    best_j = Some(j0 + 3);
                }
            }
            for j in (blocks * 4)..q {
                let s = &a_cols[j * 8..j * 8 + 8];
                let d = ((p0 * s[0] + p1 * s[1]) + (p2 * s[2] + p3 * s[3]))
                    + ((p4 * s[4] + p5 * s[5]) + (p6 * s[6] + p7 * s[7]));
                let r = c[j] - d;
                if r < best && !is_basic[j] {
                    best = r;
                    best_j = Some(j);
                }
            }
        }
        _ => {
            for j in 0..q {
                let col = &a_cols[j * p..(j + 1) * p];
                let rc = c[j] - dot_fast4(pi, col);
                if rc < best && !is_basic[j] {
                    best = rc;
                    best_j = Some(j);
                }
            }
        }
    }

    *best_rc = best;
    *enter_col = best_j;
}

/// 4-wide vertical SIMD Dantzig pricing over row-major `a_rows` (`p x q`).
///
/// Each row slice `&a_rows[r * q..(r + 1) * q]` is contiguous in column index `j`,
/// so 4-column chunks compile directly to packed AVX2 `vfmadd231pd` / NEON `fmla.2d`
/// with zero horizontal reductions.
#[allow(clippy::too_many_arguments)]
#[inline]
fn price_dantzig_fast_rows(
    p: usize,
    q: usize,
    a_rows: &[f64],
    c: &[f64],
    pi: &[f64],
    is_basic: &[bool],
    best_rc: &mut f64,
    enter_col: &mut Option<usize>,
) {
    let mut best = *best_rc;
    let mut best_j = *enter_col;
    let blocks = q / 4;
    let q4 = blocks * 4;

    match p {
        6 => {
            let [p0, p1, p2, p3, p4, p5] = [pi[0], pi[1], pi[2], pi[3], pi[4], pi[5]];
            let r0 = &a_rows[0..q];
            let r1 = &a_rows[q..2 * q];
            let r2 = &a_rows[2 * q..3 * q];
            let r3 = &a_rows[3 * q..4 * q];
            let r4 = &a_rows[4 * q..5 * q];
            let r5 = &a_rows[5 * q..6 * q];
            let mut j = 0usize;
            while j < q4 {
                let c_blk = &c[j..j + 4];
                let a0 = &r0[j..j + 4];
                let a1 = &r1[j..j + 4];
                let a2 = &r2[j..j + 4];
                let a3 = &r3[j..j + 4];
                let a4 = &r4[j..j + 4];
                let a5 = &r5[j..j + 4];
                let mut rc = [0.0_f64; 4];
                for lane in 0..4 {
                    let d = ((p0 * a0[lane] + p1 * a1[lane]) + (p2 * a2[lane] + p3 * a3[lane]))
                        + (p4 * a4[lane] + p5 * a5[lane]);
                    rc[lane] = c_blk[lane] - d;
                }
                for (lane, &val) in rc.iter().enumerate() {
                    if val < best && !is_basic[j + lane] {
                        best = val;
                        best_j = Some(j + lane);
                    }
                }
                j += 4;
            }
            for col in q4..q {
                let d = ((p0 * r0[col] + p1 * r1[col]) + (p2 * r2[col] + p3 * r3[col]))
                    + (p4 * r4[col] + p5 * r5[col]);
                let val = c[col] - d;
                if val < best && !is_basic[col] {
                    best = val;
                    best_j = Some(col);
                }
            }
        }
        7 => {
            let [p0, p1, p2, p3, p4, p5, p6] = [pi[0], pi[1], pi[2], pi[3], pi[4], pi[5], pi[6]];
            let r0 = &a_rows[0..q];
            let r1 = &a_rows[q..2 * q];
            let r2 = &a_rows[2 * q..3 * q];
            let r3 = &a_rows[3 * q..4 * q];
            let r4 = &a_rows[4 * q..5 * q];
            let r5 = &a_rows[5 * q..6 * q];
            let r6 = &a_rows[6 * q..7 * q];
            let mut j = 0usize;
            while j < q4 {
                let c_blk = &c[j..j + 4];
                let a0 = &r0[j..j + 4];
                let a1 = &r1[j..j + 4];
                let a2 = &r2[j..j + 4];
                let a3 = &r3[j..j + 4];
                let a4 = &r4[j..j + 4];
                let a5 = &r5[j..j + 4];
                let a6 = &r6[j..j + 4];
                let mut rc = [0.0_f64; 4];
                for lane in 0..4 {
                    let d = ((p0 * a0[lane] + p1 * a1[lane]) + (p2 * a2[lane] + p3 * a3[lane]))
                        + ((p4 * a4[lane] + p5 * a5[lane]) + p6 * a6[lane]);
                    rc[lane] = c_blk[lane] - d;
                }
                for (lane, &val) in rc.iter().enumerate() {
                    if val < best && !is_basic[j + lane] {
                        best = val;
                        best_j = Some(j + lane);
                    }
                }
                j += 4;
            }
            for col in q4..q {
                let d = ((p0 * r0[col] + p1 * r1[col]) + (p2 * r2[col] + p3 * r3[col]))
                    + ((p4 * r4[col] + p5 * r5[col]) + p6 * r6[col]);
                let val = c[col] - d;
                if val < best && !is_basic[col] {
                    best = val;
                    best_j = Some(col);
                }
            }
        }
        8 => {
            let [p0, p1, p2, p3, p4, p5, p6, p7] =
                [pi[0], pi[1], pi[2], pi[3], pi[4], pi[5], pi[6], pi[7]];
            let r0 = &a_rows[0..q];
            let r1 = &a_rows[q..2 * q];
            let r2 = &a_rows[2 * q..3 * q];
            let r3 = &a_rows[3 * q..4 * q];
            let r4 = &a_rows[4 * q..5 * q];
            let r5 = &a_rows[5 * q..6 * q];
            let r6 = &a_rows[6 * q..7 * q];
            let r7 = &a_rows[7 * q..8 * q];
            let mut j = 0usize;
            while j < q4 {
                let c_blk = &c[j..j + 4];
                let a0 = &r0[j..j + 4];
                let a1 = &r1[j..j + 4];
                let a2 = &r2[j..j + 4];
                let a3 = &r3[j..j + 4];
                let a4 = &r4[j..j + 4];
                let a5 = &r5[j..j + 4];
                let a6 = &r6[j..j + 4];
                let a7 = &r7[j..j + 4];
                let mut rc = [0.0_f64; 4];
                for lane in 0..4 {
                    let d = ((p0 * a0[lane] + p1 * a1[lane]) + (p2 * a2[lane] + p3 * a3[lane]))
                        + ((p4 * a4[lane] + p5 * a5[lane]) + (p6 * a6[lane] + p7 * a7[lane]));
                    rc[lane] = c_blk[lane] - d;
                }
                for (lane, &val) in rc.iter().enumerate() {
                    if val < best && !is_basic[j + lane] {
                        best = val;
                        best_j = Some(j + lane);
                    }
                }
                j += 4;
            }
            for col in q4..q {
                let d = ((p0 * r0[col] + p1 * r1[col]) + (p2 * r2[col] + p3 * r3[col]))
                    + ((p4 * r4[col] + p5 * r5[col]) + (p6 * r6[col] + p7 * r7[col]));
                let val = c[col] - d;
                if val < best && !is_basic[col] {
                    best = val;
                    best_j = Some(col);
                }
            }
        }
        _ => {
            let mut j = 0usize;
            while j < q4 {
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
                for lane in 0..4 {
                    let val = c[j + lane] - d[lane];
                    if val < best && !is_basic[j + lane] {
                        best = val;
                        best_j = Some(j + lane);
                    }
                }
                j += 4;
            }
            for col in q4..q {
                let mut d = 0.0_f64;
                for (r, &pr) in pi.iter().enumerate().take(p) {
                    if pr != 0.0 {
                        d += pr * a_rows[r * q + col];
                    }
                }
                let val = c[col] - d;
                if val < best && !is_basic[col] {
                    best = val;
                    best_j = Some(col);
                }
            }
        }
    }

    *best_rc = best;
    *enter_col = best_j;
}
