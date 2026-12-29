# Mathematical Specification — `bankdea-rs`

**Data Envelopment Analysis (CCR/BCC), Malmquist Total Factor Productivity & Simar–Wilson Double Bootstrap in Pure Base Rust**

---

## 1. Notation, Matrix Dimensions, and Production Technology

### 1.1 Data Representation

Consider $N \ge 1$ Decision Making Units (DMUs; e.g., commercial banks), indexed $i, j \in \{1, \dots, N\}$, transforming $m \ge 1$ inputs into $s \ge 1$ outputs:

- Input vector of DMU $j$: $x_j = (x_{1j}, \dots, x_{mj})^\top \in \mathbb{R}_+^m$, with $\sum_{r=1}^m x_{rj} > 0$.
- Output vector of DMU $j$: $y_j = (y_{1j}, \dots, y_{sj})^\top \in \mathbb{R}_+^s$, with $\sum_{k=1}^s y_{kj} > 0$.
- Column-oriented technology matrices (used in LP formulations):
  $$X = [x_1, \dots, x_N] \in \mathbb{R}^{m \times N}, \qquad Y = [y_1, \dots, y_N] \in \mathbb{R}^{s \times N}.$$
- Public API storage layout (`DeaDataset`): row-major flat vectors `inputs` of length $N \cdot m$ (entry $(j, r)$ at index $j \cdot m + r$) and `outputs` of length $N \cdot s$ (entry $(j, k)$ at index $j \cdot s + k$). Internal LP builders index directly without redundant allocation.
- Optional environmental covariate matrix for second-stage inference:
  $$Z = \begin{bmatrix} z_1^\top \\ \vdots \\ z_N^\top \end{bmatrix} \in \mathbb{R}^{N \times k}, \qquad z_i \in \mathbb{R}^k,$$
  where column $0$ is conventionally the intercept $z_{i,0} = 1$ (if `include_intercept = true`), requiring $N > k + 1$ and full column rank $\operatorname{rank}(Z) = k$.

For panel Malmquist estimation over $T \ge 2$ balanced periods $t \in \{1, \dots, T\}$, $(X^t, Y^t)$ denotes the $N$-DMU snapshot in period $t$, with identical DMU ordering across all periods.

### 1.2 Non-Parametric DEA Production Possibility Sets

Given an observed sample $\mathcal{S} = \{(x_j, y_j)\}_{j=1}^N$, the piecewise-linear empirical production possibility set $\hat{T}$ under intensity vector $\lambda = (\lambda_1, \dots, \lambda_N)^\top \in \mathbb{R}_+^N$ is defined by the returns-to-scale (RTS) assumption:

$$\hat{T}_{\text{RTS}} = \left\{ (x, y) \in \mathbb{R}_+^m \times \mathbb{R}_+^s \;\middle|\; X\lambda \le x,\; Y\lambda \ge y,\; \lambda \in \Lambda_{\text{RTS}} \right\},$$

where the intensity cone/hull $\Lambda_{\text{RTS}}$ is:

| Model / RTS | Intensity Constraint $\Lambda_{\text{RTS}}$ | Primary Citation |
|---|---|---|
| **CRS** (CCR) | $\lambda \ge 0$ | Charnes, Cooper & Rhodes (1978, EJOR) |
| **VRS** (BCC) | $\lambda \ge 0,\; \mathbf{1}_N^\top \lambda = 1$ | Banker, Charnes & Cooper (1984, MS) |
| **NIRS** (Non-Increasing) | $\lambda \ge 0,\; \mathbf{1}_N^\top \lambda \le 1$ | Färe, Grosskopf & Lovell (1985) |
| **NDRS** (Non-Decreasing) | $\lambda \ge 0,\; \mathbf{1}_N^\top \lambda \ge 1$ | Färe, Grosskopf & Lovell (1985) |

Inclusion hierarchy: $\hat{T}_{\text{VRS}} \subseteq \hat{T}_{\text{NIRS}} \subseteq \hat{T}_{\text{CRS}}$ and $\hat{T}_{\text{VRS}} \subseteq \hat{T}_{\text{NDRS}} \subseteq \hat{T}_{\text{CRS}}$.

### 1.3 Farrell Efficiency vs. Shephard Distance Conventions

To prevent the sign and reciprocal mismatches common across DEA software (`FEAR`, `Benchmarking`, `rDEA`, `DEAP`), `bankdea-core` adopts explicit, unified conventions:

| Quantity | Input-Oriented | Output-Oriented | Frontier Value | Inefficient Range |
|---|---|---|---|---|
| **Farrell efficiency** (`score`) | $\hat{\theta}_i = \min\{\theta : (\theta x_i, y_i) \in \hat{T}\}$ | $\hat{\phi}_i = \max\{\phi : (x_i, \phi y_i) \in \hat{T}\}$ | $1$ | $\hat{\theta}_i \in (0, 1)$, $\hat{\phi}_i \in (1, \infty)$ |
| **Shephard distance** (`shephard_distance`) | $\hat{D}_I(x_i, y_i) = \sup\{\delta : (x_i/\delta, y_i) \in \hat{T}\} = \hat{\theta}_i^{-1}$ | $\hat{D}_O(x_i, y_i) = \inf\{\eta : (x_i, y_i/\eta) \in \hat{T}\} = \hat{\phi}_i^{-1}$ | $1$ | $\hat{D}_I > 1$, $\hat{D}_O \in (0, 1)$ |
| **Simar–Wilson (2007) inefficiency** $\hat{\delta}_i \ge 1$ | $\hat{\delta}_i = \hat{D}_I(x_i, y_i) = 1 / \hat{\theta}_i$ | $\hat{\delta}_i = \hat{\phi}_i = 1 / \hat{D}_O(x_i, y_i)$ | $1$ | $\hat{\delta}_i \in (1, \infty)$ |

**Exact CRS Identity**: Under CRS, $(x_i, \phi y_i) \in \hat{T}_{\text{CRS}} \iff (\phi^{-1} x_i, y_i) \in \hat{T}_{\text{CRS}}$, hence
$$\hat{\theta}_i^{\text{CRS}} = \frac{1}{\hat{\phi}_i^{\text{CRS}}} = \hat{D}_{O,\text{CRS}}(x_i, y_i) = \frac{1}{\hat{D}_{I,\text{CRS}}(x_i, y_i)}.$$
Under VRS, $\hat{\theta}_i^{\text{VRS}} \neq 1/\hat{\phi}_i^{\text{VRS}}$ in general, although $\hat{\theta}_i^{\text{VRS}} = 1 \iff \hat{\phi}_i^{\text{VRS}} = 1$ for strictly positive DMUs.

---

## 2. Two-Stage CCR/BCC DEA Models, Slacks, Peers, Duals, and RTS

### 2.1 Why Lexicographic Two-Stage DEA Replaces Non-Archimedean $\varepsilon$

Textbook CCR/BCC models often write $\min \theta - \varepsilon (\mathbf{1}_m^\top s^- + \mathbf{1}_s^\top s^+)$ with a "non-Archimedean infinitesimal" $\varepsilon > 0$. In finite IEEE-754 `f64` arithmetic, any fixed $\varepsilon$ (e.g., $10^{-6}$) perturbs the radial optimum $\hat{\theta}_i$ by $O(\varepsilon \|s\|_1)$, violating the $10^{-8}$ parity requirement (Ali & Seiford 1993). `bankdea-core` therefore solves the **exact lexicographic two-stage formulation** (Cooper, Seiford & Tone 2007):

#### Stage 1: Radial Envelopment Linear Program

- **Input-oriented** ($m + s$ constraints for CRS; $m + s + 1$ for VRS/NIRS/NDRS; $N + 1 + m + s$ variables plus 1 slack for NIRS/NDRS):
  $$\begin{aligned}
  \hat{\theta}_i = \min_{\theta, \lambda, s^-, s^+} \quad & \theta \\
  \text{s.t.} \quad & X \lambda - \theta x_i + s^- = 0, \\
  & Y \lambda - s^+ = y_i, \\
  & \lambda \in \Lambda_{\text{RTS}}, \quad s^- \in \mathbb{R}_+^m, \quad s^+ \in \mathbb{R}_+^s, \quad \theta \ge 0.
  \end{aligned}$$
  *(Note: For any $(x_i, y_i) \ge 0$ with $x_i \neq 0, y_i \neq 0$, the optimal radial factor strictly satisfies $\theta^* > 0$, so constraining $\theta \ge 0$ does not alter the optimum.)*

- **Output-oriented**:
  $$\begin{aligned}
  \hat{\phi}_i = \max_{\phi, \lambda, s^-, s^+} \quad & \phi \\
  \text{s.t.} \quad & X \lambda + s^- = x_i, \\
  & Y \lambda - \phi y_i - s^+ = 0, \\
  & \lambda \in \Lambda_{\text{RTS}}, \quad s^- \in \mathbb{R}_+^m, \quad s^+ \in \mathbb{R}_+^s, \quad \phi \ge 0.
  \end{aligned}$$

#### Stage 2: Exact Max-Slack Linear Program at Fixed Optimal Radial Score

Holding $\theta = \hat{\theta}_i$ (input-oriented) or $\phi = \hat{\phi}_i$ (output-oriented) fixed at the Stage 1 optimum:

- **Input-oriented Stage 2**:
  $$\begin{aligned}
  S_i^* = \max_{\lambda, s^-, s^+} \quad & \mathbf{1}_m^\top s^- + \mathbf{1}_s^\top s^+ \\
  \text{s.t.} \quad & X \lambda + s^- = \hat{\theta}_i x_i, \\
  & Y \lambda - s^+ = y_i, \\
  & \lambda \in \Lambda_{\text{RTS}}, \quad s^- \ge 0, \quad s^+ \ge 0.
  \end{aligned}$$

- **Output-oriented Stage 2**:
  $$\begin{aligned}
  S_i^* = \max_{\lambda, s^-, s^+} \quad & \mathbf{1}_m^\top s^- + \mathbf{1}_s^\top s^+ \\
  \text{s.t.} \quad & X \lambda + s^- = x_i, \\
  & Y \lambda - s^+ = \hat{\phi}_i y_i, \\
  & \lambda \in \Lambda_{\text{RTS}}, \quad s^- \ge 0, \quad s^+ \ge 0.
  \end{aligned}$$

From the Stage 2 optimum $(\lambda^*, s^{-*}, s^{+*})$:
- **Frontier projection targets**:
  - Input-oriented: $x_i^* = \hat{\theta}_i x_i - s^{-*} = X\lambda^*$, $y_i^* = y_i + s^{+*} = Y\lambda^*$.
  - Output-oriented: $x_i^* = x_i - s^{-*} = X\lambda^*$, $y_i^* = \hat{\phi}_i y_i + s^{+*} = Y\lambda^*$.
- **Reference peer set**: $E_i = \{(j, \lambda_j^*) : \lambda_j^* > \tau_{\text{peer}}\}$ (default $\tau_{\text{peer}} = 10^{-9}$).
- **Strong (Pareto–Koopmans) efficiency**: DMU $i$ is strongly efficient iff $|\hat{\theta}_i - 1| \le \tau_{\text{eff}}$ (or $|\hat{\phi}_i - 1| \le \tau_{\text{eff}}$) **and** the scale-invariant normalized slack satisfies $\sum_{r=1}^m s_r^{-*} / \max_j x_{rj} + \sum_{k=1}^s s_k^{+*} / \max_j y_{kj} \le \tau_{\text{slack}}$ (default $\tau_{\text{eff}} = 10^{-9}$, $\tau_{\text{slack}} = 10^{-9}$). Normalizing by column maxima prevents raw floating-point roundoff on $\$10^8$ thousand-USD bank balance sheets from triggering false weak-efficiency flags while preserving exact Pareto–Koopmans equivalence. If radial score $= 1$ but normalized slack $> \tau_{\text{slack}}$, DMU $i$ is **weakly efficient** (Farrell efficient, Pareto–Koopmans inefficient).

### 2.2 Dual (Multiplier) Formulations and Shadow Prices

The Stage 1 simplex dual multipliers $(v^*, u^*, u_0^*)$ directly solve the multiplier LPs (verified via Lagrangian duality):

- **Input-oriented Multiplier LP**:
  $$\begin{aligned}
  \max_{u \in \mathbb{R}_+^s,\; v \in \mathbb{R}_+^m,\; u_0} \quad & u^\top y_i - u_0 \\
  \text{s.t.} \quad & v^\top x_i = 1, \\
  & u^\top Y - v^\top X - u_0 \mathbf{1}_N^\top \le 0^\top,
  \end{aligned}$$
  with $u_0 = 0$ (CRS), $u_0 \in \mathbb{R}$ free (VRS), $u_0 \ge 0$ (NIRS), and $u_0 \le 0$ (NDRS). Strong duality requires $u^{*\top} y_i - u_0^* = \hat{\theta}_i$.

- **Output-oriented Multiplier LP**:
  $$\begin{aligned}
  \min_{u \in \mathbb{R}_+^s,\; v \in \mathbb{R}_+^m,\; w_0} \quad & v^\top x_i + w_0 \\
  \text{s.t.} \quad & u^\top y_i = 1, \\
  & v^\top X - u^\top Y + w_0 \mathbf{1}_N^\top \ge 0^\top,
  \end{aligned}$$
  with $w_0 = 0$ (CRS), $w_0 \in \mathbb{R}$ free (VRS), $w_0 \ge 0$ (NIRS), and $w_0 \le 0$ (NDRS). Strong duality requires $v^{*\top} x_i + w_0^* = \hat{\phi}_i$.

### 2.3 Scale Efficiency and Returns-to-Scale (RTS) Characterization

For every DMU $i$, **Scale Efficiency** ($\text{SE}_i \in (0, 1]$) measures the ratio of CRS to VRS technical efficiency:

$$\text{SE}_i = \begin{cases}
\dfrac{\hat{\theta}_i^{\text{CRS}}}{\hat{\theta}_i^{\text{VRS}}} \in (0, 1], & \text{input-oriented}, \\[10pt]
\dfrac{\hat{\phi}_i^{\text{VRS}}}{\hat{\phi}_i^{\text{CRS}}} = \dfrac{\hat{D}_{O,\text{CRS}}(x_i, y_i)}{\hat{D}_{O,\text{VRS}}(x_i, y_i)} \in (0, 1], & \text{output-oriented}.
\end{cases}$$

Because alternate dual optima at extreme frontier vertices can make a single simplex dual intercept $u_0^*$ non-unique (Banker & Thrall 1992), `bankdea-core` classifies local RTS using the **Färe, Grosskopf & Lovell (1985, 1994) NIRS scale method**, which depends solely on unique optimal objective values $(\text{CRS}, \text{VRS}, \text{NIRS})$:

1. **Constant Returns to Scale (CRS / MPSS)**: $|\text{SE}_i - 1| \le \tau_{\text{rts}}$ (i.e., CRS and VRS radial scores coincide; DMU projects to Most Productive Scale Size).
2. **Decreasing Returns to Scale (DRS, supra-optimal scale)**: $\text{SE}_i < 1 - \tau_{\text{rts}}$ **and** $|\hat{\theta}_i^{\text{VRS}} - \hat{\theta}_i^{\text{NIRS}}| \le \tau_{\text{rts}}$ (input) or $|\hat{\phi}_i^{\text{VRS}} - \hat{\phi}_i^{\text{NIRS}}| \le \tau_{\text{rts}}$ (output). Here $\sum \lambda_j^{\text{CRS}} > 1$, so imposing $\sum \lambda_j \le 1$ binds at $1$ and matches VRS.
3. **Increasing Returns to Scale (IRS, sub-optimal scale)**: $\text{SE}_i < 1 - \tau_{\text{rts}}$ **and** $\hat{\theta}_i^{\text{NIRS}} < \hat{\theta}_i^{\text{VRS}} - \tau_{\text{rts}}$ (input) or $\hat{\phi}_i^{\text{NIRS}} > \hat{\phi}_i^{\text{VRS}} + \tau_{\text{rts}}$ (output). Here $\sum \lambda_j^{\text{CRS}} < 1$, so $\sum \lambda_j \le 1$ is non-binding relative to CRS and strictly differs from VRS.

*(Remark on Banker & Thrall 1992)*: At a VRS frontier vertex where $\text{SE}_i = 1$, multiple supporting hyperplanes may exist with dual intercepts spanning $[u_0^-, u_0^+]$ containing $0$; the FGL method unambiguously assigns `CRS` to all MPSS points ($\text{SE}_i = 1$), consistent with `Benchmarking` and `DEAP`.

---

## 3. Exact Two-Phase Revised Simplex LP Solver in Pure Base Rust

### 3.1 Standard Computational Form

Every DEA Stage 1, DEA Stage 2, and cross-period Malmquist LP is converted to standard minimization form:

$$\min_{z \in \mathbb{R}^q} c^\top z \qquad \text{s.t.} \qquad A z = b, \quad z \ge 0,$$

with $A \in \mathbb{R}^{p \times q}$ stored in **column-major** layout (`col_data[j * p + r]`), $b \in \mathbb{R}_{\ge 0}^p$ (any row with $b_r < 0$ is negated prior to adding slack/surplus/artificial variables), and $c \in \mathbb{R}^q$.

**Dimensional Asymmetry in Banking DEA**: For $N = 1{,}000$ banks, $m = 3$ inputs, $s = 3$ outputs, and VRS:
$$p = m + s + 1 = 7, \qquad q = N + 1 + m + s = 1{,}007.$$
The basis matrix $B \in \mathbb{R}^{p \times p}$ is only $7 \times 7$, whereas a full simplex tableau is $7 \times 1{,}007$. Revised Simplex operates exclusively on the $p \times p$ basis factorization and never mutates the $p \times q$ constraint matrix $A$.

### 3.2 Ruiz $\ell_\infty$ Equilibration Scaling

US commercial bank Call Reports span five orders of magnitude in asset scale (from $\$10^4$ thousand to $\$10^9$ thousand). Before running Simplex, `SimplexSolver` optionally applies $K_{\text{eq}}$ iterations (default $K_{\text{eq}} = 8$) of **Ruiz (2001) $\ell_\infty$ equilibration**:

1. Initialize diagonal scaling vectors $d_r = \mathbf{1}_p$, $d_c = \mathbf{1}_q$, and $\tilde{A} = A$.
2. For $k = 1, \dots, K_{\text{eq}}$:
   - Row scaling: $r_i = \max_j |\tilde{A}_{ij}|$; if $r_i > 0$, set $\alpha_i = r_i^{-1/2}$, $d_{r,i} \leftarrow d_{r,i} \alpha_i$, $\tilde{A}_{i,:} \leftarrow \alpha_i \tilde{A}_{i,:}$.
   - Column scaling: $s_j = \max_i |\tilde{A}_{ij}|$; if $s_j > 0$, set $\beta_j = s_j^{-1/2}$, $d_{c,j} \leftarrow d_{c,j} \beta_j$, $\tilde{A}_{:,j} \leftarrow \beta_j \tilde{A}_{:,j}$.
   - Stop early if $\max_i |1 - r_i| < 10^{-6}$ and $\max_j |1 - s_j| < 10^{-6}$.
3. Transform RHS and cost: $\tilde{b} = D_r b$, $\tilde{c} = D_c c$.
4. Solve $\min \tilde{c}^\top \tilde{z}$ s.t. $\tilde{A} \tilde{z} = \tilde{b}, \tilde{z} \ge 0$ to obtain primal $\tilde{z}^*$, dual $\tilde{\pi}^*$, reduced costs $\tilde{r}^*$.
5. Recover exact original-scale solution:
   $$z^* = D_c \tilde{z}^*, \qquad \pi^* = D_r \tilde{\pi}^*, \qquad \bar{c}^* = D_c^{-1} \tilde{r}^*, \qquad c^\top z^* = \tilde{c}^\top \tilde{z}^*.$$
   Note that scaling preserves feasibility, optimality, and exact objective value identically for all RTS models (CRS, VRS, NIRS, NDRS) and both DEA stages.

### 3.3 Two-Phase Simplex Algorithm

#### Simplex Phase I (Auxiliary Feasibility)

Identify columns of $\tilde{A}$ that form a unit identity column (existing non-negative slack variables with single entry $+1$). For every row $r \in \{0, \dots, p-1\}$ lacking an identity column, append an artificial variable $a_r \ge 0$ with column $e_r$ and Phase I cost $+1$ (all original variables have Phase I cost $0$).

1. Starting basis $B_0 = I_p$, $z_{B_0} = \tilde{b} \ge 0$ is immediately primal feasible.
2. Minimize $w = \sum a_r$ via the Revised Simplex kernel.
3. **Feasibility check**:
   - If $w^* > \epsilon_{\text{feas}}$ (default $10^{-10} \cdot (1 + \|\tilde{b}\|_\infty)$): return `LpStatus::Infeasible`.
   - If $w^* \le \epsilon_{\text{feas}}$ and any artificial variable remains in the basis at value $0$ (degenerate basic artificial): perform a **basis-cleaning pivot** choosing any non-basic original column $j$ with $|(B^{-1} \tilde{a}_j)_k| > \epsilon_{\text{piv}}$ to drive the artificial out of the basis; if no such column exists, row $k$ is linearly redundant and dropped from the active basis.

#### Simplex Phase II (Primary Optimization)

Starting from the feasible original basis produced by Phase I, optimize $\tilde{c}^\top \tilde{z}$ using the **Revised Simplex iteration**:

1. **Basis Factorization**: Maintain $P B = L U$ via Gaussian elimination with partial pivoting (`LuFactorization`), where $B = \tilde{A}_{:, \mathcal{B}} \in \mathbb{R}^{p \times p}$.
   - For typical DEA dimensions ($p \le 32$), direct $p \times p$ LU refactorization takes $\frac{2}{3} p^3 \approx 230$ FLOPs ($< 0.2\,\mu\text{s}$) and eliminates eta-file roundoff drift completely.
   - For larger $p > 32$, use Product Form of the Inverse (eta-file updates) with full LU refactorization every $\min(40, p)$ pivots or whenever $\|B z_B - \tilde{b}\|_\infty > 10^{-11}$.
2. **BTRAN (Dual Multipliers)**: Solve $B^\top \pi = \tilde{c}_{\mathcal{B}}$ via $U^\top y = \tilde{c}_{\mathcal{B}}$, $L^\top (P \pi) = y$ in $O(p^2)$.
3. **Pricing (Entering Variable)**: Compute reduced costs $\bar{c}_j = \tilde{c}_j - \pi^\top \tilde{a}_j$ for all non-basic $j \in \mathcal{N}$:
   - Standard mode (Dantzig rule): pick $e = \arg\min_{j \in \mathcal{N}} \bar{c}_j$.
   - If $\bar{c}_e \ge -\epsilon_{\text{opt}}$ (default $\epsilon_{\text{opt}} = 10^{-10}$): **OPTIMAL**.
   - Anti-cycling mode (Bland's Rule, activated after $k_{\text{stall}} = 12$ consecutive degenerate pivots with step length $\alpha \le \epsilon_{\text{feas}}$): pick the **smallest index** $e \in \mathcal{N}$ with $\bar{c}_e < -\epsilon_{\text{opt}}$.
4. **FTRAN (Pivot Column Direction)**: Solve $B d = \tilde{a}_e$ in $O(p^2)$.
5. **Ratio Test (Leaving Variable)**:
   - Unboundedness check: if $d_k \le \epsilon_{\text{piv}}$ (default $10^{-11}$) for all $k \in \{0, \dots, p-1\}$, return `LpStatus::Unbounded`.
   - **Harris (1973) Two-Pass Ratio Test** (standard mode, prevents tiny-pivot instability):
     - Pass 1: Compute relaxed maximum step $\theta_{\max} = \min_{k:\, d_k > \epsilon_{\text{piv}}} \frac{z_{B,k} + \epsilon_{\text{feas}}}{d_k}$.
     - Pass 2: Among all $k$ with $d_k > \epsilon_{\text{piv}}$ and $z_{B,k} / d_k \le \theta_{\max}$, select leaving row $\ell = \arg\max_k d_k$ (largest pivot element!).
   - **Bland's Rule** (anti-cycling mode): among all $k$ with $d_k > \epsilon_{\text{piv}}$ achieving $\min_k (z_{B,k} / d_k)$ within $\epsilon_{\text{feas}}$, choose $\ell$ minimizing basic variable index $\mathcal{B}[\ell]$.
6. **Basis Update**: Swap $\mathcal{B}[\ell] \leftarrow e$, update $z_B$, increment degenerate-stall counter if step $\alpha \le \epsilon_{\text{feas}}$ (else reset to $0$), and periodically re-solve $B z_B = \tilde{b}$ directly from fresh LU to eliminate accumulated drift.

### 3.4 Post-Solve Verification and Complexity

Before returning `LpStatus::Optimal`, verify on the unscaled original LP:
- Primal feasibility: $\|A z^* - b\|_\infty \le \epsilon_{\text{verify}}(1 + \|b\|_\infty)$ and $\min_j z_j^* \ge -\epsilon_{\text{verify}}$.
- Dual feasibility: $\min_j (c_j - \pi^{*\top} A_{:,j}) \ge -\epsilon_{\text{verify}}(1 + \|c\|_\infty)$.
- Strong duality gap: $|c^\top z^* - b^\top \pi^*| \le \epsilon_{\text{verify}}(1 + |c^\top z^*|)$.

**Complexity**:
- Per pivot: $O(p^3 + p q)$ with direct LU (for $p \ll q$, dominated by the cache-contiguous $O(pq)$ pricing dot products).
- Typical DEA pivot count: $O(p)$ to $O(2p)$ pivots ($\approx 8$–$20$ pivots for $m=3, s=3$).
- Total cost per full $N$-DMU DEA solve: $O(N \cdot p_{\text{pivots}} \cdot p \cdot N) = O(N^2 p^2)$, parallelized across DMUs with `std::thread::scope` for $O(N^2 p^2 / P_{\text{threads}})$.

---

## 4. Färe–Grosskopf–Norris–Zhang (1994) Malmquist TFP Index

### 4.1 Four Benchmark Distance Functions

Given a balanced panel $\{(X^t, Y^t)\}_{t=1}^T$ of $N$ DMUs, for each adjacent period transition $t \to t+1$ ($t = 1, \dots, T-1$) and each DMU $i \in \{1, \dots, N\}$, solve four **CRS** cross-period/within-period distance functions:

1. Within-period $t$: $D_{O,C}^t(x_i^t, y_i^t) = [\hat{\phi}_{i,C}^{t,t}]^{-1}$ (or input $\hat{\theta}_{i,C}^{t,t} = [D_{I,C}^t(x_i^t, y_i^t)]^{-1}$).
2. Within-period $t+1$: $D_{O,C}^{t+1}(x_i^{t+1}, y_i^{t+1}) = [\hat{\phi}_{i,C}^{t+1,t+1}]^{-1}$.
3. Mixed-period ($t+1$ evaluated against $t$ frontier):
   $$D_{O,C}^t(x_i^{t+1}, y_i^{t+1}) = \left[\max_{\phi, \lambda \ge 0} \left\{ \phi : X^t \lambda \le x_i^{t+1},\; Y^t \lambda \ge \phi y_i^{t+1} \right\}\right]^{-1}.$$
4. Mixed-period ($t$ evaluated against $t+1$ frontier):
   $$D_{O,C}^{t+1}(x_i^t, y_i^t) = \left[\max_{\phi, \lambda \ge 0} \left\{ \phi : X^{t+1} \lambda \le x_i^t,\; Y^{t+1} \lambda \ge \phi y_i^t \right\}\right]^{-1}.$$

**CRS Benchmark Requirement**: As established by Färe, Grosskopf, Norris & Zhang (1994, AER) and proved formally by Grifell-Tatjé & Lovell (1995), the Malmquist TFP index MUST use CRS benchmark technologies for the four core distance functions so that scale economies are accurately reflected in total factor productivity.

### 4.2 Output-Oriented and Input-Oriented Malmquist Decompositions

We adopt the universal convention that **index $> 1$ indicates productivity/efficiency/technical progress**, $< 1$ indicates regress, and $= 1$ indicates no change (matching FGNZ 1994, Coelli et al. 2005, `DEAP`, and `Benchmarking::malmq`).

#### Two-Way Decomposition ($\text{TFP} = \text{EC} \times \text{TC}$)

- **Output-oriented (FGNZ 1994, Eq. 5–7)**:
  $$\text{EC}_{i}^{t,t+1} = \frac{D_{O,C}^{t+1}(x_i^{t+1}, y_i^{t+1})}{D_{O,C}^t(x_i^t, y_i^t)},$$
  $$\text{TC}_{i}^{t,t+1} = \left[ \frac{D_{O,C}^t(x_i^{t+1}, y_i^{t+1})}{D_{O,C}^{t+1}(x_i^{t+1}, y_i^{t+1})} \cdot \frac{D_{O,C}^t(x_i^t, y_i^t)}{D_{O,C}^{t+1}(x_i^t, y_i^t)} \right]^{1/2},$$
  $$M_i^{t,t+1} = \text{EC}_i^{t,t+1} \times \text{TC}_i^{t,t+1} = \left[ \frac{D_{O,C}^t(x_i^{t+1}, y_i^{t+1})}{D_{O,C}^t(x_i^t, y_i^t)} \cdot \frac{D_{O,C}^{t+1}(x_i^{t+1}, y_i^{t+1})}{D_{O,C}^{t+1}(x_i^t, y_i^t)} \right]^{1/2}.$$

- **Input-oriented** (using Farrell input scores $\theta_{C}^\tau(x^s, y^s) = [D_{I,C}^\tau(x^s, y^s)]^{-1}$):
  $$\text{EC}_{I,i}^{t,t+1} = \frac{\theta_C^{t+1}(x_i^{t+1}, y_i^{t+1})}{\theta_C^t(x_i^t, y_i^t)} = \frac{D_{I,C}^t(x_i^t, y_i^t)}{D_{I,C}^{t+1}(x_i^{t+1}, y_i^{t+1})},$$
  $$\text{TC}_{I,i}^{t,t+1} = \left[ \frac{\theta_C^t(x_i^{t+1}, y_i^{t+1})}{\theta_C^{t+1}(x_i^{t+1}, y_i^{t+1})} \cdot \frac{\theta_C^t(x_i^t, y_i^t)}{\theta_C^{t+1}(x_i^t, y_i^t)} \right]^{1/2} = \left[ \frac{D_{I,C}^{t+1}(x_i^{t+1}, y_i^{t+1})}{D_{I,C}^t(x_i^{t+1}, y_i^{t+1})} \cdot \frac{D_{I,C}^{t+1}(x_i^t, y_i^t)}{D_{I,C}^t(x_i^t, y_i^t)} \right]^{1/2},$$
  $$M_{I,i}^{t,t+1} = \text{EC}_{I,i}^{t,t+1} \times \text{TC}_{I,i}^{t,t+1}.$$
  Since $\theta_C^\tau(x^s, y^s) = D_{O,C}^\tau(x^s, y^s)$ identically under CRS, **$M_{I,i} \equiv M_{O,i}$, $\text{EC}_{I,i} \equiv \text{EC}_{O,i}$, and $\text{TC}_{I,i} \equiv \text{TC}_{O,i}$**. *(Note: Caves, Christensen & Diewert (1982) define input Malmquist as the reciprocal $M_{I}^{\text{CCD}} = 1 / M_I$ where $< 1$ indicates growth; `bankdea-core` reports $M_I > 1$ for growth across both orientations.)*

#### Three-Way VRS Decomposition (FGNZ 1994, Eq. 8: $\text{TFP} = \text{PEC} \times \text{SEC} \times \text{TC}$)

Solving two additional **within-period VRS** distance functions $D_{O,V}^t(x_i^t, y_i^t)$ and $D_{O,V}^{t+1}(x_i^{t+1}, y_i^{t+1})$ (or $\theta_V^t, \theta_V^{t+1}$ for input orientation):

$$\text{PEC}_i^{t,t+1} = \begin{cases}
\dfrac{D_{O,V}^{t+1}(x_i^{t+1}, y_i^{t+1})}{D_{O,V}^t(x_i^t, y_i^t)}, & \text{output-oriented}, \\[10pt]
\dfrac{\theta_V^{t+1}(x_i^{t+1}, y_i^{t+1})}{\theta_V^t(x_i^t, y_i^t)}, & \text{input-oriented},
\end{cases}
\qquad
\text{SEC}_i^{t,t+1} = \frac{\text{SE}_i^{t+1}}{\text{SE}_i^t} = \frac{\text{EC}_i^{t,t+1}}{\text{PEC}_i^{t,t+1}},$$

so that the multiplicative identity holds to machine precision:
$$M_i^{t,t+1} = \text{PEC}_i^{t,t+1} \times \text{SEC}_i^{t,t+1} \times \text{TC}_i^{t,t+1}.$$
Because VRS distance functions are only ever evaluated within their own period, FGNZ (1994) avoids the mixed-period VRS LP infeasibility that affects Ray & Desli (1997).

### 4.3 Log-Space Panel Aggregation, Edge Cases, and Complexity

- **Geometric mean aggregation** across the $N_{\text{valid}}$ feasible DMUs in transition $t \to t+1$:
  $$\overline{M}_{\text{geom}}^{t,t+1} = \exp\!\left(\frac{1}{N_{\text{valid}}} \sum_{i=1}^{N_{\text{valid}}} \ln M_i^{t,t+1}\right),$$
  computed with Kahan compensated summation so that $\overline{M}_{\text{geom}} = \overline{\text{EC}}_{\text{geom}} \times \overline{\text{TC}}_{\text{geom}} = \overline{\text{PEC}}_{\text{geom}} \times \overline{\text{SEC}}_{\text{geom}} \times \overline{\text{TC}}_{\text{geom}}$ holds to `< 1e-14`.
- **Edge cases**:
  - Under strictly positive data $(X^t, Y^t) > 0$, all four CRS LPs are guaranteed feasible and bounded.
  - Under semi-positive data (zeros in some input/output dimensions), a mixed-period CRS LP can occasionally be infeasible (if DMU $i$ produces an output in $t+1$ that no DMU produced in $t$). Such DMUs are flagged `is_feasible = false` with `None` components rather than panicking or silently injecting zeros.
- **Complexity**: Within-period CRS LPs are cached across adjacent transitions, requiring $N T$ within-period CRS LPs + $2 N (T - 1)$ mixed-period CRS LPs (+ $N T$ within-period VRS LPs if `decompose_vrs = true`), fully parallelizable across DMUs.

---

## 5. Simar & Wilson (1998) Smoothed Homogeneous Bootstrap

### 5.1 Statistical Problem

Because the DEA frontier $\hat{T}$ is an inner approximation of the true production set $T$ ($\hat{T} \subseteq T$), DEA efficiency estimates exhibit systematic finite-sample bias ($\hat{\theta}_i \ge \theta_i$ for input orientation; $\hat{\phi}_i \le \phi_i$ for output orientation) and serial correlation across DMUs. Naive Efron resampling from the empirical distribution of $(x_j, y_j)$ is **inconsistent** at the boundary $\theta = 1$ (Simar & Wilson 1998, Theorem 1). The **smoothed homogeneous bootstrap** resolves inconsistency by drawing from a boundary-reflected Gaussian kernel density estimate of the efficiency scores.

### 5.2 Bandwidth Selection ($h > 0$)

Let $\hat{s} = (\hat{s}_1, \dots, \hat{s}_N)$ denote the original Farrell efficiency scores ($\hat{\theta}_i \in (0, 1]$ for input orientation; $\hat{\phi}_i \ge 1$ for output orientation), with sample standard deviation $\hat{\sigma}_{\text{sample}} = \sqrt{\frac{1}{N-1}\sum_{i=1}^N (\hat{s}_i - \bar{\hat{s}})^2}$ and population variance $\hat{\sigma}_{\text{pop}}^2 = \frac{1}{N}\sum_{i=1}^N (\hat{s}_i - \bar{\hat{s}})^2$.

Supported bandwidth rules (`BandwidthMethod`):
1. **Silverman Robust Rule (`Silverman`, R `bw.nrd0` on $\hat{s}$)**:
   $$h = 0.9 \min\!\left(\hat{\sigma}_{\text{sample}},\; \frac{\text{IQR}(\hat{s})}{1.34}\right) N^{-1/5},$$
   falling back to $0.9 \hat{\sigma}_{\text{sample}} N^{-1/5}$ if $\text{IQR}(\hat{s}) = 0$.
2. **Reflected Silverman Rule (`SilvermanReflected`, Silverman 1986 §2.10 / Simar & Wilson 1998)**:
   Form the reflected $2N$-vector $\tilde{s}_{\text{ref}} = (\hat{s}_1, \dots, \hat{s}_N, 2 - \hat{s}_1, \dots, 2 - \hat{s}_N)$ and compute:
   $$h = 0.9 \min\!\left(\hat{\sigma}_{\text{sample}}(\tilde{s}_{\text{ref}}),\; \frac{\text{IQR}(\tilde{s}_{\text{ref}})}{1.34}\right) (2N)^{-1/5}.$$
3. **Normal Reference Rule (`NormalReference`)**:
   $$h = \left(\frac{4}{3 N}\right)^{1/5} \hat{\sigma}_{\text{sample}} \approx 1.059224\,\hat{\sigma}_{\text{sample}} N^{-1/5}.$$
4. **Sheather–Jones Direct Plug-In (`SheatherJones`, Sheather & Jones 1991, JRSS-B)**:
   Solves the fixed-point equation $h = \left[R(K) / \left(\mu_2(K)^2 \hat{S}_D(\alpha(h)) (2N)\right)\right]^{1/5}$ on the reflected $2N$ density using Gaussian kernel derivatives and bisection/Newton root-finding.
5. **Fixed Bandwidth (`Fixed(h)`)**: User-supplied $h > 0$ (essential for exact cross-package parity testing).

### 5.3 Bootstrap Loop ($b = 1, \dots, B$)

For each replication $b = 1, \dots, B$ (independent deterministic RNG stream derived from `(seed, b)`):

1. **Resample**: Draw $\beta_1^*, \dots, \beta_N^*$ independently with replacement uniformly from $\{\hat{s}_1, \dots, \hat{s}_N\}$, and let $\bar{\beta}^* = \frac{1}{N} \sum_{j=1}^N \beta_j^*$.
2. **Smooth and Reflect Across Boundary $1$**: Draw $\varepsilon_j^* \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$ and compute:
   - **Input-oriented** ($\hat{\theta}_j \in (0, 1]$):
     $$\tilde{\theta}_{j,b}^* = \begin{cases} \beta_j^* + h \varepsilon_j^*, & \text{if } \beta_j^* + h \varepsilon_j^* \le 1, \\ 2 - (\beta_j^* + h \varepsilon_j^*), & \text{if } \beta_j^* + h \varepsilon_j^* > 1. \end{cases}$$
   - **Output-oriented** ($\hat{\phi}_j \ge 1$):
     $$\tilde{\phi}_{j,b}^* = \begin{cases} \beta_j^* + h \varepsilon_j^*, & \text{if } \beta_j^* + h \varepsilon_j^* \ge 1, \\ 2 - (\beta_j^* + h \varepsilon_j^*), & \text{if } \beta_j^* + h \varepsilon_j^* < 1. \end{cases}$$
3. **Variance-Preserving Rescaling (Simar & Wilson 1998, Eq. 4.10)**:
   Because $\operatorname{Var}(\beta_j^* + h\varepsilon_j^* \mid \mathcal{S}) = \hat{\sigma}_{\text{pop}}^2 + h^2$, rescale toward $\bar{\beta}^*$:
   $$s_{j,b}^* = \bar{\beta}^* + \frac{\tilde{s}_{j,b}^* - \bar{\beta}^*}{\sqrt{1 + h^2 / \hat{\sigma}_{\text{pop}}^2}}.$$
   **Boundary preservation proof**: Letting $c = (1 + h^2 / \hat{\sigma}_{\text{pop}}^2)^{-1/2} \in (0, 1]$, $s_{j,b}^* = (1 - c)\bar{\beta}^* + c \tilde{s}_{j,b}^*$ is a convex combination of two values on the same side of $1$, guaranteeing $s_{j,b}^* \le 1$ (input) or $s_{j,b}^* \ge 1$ (output). For input orientation, if a rare extreme draw yields $s_{j,b}^* \le \epsilon_{\text{pos}}$ (e.g., $\le 10^{-8}$), resample $\varepsilon_j^*$ for that draw so pseudo-inputs remain strictly positive and finite. If $\hat{\sigma}_{\text{pop}}^2 \le 10^{-24}$ (all DMUs on the frontier), set $s_{j,b}^* = 1$.
4. **Construct Pseudo-Dataset $(X_b^*, Y_b^*)$**:
   - **Input-oriented**: $x_{j,b}^* = (\hat{\theta}_j / \theta_{j,b}^*) x_j$, $y_{j,b}^* = y_j$ for $j = 1, \dots, N$.
   - **Output-oriented**: $x_{j,b}^* = x_j$, $y_{j,b}^* = (\hat{\phi}_j / \phi_{j,b}^*) y_j$ for $j = 1, \dots, N$.
5. **Re-solve DEA for Original DMUs Against Bootstrap Frontier**:
   For each $i = 1, \dots, N$, solve the Stage 1 DEA LP evaluating original $(x_i, y_i)$ against reference technology $(X_b^*, Y_b^*)$ to obtain $\hat{s}_{i,b}^*$.

### 5.4 Bias, Bias-Corrected Scores, Variance, and Confidence Intervals

Let $B_i \le B$ be the number of feasible finite bootstrap draws for DMU $i$ (for CRS with positive data, $B_i = B$ always):

- **Bootstrap mean**: $\bar{\hat{s}}_i^* = \frac{1}{B_i} \sum_{b=1}^{B_i} \hat{s}_{i,b}^*$.
- **Bootstrap bias estimate**:
  $$\widehat{\operatorname{bias}}_B(\hat{s}_i) = \bar{\hat{s}}_i^* - \hat{s}_i.$$
  *(Typically $\ge 0$ for input $\hat{\theta}_i \le 1$, and $\le 0$ for output $\hat{\phi}_i \ge 1$.)*
- **Bias-corrected efficiency score**:
  $$\hat{\hat{s}}_i = \hat{s}_i - \widehat{\operatorname{bias}}_B(\hat{s}_i) = 2\hat{s}_i - \bar{\hat{s}}_i^*.$$
- **Bootstrap sample variance** (Bessel DOF $B_i - 1$, computed via Welford's algorithm):
  $$\hat{\sigma}_i^{*2} = \frac{1}{B_i - 1} \sum_{b=1}^{B_i} \left(\hat{s}_{i,b}^* - \bar{\hat{s}}_i^*\right)^2.$$
- **Simar & Wilson (1998, §4.2) MSE Superiority Diagnostic**:
  Bias correction reduces mean squared error relative to $\hat{s}_i$ when:
  $$\hat{\sigma}_i^{*2} < \frac{1}{3} \left(\widehat{\operatorname{bias}}_B(\hat{s}_i)\right)^2 \quad \Longleftrightarrow \quad \frac{|\widehat{\operatorname{bias}}_B(\hat{s}_i)|}{\hat{\sigma}_i^*} > \frac{1}{\sqrt{3}}.$$
- **Reflected Percentile $(1 - \alpha)$ Confidence Interval (Simar & Wilson 1998, Eq. 4.13–4.15)**:
  Since $\hat{s}_{i,b}^* - \hat{s}_i \stackrel{d}{\approx} \hat{s}_i - s_i$, solving $\Pr(q_{\alpha/2}^* \le \hat{s}_i - s_i \le q_{1-\alpha/2}^*) = 1 - \alpha$ with $q_p^* = Q_p(\hat{s}_{i,\cdot}^*) - \hat{s}_i$ gives:
  $$\text{CI}_{1-\alpha}(s_i) = \left[\, 2\hat{s}_i - Q_{1-\alpha/2}\!\left(\{\hat{s}_{i,b}^*\}\right), \;\; 2\hat{s}_i - Q_{\alpha/2}\!\left(\{\hat{s}_{i,b}^*\}\right) \,\right],$$
  where $Q_p$ uses Hyndman–Fan Type 7 linear interpolation (matching R `quantile(..., type=7)`).

### 5.5 Parallel Execution and Reproducibility

Replications $b \in \{0, \dots, B-1\}$ are strictly independent given $\mathcal{S}$ and $\hat{s}$. `bankdea-core` partitions replications across $P$ OS threads using `std::thread::scope` (zero external crates). Each replication $b$ initializes its own `Xoshiro256PlusPlus` generator via `SplitMix64(master_seed ^ (b.wrapping_mul(0x9E3779B97F4A7C15)))`, ensuring **bit-for-bit identical results regardless of thread count $P$**.
- **Complexity**: $O\!\left(\frac{B \cdot N^2 \cdot p^2}{P}\right)$ time and $O(N \cdot B + P \cdot N(m+s))$ memory.

---

## 6. Simar & Wilson (2007) Second-Stage Truncated Regression (Algorithms #1 & #2)

### 6.1 Model Specification

Under the separability assumption of Simar & Wilson (2007, JoE 136:31–64), environmental covariates $z_i \in \mathbb{R}^k$ affect the distribution of inefficiency $\delta_i \in [1, \infty)$ (where $\delta_i = \hat{D}_I(x_i, y_i) = 1/\theta_i \ge 1$ for input orientation, and $\delta_i = \phi_i \ge 1$ for output orientation) via a left-truncated normal regression:

$$\delta_i = z_i^\top \beta + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma_\varepsilon^2) \;\text{ left-truncated at }\; 1 - z_i^\top \beta, \qquad i = 1, \dots, N.$$

Equivalently, $\delta_i \mid z_i$ has conditional density on $[1, \infty)$:
$$f(\delta_i \mid z_i; \beta, \sigma_\varepsilon) = \frac{\sigma_\varepsilon^{-1}\,\phi(e_i)}{\Phi(a_i)} \mathbf{1}(\delta_i \ge 1), \qquad e_i = \frac{\delta_i - z_i^\top \beta}{\sigma_\varepsilon}, \qquad a_i = \frac{z_i^\top \beta - 1}{\sigma_\varepsilon},$$
using the symmetry $1 - \Phi(-a_i) = \Phi(a_i)$.

### 6.2 Exact Log-Likelihood, Analytical Gradient, and Analytical Hessian

Over an estimation sample of $M$ observations $\{(\delta_i, z_i)\}_{i=1}^M$ with $\delta_i > 1$:

$$\ell(\beta, \sigma) = \sum_{i=1}^M \left[ -\frac{1}{2}\ln(2\pi) - \ln \sigma - \frac{1}{2} e_i^2 - \ln \Phi(a_i) \right].$$

Define the **inverse Mills ratio** and its negative derivative:
$$\lambda(a) = \frac{\phi(a)}{\Phi(a)} > 0, \qquad \kappa(a) = -\lambda'(a) = \lambda(a)\bigl(a + \lambda(a)\bigr) \in (0, 1).$$

#### Analytical Gradient ($\nabla \ell \in \mathbb{R}^{k+1}$)

$$\frac{\partial \ell}{\partial \beta} = \frac{1}{\sigma} \sum_{i=1}^M \bigl(e_i - \lambda(a_i)\bigr) z_i, \qquad \frac{\partial \ell}{\partial \sigma} = \frac{1}{\sigma} \sum_{i=1}^M \bigl(e_i^2 - 1 + a_i \lambda(a_i)\bigr).$$

#### Analytical Hessian ($H \in \mathbb{R}^{(k+1) \times (k+1)}$)

$$\frac{\partial^2 \ell}{\partial \beta \partial \beta^\top} = -\frac{1}{\sigma^2} \sum_{i=1}^M \bigl(1 - \kappa(a_i)\bigr) z_i z_i^\top \prec 0,$$
$$\frac{\partial^2 \ell}{\partial \beta \partial \sigma} = -\frac{1}{\sigma^2} \sum_{i=1}^M \bigl(2 e_i - \lambda(a_i) + a_i \kappa(a_i)\bigr) z_i,$$
$$\frac{\partial^2 \ell}{\partial \sigma^2} = \frac{1}{\sigma^2} \sum_{i=1}^M \bigl(1 - 3 e_i^2 - 2 a_i \lambda(a_i) + a_i^2 \kappa(a_i)\bigr).$$

#### Log-Scale Optimization Parameterization ($\eta = \ln \sigma \in \mathbb{R}$)

To enforce $\sigma = e^\eta > 0$ without boundary constraints during Newton–Raphson optimization, apply the chain rule $\frac{\partial}{\partial \eta} = \sigma \frac{\partial}{\partial \sigma}$ and $\frac{\partial^2}{\partial \eta^2} = \sigma^2 \frac{\partial^2}{\partial \sigma^2} + \sigma \frac{\partial}{\partial \sigma}$:
$$g_\eta = \sum_{i=1}^M \bigl(e_i^2 - 1 + a_i \lambda(a_i)\bigr), \qquad H_{\beta\eta} = \sigma H_{\beta\sigma}, \qquad H_{\eta\eta} = \sum_{i=1}^M \bigl(-2 e_i^2 - a_i \lambda(a_i) + a_i^2 \kappa(a_i)\bigr).$$

**Optimization Algorithm (QR-Orthonormalized Damped Newton–Raphson)**:
1. Compute the thin Householder QR factorization $Z = Q R$ ($Q^\top Q = I_k$, $R \in \mathbb{R}^{k \times k}$ upper triangular), reparameterizing $\gamma = R \beta$ so $Q \gamma = Z \beta$. This eliminates condition-number squaring ($\kappa(H_{\gamma\gamma}) \approx 1$ even when covariates span $10^8$) and rejects rank-deficient $Z$ immediately.
2. Initialize from orthonormal OLS: $\gamma^{(0)} = Q^\top \delta$, $\sigma^{(0)} = \max\!\left(\sqrt{\frac{1}{M - k} \|\delta - Q\gamma^{(0)}\|_2^2},\; 10^{-3}\right)$.
3. At iteration $t$, evaluate $(\ell, g, H)$ in $(\gamma, \eta)$ coordinates.
4. Compute Newton ascent direction $p = (-H)^{-1} g$. If $-H$ is not positive definite (checked by Cholesky factorization), apply Levenberg–Marquardt diagonal damping $(-H + \mu I) p = g$ with $\mu$ doubled until positive definite, guaranteeing $g^\top p > 0$.
5. Perform Armijo backtracking line search ($\alpha \in \{1, \tfrac{1}{2}, \tfrac{1}{4}, \dots\}$) until $\ell(\theta + \alpha p) \ge \ell(\theta) + 10^{-4} \alpha g^\top p$.
6. Converge when $\|g\|_\infty \le \epsilon_{\text{grad}}$ (default $10^{-10}$) and $\|\alpha p\|_\infty \le \epsilon_{\text{step}}$ (default $10^{-11}$), then recover $\hat{\beta} = R^{-1} \hat{\gamma}$.
7. Compute asymptotic MLE covariance $\widehat{\operatorname{Cov}}(\hat{\beta}, \hat{\sigma}) = T^{-1} [-H_Q(\hat{\gamma}, \hat{\sigma})]^{-1} (T^\top)^{-1}$ and HC1 sandwich covariance $\frac{M}{M - k - 1} T^{-1} C_Q (G_Q^\top G_Q) C_Q (T^\top)^{-1}$ where $T = \operatorname{diag}(R, 1)$, avoiding $\kappa(Z)^2$ inversion loss. Compute the omnibus intercept-only LR test ($\chi^2_{k-1}$) only when $k > 1$ and $\mathbf{1}_m \in \operatorname{col}(Q)$ ($\|\mathbf{1}_m - Q Q^\top \mathbf{1}_m\|_\infty \le 10^{-10}$).

### 6.3 Tail-Stable Numerical Evaluation of $\ln \Phi(a)$ and $\lambda(a)$

When $a \ll 0$ (e.g., $z_i^\top \beta < 1$ with small $\sigma$), naive `phi(a) / Phi(a)` underflows to `0.0 / 0.0 = NaN` around $a \approx -38$. `bankdea-core` computes:
- For $a \ge -5$: $\Phi(a) = \frac{1}{2}\operatorname{erfc}(-a/\sqrt{2})$ using Cody's (1969) Chebyshev rational approximation of $\operatorname{erfc}$ accurate to $< 10^{-15}$ relative error across all `f64`, with $\ln \Phi(a) = \ln(\Phi(a))$ and $\lambda(a) = \phi(a)/\Phi(a)$.
- For $a < -5$: let $x = -a > 5$ and evaluate the **Mills ratio** $R(x) = \Phi(-x)/\phi(x)$ via **Laplace's continued fraction** (Lentz's modified algorithm):
  $$R(x) = \cfrac{1}{x + \cfrac{1}{x + \cfrac{2}{x + \cfrac{3}{x + \cdots}}}}$$
  Then:
  $$\lambda(a) = \frac{1}{R(x)}, \qquad \ln \Phi(a) = -\frac{1}{2}\ln(2\pi) - \frac{1}{2} a^2 + \ln R(x), \qquad \kappa(a) = \lambda(a)\bigl(\lambda(a) - x\bigr).$$
  Note the careful cancellation check for $\kappa(a)$ when $x \gg 1$: using the continued fraction identity $\lambda(a) - x = \frac{1}{x + \frac{2}{x + \cdots}}$ directly avoids catastrophic cancellation in $\lambda(a) - x$ as $x \to \infty$, preserving full `f64` accuracy down to $a = -10^{100}$!

### 6.4 Exact Left-Truncated Normal Sampling (Robert 1995)

To sample $\varepsilon \sim \mathcal{N}(0, \sigma^2)$ left-truncated at $c = 1 - z^\top \beta$, standardize $t = c / \sigma$ and draw $Z \sim \mathcal{N}(0, 1) \mid Z \ge t$, returning $\varepsilon = \sigma Z$:

- **Case $t \le 0$**: Draw $Z \sim \mathcal{N}(0, 1)$ (Box–Muller / Marsaglia polar) until $Z \ge t$. Acceptance probability $\Phi(-t) \ge 0.5$ (expected $\le 2$ draws).
- **Case $t > 0$** (**Robert 1995, Statistics & Computing 5:121–125**): Set optimal exponential rate
  $$\alpha^* = \frac{t + \sqrt{t^2 + 4}}{2}.$$
  Repeat: draw $U_1, U_2 \stackrel{\text{i.i.d.}}{\sim} \operatorname{Uniform}(0, 1)$, propose $z = t - \frac{\ln(1 - U_1)}{\alpha^*}$, and accept $z$ iff
  $$U_2 \le \exp\!\left(-\frac{1}{2}(z - \alpha^*)^2\right).$$
  Acceptance rate exceeds $76\%$ at $t = 0^+$ and approaches $100\%$ as $t \to +\infty$, completely eliminating the precision collapse of inverse-CDF sampling for $t > 5$.

### 6.5 Simar & Wilson (2007) Algorithm #1 (Single Bootstrap)

1. Solve Stage 1 DEA for all $N$ DMUs to obtain $\hat{\delta}_i \ge 1$ ($i = 1, \dots, N$).
2. Form the interior subset $\mathcal{I} = \{i : \hat{\delta}_i > 1 + \epsilon_{\text{bnd}}\}$ with $M = |\mathcal{I}|$ (require $M > k + 1$).
3. Compute left-truncated normal MLE $(\hat{\beta}, \hat{\sigma}_\varepsilon)$ on $\{(\hat{\delta}_i, z_i)\}_{i \in \mathcal{I}}$.
4. **Parametric Bootstrap** ($b = 1, \dots, L$, default $L = 2{,}000$, parallelized via `std::thread::scope`):
   - For each $i \in \mathcal{I}$, draw $\varepsilon_{i,b}^* \sim \mathcal{N}(0, \hat{\sigma}_\varepsilon^2)$ left-truncated at $1 - z_i^\top \hat{\beta}$, and set $\delta_{i,b}^* = z_i^\top \hat{\beta} + \varepsilon_{i,b}^*$.
   - Fit left-truncated normal MLE on $\{(\delta_{i,b}^*, z_i)\}_{i \in \mathcal{I}}$ (warm-started at $(\hat{\beta}, \hat{\sigma}_\varepsilon)$) to obtain $(\hat{\beta}_b^*, \hat{\sigma}_{\varepsilon,b}^*)$.
5. Construct $(1 - \alpha)$ confidence intervals for every $\beta_j$ and $\sigma_\varepsilon$ using both the **SW07 centered percentile CI** $[2\hat{\theta} - Q_{1-\alpha/2}(\hat{\theta}^*), \; 2\hat{\theta} - Q_{\alpha/2}(\hat{\theta}^*)]$ and bootstrap SE / quantile diagnostics.

### 6.6 Simar & Wilson (2007) Algorithm #2 (Double Bootstrap)

Algorithm #2 eliminates the finite-sample bias of $\hat{\delta}_i$ before estimating the second-stage regression over ALL $N$ DMUs:

1. Solve Stage 1 DEA for all $N$ DMUs to obtain $\hat{\delta}_i \ge 1$ ($i = 1, \dots, N$).
2. Restrict to interior subset $\mathcal{I} = \{i : \hat{\delta}_i > 1 + \epsilon_{\text{bnd}}\}$ ($M = |\mathcal{I}|$) and compute initial truncated normal MLE $(\hat{\beta}, \hat{\sigma}_\varepsilon)$.
3. **First-Stage Bootstrap** ($b = 1, \dots, L_1$, e.g., $L_1 = 100$–$1{,}000$, parallelized across threads):
   - For **all** $i = 1, \dots, N$, draw $\varepsilon_{i,b}^* \sim \mathcal{N}(0, \hat{\sigma}_\varepsilon^2)$ left-truncated at $1 - z_i^\top \hat{\beta}$ and set $\delta_{i,b}^* = z_i^\top \hat{\beta} + \varepsilon_{i,b}^*$.
   - Construct pseudo-data $(X_b^*, Y_b^*)$:
     - **Input-oriented**: $x_{j,b}^* = (\delta_{j,b}^* / \hat{\delta}_j) x_j$, $y_{j,b}^* = y_j$.
     - **Output-oriented**: $x_{j,b}^* = x_j$, $y_{j,b}^* = (\hat{\delta}_j / \delta_{j,b}^*) y_j$.
   - Solve Stage 1 DEA for every original DMU $(x_i, y_i)$ ($i = 1, \dots, N$) against $(X_b^*, Y_b^*)$ to obtain $\hat{\delta}_{i,b}^*$.
4. **Bias-Corrected Efficiency Scores** (for all $i = 1, \dots, N$, over valid finite draws $L_{1,i} \le L_1$):
   $$\widehat{\operatorname{bias}}_i = \left(\frac{1}{L_{1,i}} \sum_{b=1}^{L_{1,i}} \hat{\delta}_{i,b}^*\right) - \hat{\delta}_i, \qquad \hat{\hat{\delta}}_i = \hat{\delta}_i - \widehat{\operatorname{bias}}_i = 2\hat{\delta}_i - \frac{1}{L_{1,i}} \sum_{b=1}^{L_{1,i}} \hat{\delta}_{i,b}^*.$$
5. **Second-Stage Truncated Normal MLE**: Fit left-truncated normal MLE of $\hat{\hat{\delta}}_i$ on $z_i$ across all observations with $\hat{\hat{\delta}}_i > 1$ (in standard cases, all $N$ DMUs) to obtain $(\hat{\hat{\beta}}, \hat{\hat{\sigma}}_\varepsilon)$.
6. **Second-Stage Parametric Bootstrap** ($b = 1, \dots, L_2$, e.g., $L_2 = 2{,}000$, parallelized across threads):
   - For $i = 1, \dots, N_{\text{valid}}$, draw $\varepsilon_{i,b}^{**} \sim \mathcal{N}(0, \hat{\hat{\sigma}}_\varepsilon^2)$ left-truncated at $1 - z_i^\top \hat{\hat{\beta}}$ and set $\delta_{i,b}^{**} = z_i^\top \hat{\hat{\beta}} + \varepsilon_{i,b}^{**}$.
   - Fit left-truncated normal MLE on $\{(\delta_{i,b}^{**}, z_i)\}$ (warm-started at $(\hat{\hat{\beta}}, \hat{\hat{\sigma}}_\varepsilon)$) to obtain $(\hat{\hat{\beta}}_b^{**}, \hat{\hat{\sigma}}_{\varepsilon,b}^{**})$.
7. **Inference**: Compute bootstrap means, biases, standard errors (DOF $L_2 - 1$), SW07 centered $(1 - \alpha)$ percentile CIs $[2\hat{\hat{\theta}} - Q_{1-\alpha/2}(\hat{\hat{\theta}}^{**}), \; 2\hat{\hat{\theta}} - Q_{\alpha/2}(\hat{\hat{\theta}}^{**})]$, direct percentile CIs, and two-sided empirical $p$-values for each element of $\beta$ and $\sigma_\varepsilon$.

**Complexity**:
$$O\!\left(\frac{L_1 \cdot N^2 p^2 + L_2 \cdot I_{\text{NR}} (N k^2 + k^3)}{P_{\text{threads}}}\right),$$
where $I_{\text{NR}} \approx 4$–$8$ warm-started Newton iterations per second-stage bootstrap replication.

---

## 7. Numerical Stability & Parity Contract

- **Zero External Dependencies**: All linear algebra, special functions (`erfc`, `Phi`, `Phi^{-1}`, Mills ratio continued fraction), PRNG (`SplitMix64`, `Xoshiro256++`), Revised Simplex LP solver, CSV/JSON serialization, and thread-pool parallelism (`std::thread::scope`) are implemented purely in Rust `std`.
- **Zero Panics in Library Code**: Every fallible operation returns `Result<T, BankdeaError>`; zero `unwrap()` or `expect()` in `bankdea-core`.
- **Precision Safeguards**:
  - Ruiz equilibration before LP solve; direct LU refactorization and post-solve primal/dual residual checks.
  - Kahan / Neumaier compensated summation for inner products, means, and log-likelihood accumulation.
  - Welford one-pass stable mean/variance for bootstrap distributions.
  - Log-space arithmetic for geometric means and normal tail probabilities.
- **Parity Tolerance Target**: $\le 10^{-8}$ absolute/relative agreement against independent reference implementations (`scipy.optimize.linprog`/HiGHS, `R::Benchmarking`, `R::rDEA`) on CCR/BCC efficiency scores, slacks, scale efficiency, Malmquist EC/TC/PEC/SEC/TFP indices, truncated normal MLE $(\hat{\beta}, \hat{\sigma}_\varepsilon)$, and deterministic-seed Simar–Wilson bootstrap bias-corrected scores.

---

## 8. Academic References

1. **Ali, A. I., & Seiford, L. M. (1993).** "The Mathematical Programming Approach to Efficiency Analysis." In H. O. Fried, C. A. K. Lovell & S. S. Schmidt (Eds.), *The Measurement of Productive Efficiency: Techniques and Applications*, Oxford University Press, 120–159.
2. **Banker, R. D., Charnes, A., & Cooper, W. W. (1984).** "Some Models for Estimating Technical and Scale Inefficiencies in Data Envelopment Analysis." *Management Science*, 30(9), 1078–1092.
3. **Banker, R. D., & Thrall, R. M. (1992).** "Estimation of Returns to Scale Using Data Envelopment Analysis." *European Journal of Operational Research*, 62(1), 74–84.
4. **Berger, A. N., & Humphrey, D. B. (1997).** "Efficiency of Financial Institutions: International Survey and Directions for Future Research." *European Journal of Operational Research*, 98(2), 175–212.
5. **Bland, R. G. (1977).** "New Finite Pivoting Rules for the Simplex Method." *Mathematics of Operations Research*, 2(2), 103–107.
6. **Caves, D. W., Christensen, L. R., & Diewert, W. E. (1982).** "The Economic Theory of Index Numbers and the Measurement of Input, Output, and Productivity." *Econometrica*, 50(6), 1393–1414.
7. **Charnes, A., Cooper, W. W., & Rhodes, E. (1978).** "Measuring the Efficiency of Decision Making Units." *European Journal of Operational Research*, 2(6), 429–444.
8. **Cody, W. J. (1969).** "Rational Chebyshev Approximations for the Error Function." *Mathematics of Computation*, 23(107), 631–637.
9. **Cooper, W. W., Seiford, L. M., & Tone, K. (2007).** *Data Envelopment Analysis: A Comprehensive Text with Models, Applications, References and DEA-Solver Software* (2nd ed.). Springer.
10. **Färe, R., Grosskopf, S., & Lovell, C. A. K. (1985).** *The Measurement of Efficiency of Production*. Kluwer-Nijhoff Publishing.
11. **Färe, R., Grosskopf, S., & Lovell, C. A. K. (1994).** *Production Frontiers*. Cambridge University Press.
12. **Färe, R., Grosskopf, S., Norris, M., & Zhang, Z. (1994).** "Productivity Growth, Technical Progress, and Efficiency Change in Industrialized Countries." *American Economic Review*, 84(1), 66–83.
13. **Grifell-Tatjé, E., & Lovell, C. A. K. (1995).** "A Note on the Malmquist Productivity Index." *Economics Letters*, 47(2), 169–175.
14. **Harris, P. M. J. (1973).** "Pivot Selection Methods of the Devex LP Code." *Mathematical Programming*, 5(1), 1–28.
15. **Robert, C. P. (1995).** "Simulation of Truncated Normal Variables." *Statistics and Computing*, 5(2), 121–125.
16. **Ruiz, D. (2001).** "A Scaling Algorithm to Equilibrate Both Rows and Columns Norms in Matrices." Technical Report RAL-TR-2001-034, Rutherford Appleton Laboratory.
17. **Sealey, C. W., & Lindley, J. T. (1977).** "Inputs, Outputs, and a Theory of Production and Cost at Depository Financial Institutions." *Journal of Finance*, 32(4), 1251–1266.
18. **Sheather, S. J., & Jones, M. C. (1991).** "A Reliable Data-Based Bandwidth Selection Method for Kernel Density Estimation." *Journal of the Royal Statistical Society: Series B*, 53(3), 683–690.
19. **Silverman, B. W. (1986).** *Density Estimation for Statistics and Data Analysis*. Chapman & Hall.
20. **Simar, L., & Wilson, P. W. (1998).** "Sensitivity Analysis of Efficiency Scores: How to Bootstrap in Nonparametric Frontier Models." *Management Science*, 44(1), 49–61.
21. **Simar, L., & Wilson, P. W. (2000).** "A General Methodology for Bootstrapping in Non-Parametric Frontier Models." *Journal of Applied Statistics*, 27(6), 779–802.
22. **Simar, L., & Wilson, P. W. (2007).** "Estimation and Inference in Two-Stage, Semi-Parametric Models of Production Processes." *Journal of Econometrics*, 136(1), 31–64.
