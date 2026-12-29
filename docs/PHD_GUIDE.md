# PhD Econometrics & Finance Guide to `bankdea-rs`

This guide maps nonparametric frontier theory directly to the exact equations, diagnostics, and APIs in `bankdea-rs` (`bankdea-core`, `bankdea-cli`, and the Python/R/Stata wrappers). Every numerical result cited below is reproduced verbatim by:

```bash
cargo run --release --example phd_replication
```

For full numerical-solver internals (Ruiz equilibration, revised simplex pivoting, Cody `erfc`, Laplace Mills-ratio continued fraction, Robert 1995 sampling), see [`docs/MATH_SPEC.md`](MATH_SPEC.md).

---

## 1. Econometric Framework & Exact Equations

### 1.1 Production Technology & Sign/Reciprocal Conventions

For $N$ Decision Making Units (DMUs; e.g., commercial banks) transforming inputs $X = [x_1, \dots, x_N] \in \mathbb{R}_+^{m \times N}$ into outputs $Y = [y_1, \dots, y_N] \in \mathbb{R}_+^{s \times N}$:

$$\hat{T}_{\text{RTS}} = \left\{ (x, y) \in \mathbb{R}_+^m \times \mathbb{R}_+^s \;\middle|\; X\lambda \le x,\; Y\lambda \ge y,\; \lambda \in \Lambda_{\text{RTS}} \right\},$$

where $\Lambda_{\text{CRS}} = \mathbb{R}_+^N$, $\Lambda_{\text{VRS}} = \{\lambda \ge 0 : \mathbf{1}_N^\top \lambda = 1\}$, $\Lambda_{\text{NIRS}} = \{\lambda \ge 0 : \mathbf{1}_N^\top \lambda \le 1\}$, and $\Lambda_{\text{NDRS}} = \{\lambda \ge 0 : \mathbf{1}_N^\top \lambda \ge 1\}$.

Software packages disagree sharply on reciprocals and whether efficient DMUs equal `1` with inefficient DMUs below or above `1`. `bankdea-core` stores all three quantities explicitly on every `DeaDmuResult`:

| Quantity | Field (`DeaDmuResult`) | Input-Oriented | Output-Oriented | Frontier | Inefficient |
|---|---|---|---|---|---|
| Farrell efficiency | `score` | $\hat{\theta}_i = \min\{\theta : (\theta x_i, y_i) \in \hat{T}\}$ | $\hat{\phi}_i = \max\{\phi : (x_i, \phi y_i) \in \hat{T}\}$ | $1$ | $\hat{\theta}_i \in (0,1)$, $\hat{\phi}_i > 1$ |
| Shephard distance | `shephard_distance` | $\hat{D}_I = \hat{\theta}_i^{-1}$ | $\hat{D}_O = \hat{\phi}_i^{-1}$ | $1$ | $\hat{D}_I > 1$, $\hat{D}_O \in (0,1)$ |
| SW07 inefficiency | `inefficiency_delta` | $\hat{\delta}_i = \hat{\theta}_i^{-1}$ | $\hat{\delta}_i = \hat{\phi}_i$ | $1$ | $\hat{\delta}_i > 1$ |

Under CRS, $(x_i, \phi y_i) \in \hat{T}_{\text{CRS}} \iff (\phi^{-1} x_i, y_i) \in \hat{T}_{\text{CRS}}$, so $\hat{\theta}_i^{\text{CRS}} = 1 / \hat{\phi}_i^{\text{CRS}} = \hat{D}_{O,\text{CRS}}$. Under VRS, this reciprocal identity fails in general, though $\hat{\theta}_i^{\text{VRS}} = 1 \iff \hat{\phi}_i^{\text{VRS}} = 1$ for strictly positive data.

### 1.2 Lexicographic Two-Stage CCR/BCC DEA, Slacks, Duals & RTS

To avoid non-Archimedean $\varepsilon$ perturbations that distort radial scores by $O(\varepsilon \|s\|_1)$ in IEEE-754 `f64`, `solve_dea` solves two sequential linear programs:

1. **Stage 1 (Radial envelopment)**:
   - Input: $\hat{\theta}_i = \min_{\theta, \lambda, s^-, s^+} \theta$ s.t. $X\lambda - \theta x_i + s^- = 0$, $Y\lambda - s^+ = y_i$, $\lambda \in \Lambda_{\text{RTS}}$.
   - Output: $\hat{\phi}_i = \max_{\phi, \lambda, s^-, s^+} \phi$ s.t. $X\lambda + s^- = x_i$, $Y\lambda - \phi y_i - s^+ = 0$, $\lambda \in \Lambda_{\text{RTS}}$.
2. **Stage 2 (Max-slack LP at fixed radial optimum)**: Fix $\theta = \hat{\theta}_i$ (or $\phi = \hat{\phi}_i$) and maximize $\mathbf{1}_m^\top s^- + \mathbf{1}_s^\top s^+$.
   - Frontier targets: $x_i^* = \hat{\theta}_i x_i - s^{-*} = X\lambda^*$, $y_i^* = y_i + s^{+*} = Y\lambda^*$ (input-oriented).
   - **Strong (Pareto–Koopmans) efficiency** (`is_strongly_efficient`): radial score within `efficiency_tol` (`1e-9`) of $1$ **and** column-max-normalized total slack $\sum_r s_r^{-*} / \max_j x_{rj} + \sum_k s_k^{+*} / \max_j y_{kj} \le$ `slack_tol` (`1e-9`).
   - **Weak (Farrell) efficiency** (`is_weakly_efficient`): radial score equals $1$ within tolerance, possibly with positive slacks.

Dual multipliers from Stage 1 solve the multiplier LPs ($u^\top y_i - u_0 = \hat{\theta}_i$ input; $v^\top x_i + w_0 = \hat{\phi}_i$ output). Because dual intercepts $(u_0^*, w_0^*)$ are non-unique at extreme vertices (Banker & Thrall 1992), `compute_rts_classification = true` classifies local returns to scale using the **Färe–Grosskopf–Lovell (1985, 1994) NIRS method** based solely on unique radial optima:

- **Scale efficiency**: $\text{SE}_i = \hat{\theta}_i^{\text{CRS}} / \hat{\theta}_i^{\text{VRS}}$ (input) or $\hat{\phi}_i^{\text{VRS}} / \hat{\phi}_i^{\text{CRS}}$ (output), in $(0, 1]$.
- **CRS (MPSS)**: $|\text{SE}_i - 1| \le \tau_{\text{rts}}$ (default `1e-7`).
- **DRS (supra-optimal scale)**: $\text{SE}_i < 1 - \tau_{\text{rts}}$ and $|\hat{s}_i^{\text{VRS}} - \hat{s}_i^{\text{NIRS}}| \le \tau_{\text{rts}}$.
- **IRS (sub-optimal scale)**: $\text{SE}_i < 1 - \tau_{\text{rts}}$ and $\hat{\theta}_i^{\text{NIRS}} < \hat{\theta}_i^{\text{VRS}} - \tau_{\text{rts}}$ (input) or $\hat{\phi}_i^{\text{NIRS}} > \hat{\phi}_i^{\text{VRS}} + \tau_{\text{rts}}$ (output).

### 1.3 Formal Returns-to-Scale Hypothesis Tests

Testing $H_0: \text{CRS}$ (or $\text{NIRS}$) against $H_1: \text{VRS}$ is mandatory before choosing CCR vs. BCC:

- **Banker (1993) parametric $F$-tests** (`test_rts_banker`):
  - Exponential inefficiency: $F_{\text{exp}} = \sum_{i=1}^N (\hat{\delta}_i^{\text{CRS}} - 1) / \sum_{i=1}^N (\hat{\delta}_i^{\text{VRS}} - 1) \sim F_{2N, 2N}$.
  - Half-normal inefficiency: $F_{\text{HN}} = \sum_{i=1}^N (\hat{\delta}_i^{\text{CRS}} - 1)^2 / \sum_{i=1}^N (\hat{\delta}_i^{\text{VRS}} - 1)^2 \sim F_{N, N}$.
- **Simar & Wilson (2002) bootstrap RTS test** (`simar_wilson_2002_rts_test`): Nonparametric left-tailed test on ratio-of-sums $\hat{S}_1 \in (0, 1]$ and mean-of-ratios $\hat{S}_2 = \frac{1}{N} \sum \text{SE}_i \in (0, 1]$, simulating pseudo-samples projected onto the $H_0$ frontier with finite-sample empirical $p$-value $(1 + \#\{S_b^* \le \hat{S}_{\text{obs}}\}) / (B + 1)$.

### 1.4 Färe–Grosskopf–Norris–Zhang (1994) Malmquist TFP

For balanced panel snapshots $(X^t, Y^t)$ and $(X^{t+1}, Y^{t+1})$, using **CRS** benchmark distances $D_{O,C}^\tau(x^s, y^s) = [\hat{\phi}_C^{\tau,s}]^{-1}$ (index $> 1$ indicates progress):

$$M_i^{t,t+1} = \underbrace{\frac{D_{O,C}^{t+1}(x_i^{t+1}, y_i^{t+1})}{D_{O,C}^t(x_i^t, y_i^t)}}_{\text{EC}_i^{t,t+1}} \times \underbrace{\left[ \frac{D_{O,C}^t(x_i^{t+1}, y_i^{t+1})}{D_{O,C}^{t+1}(x_i^{t+1}, y_i^{t+1})} \cdot \frac{D_{O,C}^t(x_i^t, y_i^t)}{D_{O,C}^{t+1}(x_i^t, y_i^t)} \right]^{1/2}}_{\text{TC}_i^{t,t+1}}.$$

With `decompose_vrs = true`, within-period VRS solves factor $\text{EC}_i = \text{PEC}_i \times \text{SEC}_i$, where $\text{PEC}_i = D_{O,V}^{t+1}(t+1) / D_{O,V}^t(t)$ and $\text{SEC}_i = \text{SE}_i^{t+1} / \text{SE}_i^t$. Grifell-Tatjé & Lovell (1995) prove that CRS benchmarks are **mandatory** in $M_i^{t,t+1}$; substituting VRS mixed-period distances mismeasures scale change and causes infeasibility. Panel aggregates use log-space geometric means with Kahan summation, preserving $\overline{\text{TFP}} = \overline{\text{PEC}} \times \overline{\text{SEC}} \times \overline{\text{TC}}$ to machine precision (`2.22e-16` in the FDIC replication below).

### 1.5 Simar & Wilson (1998) Smoothed Homogeneous Bootstrap

Because $\hat{T} \subseteq T$, raw DEA scores are systematically biased toward `1` and serially correlated across DMUs. Naive Efron resampling is inconsistent at the boundary (Simar & Wilson 1998, Theorem 1). `simar_wilson_1998_bootstrap` implements:

1. Resample $\beta_1^*, \dots, \beta_N^*$ uniformly with replacement from $\{\hat{s}_1, \dots, \hat{s}_N\}$ with sample mean $\bar{\beta}^*$.
2. Add Gaussian kernel noise $h \varepsilon_j^*$, reflect across $1$ ($\tilde{s}_{j,b}^* = 2 - (\beta_j^* + h\varepsilon_j^*)$ if outside the feasible side of $1$), and apply variance-preserving rescaling (SW98 Eq. 4.10):
   $$s_{j,b}^* = \bar{\beta}^* + \frac{\tilde{s}_{j,b}^* - \bar{\beta}^*}{\sqrt{1 + h^2 / \hat{\sigma}_{\text{pop}}^2}}.$$
3. Build pseudo-technology: $x_{j,b}^* = (\hat{\theta}_j / \theta_{j,b}^*) x_j$ (input) or $y_{j,b}^* = (\hat{\phi}_j / \phi_{j,b}^*) y_j$ (output), and re-solve Stage 1 DEA for all $N$ original DMUs against $(X_b^*, Y_b^*)$.
4. Compute $\widehat{\operatorname{bias}}_i = \bar{\hat{s}}_i^* - \hat{s}_i$, bias-corrected score $\hat{\hat{s}}_i = 2\hat{s}_i - \bar{\hat{s}}_i^*$, Welford variance $\hat{\sigma}_i^{*2}$, MSE flag `bias_correction_recommended` ($\hat{\sigma}_i^{*2} < \frac{1}{3} \widehat{\operatorname{bias}}_i^2$, SW98 §4.2), and reflected $(1-\alpha)$ percentile CI $[2\hat{s}_i - Q_{1-\alpha/2}^*, \; 2\hat{s}_i - Q_{\alpha/2}^*]$.

Supported bandwidth rules (`BandwidthMethod`): `SilvermanReflected` (default, Silverman robust rule on $2N$ reflected scores), `Silverman` (R `bw.nrd0`), `NormalReference`, `SheatherJones` (direct plug-in on reflected density), and `Fixed(h)`.

### 1.6 Simar & Wilson (2007) Second-Stage Truncated Regression

For inefficiency $\delta_i \in [1, \infty)$ and covariates $z_i \in \mathbb{R}^k$ (with column `0` conventionally an intercept):

$$\delta_i = z_i^\top \beta + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma_\varepsilon^2) \;\text{ left-truncated at }\; 1 - z_i^\top \beta.$$

With $e_i = (\delta_i - z_i^\top \beta)/\sigma$, $a_i = (z_i^\top \beta - 1)/\sigma$, and inverse Mills ratio $\lambda(a) = \phi(a)/\Phi(a)$:

$$\ell(\beta, \sigma) = \sum_{i=1}^M \left[ -\tfrac{1}{2}\ln(2\pi) - \ln\sigma - \tfrac{1}{2}e_i^2 - \ln\Phi(a_i) \right].$$

`fit_left_truncated_normal_mle` uses thin Householder QR ($Z = QR$), damped Newton–Raphson on $(\gamma = R\beta, \eta = \ln\sigma)$ with analytical gradient/Hessian, Laplace continued-fraction Mills ratio for $a < -5$, and reports:
- Inverse-Hessian MLE covariance $[-H(\hat{\beta}, \hat{\sigma})]^{-1}$ and HC1 QML sandwich covariance (`M/(M - k - 1)`).
- Omnibus intercept-only LR test ($\chi^2_{k-1}$) when $k > 1$ and $\mathbf{1}_M \in \operatorname{col}(Q)$, plus AIC/BIC.
- **Algorithm #1** (`simar_wilson_2007_algorithm1`): single parametric truncated-normal bootstrap ($L$ draws) on the $M$ interior DMUs ($\hat{\delta}_i > 1 + 10^{-9}$).
- **Algorithm #2** (`simar_wilson_2007_algorithm2`): double bootstrap—$L_1$ frontier bootstraps generating $\hat{\hat{\delta}}_i$ for **all** $N$ DMUs (eliminating the boundary point mass at `1`), followed by Stage-2 truncated-normal MLE and $L_2$ parametric bootstrap draws yielding centered $(1-\alpha)$ percentile CIs $[2\hat{\hat{\theta}} - Q_{1-\alpha/2}^{**}, \; 2\hat{\hat{\theta}} - Q_{\alpha/2}^{**}]$.
- **Cluster-robust panel inference** (`cluster_robust_trunc_reg_inference`): Cameron–Gelbach–Miller (CGM) small-sample-corrected sandwich covariance with factor $\frac{G}{G-1} \frac{M-1}{M-k-1}$ and $t_{G-1}$ critical values / $p$-values.

---

## 2. Identification Assumptions & Finite-Sample Theory

| Assumption | Required By | Formal Statement | Violation Consequence |
|---|---|---|---|
| **No measurement error / noise** | Deterministic DEA, SW98, SW07 | $\Pr[(x_i, y_i) \in T] = 1$ | Extreme outliers shift the entire frontier; one erroneous bank corrupts scores for all peers. |
| **Free disposability** | All DEA | $(x, y) \in T,\; x' \ge x,\; y' \le y \implies (x', y') \in T$ | Congested inputs or undesirable outputs (e.g., NPLs treated as standard outputs) distort targets. |
| **Convexity** | CCR, BCC, NIRS, NDRS | $T$ is convex | Non-convex technologies overestimate inefficiency relative to FDH. |
| **Smoothness & Curse of Dimensionality** | SW98, SW02, SW07 | Boundary $\partial T$ smooth; $N^{-2/(m+s)}$ rate (Kneip–Park–Simar 1998) | With large $m+s$ and small $N$ (rule of thumb: $N \ge 3(m+s)$ minimum, $N \ge 100$ for inference), frontier mass collapses to `1` and bias dominates variance. |
| **Homogeneity** | SW98, SW02 | Distribution of inefficiency independent of input/output mix $(x/\|x\|, y/\|y\|)$ | Bootstrap pseudo-frontiers misstate finite-sample bias when inefficiency varies systematically with scale/mix. |
| **Separability** | SW07 Alg. #1 & #2 | $Z$ shifts the *distribution* of $\delta_i$ inside $T$, NOT the support/boundary $\partial T$ | Two-stage DEA scores are biased and inconsistent (Simar & Wilson 2007, §2); conditional frontiers (Daraio & Simar 2005) are required instead. |
| **Balanced positive panel** | Malmquist TFP | Identical DMUs in $t, t+1$ with strictly positive values (or feasible mixed LPs) | Entry/exit introduces survivorship bias; zeros can create infeasible mixed-period CRS LPs (`is_feasible = false`). |

**Why Naive OLS and Tobit Fail in Stage 2 (Simar & Wilson 2007):**
1. **Left-truncation vs. censoring**: Scores at $\delta_i = 1$ are *finite-sample boundary estimates* of a continuous distribution supported on $[1, \infty)$—not a censored latent variable crossing `0`. Tobit assumes a probability mass at the boundary generated by censoring, which does not match DEA's true DGP.
2. **Severe attenuation bias & invalid SEs**: Because $\hat{\delta}_i$ is bounded at $1$ and serially correlated across DMUs (all scores share the same $\hat{T}$), OLS shrinks slopes toward zero and produces standard errors that collapse toward `0` as $N$ grows. In Part I-A below, Naive OLS coverage of the true $\beta_1 = -0.15$ falls from `0.380` ($N=50$) to `0.130` ($N=100$) to **`0.000`** ($N=200$).

---

## 3. Common Pitfalls & Practical Remedies

1. **Treating Farrell `score` and Shephard `shephard_distance` interchangeably**: Under input orientation, `score` $\hat{\theta}_i \le 1$ (higher = better) while `inefficiency_delta` $\hat{\delta}_i = 1/\hat{\theta}_i \ge 1$ (higher = worse). Always read `dmu.inefficiency_delta` for second-stage interpretation.
2. **Running second-stage OLS or Tobit instead of SW07 Algorithm #2**: Use `simar_wilson_2007_algorithm2` for cross-sections; use `fit_left_truncated_normal_mle` + `cluster_robust_trunc_reg_inference` for pooled multi-period panels with repeated banks.
3. **Ignoring non-uniqueness of dual RTS intercepts**: Never classify local RTS from the sign of a single simplex dual $u_0^*$ (Banker & Thrall 1992). Enable `compute_rts_classification: true` to use FGL (1985) NIRS radial comparisons.
4. **Assuming CRS without testing**: Run both `test_rts_banker` and `simar_wilson_2002_rts_test` before fixing CCR vs. BCC. Note that under bounded input boxes, input-oriented Banker $F$-tests can over-reject CRS because small-scale DMUs hit the lower VRS hull; prefer output-oriented RTS checks when testing a Cobb–Douglas technology.
5. **Unchecked SW98/SW02 bandwidth dead-zone effect**: Under variance-preserving rescaling $s_{j,b}^* = \bar{\beta}^* + (\tilde{s}_{j,b}^* - \bar{\beta}^*)/\sqrt{1 + h^2/\hat{\sigma}_{\text{pop}}^2}$, a wide bandwidth pulls boundary draws away from `1.0` toward $\bar{\beta}^*$, creating a dead zone at the frontier. Always compare `SilvermanReflected` against a narrower `Fixed(h)` when $h^2/\hat{\sigma}_{\text{pop}}^2$ is non-trivial (e.g., $> 0.05$).
6. **Using VRS mixed-period distances in Malmquist TFP**: `solve_malmquist` enforces CRS benchmarks for the four core distance functions and restricts VRS strictly to within-period `PEC`/`SEC` terms (FGNZ 1994).
7. **Mixing balance-sheet stock magnitudes without numerical scaling**: US bank assets span $10^4$–$10^9$ thousand USD. `bankdea-core` applies Ruiz $\ell_\infty$ equilibration inside the simplex solver and QR orthonormalization inside truncated-normal MLE automatically; do not pre-round CSV exports below full IEEE-754 precision.
8. **Ignoring weak efficiency (slacks)**: A bank with `score == 1.0` can still have excess inputs (`is_weakly_efficient == true`, `is_strongly_efficient == false`). Report both counts.
9. **Over-parameterizing $(m, s)$ relative to $N$**: Including redundant highly correlated ratios inflates the fraction of frontier banks (`score == 1`) and degrades SW07 Algorithm #1's interior sample $M$. Check `n_interior` before trusting Algorithm #1.
10. **Nested thread contention in custom Monte Carlo loops**: When parallelizing outer Monte Carlo replications with `std::thread::scope`, pass `num_threads: 1` inside inner `bankdea-core` calls. For single empirical datasets, pass `num_threads: 0` (auto-detect all cores).

---

## 4. Diagnostic Interpretation & Verified Replication Results

### 4.1 Quick Diagnostic Decision Table

| Output Struct / Field | What to Check | Action / Interpretation |
|---|---|---|
| `DeaResult.n_weakly_efficient` vs. `n_strongly_efficient` | Large gap (`weak >> strong`) | Degenerate frontier facets with positive slacks; inspect `input_slacks` / `output_slacks` and report Pareto–Koopmans efficiency. |
| `DeaResult.n_strongly_efficient / N` | $> 30\text{–}40\%$ | Likely curse of dimensionality ($m+s$ too large for $N$); trim inputs/outputs or expand sample. |
| `BankerRtsTestResult` & `SimarWilsonRtsTestResult` | Both $p < 0.05$ | Reject CRS; adopt VRS (BCC) and report FGL RTS counts (`CRS`/`IRS`/`DRS`). |
| `BootstrapDmuResult.bias_correction_recommended` | Share of DMUs where $\hat{\sigma}_i^{*2} < \frac{1}{3}\widehat{\operatorname{bias}}_i^2$ | Low share means bootstrap variance dominates bias correction for most DMUs; report **both** raw and bias-corrected estimates alongside 95% CIs. |
| `MalmquistPeriodResult.n_infeasible` | $> 0$ | Semi-positive inputs/outputs caused infeasible mixed-period CRS LPs; inspect which DMUs entered/dropped zero categories. |
| `TruncRegResult.converged`, `grad_norm` | `converged == true`, `grad_norm <= 1e-10` | Verify MLE convergence; inspect `lr_p_value` ($\chi^2_{k-1}$) for joint covariate significance. |
| `Algorithm2Result.n_stage1_interior` vs. `n_stage2_used` | `n_stage2_used == N` | Confirm bias correction pulled boundary DMUs into the interior $\hat{\hat{\delta}}_i > 1$ for Stage 2. |

### 4.2 Verified Monte Carlo Study (`examples/phd_replication.rs`, 11.09 s on 16 threads)

DGP: Cobb–Douglas production $y_i = (x_{1i}^{0.55} x_{2i}^{0.45})^\gamma / \delta_i$, $x_{1i}, x_{2i} \sim U(1, 5)$, independent covariates $z_{1i}, z_{2i} \sim \mathcal{N}(0, 1)$, $\delta_i = 1.25 - 0.15 z_{1i} + 0.00 z_{2i} + \varepsilon_i$ with $\varepsilon_i \sim \mathcal{N}(0, 0.25^2) \mid \delta_i \ge 1$.

**Panel A — Second-Stage Estimators ($R = 100$ replications; Alg. #1 $L = 300$; Alg. #2 $L_1 = 50, L_2 = 300$; $\alpha = 0.05$):**

| $N$ | Estimator | $\beta_1$ Bias | $\beta_1$ RMSE | $\beta_1$ 95% Cov. | $\beta_1$ Power | $\beta_2$ Bias | $\beta_2$ RMSE | $\beta_2$ 95% Cov. | $\beta_2$ Size |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | Naive OLS (HC1) | +0.0656 | 0.0711 | 0.380 | 0.850 | +0.0019 | 0.0237 | 0.980 | 0.020 |
| 50 | SW07 Alg. #1 | +0.0097 | 0.0585 | 0.870 | 0.540 | +0.0026 | 0.0438 | 0.970 | 0.030 |
| 50 | SW07 Alg. #2 | -0.0005 | 0.0577 | 0.930 | 0.780 | +0.0028 | 0.0416 | 0.960 | 0.040 |
| 100 | Naive OLS (HC1) | +0.0619 | 0.0652 | 0.130 | 1.000 | -0.0015 | 0.0200 | 0.960 | 0.040 |
| 100 | SW07 Alg. #1 | +0.0051 | 0.0409 | 0.900 | 0.980 | -0.0030 | 0.0373 | 0.980 | 0.020 |
| 100 | SW07 Alg. #2 | -0.0015 | 0.0392 | 0.950 | 1.000 | -0.0028 | 0.0350 | 0.980 | 0.020 |
| 200 | Naive OLS (HC1) | +0.0598 | 0.0616 | 0.000 | 1.000 | -0.0010 | 0.0125 | 1.000 | 0.000 |
| 200 | SW07 Alg. #1 | +0.0060 | 0.0273 | 0.930 | 1.000 | -0.0019 | 0.0206 | 0.990 | 0.010 |
| 200 | SW07 Alg. #2 | +0.0011 | 0.0260 | 0.950 | 1.000 | -0.0019 | 0.0203 | 1.000 | 0.000 |

Scale parameter $\sigma_\varepsilon = 0.25$: SW07 Alg. #2 achieves mean `0.2402` (cov `0.860`) at $N=50$, `0.2497` (cov `0.960`) at $N=100$, and `0.2489` (cov `0.960`) at $N=200$, strictly outperforming Alg. #1 (`0.780`, `0.870`, `0.930`).

**Panel B — SW98 Frontier Bias Correction & RTS Test Size ($H_0$: CRS, $\gamma = 1.0$) / Power ($H_1$: DRS, $\gamma = 0.82$; $R = 60$, $B = 200$):**

| $N$ | Raw Bias | Raw RMSE | BC Bias (`SilvermanReflected`) | BC RMSE | SW98 Cov. (`SilvRef` / `Fixed 0.02`) | SW02 $\hat{S}_1$ Size (`SilvRef` / `Fixed 0.02`) | SW02 $\hat{S}_1$ Power | Banker Exp. Size / Power | Banker HN Size / Power |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | -0.0828 | 0.1110 | -0.0030 | 0.0722 | 0.585 / 0.628 | 0.217 / 0.100 | 0.867 | 0.150 / 0.833 | 0.150 / 0.867 |
| 100 | -0.0476 | 0.0669 | +0.0256 | 0.0510 | 0.356 / 0.757 | 0.217 / 0.183 | 0.983 | 0.167 / 0.933 | 0.167 / 0.967 |
| 200 | -0.0351 | 0.0518 | +0.0239 | 0.0428 | 0.243 / 0.767 | 0.233 / 0.167 | 1.000 | 0.117 / 1.000 | 0.100 / 1.000 |

**Key pedagogical finding (bandwidth dead-zone diagnostic):** With `SilvermanReflected` ($h \approx 0.093$ at $N=200$, $h^2/\hat{\sigma}^2 \approx 0.20$), SW98 Eq. 4.10's variance-preserving rescaling pulls frontier draws away from `1.0`, overshooting `BC_Bias` from `-0.0351` to `+0.0239` and dropping 95% CI coverage to `0.243`. Narrowing to `Fixed(0.02)` removes most of the dead zone (`BC_Bias = -0.0123`, coverage rises to `0.767` at $N=200$, and SW02 $\hat{S}_1$ size drops from `0.217` to `0.100` at $N=50$).

### 4.3 Verified Empirical FDIC/FFIEC Bank Replication (`benchmarks/data/parity.csv`, $N = 100$, 2024Q4–2025Q4)

- **Efficiency & Scale (2024Q4 input-oriented)**: CCR mean `0.9277` (22 strongly efficient); BCC mean `0.9551` (38 strongly / 38 weakly efficient); mean SE `0.9719`; FGL RTS counts `22 CRS / 22 IRS / 56 DRS` (shifting to `17 CRS / 18 IRS / 65 DRS` in 2025Q4).
- **RTS Hypothesis Tests (2024Q4, $H_0$: CRS vs. $H_1$: VRS)**: All four tests strongly reject CRS—Banker Exponential $F = 1.6224$ ($p = 0.0003$), Half-Normal $F = 1.7436$ ($p = 0.0029$), SW02 $\hat{S}_1 = 0.9714$ ($p = 0.0010$), SW02 $\hat{S}_2 = 0.9719$ ($p = 0.0010$).
- **SW98 VRS Bootstrap (2024Q4, $B = 1{,}000$)**: $h = 0.01309$, original mean `0.9551`, bias-corrected mean `0.9266`, mean bias `+0.0284`, mean 95% CI width `0.0812`, `MSE_rec = 8.0%` (report both raw and BC scores).
- **Malmquist TFP (2024Q4 $\to$ 2025Q4, 100/100 feasible)**: `TFP = 0.9927 = EC(0.9958) * TC(0.9969) = PEC(1.0051) * SEC(0.9908) * TC(0.9969)` (max multiplicative error `2.22e-16`). Pure managerial efficiency ticked up (`+0.51%`), offset by mild scale-efficiency drag (`-0.92%`) and frontier shift (`-0.31%`).
- **Policy Size Split (median 2024Q4 `log_total_assets`, 10,000 permutations)**: Larger banks exhibit higher bias-corrected VRS efficiency (`0.9372` vs. `0.9160`, $\Delta = -0.0212$, $p = 0.0133$), with no statistically significant difference in annual TFP growth (`1.0010` vs. `0.9919`, $p = 0.5865$).
- **Second-Stage Determinants of Inefficiency ($\hat{\delta}_i = 1/\hat{\theta}_i^{\text{VRS}} \ge 1$)**:
  - Naive OLS misses lending specialization (`loans_to_assets = -0.0443`, SE `0.0459`, not significant) and attenuates size (`log_total_assets = -0.0164`, ~60% smaller in magnitude than SW07).
  - SW07 Algorithm #2 ($M = 100$, LL `165.97`, $\hat{\sigma}_\varepsilon = 0.0602$): `log_total_assets = -0.0416***` (95% CI `[-0.0576, -0.0230]`), `tier1_leverage_ratio_pct = -0.0049***` (`[-0.0071, -0.0017]`), `loans_to_assets = -0.1933***` (`[-0.2940, -0.0851]`).
  - Pooled 2024Q4–2025Q4 Truncated MLE with CGM bank-clustered SEs ($M = 122$, $G = 72$ banks, LL `211.526`, omnibus $\chi^2_4 = 15.408$, $p = 0.0039$): confirms `log_total_assets = -0.0250**` (SE `0.0110`) and `loans_to_assets = -0.1988***` (SE `0.0705`), with no significant 2025Q4 level shift (`-0.0065`, SE `0.0111`).

`examples/phd_replication.rs` emits Tables 1–3 directly as copy-paste-ready LaTeX using `booktabs` and `threeparttable`.

---

## 5. Migrating Existing Stata, R, and Python Code to `bankdea-rs`

Measured same-host speedups on `scale.csv` ($N = 1{,}000, m = 3, s = 3, T = 2$, full results in [`README.md`](../README.md)): **227x–516x** faster than Python/HiGHS on `m4`, **155x–311x** faster than pure base R `4.6.2` on `m5`, and **17x–52x** faster than `StataNow 19.5 SE` Mata on `mm4`, with `<= 1.56e-10` parity across all 11 suites in [`benchmarks/parity_summary.json`](../benchmarks/parity_summary.json).

First build the zero-dependency binary once:

```bash
cargo build --release
```

### 5.1 Stata (`dea` / `malmq` / `simarwilson` / `truncreg` $\to$ `wrappers/stata/bankdea.ado`)

| Legacy Stata Command | `bankdea.ado` Equivalent | Key Difference |
|---|---|---|
| `dea x1 x2 = y1 y2, rts(vrs) ort(in)` | `bankdea, inputs(x1 x2) outputs(y1 y2) id(dmu_id) model(dea) rts(vrs) orientation(input) scalerts generate(eff)` | Exact two-stage LPs (no $\varepsilon$); adds `eff_se` and `eff_rts` (FGL). |
| `malmq x1 x2 = y1 y2, ort(out) period(year)` | `bankdea, inputs(x1 x2) outputs(y1 y2) id(dmu_id) period(year) model(malmquist) orientation(output)` | Stores `e(transitions)` matrix with `EC`, `TC`, `TFP`, `PEC`, `SEC`. |
| `simarwilson delta z1 z2, alg(2) reps(2000)` | `bankdea, inputs(...) outputs(...) covariates(z1 z2) id(dmu_id) model(truncreg) algorithm(2) l1(100) l2(2000) seed(20260101)` | Runs Stages 1 & 2 end-to-end in Rust; stores `e(b)`, `e(V)`, `e(table)`. |

```stata
adopath ++ "wrappers/stata"
set type double
import delimited using "benchmarks/data/parity.csv", clear

bankdea if period == "2024-12-31", ///
    inputs(total_deposits total_equity interest_expense) ///
    outputs(total_loans_net other_earning_assets interest_income) ///
    covariates(log_total_assets tier1_leverage_ratio_pct loans_to_assets) ///
    id(dmu_id) model(truncreg) algorithm(2) l1(200) l2(2000) seed(20260405)
matrix list e(table)
```

### 5.2 R (`Benchmarking` / `FEAR` / `rDEA` $\to$ `wrappers/r/bankdea.R`)

| Legacy R Call | `bankdea.R` Equivalent | Convention Check |
|---|---|---|
| `Benchmarking::dea(X, Y, RTS="vrs", ORIENTATION="in")` | `bankdea_dea(df, inputs, outputs, id_col="dmu_id", rts="vrs", orientation="input", scale_rts=TRUE)` | `score` matches `eff` (`theta <= 1` input, `phi >= 1` output). |
| `FEAR::dea(X, Y, ORIENTATION=2)` | `bankdea_dea(df, inputs, outputs, orientation="output")` | **Warning**: `FEAR` returns Shephard $D_O \le 1$ for output orientation; `bankdea` returns Farrell $\phi \ge 1$ in `score` and $D_O$ in `shephard_distance`. |
| `Benchmarking::malmq(X1, Y1, X2, Y2)` | `bankdea_malmquist(panel_df, inputs, outputs, id_col="dmu_id", period_col="period", orientation="output")` | Index $> 1$ = growth (same convention as `malmq`). |
| `rDEA::dea.env.robust(X, Y, Z, model="output")` | `bankdea_truncreg(df, inputs, outputs, covariates, orientation="output", algorithm=2L, l1=200L, l2=2000L)` | Matches SW07 centered percentile CIs and reports both Stage-1 and Stage-2 MLEs. |

```r
source("wrappers/r/bankdea.R")
df <- read.csv("benchmarks/data/parity.csv")
df24 <- df[df$period == "2024-12-31", ]

in_cols  <- c("total_deposits", "total_equity", "interest_expense")
out_cols <- c("total_loans_net", "other_earning_assets", "interest_income")
cov_cols <- c("log_total_assets", "tier1_leverage_ratio_pct", "loans_to_assets")

res  <- bankdea_dea(df24, inputs = in_cols, outputs = out_cols, id_col = "dmu_id", rts = "vrs", scale_rts = TRUE)
boot <- bankdea_bootstrap(df24, inputs = in_cols, outputs = out_cols, id_col = "dmu_id", reps = 1000L, seed = 20260402L)
reg  <- bankdea_truncreg(df24, inputs = in_cols, outputs = out_cols, covariates = cov_cols,
                         id_col = "dmu_id", algorithm = 2L, l1 = 200L, l2 = 2000L, seed = 20260405L)
```

### 5.3 Python (`scipy.optimize.linprog` / `pyDEA` $\to$ `wrappers/python/bankdea_py.py`)

```python
import pandas as pd
from wrappers.python.bankdea_py import dea, malmquist, bootstrap, truncreg

df = pd.read_csv("benchmarks/data/parity.csv")
df24 = df[df["period"] == "2024-12-31"]
in_cols  = ["total_deposits", "total_equity", "interest_expense"]
out_cols = ["total_loans_net", "other_earning_assets", "interest_income"]
cov_cols = ["log_total_assets", "tier1_leverage_ratio_pct", "loans_to_assets"]

X24, Y24, Z24 = df24[in_cols].to_numpy(), df24[out_cols].to_numpy(), df24[cov_cols].to_numpy()
res  = dea(X24, Y24, rts="vrs", orientation="input", scale_rts=True)
boot = bootstrap(X24, Y24, rts="vrs", reps=1000, seed=20260402)
malm = malmquist(df[in_cols], df[out_cols], dmu_ids=df["dmu_id"], periods=df["period"], orientation="output")
reg  = truncreg(X24, Y24, Z24, covariate_names=cov_cols, algorithm=2, l1=200, l2=2000, seed=20260405)
```

For maximum speed inside custom Monte Carlo studies or production pipelines, depend on `bankdea-core` directly as demonstrated in [`examples/phd_replication.rs`](../examples/phd_replication.rs).

---

## 6. Journal Replication Package Checklist

- [ ] Pin exact `bankdea-rs` commit/version and record `rustc --version` (`cargo 1.101.0` / `rustc 1.101.0` verified).
- [ ] Document data provenance, filtering (`> 0` positive inputs/outputs), and derived columns (see [`docs/DATA_PROVENANCE.md`](DATA_PROVENANCE.md)).
- [ ] Fix explicit deterministic `seed` values for SW98, SW02, SW07, and permutation tests (outputs are bit-identical across thread counts).
- [ ] Report RTS test results (Banker + SW02) justifying CCR vs. BCC, plus FGL RTS counts.
- [ ] Report weak vs. strong efficiency counts alongside raw **and** SW98 bias-corrected means, `MSE_rec` share, and bandwidth rule (with sensitivity check).
- [ ] For Stage 2, report Naive OLS strictly as a benchmark column beside SW07 Algorithm #2 (and clustered CGM MLE for panels), stating whether the dependent variable is $\hat{\delta}_i \ge 1$ or $\hat{\theta}_i \le 1$.
- [ ] Run `bash scripts/verify.sh` and `cargo run --release --example phd_replication` cleanly before archiving the replication package.
