# bankdea-rs

**Data Envelopment Analysis (CCR/BCC), Färe–Grosskopf–Norris–Zhang (1994) Malmquist TFP, and Simar–Wilson (1998, 2007) Double Bootstrap in Pure Base Rust**

`bankdea-rs` is a zero-dependency, `f64`-only, thread-parallel Rust workspace (`bankdea-core` + `bankdea-cli`) for nonparametric frontier efficiency estimation and valid semi-parametric inference in banking and production economics.

Every numerical component—the column-major two-phase revised simplex LP solver, Ruiz $\ell_\infty$ matrix equilibration, LU/Cholesky/QR linear algebra, Cody's Chebyshev `erfc`, Laplace continued-fraction Mills ratio, Robert (1995) truncated normal sampler, `Xoshiro256++` PRNG, CSV/JSON parser and serializer, CLI parser, and `std::thread::scope` parallel scheduler—is implemented strictly in the Rust standard library.

| Guarantee | Enforcement |
|---|---|
| Zero external dependencies | `crates/bankdea-core/Cargo.toml` has an empty `[dependencies]` table; `bankdea-cli` depends only on `bankdea-core` |
| Zero `unsafe` | `#![forbid(unsafe_code)]` enforced in both crates |
| Zero panics in library code | `scripts/verify.sh` rejects any `.unwrap()` / `.expect()` in `crates/bankdea-core/src/*.rs`; all fallible calls return `Result<T, BankdeaError>` |
| Thread-count-invariant determinism | Per-replication RNG streams seeded via `SplitMix64(seed ^ b.wrapping_mul(0x9E3779B97F4A7C15))` produce bit-for-bit identical estimates across thread counts and hosts |
| Local-only CI | Zero `.github/workflows/` files; all verification runs locally via `bash scripts/verify.sh` |

---

## Why This Exists

Empirical banking efficiency studies routinely combine three computationally intensive pieces:

1. **Exact two-stage DEA**: Solving $2N$ linear programs (radial envelopment + max-slack Stage 2) per model without non-Archimedean $\varepsilon$ perturbations that distort radial scores by $O(\varepsilon \|s\|_1)$ in IEEE-754 arithmetic.
2. **Malmquist panel productivity**: Solving $NT + 2N(T-1)$ CRS linear programs (plus $NT$ within-period VRS LPs for three-way VRS decomposition) across balanced bank panels.
3. **Simar–Wilson bootstrap inference**: Re-solving $B = 1{,}000$ full $N$-DMU DEA frontiers ($1{,}000{,}000$ LPs for $N = 1{,}000$) for SW98 bias correction, plus $L_1 = 100$ frontier bootstraps and $L_2 = 1{,}000$ left-truncated normal MLEs for SW07 Algorithm #2.

For commercial banking DEA ($N = 1{,}000$, $m = 3$ inputs, $s = 3$ outputs), each VRS constraint matrix has only $p = m + s + 1 = 7$ rows and $q = N + 1 + m + s = 1{,}007$ columns. In interpreted environments such as Python (`scipy.optimize.linprog` / HiGHS) or R, per-LP wrapper dispatch and matrix reconstruction dominate runtime (`~2,017 ms` per SW98 replication on `m4` in Python). By keeping the $7 \times 7$ basis factorization in cache-contiguous Rust `f64` arrays with zero FFI overhead and deterministic `std::thread::scope` parallelism, `bankdea-rs` completes the entire $N = 1{,}000, T = 2$ PhD pipeline—CCR, BCC + FGL RTS, Banker RTS tests, Malmquist TFP + VRS decomposition, SW98 ($B = 1{,}000$), and SW07 Algorithm #2 ($L_1 = 100, L_2 = 1{,}000$)—in **`647.704 ms`** on `rust_ms5` (`18` threads) and **`1,367.039 ms`** on `rust_m4` (`10` threads).

For researchers, zero external dependencies means `cargo build --release` compiles offline with no C/Fortran BLAS/LAPACK or LP library setup, no `LD_LIBRARY_PATH` fragility, and exact numerical reproducibility years later from a single standalone binary.

---

## Live Measured Benchmarks (`benchmarks/results.json`)

All figures in this section come exclusively from [`benchmarks/results.json`](benchmarks/results.json) (`measured_at_utc: "2026-12-29T18:30:09Z"`, `primary_host: "b2"`). No figure is invented or extrapolated.

- **Scale dataset (`benchmarks/data/scale.csv`)**: $N = 1{,}000$ banks, $m = 3$ inputs (`total_deposits`, `total_equity`, `interest_expense`), $s = 3$ outputs (`total_loans_net`, `other_earning_assets`, `interest_income`), $T = 2$ periods, calibrated deterministically (seed `42`) to empirical moments of the balanced 173-bank FDIC/FFIEC Call Report panel (`2024-12-31` $\to$ `2025-12-31`). See [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).
- **Parity dataset (`benchmarks/data/parity.csv`)**: $N = 100$ real US commercial banks extracted directly from FDIC/FFIEC Call Reports (`2024-12-31` $\to$ `2025-12-31`).
- **Engine completion status in `benchmarks/results.json`**: Five engine slots succeeded: `rust_ms5`, `rust_m4`, `rust_mm4`, `python_m4`, and `stata_mm4`. Five slots are `null` and reported honestly as missing:
  - `r_m5` (`R 4.6.2`) and `rust_m5` failed during fleet rsync staging (`diagnostics.r_rc: -1`, `diagnostics.r_err: "push .../->m5 failed: rsync(7414)..."`), so no R `4.6.2` numbers exist in `benchmarks/results.json`.
  - `rust_b2`, `rust_parity`, and `python_b2` timed out on `primary_host: "b2"` (`diagnostics.primary_rc: 124`). Standalone `b2` parity and 1T/16T scaling measurements from [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json) are kept in a separate, explicitly labeled section below.

### Same-Host Head-to-Head on `scale.csv` ($N = 1{,}000, m = 3, s = 3, T = 2$)

Rust executes the **full** bootstrap workload (`B = 1,000` SW98; `L1 = 100, L2 = 1,000` SW07 Algorithm #2). Python and Stata execute the identical deterministic stages ($N = 1{,}000$) plus a reduced bootstrap (`B = 5` SW98; `L1 = 5, L2 = 100` SW07). For SW98, speedups compare measured per-replication times (`ms / reps`) without projecting; for SW07, speedups show the raw measured ratio alongside the unequal `(L1, L2)` workload.

| Host / Comparison | Stage | Rust (median ms) | Reference (median ms) | Measured Speedup |
|---|---|---:|---:|---:|
| **`m4`** (`rust_m4` 10T vs `python_m4` 1T: `scipy.optimize.linprog` HiGHS + `minimize` `trust-ncg`/BFGS, peak RSS `136.266 MB`) | CCR (input) | `3.155` | `3,013.426` | **955.2x** |
| | BCC + FGL RTS | `9.602` | `6,571.312` | **684.4x** |
| | Banker (1996) RTS test | `5.669` | `3,120.090` | **550.4x** |
| | Malmquist TFP + VRS decomp | `12.754` | `9,503.224` | **745.1x** |
| | Det + Malmquist (Rust stage sum vs Py median total) | `31.180` | `22,204.120` | **712.1x** |
| | SW98 bootstrap (`B=1,000` vs `B=5`) | `1,197.993` (`1.198` / rep) | `10,085.936` (`2,017.187` / rep) | **1,683.8x** / rep |
| | SW07 Alg. #2 (`L1=100, L2=1,000` vs `L1=5, L2=100`) | `133.495` | `10,077.687` | **75.5x** raw (20x $L_1$, 10x $L_2$) |
| **`mm4`** (`rust_mm4` 10T vs `stata_mm4` 1T: `StataNow 19.50 SE`, Mata revised simplex + `truncreg` / Mata QR Newton) | CCR (input) | `5.893` | `605.000` | **102.7x** |
| | BCC + FGL RTS | `18.393` | `1,171.000` | **63.7x** |
| | Banker (1996) RTS test | `10.766` | `458.000` | **42.5x** |
| | Malmquist TFP + VRS decomp | `24.082` | `2,082.000` | **86.5x** |
| | Det + Malmquist (Rust stage sum vs Stata median total) | `59.134` | `4,316.000` | **73.0x** |
| | SW98 bootstrap (`B=1,000` vs `B=5`) | `1,624.878` (`1.625` / rep) | `1,890.000` (`378.000` / rep) | **232.6x** / rep |
| | SW07 Alg. #2 (`L1=100, L2=1,000` vs `L1=5, L2=100`) | `192.058` | `3,364.000` | **17.5x** raw (20x $L_1$, 10x $L_2$) |

Reference engine wall times on `parity.csv` ($N = 100$ real FDIC, full parity suite) in `benchmarks/results.json`: `python_m4` `13,083.476 ms`, `stata_mm4` `2,932 ms` (`parity_metrics.elapsed_ms = 2,878 ms`).

### Cross-Host Rust Summary & Multi-Core Scaling (`benchmarks/results.json`)

Every Rust host runs `bankdea bench` on `scale.csv` (`cold` + `3` warm runs, `B=1,000`, `L1=100`, `L2=1,000`) plus a single-thread (`1T`) reference run:

| Engine | Threads | CSV Load (ms) | Cold Total (ms) | Warm Median (ms) | Warm Min–Max (ms) | 1T Total (ms) | 1T $\to$ NT Scaling | Det+Malm Sum (ms) | SW98 (`B=1,000`) (ms) | SW07 Alg. #2 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rust_ms5` | `18` | `2.167` | `627.839` | `647.704` | `641.205–650.115` | `7,308.484` | **11.28x** | `13.210` | `574.710` (`0.575`/rep) | `59.509` |
| `rust_m4` | `10` | `2.375` | `1,338.720` | `1,367.039` | `1,355.195–1,401.178` | `8,612.276` | **6.30x** | `31.180` | `1,197.993` (`1.198`/rep) | `133.495` |
| `rust_mm4` | `10` | `12.081` | `1,822.837` | `1,874.700` | `1,860.698–1,915.410` | `9,108.725` | **4.86x** | `59.134` | `1,624.878` (`1.625`/rep) | `192.058` |

All three Rust runs (`rust_ms5`, `rust_m4`, `rust_mm4`) across `10` and `18` threads produce **exact bit-for-bit identical (`max_abs_diff = 0.0`)** estimates on `scale.csv`:
- `ccr_mean_score = 0.7850384741295666` (`58` strongly efficient)
- `bcc_mean_score = 0.8095743590698922` (`114` strongly efficient)
- `malmquist_geom_mean_tfp = 1.0462728941682726` (`ec = 0.962537515702253`, `tc = 1.0869944049972198`)
- `sw98_bandwidth = 0.04389395099041428`, `sw98_mean_bias_corrected_score = 0.7393163779320765`, `sw98_mean_bias = 0.07025798113781563`
- `sw07_stage2_log_likelihood = 331.9354705134457`

---

## Mathematical Formulation & Implemented Estimators

Complete derivations, edge-case guards, and proofs are documented in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md); econometric guidance and Monte Carlo validation are in [`docs/PHD_GUIDE.md`](docs/PHD_GUIDE.md).

### 1. Production Technology & Efficiency Conventions

For $N$ DMUs transforming inputs $X = [x_1, \dots, x_N] \in \mathbb{R}_+^{m \times N}$ into outputs $Y = [y_1, \dots, y_N] \in \mathbb{R}_+^{s \times N}$, the empirical production possibility set is:

$$\hat{T}_{\text{RTS}} = \left\{ (x, y) \in \mathbb{R}_+^m \times \mathbb{R}_+^s \;\middle|\; X\lambda \le x,\; Y\lambda \ge y,\; \lambda \in \Lambda_{\text{RTS}} \right\},$$

where $\Lambda_{\text{CRS}} = \mathbb{R}_+^N$ (Charnes, Cooper & Rhodes 1978, *EJOR*), $\Lambda_{\text{VRS}} = \{\lambda \ge 0 : \mathbf{1}_N^\top \lambda = 1\}$ (Banker, Charnes & Cooper 1984, *MS*), $\Lambda_{\text{NIRS}} = \{\lambda \ge 0 : \mathbf{1}_N^\top \lambda \le 1\}$, and $\Lambda_{\text{NDRS}} = \{\lambda \ge 0 : \mathbf{1}_N^\top \lambda \ge 1\}$.

| Quantity | Field (`DeaDmuResult`) | Input-Oriented | Output-Oriented | Efficient Boundary |
|---|---|---|---|---|
| Farrell efficiency | `score` | $\hat{\theta}_i = \min\{\theta : (\theta x_i, y_i) \in \hat{T}\} \in (0, 1]$ | $\hat{\phi}_i = \max\{\phi : (x_i, \phi y_i) \in \hat{T}\} \ge 1$ | $1$ |
| Shephard distance | `shephard_distance` | $\hat{D}_I(x_i, y_i) = \hat{\theta}_i^{-1} \ge 1$ | $\hat{D}_O(x_i, y_i) = \hat{\phi}_i^{-1} \in (0, 1]$ | $1$ |
| SW07 inefficiency | `inefficiency_delta` | $\hat{\delta}_i = \hat{\theta}_i^{-1} \ge 1$ | $\hat{\delta}_i = \hat{\phi}_i \ge 1$ | $1$ |

### 2. Lexicographic Two-Stage CCR/BCC DEA, Slacks, Peers & RTS

Rather than a finite non-Archimedean $\varepsilon$, `solve_dea` solves two sequential LPs per DMU:

- **Stage 1 (Radial Envelopment LP)**:
  $$\hat{\theta}_i = \min_{\theta,\lambda,s^-,s^+} \theta \;\;\text{s.t.}\;\; X\lambda - \theta x_i + s^- = 0,\; Y\lambda - s^+ = y_i,\; \lambda \in \Lambda_{\text{RTS}} \quad (\text{input}),$$
  $$\hat{\phi}_i = \max_{\phi,\lambda,s^-,s^+} \phi \;\;\text{s.t.}\;\; X\lambda + s^- = x_i,\; Y\lambda - \phi y_i - s^+ = 0,\; \lambda \in \Lambda_{\text{RTS}} \quad (\text{output}).$$
- **Stage 2 (Max-Slack LP)**: Holding $\theta = \hat{\theta}_i$ (or $\phi = \hat{\phi}_i$) fixed, maximize $\mathbf{1}_m^\top s^- + \mathbf{1}_s^\top s^+$. Strong (Pareto–Koopmans) efficiency holds iff the radial score is within `1e-9` of $1$ **and** the column-max-normalized slack $\sum_r s_r^{-*} / \max_j x_{rj} + \sum_k s_k^{+*} / \max_j y_{kj} \le 10^{-9}$.
- **Scale Efficiency & RTS**: $\text{SE}_i = \hat{\theta}_i^{\text{CRS}} / \hat{\theta}_i^{\text{VRS}}$ (input) or $\hat{\phi}_i^{\text{VRS}} / \hat{\phi}_i^{\text{CRS}}$ (output). Local RTS (`CRS`, `IRS`, `DRS`) uses the Färe–Grosskopf–Lovell (1985) NIRS scale method, avoiding non-unique dual intercepts at extreme vertices (Banker & Thrall 1992). Also implements Banker (1993, 1996) exponential/half-normal $F$-tests, Simar & Wilson (2002) bootstrap RTS tests, and group permutation tests.

### 3. Two-Phase Revised Simplex LP Solver in Pure Base Rust

Every LP converts to standard form $\min c^\top z$ s.t. $Az = b, z \ge 0$ with column-major storage:
- **Ruiz (2001) $\ell_\infty$ equilibration** before solving stabilizes bank balance sheets spanning five orders of magnitude.
- **Direct $p \times p$ LU factorization with partial pivoting** ($p \le 32$) eliminates eta-file roundoff drift; product-form eta updates with periodic refactorization handle larger $p$.
- **Harris (1973) two-pass ratio test** prevents small-pivot instability; **Bland's (1977) rule** activates after degenerate stalls to guarantee finite termination.
- Post-solve primal feasibility, dual feasibility, and strong duality gap are verified on the **unscaled** original LP.

### 4. Färe–Grosskopf–Norris–Zhang (1994) Malmquist TFP Index

Across balanced panel snapshots $(X^t, Y^t)$ and $(X^{t+1}, Y^{t+1})$, using CRS benchmark distances $D_{O,C}^\tau(x^s, y^s) = [\hat{\phi}_C^{\tau,s}]^{-1}$ (`> 1` denotes growth):

$$M_i^{t,t+1} = \underbrace{\frac{D_{O,C}^{t+1}(x_i^{t+1}, y_i^{t+1})}{D_{O,C}^t(x_i^t, y_i^t)}}_{\text{EC}_i^{t,t+1}} \times \underbrace{\left[\frac{D_{O,C}^t(x_i^{t+1}, y_i^{t+1})}{D_{O,C}^{t+1}(x_i^{t+1}, y_i^{t+1})} \cdot \frac{D_{O,C}^t(x_i^t, y_i^t)}{D_{O,C}^{t+1}(x_i^t, y_i^t)}\right]^{1/2}}_{\text{TC}_i^{t,t+1}}.$$

With `decompose_vrs = true`, within-period VRS solves factor $\text{EC}_i = \text{PEC}_i \times \text{SEC}_i$ so $M_i = \text{PEC}_i \times \text{SEC}_i \times \text{TC}_i$. Panel geometric means use log-space Kahan compensated summation.

### 5. Simar & Wilson (1998) Smoothed Homogeneous Bootstrap

For $b = 1, \dots, B$ independent streams (`std::thread::scope`):

1. Draw $\beta_1^*, \dots, \beta_N^*$ uniformly with replacement from $\{\hat{s}_1, \dots, \hat{s}_N\}$ with sample mean $\bar{\beta}^*$, perturb by $h \varepsilon_j^*$ ($\varepsilon_j^* \sim \mathcal{N}(0, 1)$), reflect across $1$, and rescale (SW98 Eq. 4.10):
   $$s_{j,b}^* = \bar{\beta}^* + \frac{\tilde{s}_{j,b}^* - \bar{\beta}^*}{\sqrt{1 + h^2 / \hat{\sigma}_{\text{pop}}^2}}.$$
2. Construct pseudo-technology ($x_{j,b}^* = (\hat{\theta}_j / \theta_{j,b}^*) x_j$ input-oriented; $y_{j,b}^* = (\hat{\phi}_j / \phi_{j,b}^*) y_j$ output-oriented) and re-solve DEA for all $N$ original DMUs.
3. Compute $\widehat{\operatorname{bias}}_i = \bar{\hat{s}}_i^* - \hat{s}_i$, bias-corrected score $\hat{\hat{s}}_i = 2\hat{s}_i - \bar{\hat{s}}_i^*$, Welford bootstrap variance $\hat{\sigma}_i^{*2}$, MSE superiority flag ($\hat{\sigma}_i^{*2} < \frac{1}{3}\widehat{\operatorname{bias}}_i^2$), and reflected percentile CIs $[2\hat{s}_i - Q_{1-\alpha/2}^*, \; 2\hat{s}_i - Q_{\alpha/2}^*]$ (Hyndman–Fan Type 7).

Bandwidths: `SilvermanReflected` (default), `Silverman`, `NormalReference`, `SheatherJones`, `Fixed(h)`.

### 6. Simar & Wilson (2007) Second-Stage Truncated Regression (Algorithms #1 & #2)

For inefficiency $\delta_i \in [1, \infty)$ and covariates $z_i \in \mathbb{R}^k$:

$$\delta_i = z_i^\top \beta + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma_\varepsilon^2) \;\text{ left-truncated at }\; 1 - z_i^\top \beta,$$

$$\ell(\beta, \sigma) = \sum_{i=1}^M \left[ -\tfrac{1}{2}\ln(2\pi) - \ln\sigma - \tfrac{1}{2}\left(\frac{\delta_i - z_i^\top\beta}{\sigma}\right)^2 - \ln\Phi\!\left(\frac{z_i^\top\beta - 1}{\sigma}\right) \right].$$

Optimized via thin Householder QR ($Z = QR$), damped Newton–Raphson on $(\gamma = R\beta, \eta = \ln\sigma)$ with exact analytical gradient/Hessian, Laplace continued-fraction Mills ratio for $a < -5$, and Robert (1995) exponential accept–reject sampling for left-truncated normal draws ($t > 0$). Supports Algorithm #1 (interior subset), Algorithm #2 (double bootstrap retaining all $N$ DMUs via first-stage bias correction), HC1 sandwich SEs, and cluster-robust inference.

### Key Academic Citations

- **Charnes, A., Cooper, W. W., & Rhodes, E. (1978).** "Measuring the Efficiency of Decision Making Units." *European Journal of Operational Research*, 2(6), 429–444.
- **Banker, R. D., Charnes, A., & Cooper, W. W. (1984).** "Some Models for Estimating Technical and Scale Inefficiencies in Data Envelopment Analysis." *Management Science*, 30(9), 1078–1092.
- **Färe, R., Grosskopf, S., & Lovell, C. A. K. (1985).** *The Measurement of Efficiency of Production*. Kluwer-Nijhoff.
- **Banker, R. D., & Thrall, R. M. (1992).** "Estimation of Returns to Scale Using Data Envelopment Analysis." *European Journal of Operational Research*, 62(1), 74–84.
- **Banker, R. D. (1993).** "Maximum Likelihood, Consistency and Data Envelopment Analysis: A Statistical Foundation." *Management Science*, 39(10), 1265–1273.
- **Färe, R., Grosskopf, S., Norris, M., & Zhang, Z. (1994).** "Productivity Growth, Technical Progress, and Efficiency Change in Industrialized Countries." *American Economic Review*, 84(1), 66–83.
- **Simar, L., & Wilson, P. W. (1998).** "Sensitivity Analysis of Efficiency Scores: How to Bootstrap in Nonparametric Frontier Models." *Management Science*, 44(1), 49–61.
- **Simar, L., & Wilson, P. W. (2002).** "Non-Parametric Tests of Returns to Scale." *European Journal of Operational Research*, 139(1), 115–132.
- **Simar, L., & Wilson, P. W. (2007).** "Estimation and Inference in Two-Stage, Semi-Parametric Models of Production Processes." *Journal of Econometrics*, 136(1), 31–64.

---

## Quick Start

### Build from Source (Zero External Crates)

Requires only a standard Rust toolchain (`edition = "2021"`). No network access is needed because `[dependencies]` is empty.

```bash
cargo build --release
```

### CLI Commands (`estimate`, `parity`, `bench`, `demo`)

```bash
# Self-contained commercial-bank DEA/Malmquist/Simar-Wilson demo
./target/release/bankdea demo

# Full end-to-end estimation (CCR, BCC+RTS, Banker test, Malmquist, SW98, SW07 Alg. #2)
./target/release/bankdea estimate \
  --input benchmarks/data/parity.csv \
  --output /tmp/bankdea_est.json \
  --orientation input \
  --reps 1000 --l1 100 --l2 1000 \
  --seed 20260101 --threads 0

# Deterministic full-precision parity suite JSON
./target/release/bankdea parity \
  --input benchmarks/data/parity.csv \
  --output /tmp/bankdea_parity.json \
  --reps 200 --l1 50 --l2 200 --seed 20260101

# Cold + warm multi-run timing benchmark with median ms and key estimates
./target/release/bankdea bench \
  --input benchmarks/data/scale.csv \
  --output /tmp/bankdea_bench.json \
  --runs 3 --reps 1000 --l1 100 --l2 1000 --threads 0

# Direct component commands & capability metadata
./target/release/bankdea dea       --input benchmarks/data/parity.csv --rts vrs --scale-rts
./target/release/bankdea malmquist --input benchmarks/data/parity.csv --orientation output
./target/release/bankdea bootstrap --input benchmarks/data/parity.csv --reps 1000 --bandwidth ref
./target/release/bankdea truncreg  --input benchmarks/data/parity.csv --algorithm 2 --l1 100 --l2 1000
./target/release/bankdea info
```

Raw FDIC/FFIEC Call Report CSVs containing `total_assets`, `total_deposits`, `total_equity`, `total_loans_net`, `interest_income`, and `interest_expense` are auto-detected and mapped to the intermediation schema (`other_earning_assets = total_assets - total_loans_net`, `log_total_assets`, `tier1_leverage_ratio_pct`, `loans_to_assets`). For arbitrary tabular CSVs, pass `--inputs`, `--outputs`, `--covariates`, `--id-col`, and `--period-col`.

### Rust Library API Example

Add `bankdea-core = { path = "crates/bankdea-core" }` to your `Cargo.toml`:

```rust
use bankdea_core::linalg::DenseMatrix;
use bankdea_core::{
    simar_wilson_1998_bootstrap, simar_wilson_2007_algorithm2, solve_dea, solve_malmquist,
    Algorithm2Config, BandwidthMethod, BootstrapConfig, DeaConfig, DeaDataset, EnvironmentalData,
    MalmquistConfig, Orientation, PanelDeaDataset, Result, ReturnsToScale,
};

fn run() -> Result<()> {
    let ids = vec!["B1".into(), "B2".into(), "B3".into(), "B4".into(), "B5".into()];
    let in_names = vec!["deposits".into(), "equity".into()];
    let out_names = vec!["loans".into(), "securities".into()];

    let x_t0 = vec![100., 10., 120., 14., 80., 9., 150., 18., 110., 11.];
    let y_t0 = vec![75., 20., 82., 22., 60., 18., 110., 28., 72., 19.];
    let x_t1 = vec![102., 10., 118., 13., 81., 9., 148., 18., 108., 11.];
    let y_t1 = vec![78., 22., 88., 24., 62., 19., 116., 31., 76., 21.];

    let ds0 = DeaDataset::new(ids.clone(), in_names.clone(), out_names.clone(), x_t0, y_t0)?;
    let ds1 = DeaDataset::new(ids, in_names, out_names, x_t1, y_t1)?;

    // 1. BCC (VRS) input-oriented DEA with Stage 2 slacks & FGL RTS classification
    let bcc = solve_dea(
        &ds0,
        &DeaConfig {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Vrs,
            compute_rts_classification: true,
            ..DeaConfig::default()
        },
    )?;
    println!("BCC mean = {:.6}, strongly efficient = {}", bcc.mean_score, bcc.n_strongly_efficient);

    // 2. Malmquist TFP with three-way VRS decomposition (PEC * SEC * TC)
    let panel = PanelDeaDataset::new(vec!["2024".into(), "2025".into()], vec![ds0.clone(), ds1])?;
    let malm = solve_malmquist(&panel, &MalmquistConfig::default())?;
    println!("Malmquist TFP = {:.6}", malm.overall_geom_mean_tfp);

    // 3. Simar-Wilson (1998) smoothed homogeneous bootstrap
    let sw98 = simar_wilson_1998_bootstrap(
        &ds0,
        &BootstrapConfig {
            replications: 1_000,
            bandwidth: BandwidthMethod::SilvermanReflected,
            seed: 2026_0101,
            ..BootstrapConfig::default()
        },
    )?;
    println!("SW98 bias-corrected mean = {:.6}", sw98.mean_bias_corrected_score);

    // 4. Simar-Wilson (2007) Algorithm #2 double bootstrap truncated regression
    let z_raw = DenseMatrix::from_row_major(5, 1, vec![4.6, 4.8, 4.4, 5.0, 4.7])?;
    let env = EnvironmentalData::with_intercept(vec!["log_assets".into()], &z_raw)?;
    let sw07 = simar_wilson_2007_algorithm2(
        &ds0,
        &env,
        &Algorithm2Config {
            l1_replications: 100,
            l2_replications: 1_000,
            seed: 2026_0102,
            ..Algorithm2Config::default()
        },
    )?;
    println!("SW07 stage-2 LL = {:.6}", sw07.stage2_mle.log_likelihood);
    Ok(())
}
```

Thin zero-extra-crate wrappers are also provided for Python ([`wrappers/python/bankdea_py.py`](wrappers/python/bankdea_py.py)), R ([`wrappers/r/bankdea.R`](wrappers/r/bankdea.R)), and Stata ([`wrappers/stata/bankdea.ado`](wrappers/stata/bankdea.ado)), and an end-to-end FDIC/SOD empirical study is documented in [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md).

---

## Numerical Parity & Verification

Target tolerance: **`1e-8`** on CCR/BCC efficiency scores, Malmquist EC/TC/TFP/PEC/SEC indices, truncated-normal MLE parameters, and deterministic-RNG bootstrap bias-corrected scores.

### 1. Cross-Engine Parity Inside `benchmarks/results.json`

- **`scale.csv` ($N = 1{,}000$) deterministic & bandwidth parity**:
  - `rust_m4` vs `python_m4` (HiGHS): `ccr_mean_score` diff `1.221e-15`, `bcc_mean_score` `1.221e-15`, Malmquist TFP/EC/TC `0.000e+00`, SW98 bandwidth `1.388e-17`.
  - `rust_mm4` vs `stata_mm4` (`StataNow 19.50 SE`): `ccr_mean_score` diff `0.000e+00`, `bcc_mean_score` `0.000e+00`, Malmquist TFP/EC/TC `0.000e+00`, SW98 bandwidth `2.776e-17`.
  - `rust_m4` vs `rust_ms5` vs `rust_mm4`: `0.000e+00` across every deterministic and bootstrap estimate.
- **`parity.csv` ($N = 100$ real FDIC) agreement between `python_m4` and `stata_mm4`**:
  - CCR input `1.710e-14`, CCR output `2.265e-14`, BCC input `4.504e-12`, BCC output `3.242e-14`, Banker RTS test `4.021e-12`, Malmquist output `3.264e-14`, Malmquist input `4.251e-12`, truncated-normal MLE (`beta` `3.022e-12`, `sigma` `2.200e-13`, log-likelihood `9.706e-11`).
  - As noted above, `r_m5` is `null` in `benchmarks/results.json` due to the `m5` rsync staging error.

### 2. Full 11-Suite Parity & Standalone `b2` Scaling (`benchmarks/parity_summary.json`)

Separately from `benchmarks/results.json`, [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json) records the standalone `b2` (`threads_available: 16`) verification run from `python3 benchmarks/compare_parity.py` (`all_pass: true`, `tolerance_target: 1e-8`):

| Suite ($N=100$ real FDIC Call Reports) | vs Python/HiGHS Max Abs Diff | vs StataNow 19.5 SE Max Abs Diff | Status |
|---|---:|---:|---|
| CCR Input (`score`) | `3.00e-15` | `3.33e-16` | PASS |
| CCR Output (`score`) | `2.17e-13` | `8.88e-16` | PASS |
| BCC Input (`score`, 0 RTS mismatches) | `2.37e-12` | `2.78e-15` | PASS |
| BCC Output (`score`, 0 RTS mismatches) | `6.57e-14` | `1.55e-15` | PASS |
| Banker (1996) RTS Test ($F$, $p$-values) | `3.27e-12` | `6.66e-16` | PASS |
| Malmquist Output (EC/TC/TFP/PEC/SEC) | `2.17e-13` | `8.77e-15` | PASS |
| Malmquist Input (EC/TC/TFP/PEC/SEC) | `3.02e-12` | `6.99e-15` | PASS |
| Simar–Wilson (1998) VRS Input Bootstrap | `4.68e-12` | — (indep. RNG) | PASS |
| Truncated Normal MLE (`log_likelihood` / `AIC` / `BIC`) | `1.56e-10` | `1.27e-12` | PASS |
| Simar–Wilson (2007) Algorithm #1 | `1.15e-11` | — (indep. RNG) | PASS |
| Simar–Wilson (2007) Algorithm #2 | `1.50e-10` | — (indep. RNG) | PASS |

In the same `b2` run (`benchmarks/parity_summary.json`):
- **Real FDIC `2024-12-31` cross-section ($N = 183$)**: CCR input `max_abs_diff_score = 2.442e-14`, BCC input `max_abs_diff_score = 4.226e-13`, `0` RTS mismatches (`pass: true`).
- **`b2` single-thread vs. 16-thread scaling on `scale.csv`**: Deterministic + Malmquist `171.693 ms` (`1T`) $\to$ `36.294 ms` (`16T`) vs Python `45,701.334 ms` (`266.2x` 1T / `1,259.2x` 16T); full PhD run (`B=1,000, L1=100, L2=1,000`) `1,705.121 ms` (`16T`).

### 3. Local CI Gate (`scripts/verify.sh`)

```bash
cargo fmt --all && bash scripts/verify.sh
```

`scripts/verify.sh` enforces five local checks: (1) zero `.github/workflows/` files, (2) zero external crates in `bankdea-core` and only `bankdea-core` in `bankdea-cli`, plus zero `.unwrap()` / `.expect()` calls in `crates/bankdea-core/src/*.rs`, (3) `cargo fmt --all -- --check`, (4) `cargo clippy --workspace --all-targets -- -D warnings`, and (5) `cargo test --workspace --release`.

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most vs. least**: Per-LP FFI and interpreter dispatch dominate Python/HiGHS (`550x–1,684x` on `m4`), whereas compiled Mata inside `StataNow 19.50 SE` narrows the deterministic margin to `42.5x–102.7x` (`232.6x` per SW98 replication) on `mm4`. On `SW07` Algorithm #2, Rust's advantage comes from combining fast Stage-1 bootstrap LPs with QR-orthonormalized damped Newton–Raphson on Stage-2 MLEs.
- **Single-core vs. multi-core scaling**: On `scale.csv` (`B=1,000, L1=100, L2=1,000`), multi-core scaling from `1T` to `NT` in `benchmarks/results.json` is **`11.28x`** on `rust_ms5` (`18` threads), **`6.30x`** on `rust_m4` (`10` threads), and **`4.86x`** on `rust_mm4` (`10` threads). Sub-linear scaling reflects sequential Stage-1/Stage-2 aggregation barriers, Amdahl overhead on small `N=1,000` deterministic stages, and P/E-core heterogeneity on Apple Silicon (`10T` hosts).
- **Incomplete slots in `benchmarks/results.json`**: In the `2026-12-29T18:30:09Z` fleet snapshot, `r_m5` and `rust_m5` failed during `rsync` staging (`r_rc: -1`), and `rust_b2`, `rust_parity`, and `python_b2` timed out (`primary_rc: 124`). R `4.6.2` (`r_m5`) is therefore omitted rather than filled from stale runs.
- **Basis-dimension sweet spot**: The revised simplex kernel uses dense $p \times p$ LU factorization with partial pivoting for $p \le 32$, ideal for production/banking DEA ($m + s \lesssim 30$, any $N$). For high-dimensional general LPs ($p \gg 100$) with sparse constraint matrices, a dedicated sparse simplex/IPM solver (e.g., HiGHS) is more suitable.
- **Semi-positive data & mixed-period Malmquist**: When inputs or outputs contain zeros, a mixed-period CRS LP can be genuinely infeasible (a bank producing an output in $t+1$ absent in $t$). `bankdea-core` flags those DMUs with `is_feasible = false` and `None` components rather than injecting synthetic tolerances.
- **Alternate Stage-2 optima**: At degenerate frontier vertices, radial efficiency scores are unique (`1e-12`–`1e-15` parity across solvers), whereas individual peer weights $\lambda_j^*$ and slack allocations across dimensions can admit alternate optima; parity checks therefore compare radial scores and normalized total slacks rather than arbitrary vertex bases.

---

## Repository Layout

```text
bankdea-rs/
├── Cargo.toml                  # Workspace config (opt-level=3, lto="fat", codegen-units=1)
├── crates/
│   ├── bankdea-core/           # Pure base Rust library (ZERO external dependencies)
│   │   ├── src/                # linalg, rng, simplex, dea, malmquist, bootstrap, trunc_reg, data, io, error
│   │   └── tests/              # comprehensive.rs + integration_tests.rs
│   └── bankdea-cli/            # Zero-dependency CLI binary (`bankdea`)
│       ├── src/main.rs         # estimate, parity, bench, demo, dea, malmquist, bootstrap, truncreg, info
│       └── tests/cli_tests.rs  # End-to-end CLI tests
├── benchmarks/
│   ├── generate_data.py        # Deterministic FDIC parity (N=100) & calibrated scale (N=1,000) builder
│   ├── compare_parity.py       # Cross-engine parity + b2 scaling harness
│   ├── bench_python.py         # SciPy/HiGHS reference benchmark
│   ├── bench_r.R               # R 4.6.2 reference benchmark
│   ├── bench_stata.do          # StataNow 19.5 SE Mata reference benchmark
│   ├── results.json            # Live fleet benchmark output (2026-12-29T18:30:09Z)
│   └── parity_summary.json     # Standalone b2 11-suite Rust vs Python/Stata parity & 1T/16T scaling
├── docs/
│   ├── MATH_SPEC.md            # Complete mathematical derivations & references
│   ├── DATA_PROVENANCE.md      # FDIC/FFIEC Call Report schema & slice verification
│   ├── PHD_GUIDE.md            # PhD econometrics guide, Monte Carlo & migration tables
│   └── EMPIRICAL_RESULTS.md    # Real FDIC Call Reports + SOD HHI empirical replication
├── examples/
│   ├── phd_replication.rs      # Monte Carlo size/power + worked FDIC replication
│   └── real_data_analysis.py   # End-to-end real FDIC/SOD empirical runner via `bankdea` CLI
├── wrappers/
│   ├── python/bankdea_py.py    # Zero-extra-crate Python + NumPy wrapper & doctests
│   ├── r/bankdea.R             # Zero-extra-crate R + data.table::fwrite wrapper
│   └── stata/bankdea.ado       # Zero-SSC Stata .ado + Mata JSON wrapper (`e()` / `r()`)
├── scripts/verify.sh           # 5-gate local CI verification script
└── LICENSE                     # MIT
```

## License

MIT — see [`LICENSE`](LICENSE).
