# bankdea-rs

**Data Envelopment Analysis (CCR/BCC), Färe–Grosskopf–Norris–Zhang (1994) Malmquist TFP, and Simar–Wilson (1998, 2007) Double Bootstrap in Pure Base Rust**

`bankdea-rs` is a zero-dependency, single-precision-free (`f64`), thread-parallel Rust workspace (`bankdea-core` + `bankdea-cli`) for nonparametric frontier efficiency estimation and valid semi-parametric inference in banking and production economics.

Every solver component—the column-major two-phase revised simplex LP engine, Ruiz $\ell_\infty$ matrix equilibration, LU/Cholesky/QR linear algebra, Cody's Chebyshev `erfc`, Laplace continued-fraction Mills ratio, Robert (1995) truncated normal sampler, `Xoshiro256++` PRNG, CSV/JSON serialization, CLI parser, and `std::thread::scope` parallel scheduler—is implemented strictly in the Rust standard library.

| Guarantee | Enforcement |
|---|---|
| Zero external dependencies | `crates/bankdea-core/Cargo.toml` has an empty `[dependencies]` table; `bankdea-cli` depends only on `bankdea-core` |
| Zero `unsafe` | `#![forbid(unsafe_code)]` in both crates |
| Zero panics in library code | `scripts/verify.sh` rejects any `.unwrap()` / `.expect()` in `crates/bankdea-core/src/*.rs`; all fallible calls return `Result<T, BankdeaError>` |
| Thread-count-invariant determinism | Per-replication RNG streams seeded via `SplitMix64(seed ^ b.wrapping_mul(0x9E3779B97F4A7C15))` produce bit-for-bit identical output across thread counts and architectures |
| Local-only CI | Zero `.github/workflows/` files; all verification runs locally via `bash scripts/verify.sh` |

---

## Why This Exists

Empirical banking efficiency papers routinely combine three computationally expensive pieces:

1. **Exact two-stage DEA**: Solving $2N$ linear programs (radial envelopment + max-slack Stage 2) per specification without non-Archimedean $\varepsilon$ perturbations that break `1e-8` parity in IEEE-754 arithmetic.
2. **Malmquist panel productivity**: Solving $NT + 2N(T-1)$ CRS LPs (plus $NT$ within-period VRS LPs for three-way decomposition) across balanced bank panels.
3. **Simar–Wilson bootstrap inference**: Re-solving $B = 1{,}000$ full $N$-DMU DEA frontiers (1,000,000 LPs for $N = 1{,}000$) for SW98 bias correction, plus $L_1 = 100$ frontier bootstraps and $L_2 = 1{,}000$ truncated-normal MLEs for SW07 Algorithm #2.

In Python (`scipy.optimize.linprog` / HiGHS) and pure base R, the Python/R dispatch overhead per tiny $7 \times 1{,}007$ bank LP dominates runtime: at $N = 1{,}000$, a single SW98 replication takes ~2.0 s in Python and ~1.5 s in R on Apple Silicon. In `bankdea-rs`, the entire $N = 1{,}000$, $m = 3$, $s = 3$, $T = 2$ pipeline—CCR, BCC with FGL returns-to-scale classification, Banker (1996) RTS tests, Malmquist TFP with VRS decomposition, SW98 ($B = 1{,}000$), and SW07 Algorithm #2 ($L_1 = 100, L_2 = 1{,}000$)—finishes in **2.01 s** on an 18-thread Apple Silicon host (`rust_ms5`) and **4.46 s** on a 10-thread Apple M4 (`rust_m4`).

---

## Live Measured Benchmarks

All primary numbers below come verbatim from [`benchmarks/results.json`](benchmarks/results.json) (`measured_at_utc: "2026-12-29T10:12:35Z"`, `primary_host: "b2"`). No figure is invented or extrapolated.

- **Scale benchmark dataset (`benchmarks/data/scale.csv`)**: $N = 1{,}000$ commercial banks, $m = 3$ inputs (`total_deposits`, `total_equity`, `interest_expense`), $s = 3$ outputs (`total_loans_net`, `other_earning_assets`, `interest_income`), $T = 2$ periods, calibrated deterministically (seed `42`) to empirical log-level and log-growth moments of the balanced 173-bank FDIC/FFIEC Call Report panel (`2024-12-31` $\to$ `2025-12-31`). See [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).
- **Parity dataset (`benchmarks/data/parity.csv`)**: $N = 100$ real US commercial banks extracted verbatim from FDIC/FFIEC Call Reports (`2024-12-31` $\to$ `2025-12-31`).
- **Engines & honest status**: Seven live engine slots completed with exit code `0` across four hosts (`m4`, `m5`, `mm4`, `ms5`). On `primary_host: "b2"`, `diagnostics.primary_rc` returned `124` (timeout during the fleet harness run), leaving `engines.rust_b2`, `engines.rust_parity`, and `engines.python_b2` as `null` in `benchmarks/results.json`. Separate standalone `b2` parity and scaling measurements from `benchmarks/compare_parity.py` are reported in the next section and clearly labeled as sourced from [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json).

### Same-Host Head-to-Head on `scale.csv` ($N = 1{,}000, m = 3, s = 3, T = 2$)

In every pair below, Rust executes the **full** publication-grade bootstrap ($B = 1{,}000$ SW98; $L_1 = 100, L_2 = 1{,}000$ SW07 Algorithm #2). Python, R, and Stata execute the exact same deterministic stages ($N = 1{,}000$) plus a measured reduced bootstrap ($B = 5$ SW98; $L_1 = 5, L_2 = 100$ SW07) so their runs complete within wall-clock limits. SW98 speedups compare **measured per-replication ms** (`total_ms / reps`); SW07 speedups report the raw total ratio with the unequal workload noted explicitly.

| Host / Comparison | Stage | Rust (median ms, 10T) | Reference (median ms, 1T) | Speedup |
|---|---|---:|---:|---:|
| **`m4`** (`rust_m4` vs `python_m4`: `scipy.optimize.linprog` HiGHS + `minimize` `trust-ncg`/BFGS, peak RSS `136.0 MB`) | CCR (input) | `13.097` | `3,047.668` | **232.7x** |
| | BCC + FGL RTS | `29.153` | `6,624.756` | **227.2x** |
| | Banker (1996) RTS test | `12.436` | `3,141.709` | **252.6x** |
| | Malmquist TFP + VRS decomp | `39.096` | `9,586.715` | **245.2x** |
| | Det + Malmquist (sum of medians vs median total) | `93.782` | `22,401.878` | **238.9x** |
| | SW98 bootstrap (`B=1,000` vs `B=5`) | `3,936.377` (`3.936` / rep) | `10,152.020` (`2,030.404` / rep) | **515.8x** / rep |
| | SW07 Alg. #2 (`L1=100, L2=1,000` vs `L1=5, L2=100`) | `433.795` | `10,184.428` | **23.5x** raw (20x $L_1$, 10x $L_2$) |
| **`m5`** (`rust_m5` vs `r_m5`: R `4.6.2 (2026-10-29)`, pure base R revised simplex + QR damped Newton) | CCR (input) | `13.707` | `2,745.000` | **200.3x** |
| | BCC + FGL RTS | `37.667` | `5,835.000` | **154.9x** |
| | Banker (1996) RTS test | `13.011` | `2,584.000` | **198.6x** |
| | Malmquist TFP + VRS decomp | `45.236` | `7,079.000` | **156.5x** |
| | Det + Malmquist (sum of medians vs median total) | `109.621` | `18,243.000` | **166.4x** |
| | SW98 bootstrap (`B=1,000` vs `B=5`) | `4,927.079` (`4.927` / rep) | `7,672.000` (`1,534.400` / rep) | **311.4x** / rep |
| | SW07 Alg. #2 (`L1=100, L2=1,000` vs `L1=5, L2=100`) | `581.907` | `8,282.000` | **14.2x** raw (20x $L_1$, 10x $L_2$) |
| **`mm4`** (`rust_mm4` vs `stata_mm4`: `StataNow 19.5 SE`, Mata revised simplex + `truncreg` / Mata QR Newton) | CCR (input) | `21.341` | `589.000` | **27.6x** |
| | BCC + FGL RTS | `49.474` | `1,168.000` | **23.6x** |
| | Banker (1996) RTS test | `23.733` | `488.000` | **20.6x** |
| | Malmquist TFP + VRS decomp | `116.493` | `2,010.000` | **17.3x** |
| | Det + Malmquist (sum of medians vs median total) | `211.041` | `4,324.000` | **20.5x** |
| | SW98 bootstrap (`B=1,000` vs `B=5`) | `6,208.523` (`6.209` / rep) | `1,611.000` (`322.200` / rep) | **51.9x** / rep |
| | SW07 Alg. #2 (`L1=100, L2=1,000` vs `L1=5, L2=100`) | `622.875` | `2,954.000` | **4.7x** raw (20x $L_1$, 10x $L_2$) |

Reference engine `parity.csv` ($N = 100$ real FDIC, full parity suite) wall times in `benchmarks/results.json`: `stata_mm4` `3,029 ms`, `r_m5` `12,076 ms`, `python_m4` `13,332.259 ms`.

### Cross-Host Rust Summary & Bit-Exactness (`benchmarks/results.json`)

Every Rust host runs `bankdea bench` on `scale.csv` (`cold` + `3` warm runs, `B=1,000`, `L1=100`, `L2=1,000`):

| Engine | Threads | CSV Load (ms) | Cold Total (ms) | Warm Median (ms) | Warm Min–Max (ms) | Det+Malm Sum (ms) | SW98 (`B=1,000`) (ms) | SW07 Alg. #2 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rust_ms5` | `18` | `2.055` | `1,844.270` | `2,009.388` | `1,935.771–2,160.046` | `53.986` | `1,785.856` (`1.786`/rep) | `180.149` |
| `rust_m4` | `10` | `2.369` | `4,271.639` | `4,462.976` | `4,359.472–4,634.551` | `93.782` | `3,936.377` (`3.936`/rep) | `433.795` |
| `rust_m5` | `10` | `5.138` | `3,879.433` | `5,620.121` | `4,973.390–7,278.761` | `109.621` | `4,927.079` (`4.927`/rep) | `581.907` |
| `rust_mm4` | `10` | `11.280` | `5,843.624` | `7,105.666` | `6,018.972–7,500.066` | `211.041` | `6,208.523` (`6.209`/rep) | `622.875` |

All four Rust runs (`rust_m4`, `rust_m5`, `rust_mm4`, `rust_ms5`) across `10` and `18` threads produce **`max_abs_diff = 0.0` (exact bit-for-bit equality)** on every reported deterministic and bootstrap estimate on `scale.csv`:
- `ccr_mean_score = 0.7850384741295667` (`58` strongly efficient banks)
- `bcc_mean_score = 0.8095743590698923` (`114` strongly efficient banks)
- `malmquist_geom_mean_tfp = 1.0462728941682726` (`ec = 0.962537515702253`, `tc = 1.0869944049972198`)
- `sw98_bandwidth = 0.04389395099041428`, `sw98_mean_bias_corrected_score = 0.7393163779320765`, `sw98_mean_bias = 0.07025798113781566`
- `sw07_stage2_log_likelihood = 331.93547051344524`

### Standalone `b2` Single-Thread vs. Multi-Core Scaling (`benchmarks/parity_summary.json`)

Separately from `results.json`, `benchmarks/compare_parity.py` ran directly on `b2` (AMD Ryzen 7 6800H, 16 logical threads) to isolate single-thread algorithmic advantage from multi-core scaling on `scale.csv`:

| Workload on `b2` ($N=1{,}000, m=3, s=3, T=2$) | Python (1T, ms) | Stata (1T, ms) | Rust (1T, ms) | Rust (16T, ms) | Rust 1T $\to$ 16T | Speedup vs Python (1T / 16T) | Speedup vs Stata (1T / 16T) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Det + Malmquist median | `41,313.08` | `3,856.00` | `787.73` | `113.04` | **6.97x** | **52.4x** / **365.5x** | **4.9x** / **34.1x** |
| SW98 bootstrap (`B=5` matching) | `18,019.73` | `1,602.00` | `241.84` | `54.40` | **4.45x** | **74.5x** / **331.2x** | **6.6x** / **29.4x** |
| SW07 Alg. #2 (`L1=5, L2=100` matching) | `17,829.74` | `3,015.00` | `280.80` | `56.46` | **4.97x** | **63.5x** / **315.8x** | **10.7x** / **53.4x** |
| Full Rust PhD run (`B=1,000, L1=100, L2=1,000`) | — | — | — | `5,431.22` | — | — | — |

On `b2`, full Rust stage medians (`B=1,000, L1=100, L2=1,000`) were CCR `15.83 ms`, BCC `35.46 ms`, Banker RTS `15.42 ms`, Malmquist `47.90 ms`, SW98 `4,785.22 ms`, SW07 `517.67 ms`.

---

## Mathematical Formulation & Implemented Estimators

Full derivations, edge cases, and proofs are in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 1. Production Technology & Conventions

For $N$ DMUs transforming $X = [x_1, \dots, x_N] \in \mathbb{R}_+^{m \times N}$ into $Y = [y_1, \dots, y_N] \in \mathbb{R}_+^{s \times N}$:

$$\hat{T}_{\text{RTS}} = \left\{ (x, y) \in \mathbb{R}_+^m \times \mathbb{R}_+^s \;\middle|\; X\lambda \le x,\; Y\lambda \ge y,\; \lambda \in \Lambda_{\text{RTS}} \right\},$$

with $\Lambda_{\text{CRS}} = \mathbb{R}_+^N$, $\Lambda_{\text{VRS}} = \{\lambda \ge 0 : \mathbf{1}^\top \lambda = 1\}$, $\Lambda_{\text{NIRS}} = \{\lambda \ge 0 : \mathbf{1}^\top \lambda \le 1\}$, and $\Lambda_{\text{NDRS}} = \{\lambda \ge 0 : \mathbf{1}^\top \lambda \ge 1\}$.

| Quantity | Input-Oriented | Output-Oriented | Efficient Boundary |
|---|---|---|---|
| Farrell efficiency (`score`) | $\hat{\theta}_i = \min\{\theta : (\theta x_i, y_i) \in \hat{T}\} \in (0, 1]$ | $\hat{\phi}_i = \max\{\phi : (x_i, \phi y_i) \in \hat{T}\} \ge 1$ | $1$ |
| Shephard distance | $\hat{D}_I = \hat{\theta}_i^{-1} \ge 1$ | $\hat{D}_O = \hat{\phi}_i^{-1} \in (0, 1]$ | $1$ |
| SW07 inefficiency $\hat{\delta}_i$ | $\hat{\delta}_i = \hat{\theta}_i^{-1} \ge 1$ | $\hat{\delta}_i = \hat{\phi}_i \ge 1$ | $1$ |

### 2. Lexicographic Two-Stage CCR/BCC DEA, Slacks, Peers & RTS

Rather than a finite non-Archimedean $\varepsilon$ (which introduces $O(\varepsilon \|s\|_1)$ radial error), `bankdea-core` solves the exact two-stage formulation:

- **Stage 1 (Radial LP)**: Input $\min_{\theta,\lambda,s^-,s^+} \theta$ s.t. $X\lambda - \theta x_i + s^- = 0,\; Y\lambda - s^+ = y_i,\; \lambda \in \Lambda_{\text{RTS}}$; Output $\max_{\phi,\lambda,s^-,s^+} \phi$ s.t. $X\lambda + s^- = x_i,\; Y\lambda - \phi y_i - s^+ = 0,\; \lambda \in \Lambda_{\text{RTS}}$.
- **Stage 2 (Max-Slack LP)**: Fix $\theta = \hat{\theta}_i$ (or $\phi = \hat{\phi}_i$) and maximize $\mathbf{1}_m^\top s^- + \mathbf{1}_s^\top s^+$. Strong (Pareto–Koopmans) efficiency requires radial score $= 1$ and column-max-normalized total slack $\le \tau_{\text{slack}}$.
- **Scale Efficiency & RTS**: $\text{SE}_i = \hat{\theta}_i^{\text{CRS}} / \hat{\theta}_i^{\text{VRS}}$ (input) or $\hat{\phi}_i^{\text{VRS}} / \hat{\phi}_i^{\text{CRS}}$ (output). Local RTS (`CRS`, `IRS`, `DRS`) uses the Färe–Grosskopf–Lovell (1985) NIRS method, avoiding non-unique dual intercepts at extreme vertices (Banker & Thrall 1992). Also includes Banker (1996) exponential/half-normal $F$-tests, Simar & Wilson (2002) bootstrap RTS tests, and group permutation tests.

### 3. Two-Phase Revised Simplex LP Solver (Pure Base Rust)

For banking DEA ($N = 1{,}000, m = 3, s = 3$), the constraint matrix is $p \times q \approx 7 \times 1{,}007$ while the basis matrix $B$ is only $7 \times 7$:

- **Ruiz (2001) $\ell_\infty$ equilibration** before solving handles bank balance sheets spanning five orders of magnitude (`$10^4`–`$10^9` thousand USD).
- **Direct $p \times p$ LU with partial pivoting** for $p \le 32$ eliminates eta-file drift; product-form eta-file updates with periodic refactorization handle larger $p$.
- **Harris (1973) two-pass ratio test** prevents small-pivot instability; **Bland's (1977) rule** engages after stalling degenerate pivots to guarantee finite termination.
- Post-solve primal feasibility, dual feasibility, and strong duality gap are verified on the **unscaled** original LP.

### 4. Färe–Grosskopf–Norris–Zhang (1994) Malmquist TFP

For balanced panel snapshots $(X^t, Y^t)$ and $(X^{t+1}, Y^{t+1})$, using CRS benchmark distances $D_{O,C}^\tau(x^s, y^s) = [\hat{\phi}_{C}^{\tau,s}]^{-1}$ (index $> 1$ indicates progress):

$$M_i^{t,t+1} = \underbrace{\frac{D_{O,C}^{t+1}(x_i^{t+1}, y_i^{t+1})}{D_{O,C}^t(x_i^t, y_i^t)}}_{\text{EC}_i^{t,t+1}} \times \underbrace{\left[\frac{D_{O,C}^t(x_i^{t+1}, y_i^{t+1})}{D_{O,C}^{t+1}(x_i^{t+1}, y_i^{t+1})} \cdot \frac{D_{O,C}^t(x_i^t, y_i^t)}{D_{O,C}^{t+1}(x_i^t, y_i^t)}\right]^{1/2}}_{\text{TC}_i^{t,t+1}}.$$

With `decompose_vrs = true`, within-period VRS solves further factor $\text{EC}_i = \text{PEC}_i \times \text{SEC}_i$ so $M_i = \text{PEC}_i \times \text{SEC}_i \times \text{TC}_i$. Panel geometric means are accumulated in log-space with Kahan compensated summation.

### 5. Simar & Wilson (1998) Smoothed Homogeneous Bootstrap

Boundary-consistent smoothed resampling across $b = 1, \dots, B$:

1. Resample $\beta_1^*, \dots, \beta_N^*$ uniformly from $\{\hat{s}_1, \dots, \hat{s}_N\}$ with smoothing noise $h\varepsilon_j^*$, $\varepsilon_j^* \sim \mathcal{N}(0, 1)$, reflected across $1$.
2. Apply variance-preserving rescaling $s_{j,b}^* = \bar{\beta}^* + (\tilde{s}_{j,b}^* - \bar{\beta}^*)/\sqrt{1 + h^2/\hat{\sigma}_{\text{pop}}^2}$.
3. Build pseudo-technology ($x_{j,b}^* = (\hat{\theta}_j / \theta_{j,b}^*) x_j$ input-oriented; $y_{j,b}^* = (\hat{\phi}_j / \phi_{j,b}^*) y_j$ output-oriented) and re-solve DEA for all $N$ original DMUs.
4. Report $\widehat{\operatorname{bias}}_i = \bar{\hat{s}}_i^* - \hat{s}_i$, bias-corrected score $\hat{\hat{s}}_i = 2\hat{s}_i - \bar{\hat{s}}_i^*$, Welford bootstrap variance, MSE superiority flag ($\hat{\sigma}_i^{*2} < \frac{1}{3}\widehat{\operatorname{bias}}_i^2$), and reflected percentile CIs $[2\hat{s}_i - Q_{1-\alpha/2}^*, \; 2\hat{s}_i - Q_{\alpha/2}^*]$ (Hyndman–Fan Type 7).

Bandwidth rules: `Silverman`, `SilvermanReflected` (default), `NormalReference`, `SheatherJones`, and `Fixed(h)`.

### 6. Simar & Wilson (2007) Second-Stage Truncated Regression (Algorithms #1 & #2)

Under separability, $\delta_i = z_i^\top \beta + \varepsilon_i$ with $\varepsilon_i \sim \mathcal{N}(0, \sigma_\varepsilon^2)$ left-truncated at $1 - z_i^\top \beta$:

$$\ell(\beta, \sigma) = \sum_{i=1}^M \left[ -\tfrac{1}{2}\ln(2\pi) - \ln\sigma - \tfrac{1}{2}\left(\frac{\delta_i - z_i^\top\beta}{\sigma}\right)^2 - \ln\Phi\!\left(\frac{z_i^\top\beta - 1}{\sigma}\right) \right].$$

Solved via thin Householder QR orthonormalization ($Z = QR$, eliminating $\kappa(Z)^2$ ill-conditioning), damped Newton–Raphson on $(\gamma = R\beta,\; \eta = \ln\sigma)$ with exact analytical gradient and Hessian, Armijo backtracking, Laplace continued-fraction Mills ratio for extreme negative tails ($a < -5$), and Robert (1995) exponential accept–reject sampling for left-truncated normal draws ($t > 0$). Supports both single bootstrap (Algorithm #1), double bootstrap over all $N$ DMUs (Algorithm #2), HC1 sandwich SEs, and cluster-robust inference.

### Primary References

- Banker, R. D., Charnes, A., & Cooper, W. W. (1984). "Some Models for Estimating Technical and Scale Inefficiencies in Data Envelopment Analysis." *Management Science*, 30(9), 1078–1092.
- Banker, R. D., & Thrall, R. M. (1992). "Estimation of Returns to Scale Using Data Envelopment Analysis." *European Journal of Operational Research*, 62(1), 74–84.
- Bland, R. G. (1977). "New Finite Pivoting Rules for the Simplex Method." *Mathematics of Operations Research*, 2(2), 103–107.
- Charnes, A., Cooper, W. W., & Rhodes, E. (1978). "Measuring the Efficiency of Decision Making Units." *European Journal of Operational Research*, 2(6), 429–444.
- Färe, R., Grosskopf, S., & Lovell, C. A. K. (1985). *The Measurement of Efficiency of Production*. Kluwer-Nijhoff.
- Färe, R., Grosskopf, S., Norris, M., & Zhang, Z. (1994). "Productivity Growth, Technical Progress, and Efficiency Change in Industrialized Countries." *American Economic Review*, 84(1), 66–83.
- Harris, P. M. J. (1973). "Pivot Selection Methods of the Devex LP Code." *Mathematical Programming*, 5(1), 1–28.
- Robert, C. P. (1995). "Simulation of Truncated Normal Variables." *Statistics and Computing*, 5(2), 121–125.
- Ruiz, D. (2001). "A Scaling Algorithm to Equilibrate Both Rows and Columns Norms in Matrices." RAL-TR-2001-034.
- Simar, L., & Wilson, P. W. (1998). "Sensitivity Analysis of Efficiency Scores: How to Bootstrap in Nonparametric Frontier Models." *Management Science*, 44(1), 49–61.
- Simar, L., & Wilson, P. W. (2007). "Estimation and Inference in Two-Stage, Semi-Parametric Models of Production Processes." *Journal of Econometrics*, 136(1), 31–64.

---

## Quick Start

### Build from Source (Zero External Crates)

Requires only a standard Rust toolchain (`rustc` / `cargo`, edition `2021`). No network download is needed because `[dependencies]` is empty.

```bash
cargo build --release
```

### CLI Commands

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

# Component commands & capability metadata
./target/release/bankdea dea       --input benchmarks/data/parity.csv --rts vrs --scale-rts
./target/release/bankdea malmquist --input benchmarks/data/parity.csv --orientation output
./target/release/bankdea bootstrap --input benchmarks/data/parity.csv --reps 1000 --bandwidth ref
./target/release/bankdea truncreg  --input benchmarks/data/parity.csv --algorithm 2 --l1 100 --l2 1000
./target/release/bankdea info
```

Raw FDIC/FFIEC Call Report CSVs containing `total_assets`, `total_deposits`, `total_equity`, `total_loans_net`, `interest_income`, and `interest_expense` are auto-detected and mapped to the intermediation-approach 3-input / 3-output / 3-covariate schema (`other_earning_assets = total_assets - total_loans_net`, `log_total_assets`, `tier1_leverage_ratio_pct`, `loans_to_assets`). For arbitrary tabular CSVs, pass `--inputs`, `--outputs`, `--covariates`, `--id-col`, and `--period-col` explicitly.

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

    // Row-major: N * m inputs, N * s outputs
    let x_t0 = vec![100., 10., 120., 14., 80., 9., 150., 18., 110., 11.];
    let y_t0 = vec![75., 20., 82., 22., 60., 18., 110., 28., 72., 19.];
    let x_t1 = vec![102., 10., 118., 13., 81., 9., 148., 18., 108., 11.];
    let y_t1 = vec![78., 22., 88., 24., 62., 19., 116., 31., 76., 21.];

    let ds0 = DeaDataset::new(ids.clone(), in_names.clone(), out_names.clone(), x_t0, y_t0)?;
    let ds1 = DeaDataset::new(ids, in_names, out_names, x_t1, y_t1)?;

    // 1. BCC (VRS) input-oriented DEA with exact Stage 2 slacks and FGL RTS classification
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
    println!("Malmquist TFP = {:.6} (EC={:.6}, TC={:.6})",
        malm.overall_geom_mean_tfp, malm.overall_geom_mean_ec, malm.overall_geom_mean_tc);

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
    println!("SW98 mean bias-corrected = {:.6} (h={:.6})",
        sw98.mean_bias_corrected_score, sw98.bandwidth_used);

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

---

## Python, R & Stata Wrappers (Zero Extra Crates)

Thin, zero-extra-crate wrappers let Economics and Finance researchers invoke the compiled `bankdea` Rust binary directly from Python, R, or Stata with automatic temporary CSV/JSON marshaling and full IEEE-754 double precision. Build once with `cargo build --release` (all wrappers resolve `BANKDEA_BIN`, `CARGO_TARGET_DIR`, `target/release/bankdea`, and `PATH` automatically).

### Python (`wrappers/python/bankdea_py.py`)

Requires only Python stdlib + `numpy` (accepts NumPy arrays, Python lists, or pandas DataFrames; returns typed dataclasses with `np.ndarray` fields).

```python
import numpy as np
from wrappers.python.bankdea_py import dea, malmquist, bootstrap, truncreg, estimate

res  = dea(X, Y, rts="vrs", orientation="input", scale_rts=True)       # res.scores, res.input_slacks, res.scale_efficiency
malm = malmquist(X_panel, Y_panel, orientation="output")               # supports 3D (T, N, m) or stacked 2D + dmu_ids/periods
boot = bootstrap(X, Y, rts="vrs", reps=1000, seed=20260101)            # boot.bias_corrected_scores
reg  = truncreg(X, Y, Z, algorithm=2, l1=100, l2=1000, seed=20260101)  # reg.beta, reg.ci_lower, reg.ci_upper, reg.p_values
est  = estimate("benchmarks/data/parity.csv", reps=1000, l1=100, l2=1000)
```

```bash
python3 wrappers/python/bankdea_py.py --doctest -v   # run built-in doctests
python3 wrappers/python/bankdea_py.py                # run end-to-end example
```

### R (`wrappers/r/bankdea.R`)

Uses `data.table::fwrite` for fast exact-precision CSV export (with a base-R exact-precision fallback) and returns tidy S3 `list` / `data.frame` objects (parses JSON via `jsonlite` if installed, otherwise uses a built-in pure base-R RFC-8259 parser).

```r
source("wrappers/r/bankdea.R")

res  <- bankdea_dea(df0, inputs = c("total_deposits", "total_equity", "interest_expense"),
                    outputs = c("total_loans_net", "other_earning_assets", "interest_income"),
                    id_col = "dmu_id", rts = "vrs", scale_rts = TRUE)  # res$scores, res$peers
malm <- bankdea_malmquist(panel_df, inputs = in_cols, outputs = out_cols,
                          id_col = "dmu_id", period_col = "period")    # malm$transitions
boot <- bankdea_bootstrap(df0, inputs = in_cols, outputs = out_cols, reps = 1000L)
reg  <- bankdea_truncreg(df0, inputs = in_cols, outputs = out_cols,
                         covariates = cov_cols, algorithm = 2L, l1 = 100L, l2 = 1000L)
est  <- bankdea_estimate("benchmarks/data/parity.csv", reps = 1000L, l1 = 100L, l2 = 1000L)
```

### Stata (`wrappers/stata/bankdea.ado`)

Self-contained `.ado` command (zero external SSC packages) that exports the active `if`/`in` sample to a temporary double-precision CSV, invokes `bankdea` via `shell`, parses JSON in built-in Mata, optionally writes per-DMU variables via `generate()`, and stores results in both `e()` and `r()` scalars (plus `e(b)`, `e(V)`, `e(table)`, and `e(transitions)`).

```stata
adopath ++ "wrappers/stata"
set type double
import delimited using "benchmarks/data/parity.csv", clear

* Two-stage VRS DEA + FGL RTS classification, writing eff_bcc / eff_bcc_se / eff_bcc_rts
bankdea if period == "2024-12-31", ///
    inputs(total_deposits total_equity interest_expense) ///
    outputs(total_loans_net other_earning_assets interest_income) ///
    id(dmu_id) model(dea) rts(vrs) scalerts generate(eff_bcc)
display e(mean_score) r(mean_score) e(mean_scale_eff)

* Malmquist TFP panel & Simar-Wilson (2007) Algorithm #2 truncated regression
bankdea, inputs(total_deposits total_equity interest_expense) ///
    outputs(total_loans_net other_earning_assets interest_income) ///
    id(dmu_id) period(period) model(malmquist) orientation(output)

bankdea if period == "2024-12-31", ///
    inputs(total_deposits total_equity interest_expense) ///
    outputs(total_loans_net other_earning_assets interest_income) ///
    covariates(log_total_assets tier1_leverage_ratio_pct loans_to_assets) ///
    id(dmu_id) model(truncreg) algorithm(2) l1(100) l2(1000) seed(20260101)
matrix list e(table)
```

---

## Numerical Parity & Local Verification

Target tolerance: **`1e-8`** on efficiency scores, Malmquist EC/TC/TFP/PEC/SEC, truncated-normal MLE parameters, and deterministic-RNG bootstrap bias-corrected scores.

### Cross-Engine Parity Inside `benchmarks/results.json`

1. **`scale.csv` ($N = 1{,}000$) deterministic & bandwidth estimates**:
   - `rust_m4` vs `python_m4` (HiGHS): `ccr_mean_score` diff `1.33e-15`, `bcc_mean_score` `1.33e-15`, Malmquist TFP/EC/TC `0.0`, SW98 bandwidth `1.39e-17`.
   - `rust_m5` vs `r_m5` (R 4.6.2): `ccr_mean_score` diff `1.11e-16`, `bcc_mean_score` `1.11e-16`, Malmquist TFP/EC/TC `0.0`, SW98 bandwidth `3.47e-17`.
   - `rust_mm4` vs `stata_mm4` (StataNow 19.5 SE): `ccr_mean_score` diff `1.11e-16`, `bcc_mean_score` `1.11e-16`, Malmquist TFP/EC/TC `0.0`, SW98 bandwidth `2.78e-17`.
2. **`parity.csv` ($N = 100$ real FDIC) per-DMU agreement across reference engines**:
   - R (`r_m5`) vs Stata (`stata_mm4`): $\le$ `4.22e-15` on all CCR/BCC scores, $\le$ `1.18e-14` on all Malmquist components, `2.22e-15` on Banker RTS test, `2.84e-14` on truncated-normal MLE log-likelihood (`1.33e-14` on $\hat{\beta}$).
   - Python (`python_m4`) vs R/Stata: $\le$ `3.34e-12` on CCR/BCC scores, $\le$ `4.25e-12` on Malmquist components, `4.02e-12` on Banker RTS test, `9.71e-11` on MLE log-likelihood (`3.04e-12` on $\hat{\beta}$).

### Full 11-Suite Rust vs. Python/HiGHS Parity (`benchmarks/parity_summary.json`, `b2`)

Run via `python3 benchmarks/compare_parity.py` with shared deterministic RNG streams (`all_pass: true` at `1e-8` target):

| Suite ($N=100$ real FDIC Call Reports) | Max Abs Diff | Status |
|---|---:|---|
| CCR Input (`score`) | `3.00e-15` | PASS |
| CCR Output (`score`) | `2.17e-13` | PASS |
| BCC Input (`score`, 0 RTS mismatches) | `2.37e-12` | PASS |
| BCC Output (`score`, 0 RTS mismatches) | `6.55e-14` | PASS |
| Banker (1996) RTS Test ($F$, $p$-values) | `3.27e-12` | PASS |
| Malmquist Output (EC/TC/TFP/PEC/SEC) | `2.17e-13` | PASS |
| Malmquist Input (EC/TC/TFP/PEC/SEC) | `3.02e-12` | PASS |
| Simar–Wilson (1998) VRS Input Bootstrap | `4.69e-12` | PASS |
| Truncated Normal MLE (`beta`: `2.55e-12`, `sigma`: `1.78e-13`, `ll`: `7.78e-11`, AIC/BIC: `1.56e-10`) | `1.56e-10` | PASS |
| Simar–Wilson (2007) Algorithm #1 | `1.14e-11` | PASS |
| Simar–Wilson (2007) Algorithm #2 (`bc_delta`: `8.61e-11`, `stage2_ll`: `1.75e-09`, coefs/CIs: `1.50e-10`) | `1.50e-10` | PASS |

Additional real-data validation on the full `2024-12-31` cross-section ($N = 183$ FDIC banks): CCR input `max_abs_diff_score = 2.44e-14`, BCC input `max_abs_diff_score = 4.22e-13`, `0` RTS mismatches.

### Run Local Verification

```bash
# 5-gate local CI (no .github/workflows, zero ext deps, zero unwrap/expect, fmt, clippy -D warnings, release tests)
bash scripts/verify.sh

# Regenerate datasets (requires REAL_DATA_DIR containing fdic_call_reports_real.csv) and run parity suite
python3 benchmarks/generate_data.py
python3 benchmarks/compare_parity.py
```

`bash scripts/verify.sh` executes `55` tests (`6` CLI integration tests, `13` comprehensive core tests, `36` analytical/finite-difference/invariance/Monte Carlo/empirical tests).

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most vs. least**: Per-LP dispatch overhead dominates Python/HiGHS (`227x–516x` on `m4`) and base R (`155x–311x` on `m5`), so Rust delivers its largest gains on repeated small-basis LPs (`SW98` and deterministic DEA/Malmquist sweeps). Against compiled Mata inside `StataNow 19.5 SE`, the advantage narrows to `17x–28x` on deterministic stages and `51.9x` per SW98 replication.
- **Multi-core scaling & thermal variance**: On `b2` (16 logical threads), scaling from 1 to 16 threads yields `6.97x` on deterministic+Malmquist and `4.45x–4.97x` on the short $B=5$ / $L_1=5$ bootstrap runs due to thread-spawn and barrier overhead on tiny tasks. On fanless Apple M5 (`rust_m5`), sustained multi-core runs show thermal variance (`warm_runs_ms` spanning `4,973.390–7,278.761 ms`).
- **Problem-dimension sweet spot**: The revised simplex kernel uses dense $p \times p$ LU factorization ($p \le 32$), which is optimal for typical DEA models ($m + s \lesssim 30$, any $N$). For very high-dimensional constraint systems ($p \gg 100$) or general sparse LPs, a dedicated sparse solver (e.g., HiGHS) is more appropriate.
- **Semi-positive data & mixed-period Malmquist**: When inputs or outputs contain zeros, a mixed-period CRS LP can be genuinely infeasible (a DMU producing an output in $t+1$ absent in $t$). `bankdea-core` flags those DMUs as `is_feasible = false` with `None` components rather than substituting synthetic epsilon values.
- **Alternate Stage-2 optima**: At degenerate frontier vertices, radial scores are unique (`1e-12`–`1e-15` parity) while individual peer weights $\lambda_j^*$ and max-slack splits can admit alternate optima; parity checks therefore evaluate normalized total slack and radial scores rather than arbitrary basis vertex identities.
- **Zero-dependency I/O**: The built-in CSV/JSON helpers cover RFC-4180 quoting and strict numeric parsing for DEA workflows; they are intentionally minimal and do not aim to replace streaming columnar formats (Parquet/Arrow) for multi-gigabyte ETL pipelines.
- **Primary-host timeout in `benchmarks/results.json`**: In the multi-host fleet run recorded in `benchmarks/results.json`, `b2` timed out (`primary_rc: 124`), so `rust_b2`, `rust_parity`, and `python_b2` are `null`. Standalone `b2` parity and scaling numbers are kept separately in [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json).

---

## Repository Layout

```text
bankdea-rs/
├── Cargo.toml                  # Workspace config (opt-level=3, lto="fat", codegen-units=1)
├── crates/
│   ├── bankdea-core/           # Pure base Rust library (ZERO external dependencies)
│   │   ├── src/                # linalg, rng, simplex, dea, malmquist, bootstrap, trunc_reg, data, io, error
│   │   └── tests/              # comprehensive.rs (13 tests) + integration_tests.rs (36 tests)
│   └── bankdea-cli/            # Zero-dependency CLI binary (`bankdea`)
│       ├── src/main.rs         # estimate, parity, bench, demo, dea, malmquist, bootstrap, truncreg, info
│       └── tests/cli_tests.rs  # End-to-end CLI tests (6 tests)
├── benchmarks/
│   ├── generate_data.py        # Deterministic FDIC parity (N=100) & calibrated scale (N=1,000) builder
│   ├── compare_parity.py       # Cross-engine parity + b2 scaling harness
│   ├── bench_python.py         # SciPy/HiGHS reference benchmark
│   ├── bench_r.R               # R 4.6.2 reference benchmark
│   ├── bench_stata.do          # StataNow 19.5 SE Mata reference benchmark
│   ├── results.json            # Live fleet benchmark output across m4, m5, mm4, ms5
│   └── parity_summary.json     # Full 11-suite Rust vs Python/HiGHS parity & b2 1T/16T scaling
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
