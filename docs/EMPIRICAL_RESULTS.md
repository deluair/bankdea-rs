# Real Empirical Public-Data Replication & Provenance (`bankdea-rs`)

This report documents a full, reproducible empirical banking-efficiency and productivity study executed directly by the compiled zero-dependency Rust binary (`bankdea`) on real US federal banking regulatory filings. Every number in this document is generated verbatim by [`examples/real_data_analysis.py`](../examples/real_data_analysis.py) with deterministic seed `20260101` (`B = 1,000` SW98 replications; `L1 = 100`, `L2 = 1,000` SW07 replications).

```bash
cargo build --release
python3 examples/real_data_analysis.py
```

---

## 1. Agency Provenance & Sample-Selection Waterfall

### 1.1 Primary Federal Datasets

| Dataset | Issuing Federal Agency | Regulatory Instrument | Vintage / Coverage | Local Staging File | Verified Size & Rows |
|---|---|---|---|---|---|
| **US Commercial Bank Call Reports** | FFIEC Central Data Repository (CDR) / FDIC | Consolidated Reports of Condition and Income (FFIEC 031 / 041 / 051) | `2006-06-30` to `2026-03-31` (`80` quarters) | `$REAL_DATA_DIR/fdic_call_reports_real.csv` (from `b1/finobservatory/data/parquet/call_reports.parquet`) | `2,369,602` bytes; `20,000` bank-quarter rows; `500` unique banks (`idrssd`) across `48` US states |
| **FDIC Deposit Market Concentration** | Federal Deposit Insurance Corporation (FDIC) | Summary of Deposits (SOD) Annual Branch Survey (`geo_level = state`) | `2019` to `2025` (`7` annual vintages) | `$REAL_DATA_DIR/fdic_sod_hhi_real.csv` | `1,176,400` bytes; `20,000` total rows (`411` state-year, `19,589` county-year); `59` states/territories (`100%` match to Call Report banks) |

> **Income-Flow Alignment Note (FFIEC Schedule RI):** Quarterly Call Report income-statement items (`interest_income`, `interest_expense`) are reported on a **calendar year-to-date (YTD)** cumulative basis (`Q1 = 3m`, `Q2 = 6m`, `Q3 = 9m`, `Q4 = 12m`). All cross-sectional DEA and multi-year Malmquist panels below use strictly **Q4 year-end filings (`12-31`)** so stock balance-sheet inputs/outputs align cleanly with full 12-month annual interest flows. The `2026-03-31` Q1 filing in the raw archive is intentionally excluded from annual comparisons.

### 1.2 Intermediation Technology Mapping (Sealey & Lindley 1977; Berger & Humphrey 1997)

- **Inputs ($m = 3$, thousands USD):** `total_deposits`, `total_equity`, `interest_expense`.
- **Outputs ($s = 3$, thousands USD):** `total_loans_net`, `other_earning_assets` (exact Call Report identity `total_assets - total_loans_net`), `interest_income`.
- **Second-Stage Environmental Covariates ($Z$):** `log_total_assets` ($\ln(\text{total\_assets})$), `tier1_leverage_ratio_pct` (regulatory Tier 1 leverage ratio, %), `loans_to_assets` ($\text{total\_loans\_net} / \text{total\_assets}$), and in the extended FDIC SOD merge, `state_hhi_k` (state-level deposit Herfindahl-Hirschman Index divided by 1,000, so a `+1.0` unit equals `+1,000` DOJ/FTC HHI points).

### 1.3 Exact Sample-Selection Waterfall

| Empirical Slice | Raw Filings | Dropped (Missing Core I/O) | Dropped (Non-Positive I/O) | Dropped (Missing Tier 1) | Final Clean Sample ($N$) | SOD State HHI Match |
|---|---:|---:|---:|---:|---:|---:|
| **2024Q4 Cross-Section (`2024-12-31`)** | `209` | `0` | `26` | `0` | **`183`** (`41` states) | `183/183` (`100%`) |
| **2025Q4 Cross-Section (`2025-12-31`)** | `202` | `0` | `22` | `0` | **`180`** (`39` states) | `180/180` (`100%`) |
| **Balanced 2-Year Panel (`2024Q4 -> 2025Q4`)** | — | — | — | — | **`173`** banks (`2` periods) | — |
| **Balanced 7-Year Macro Panel (`2019Q4 -> 2025Q4`)** | — | — | — | — | **`132`** banks (`7` periods, `6` transitions) | — |

### 1.4 Real Empirical Descriptive Statistics (`2024-12-31`, $N = 183$ US Commercial Banks)

| Variable | Role | Units | Mean | Std. Dev. | P10 | Median | P90 | Min | Max |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `total_deposits` | Input $x_1$ | $M | `1,381.8` | `3,489.5` | `113.0` | `370.5` | `2,246.5` | `7.9` | `28,172.2` |
| `total_equity` | Input $x_2$ | $M | `162.0` | `369.7` | `18.8` | `50.5` | `339.4` | `4.9` | `3,233.4` |
| `interest_expense` | Input $x_3$ | $M (annual) | `39.96` | `109.80` | `2.22` | `10.80` | `67.45` | `0.01` | `972.79` |
| `total_loans_net` | Output $y_1$ | $M | `1,050.9` | `2,560.5` | `85.5` | `332.1` | `2,038.9` | `9.6` | `24,074.8` |
| `other_earning_assets` | Output $y_2$ | $M | `570.4` | `2,016.7` | `38.3` | `115.6` | `797.3` | `7.8` | `22,289.0` |
| `interest_income` | Output $y_3$ | $M (annual) | `90.70` | `225.68` | `6.73` | `25.68` | `143.23` | `0.42` | `1,924.69` |
| `total_assets` | Scale | $M | `1,621.3` | `4,061.9` | `130.4` | `461.1` | `2,471.3` | `46.6` | `35,206.6` |
| `log_total_assets` | Covariate $z_1$ | $\ln(\$\text{k})$ | `13.227` | `1.281` | `11.778` | `13.041` | `14.720` | `10.749` | `17.377` |
| `tier1_leverage_ratio_pct` | Covariate $z_2$ | % | `13.49` | `11.14` | `8.67` | `10.91` | `17.51` | `5.60` | `117.66` |
| `loans_to_assets` | Covariate $z_3$ | Ratio | `0.696` | `0.163` | `0.439` | `0.742` | `0.848` | `0.056` | `0.907` |
| `state_hhi_k` | Covariate $z_4$ | HHI / 1,000 | `1.064` | `0.561` | `0.705` | `0.970` | `1.501` | `0.228` | `4.717` |

---

## 2. End-to-End Native Rust CLI Execution (`bankdea estimate`)

Running the compiled pure-Rust binary (`bankdea-cli v0.1.0`, `16` hardware threads, zero external crates) directly on the raw `20,000`-row `$REAL_DATA_DIR/fdic_call_reports_real.csv` file triggers automatic `fdic_call_reports` schema recognition and executes CCR, BCC + FGL RTS, Banker (1993) RTS $F$-tests, Malmquist TFP, SW98 (`B = 1,000`), and SW07 Algorithm #2 (`L1 = 100, L2 = 1,000`) in **147.3 ms** (plus `47.1 ms` CSV parse).

| Metric (Input-Oriented Intermediation DEA) | 2024Q4 (`2024-12-31`, $N = 183$) | 2025Q4 (`2025-12-31`, $N = 180$) | YoY Change |
|---|---:|---:|---:|
| CCR (CRS) Mean Efficiency $\bar{\theta}_{\text{CRS}}$ | `0.9102` | `0.9067` | `-0.0036` |
| CCR (CRS) Geometric Mean | `0.9086` | `0.9053` | `-0.0033` |
| CCR Strongly Efficient Banks | `27/183` (`14.8%`) | `20/180` (`11.1%`) | `-7` |
| BCC (VRS) Mean Efficiency $\bar{\theta}_{\text{VRS}}$ | `0.9412` | `0.9401` | `-0.0011` |
| BCC (VRS) Geometric Mean | `0.9395` | `0.9386` | `-0.0009` |
| BCC Weak / Strong Efficient Banks | `53` / `53` (`29.0%`) | `48` / `48` (`26.7%`) | `-5` |
| Mean Scale Efficiency ($\text{SE} = \theta_{\text{CRS}} / \theta_{\text{VRS}}$) | `0.9679` | `0.9652` | `-0.0026` |
| FGL Local RTS Counts (CRS / IRS / DRS) | `27` / `45` / `111` | `20` / `35` / `125` | `-7` / `-10` / `+14` |
| Banker (1993) Exponential $F$-test ($H_0$: CRS) | `F = 1.5447` (`p = 1.733e-05`) | `F = 1.5829` (`p = 7.290e-06`) | Reject CRS ($p < 0.001$) |
| Banker (1993) Half-Normal $F$-test ($H_0$: CRS) | `F = 1.6914` (`p = 2.079e-04`) | `F = 1.8198` (`p = 3.424e-05`) | Reject CRS ($p < 0.001$) |
| SW98 Bias-Corrected BCC Mean (`B = 1,000`) | `0.9066` | `0.9051` | `-0.0015` |
| SW98 Mean Finite-Sample Bias | `0.0346` | `0.0349` | `+0.0004` |
| Pure-Rust Pipeline Elapsed Time (ms) | `147.3 ms` (incl. Malmquist) | `146.7 ms` (cross-section only) | Sub-second full bootstrap |

**Stage Timings (`2024-12-31` full pipeline, `16` threads):** CSV load `47.1 ms` · CCR `10.1 ms` · BCC+RTS `1.8 ms` · Banker RTS `1.1 ms` · Malmquist `3.1 ms` · SW98 (`B=1,000`) `107.4 ms` · SW07 Alg #2 (`L1=100, L2=1,000`) `23.8 ms`.

---

## 3. Cross-Sectional Frontier Structure: Size Tiers, Slacks, Peers & Bandwidth Sensitivity

### 3.1 Efficiency & Returns-to-Scale by US Bank Regulatory Asset Tier

| Period | Asset Size Tier | $N$ | Median Assets ($M) | CCR Mean | BCC Mean | SW98 BC Mean | Scale Eff. (SE) | BCC Strong Eff. | CRS / IRS / DRS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2024Q4 | Community (< $1B) | `135` | `325.1` | `0.9136` | `0.9306` | `0.8988` | `0.9820` | `28` (`20.7%`) | `21` / `45` / `69` |
| 2024Q4 | Midsize / Regional ($1B-$10B) | `41` | `1,833.1` | `0.9024` | `0.9661` | `0.9269` | `0.9342` | `18` (`43.9%`) | `5` / `0` / `36` |
| 2024Q4 | Large (>= $10B) | `7` | `17,204.0` | `0.8920` | `1.0000` | `0.9388` | `0.8920` | `7` (`100.0%`) | `1` / `0` / `6` |
| 2025Q4 | Community (< $1B) | `131` | `343.8` | `0.9081` | `0.9304` | `0.8983` | `0.9765` | `25` (`19.1%`) | `14` / `35` / `82` |
| 2025Q4 | Midsize / Regional ($1B-$10B) | `43` | `1,790.7` | `0.9005` | `0.9613` | `0.9220` | `0.9373` | `17` (`39.5%`) | `5` / `0` / `38` |
| 2025Q4 | Large (>= $10B) | `6` | `19,198.1` | `0.9202` | `1.0000` | `0.9330` | `0.9202` | `6` (`100.0%`) | `1` / `0` / `5` |

**Key structural finding:** Across both Q4 vintages, **Decreasing Returns to Scale (DRS)** predominates among midsize/regional (`$1B–$10B`) and large (`>= $10B`) banks, while **Increasing Returns to Scale (IRS)** occurs **exclusively (`100%`)** in smaller community banks (`< $1B`)—`45/45` IRS banks in 2024Q4 and `35/35` in 2025Q4—reflecting fixed regulatory compliance and branch/IT overhead at smaller scales versus rising funding costs at larger balance sheets. All large (`>= $10B`) banks sit on the upper VRS hull (`BCC = 1.0000` in 2024Q4, `1.0000` in 2025Q4), while SW98 bias correction pulls them down to `0.9388` (2024Q4) and `0.9330` (2025Q4), exposing finite-sample boundary optimism.

### 3.2 Top 10 BCC Frontier Peer Benchmark Banks (`2024-12-31`, $N = 183$)

Peers are ranked by the number of *other* banks (`Ext. Peers`) whose Stage-2 BCC projection assigns a strictly positive intensity weight ($\lambda_j > 10^{-7}$).

| Rank | Bank Name | State | RSSD ID | Total Assets ($M) | Tier 1 Lev. (%) | Loans / Assets | Ext. Peers | $\sum \lambda$ | Local RTS |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | MERCHANTS COMMERCIAL BANK | `VI` | `3487433` | `466.7` | `10.88` | `0.395` | `74` | `13.96` | `Constant` |
| 2 | GATEWAY FIRST BANK | `OK` | `3851427` | `1,894.7` | `13.30` | `0.654` | `65` | `6.56` | `Constant` |
| 3 | HYPERION BANK | `PA` | `3517590` | `463.3` | `10.12` | `0.840` | `47` | `16.38` | `Constant` |
| 4 | BEACON COMMUNITY BANK | `SC` | `5136959` | `781.7` | `7.96` | `0.878` | `42` | `10.27` | `Constant` |
| 5 | SQUARE FINANCIAL SERVICES, INC. | `UT` | `5582846` | `931.1` | `64.75` | `0.394` | `39` | `1.82` | `Constant` |
| 6 | GUADALUPE BANK | `TX` | `3635551` | `234.0` | `9.08` | `0.790` | `38` | `12.78` | `Constant` |
| 7 | CALPRIVATE BANK | `CA` | `3545258` | `2,424.2` | `10.39` | `0.849` | `37` | `6.34` | `Decreasing` |
| 8 | WEST VALLEY NATIONAL BANK | `AZ` | `3480069` | `68.6` | `13.88` | `0.828` | `35` | `16.71` | `Constant` |
| 9 | NEW HAVEN BANK | `CT` | `3843392` | `199.7` | `8.31` | `0.840` | `32` | `9.17` | `Constant` |
| 10 | GOLDWATER BANK, NATIONAL ASSOCIATION | `AZ` | `3592047` | `444.5` | `12.07` | `0.805` | `31` | `7.03` | `Constant` |

### 3.3 Stage-2 Non-Radial Slack Decomposition (`2024-12-31`, BCC Input-Oriented)

Of `183` banks, **`69`** (`37.7%`) exhibit strictly positive Stage-2 non-radial slacks (`total_slack > 1e-6`), underscoring why exact lexicographic Stage-2 LP optimization matters beyond radial scores alone:

| Channel | Variable | Aggregate Sample Total ($M) | Radial Saving ($M / %) | Stage-2 Slack ($M / %) | Banks with Slack > 0 |
|---|---|---:|---:|---:|---:|
| Input excess | `total_deposits` | `252,867.7` | `5,307.5` (`2.10%`) | `0.0` (`0.00%`) | `0/183` |
| Input excess | `total_equity` | `29,641.5` | `684.0` (`2.31%`) | `100.4` (`0.34%`) | `2/183` |
| Input excess | `interest_expense` | `7,312.6` | `168.2` (`2.30%`) | `51.8` (`0.71%`) | `13/183` |
| Output shortfall | `total_loans_net` | `192,311.5` | — | `2.4` (`0.00%`) | `1/183` |
| Output shortfall | `other_earning_assets` | `104,384.1` | — | `843.6` (`0.81%`) | `25/183` |
| Output shortfall | `interest_income` | `16,597.6` | — | `171.3` (`1.03%`) | `48/183` |

### 3.4 Simar-Wilson (1998) Bandwidth Sensitivity (`2024-12-31`, VRS Input, `B = 1,000`)

| Bandwidth Rule | $h$ Used | Original BCC Mean | Bias-Corrected Mean | Mean Bias | Rust Runtime (ms) |
|---|---:|---:|---:|---:|---:|
| `SilvermanReflected (default)` | `0.019876` | `0.94119` | `0.90664` | `+0.03456` | `146.3` |
| `SheatherJones (plug-in)` | `0.003294` | `0.94119` | `0.91473` | `+0.02646` | `119.8` |
| `Silverman (bw.nrd0)` | `0.017968` | `0.94119` | `0.90755` | `+0.03365` | `123.8` |
| `Fixed(0.015)` | `0.015000` | `0.94119` | `0.90898` | `+0.03221` | `111.6` |

---

## 4. Multi-Year Macro-Cycle Malmquist TFP (`2019Q4 -> 2025Q4`, $N = 132$ Balanced Panel)

Tracking the exact same **`132` US commercial banks** across seven consecutive year-end Q4 Call Reports (`2019-12-31` through `2025-12-31`, `6` annual transitions, `14.2 ms` in Rust, **`0` infeasible LPs** across all `792` bank-year transitions) reveals how US banking productivity reacted to the COVID-19 liquidity wave, the 2022–2023 Federal Reserve tightening shock, and post-2024 normalization. Output-oriented CRS Malmquist indices satisfy $\text{TFP} = \text{EC} \times \text{TC}$ and $\text{EC} = \text{PEC} \times \text{SEC}$ (`> 1.0` indicates improvement).

| Transition | Feasible | TFP ($M$) | Eff. Change (EC) | Tech. Change (TC) | Pure Eff. (PEC) | Scale Eff. (SEC) | Cumulative TFP (2019=1) | Macro / Rate Regime Context |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `2019Q4 -> 2020Q4` | `132/132` | **`1.0305`** | `0.8349` | `1.2344` | `0.8691` | `0.9606` | `1.0305` | COVID-19 shock, PPP lending, ZIRP deposit surge |
| `2020Q4 -> 2021Q4` | `132/132` | **`1.1301`** | `1.0958` | `1.0313` | `1.0831` | `1.0117` | `1.1647` | Ultra-low rate peak & excess liquidity |
| `2021Q4 -> 2022Q4` | `132/132` | **`0.9997`** | `1.0846` | `0.9217` | `1.0515` | `1.0315` | `1.1643` | Fed tightening onset (+425 bps) |
| `2022Q4 -> 2023Q4` | `132/132` | **`0.8045`** | `1.0118` | `0.7952` | `1.0142` | `0.9976` | `0.9367` | Peak tightening & 2023 regional bank deposit repricing |
| `2023Q4 -> 2024Q4` | `132/132` | **`0.9542`** | `0.9845` | `0.9693` | `0.9985` | `0.9859` | `0.8939` | Higher-for-longer rates & initial easing |
| `2024Q4 -> 2025Q4` | `132/132` | **`0.9956`** | `1.0031` | `0.9925` | `1.0055` | `0.9976` | `0.8899` | Rate normalization & net-interest-margin repricing |
| **6-Year Geometric Mean (Annualized)** | `132` | **`0.9807`** | `0.9986` | `0.9822` | `1.0013` | `0.9972` | `0.8899` | Max identity residual `2.22e-16` |
| *Wider 2-Year Panel (`2024Q4 -> 2025Q4`)* | `173/173` | **`0.9913`** | `0.9959` | `0.9954` | `0.9999` | `0.9960` | — | Direct check on all 173 surviving 2024–2025 banks |

**Economic interpretation of the rate-cycle TFP path:** Notice the sharp asymmetry between **frontier shift (`TC`)** and **catch-up (`EC`)** across monetary regimes. During the 2020–2021 ZIRP/PPP wave, plunging deposit interest expenses pushed the intermediation frontier outward (`TC > 1.0`). When the Federal Reserve hiked policy rates in 2022–2023 and deposit funding costs repriced sharply upward during the 2023 regional banking stress, the intermediation frontier contracted (`TC < 1.0`), driving negative Malmquist TFP growth before stabilizing toward `~0.99` in 2024–2025. Crucially, the exact multiplicative identities `TFP = EC * TC` and `EC = PEC * SEC` hold to `2.22e-16` across every period.

---

## 5. Second-Stage Efficiency Determinants: Simar & Wilson (2007) + FDIC SOD HHI

The dependent variable is VRS Farrell inefficiency $\hat{\delta}_i \ge 1$ ($\hat{\delta}_i = 1 / \hat{\theta}_i^{\text{VRS}}$ under input orientation; $\hat{\delta}_i = \hat{\phi}_i^{\text{VRS}}$ under output orientation). **Sign convention:** a **negative coefficient ($\beta_j < 0$)** means higher $z_{ij}$ reduces inefficiency (i.e., **increases technical efficiency**). Table reports truncated-normal MLE point estimates with Simar-Wilson (2007) bootstrap standard errors and centered 95% confidence intervals (`L1 = 100`, `L2 = 1,000`, seed `20260101`). Significance: `***` $p < 0.01$, `**` $p < 0.05$, `*` $p < 0.10$.

| Parameter | (1) 2024Q4 Base Alg. #1 (Input) | (2) 2024Q4 Base Alg. #2 (Input) | (3) 2024Q4 + SOD HHI Alg. #2 (Input) | (4) 2025Q4 + SOD HHI Alg. #2 (Input) | (5) 2024Q4 + SOD HHI Alg. #2 (Output) |
|---|---|---|---|---|---|
| Intercept | `+1.6448***` (`0.1735`; [+1.2780, +1.9593]) | `+1.6882***` (`0.0884`; [+1.5152, +1.8569]) | `+1.6836***` (`0.0892`; [+1.5140, +1.8473]) | `+1.5167***` (`0.0644`; [+1.3886, +1.6337]) | `+1.7240***` (`0.0901`; [+1.5364, +1.8865]) |
| `log_total_assets` (Bank Size) | `-0.0322***` (`0.0116`; [-0.0517, -0.0073]) | `-0.0362***` (`0.0060`; [-0.0470, -0.0242]) | `-0.0362***` (`0.0060`; [-0.0469, -0.0238]) | `-0.0280***` (`0.0043`; [-0.0358, -0.0192]) | `-0.0390***` (`0.0061`; [-0.0499, -0.0250]) |
| `tier1_leverage_ratio_pct` (Capitalization) | `-0.0051*` (`0.0023`; [-0.0089, +0.0001]) | `-0.0043***` (`0.0010`; [-0.0060, -0.0020]) | `-0.0043***` (`0.0010`; [-0.0060, -0.0020]) | `+0.0002` (`0.0005`; [-0.0007, +0.0012]) | `-0.0043***` (`0.0010`; [-0.0058, -0.0020]) |
| `loans_to_assets` (Lending Share) | `-0.1317*` (`0.0723`; [-0.2767, +0.0016]) | `-0.0702**` (`0.0350`; [-0.1436, -0.0071]) | `-0.0690**` (`0.0352`; [-0.1453, -0.0059]) | `-0.0501*` (`0.0302`; [-0.1065, +0.0062]) | `-0.0782**` (`0.0357`; [-0.1522, -0.0076]) |
| `state_hhi_k` (FDIC SOD State HHI / 1,000) | — | — | `+0.0038` (`0.0105`; [-0.0150, +0.0260]) | `+0.0003` (`0.0085`; [-0.0157, +0.0178]) | `+0.0032` (`0.0099`; [-0.0168, +0.0226]) |
| $\hat{\sigma}_\varepsilon$ (Truncated Normal SD) | `0.0757***` (`0.0082`; [0.0601, 0.0918]) | `0.0672***` (`0.0048`; [0.0576, 0.0767]) | `0.0674***` (`0.0048`; [0.0578, 0.0774]) | `0.0567***` (`0.0036`; [0.0501, 0.0642]) | `0.0661***` (`0.0047`; [0.0573, 0.0756]) |
| Stage-1 Interior / Stage-2 Used ($N$) | `130` / `130` (of `183`) | `130` / `183` (of `183`) | `130` / `183` (of `183`) | `132` / `180` (of `180`) | `130` / `183` (of `183`) |
| Log-Likelihood | `199.003` | `272.298` | `272.106` | `281.351` | `276.686` |
| Valid $L_2$ Bootstrap Replications | `1000` | `1000` | `1000` | `1000` | `1000` |
| Pure-Rust Wall Time (ms) | `12.3 ms` | `29.8 ms` | `27.3 ms` | `25.5 ms` | `26.5 ms` |

### 5.1 Observed Empirical Takeaways

1. **Bank Size (`log_total_assets`)**: Consistently negative and statistically significant at 1% across all five specifications—2024Q4 input (`-0.0362`, $p = 0.0020$), 2025Q4 input (`-0.0280`, $p = 0.0020$), and 2024Q4 output orientation (`-0.0390`, $p = 0.0020$). Larger US commercial banks operate significantly closer to the VRS intermediation frontier.
2. **Regulatory Capitalization (`tier1_leverage_ratio_pct`)**: Strongly negative and significant at 1% in 2024Q4 across both input (`-0.0043`, $p = 0.0040$) and output (`-0.0043`, $p = 0.0020$) Algorithm #2 specifications (consistent with the Berger & DeYoung 1997 / Fiordelisi et al. 2011 capital-discipline channel), but attenuates to a statistical zero in 2025Q4 (`+0.0002`, $p = 0.7173$), showing that the leverage-efficiency relationship is vintage-sensitive in post-tightening balance sheets.
3. **Lending Specialization (`loans_to_assets`)**: Negative across all five specifications—significant at 5% in 2024Q4 input (`-0.0690`, $p = 0.0340$) and output (`-0.0782`, $p = 0.0320$), and at 10% in 2025Q4 (`-0.0501`, $p = 0.0919$)—indicating that banks deploying a greater share of assets into net loans rather than lower-yielding securities operate with lower intermediation inefficiency.
4. **State Deposit Market Concentration (`state_hhi_k`, FDIC SOD)**: Estimated at `+0.0038` ($p = 0.6693$) in 2024Q4 and `+0.0003` ($p = 0.9351$) in 2025Q4 (and `+0.0032`, $p = 0.7233$ under output orientation), with 95% CIs spanning zero throughout. Statewide deposit concentration shows no statistically significant direct association with bank-level intermediation inefficiency once bank size, Tier 1 leverage, and loan share are controlled—an honest empirical null result underscoring that local county/MSA deposit markets are finer than statewide aggregates.
5. **Algorithm #1 vs. Algorithm #2 Finite-Sample Discipline**: In 2024Q4, Algorithm #1 drops `53` boundary-efficient banks (`n_interior = 130`), whereas Algorithm #2's first-stage frontier bootstrap removes the boundary point mass, retains all `183/183` banks, and cuts bootstrap standard errors nearly in half (e.g., `log_total_assets` SE drops from `0.0116` to `0.0060`). *(Note: Stage-2 log-likelihoods across different Algorithm #2 covariate sets—such as (2) vs. (3)—are not strictly nested because Stage 1 generates covariate-dependent bias-corrected $\hat{\hat{\delta}}_i$ targets.)*

---

## 6. Reproducibility & Verification Checklist

- **Executed UTC Timestamp:** `2026-12-29T17:44:42Z`
- **Compiled Binary:** `bankdea-cli v0.1.0` (`available_parallelism = 16`)
- **Solver Tolerances:** simplex feasibility `1e-10`, optimality `1e-10` (full IEEE-754 `f64`, zero external crates, `#![forbid(unsafe_code)]`).
- **Repository Hygiene:** Raw datasets reside strictly in `$REAL_DATA_DIR` (outside git); `benchmarks/data/*.csv` remains gitignored; `examples/real_data_analysis.py` writes temporary slices strictly inside `tempfile.TemporaryDirectory()`.
