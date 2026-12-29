# Data Provenance

## Primary Empirical Dataset: US Commercial Bank Call Reports (FDIC / FFIEC)

- **Agency Source**: Federal Financial Institutions Examination Council (FFIEC) Central Data Repository (CDR) / Federal Deposit Insurance Corporation (FDIC) Quarterly Call Reports (FFIEC 031 / 041 / 051), extracted from the fleet empirical parquet store (`b1/finobservatory/data/parquet/call_reports.parquet`).
- **Local Staging File**: `$REAL_DATA_DIR/fdic_call_reports_real.csv` (`/tmp/rust-econ-fleet/real_data/fdic_call_reports_real.csv`, 2,369,602 bytes; excluded from git commits to satisfy the `< 2 MB` repository rule).
- **Verified Record Counts** (inspected 2026-12-28):
  - Total bank-quarter rows: `20,000` (header + 20,000 data rows).
  - Unique financial institutions (`idrssd`): `500` across `48` US states.
  - Quarterly reporting dates (`report_date`): `80` quarters spanning `2006-06-30` through `2026-03-31`.
- **Schema** (17 columns; monetary balance-sheet and income-statement items reported in thousands of USD, ratios in percent):
  - Identifiers: `idrssd`, `report_date`, `fdic_cert`, `bank_name`, `state`
  - Balance Sheet: `total_assets`, `total_deposits`, `total_equity`, `total_loans_net`, `nonaccrual_loans`, `loans_90plus_past_due`, `tier1_capital`
  - Regulatory Capital Ratios: `total_rbc_ratio_pct`, `tier1_leverage_ratio_pct`
  - Income Statement: `net_income`, `interest_income`, `interest_expense`

### Intermediation Approach DEA Mapping (Sealey & Lindley 1977; Berger & Humphrey 1997)

Following the standard banking intermediation approach in empirical efficiency literature, commercial banks collect loanable funds and equity capital (incurring funding costs) to originate loans and other earning assets generating interest revenue:

- **3 Inputs ($m = 3$)**:
  1. `total_deposits` — Total customer deposits (thousands USD)
  2. `total_equity` — Total bank equity capital (thousands USD)
  3. `interest_expense` — Total interest expense on deposits and borrowings (thousands USD)
- **3 Outputs ($s = 3$)**:
  1. `total_loans_net` — Net loans and leases (thousands USD)
  2. `other_earning_assets` — Derived strictly from Call Report columns as `total_assets - total_loans_net` (securities, cash/due from banks, fed funds sold, trading & other non-loan assets; thousands USD)
  3. `interest_income` — Total interest income (thousands USD)
- **Environmental Covariates ($Z$) for Simar-Wilson (2007) Second-Stage Truncated Regression**:
  - `log_total_assets` $= \ln(\text{total\_assets})$ (bank size)
  - `tier1_leverage_ratio_pct` (Tier 1 capital-to-assets leverage ratio, %)
  - `loans_to_assets` $= \text{total\_loans\_net} / \text{total\_assets}$ (lending specialization)

### Verified Empirical Slices

Filtering strictly to observations with all 3 inputs and 3 outputs strictly positive (`> 0`) and finite covariates yields:
- **Single-period cross-section (2024-12-31)**: `183` banks (of `209` reporting on `2024-12-31`).
- **Single-period cross-section (2012-03-31, peak count)**: `336` banks (of `349` reporting).
- **Balanced 2-period Malmquist panel (2024-12-31 → 2025-12-31)**: `173` banks present in both Q4 quarters with strictly positive 3 inputs × 3 outputs (of `198` common `idrssd` banks).
- **Balanced 2-period Malmquist panel (2023-12-31 → 2024-12-31)**: `180` banks (of `200` common `idrssd` banks).

## Deterministic Parity & Scale Benchmark Datasets

Alongside real FDIC Call Report validation, parity verification (`1e-8` tolerance against independent R/Python reference implementations) and scalability benchmarking use deterministic datasets generated reproducibly from fixed seeds (never committed above 500 KB):
1. **Parity Dataset ($N = 100$, $m = 3$, $s = 3$, $T = 2$)**: Calibrated to US commercial bank Call Report marginal scales and correlations for exact numerical parity verification of CCR/BCC scores, slacks, peers, RTS, Malmquist EC/TC/TFP, and Simar-Wilson (1998/2007) estimators.
2. **Scale Benchmark Dataset ($N = 1,000$, $m = 3$, $s = 3$, $T = 2$, $B = 1,000$ bootstrap replications)**: Calibrated to US commercial bank Call Report distributions to measure multi-core scaling and throughput across `std::thread::scope`.
