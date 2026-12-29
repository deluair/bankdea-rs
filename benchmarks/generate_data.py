#!/usr/bin/env python3
"""Deterministic benchmark dataset generator for bankdea-rs.

Generates two CSV datasets into benchmarks/data/ (fixed seed = 42):
  1. parity.csv — N=100 real US commercial banks (balanced 2024-12-31 -> 2025-12-31
     slice extracted verbatim from FDIC/FFIEC Call Reports in $REAL_DATA_DIR).
  2. scale.csv  — N=1,000 banks x 2 periods (2,000 rows), calibrated deterministically
     to the empirical log-level and log-growth joint moments of the full 173-bank
     balanced 2024-12-31 -> 2025-12-31 FDIC/FFIEC Call Report panel.

Output CSV schema matches crates/bankdea-cli auto-detected tabular DEA columns:
  dmu_id,period,total_deposits,total_equity,interest_expense,
  total_loans_net,other_earning_assets,interest_income,
  log_total_assets,tier1_leverage_ratio_pct,loans_to_assets
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
PERIOD_1 = "2024-12-31"
PERIOD_2 = "2025-12-31"
PARITY_N = 100
SCALE_N = 1000

INPUT_COLS = ["total_deposits", "total_equity", "interest_expense"]
OUTPUT_COLS = ["total_loans_net", "other_earning_assets", "interest_income"]
COV_COLS = ["log_total_assets", "tier1_leverage_ratio_pct", "loans_to_assets"]
DEA_COLS = INPUT_COLS + OUTPUT_COLS
CAL_COLS = DEA_COLS + ["tier1_leverage_ratio_pct"]
OUT_SCHEMA = ["dmu_id", "period"] + INPUT_COLS + OUTPUT_COLS + COV_COLS


def resolve_real_data_path() -> Path:
    real_dir = os.environ.get("REAL_DATA_DIR", "/tmp/rust-econ-fleet/real_data")
    path = Path(real_dir) / "fdic_call_reports_real.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Real FDIC Call Reports CSV not found at {path}. "
            "Set REAL_DATA_DIR to the directory containing fdic_call_reports_real.csv."
        )
    return path


def load_balanced_fdic_panel(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[int]]:
    df = pd.read_csv(csv_path)
    df["other_earning_assets"] = df["total_assets"] - df["total_loans_net"]
    df["log_total_assets"] = np.log(df["total_assets"].where(df["total_assets"] > 0.0))
    df["loans_to_assets"] = df["total_loans_net"] / df["total_assets"].where(df["total_assets"] > 0.0)

    required = ["idrssd", "report_date", "total_assets"] + DEA_COLS + COV_COLS
    valid = df.dropna(subset=required).copy()
    for col in ["total_assets"] + DEA_COLS + ["tier1_leverage_ratio_pct"]:
        valid = valid[np.isfinite(valid[col]) & (valid[col] > 0.0)]
    for col in ["log_total_assets", "loans_to_assets"]:
        valid = valid[np.isfinite(valid[col])]

    p1 = valid[valid["report_date"] == PERIOD_1].set_index("idrssd")
    p2 = valid[valid["report_date"] == PERIOD_2].set_index("idrssd")
    if not p1.index.is_unique or not p2.index.is_unique:
        raise ValueError("Duplicate idrssd found within a single FDIC reporting quarter.")

    common_ids = sorted(int(x) for x in (set(p1.index) & set(p2.index)))
    if len(common_ids) < PARITY_N:
        raise ValueError(
            f"Expected at least {PARITY_N} balanced FDIC banks for {PERIOD_1}->{PERIOD_2}, "
            f"found {len(common_ids)}."
        )
    return p1.loc[common_ids].copy(), p2.loc[common_ids].copy(), common_ids


def format_panel_rows(
    dmu_ids: list[str],
    period_label: str,
    deposits: np.ndarray,
    equity: np.ndarray,
    int_exp: np.ndarray,
    loans: np.ndarray,
    other_ea: np.ndarray,
    int_inc: np.ndarray,
    tier1_lev: np.ndarray,
    total_assets: np.ndarray | None = None,
) -> pd.DataFrame:
    if total_assets is None:
        total_assets = loans + other_ea
    log_assets = np.log(total_assets)
    loans_to_assets = loans / total_assets
    return pd.DataFrame(
        {
            "dmu_id": dmu_ids,
            "period": period_label,
            "total_deposits": deposits,
            "total_equity": equity,
            "interest_expense": int_exp,
            "total_loans_net": loans,
            "other_earning_assets": other_ea,
            "interest_income": int_inc,
            "log_total_assets": log_assets,
            "tier1_leverage_ratio_pct": tier1_lev,
            "loans_to_assets": loans_to_assets,
        }
    )[OUT_SCHEMA]


def build_parity_dataset(
    p1: pd.DataFrame, p2: pd.DataFrame, common_ids: list[int], rng: np.random.Generator
) -> pd.DataFrame:
    chosen = sorted(int(x) for x in rng.choice(common_ids, size=PARITY_N, replace=False))
    s1 = p1.loc[chosen]
    s2 = p2.loc[chosen]
    ids = [str(i) for i in chosen]

    df1 = format_panel_rows(
        ids,
        PERIOD_1,
        s1["total_deposits"].to_numpy(dtype=np.float64),
        s1["total_equity"].to_numpy(dtype=np.float64),
        s1["interest_expense"].to_numpy(dtype=np.float64),
        s1["total_loans_net"].to_numpy(dtype=np.float64),
        s1["other_earning_assets"].to_numpy(dtype=np.float64),
        s1["interest_income"].to_numpy(dtype=np.float64),
        s1["tier1_leverage_ratio_pct"].to_numpy(dtype=np.float64),
        total_assets=s1["total_assets"].to_numpy(dtype=np.float64),
    )
    df2 = format_panel_rows(
        ids,
        PERIOD_2,
        s2["total_deposits"].to_numpy(dtype=np.float64),
        s2["total_equity"].to_numpy(dtype=np.float64),
        s2["interest_expense"].to_numpy(dtype=np.float64),
        s2["total_loans_net"].to_numpy(dtype=np.float64),
        s2["other_earning_assets"].to_numpy(dtype=np.float64),
        s2["interest_income"].to_numpy(dtype=np.float64),
        s2["tier1_leverage_ratio_pct"].to_numpy(dtype=np.float64),
        total_assets=s2["total_assets"].to_numpy(dtype=np.float64),
    )
    return pd.concat([df1, df2], ignore_index=True)


def build_scale_dataset(
    p1: pd.DataFrame, p2: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    # Fit multivariate normal to empirical log-levels (period 1) and empirical YoY log-growth.
    log_p1 = np.log(p1[CAL_COLS].to_numpy(dtype=np.float64))
    log_p2 = np.log(p2[CAL_COLS].to_numpy(dtype=np.float64))
    log_diff = log_p2 - log_p1

    mu_1 = log_p1.mean(axis=0)
    cov_1 = np.cov(log_p1, rowvar=False, ddof=1)
    mu_g = log_diff.mean(axis=0)
    cov_g = np.cov(log_diff, rowvar=False, ddof=1)

    # Tiny diagonal jitter only if needed for strict PSD factorization.
    eps = 1e-12
    cov_1 = 0.5 * (cov_1 + cov_1.T) + eps * np.eye(cov_1.shape[0])
    cov_g = 0.5 * (cov_g + cov_g.T) + eps * np.eye(cov_g.shape[0])

    # Keep simulated leverage ratio within observed real banking bounds to avoid extreme tails.
    t1_lo = float(np.percentile(p1["tier1_leverage_ratio_pct"], 0.0))
    t1_hi = float(np.percentile(p1["tier1_leverage_ratio_pct"], 98.0))

    draw_log_1 = rng.multivariate_normal(mu_1, cov_1, size=SCALE_N)
    draw_log_g = rng.multivariate_normal(mu_g, cov_g, size=SCALE_N)

    # Clip extreme YoY log-growth to empirical [min, max] bounds per column for financial realism.
    g_lo = log_diff.min(axis=0)
    g_hi = log_diff.max(axis=0)
    draw_log_g = np.clip(draw_log_g, g_lo, g_hi)

    v1 = np.exp(draw_log_1)
    v2 = np.exp(draw_log_1 + draw_log_g)
    v1[:, 6] = np.clip(v1[:, 6], t1_lo, t1_hi)
    v2[:, 6] = np.clip(v2[:, 6], t1_lo, t1_hi)

    # Round monetary amounts to 2 decimals (thousands USD, i.e., $10 resolution) while keeping
    # derived ratios exact in float64 precision.
    v1[:, :6] = np.round(v1[:, :6], 2)
    v2[:, :6] = np.round(v2[:, :6], 2)
    v1[:, 6] = np.round(v1[:, 6], 6)
    v2[:, 6] = np.round(v2[:, 6], 6)

    ids = [f"SYN_{i + 1:04d}" for i in range(SCALE_N)]
    df1 = format_panel_rows(
        ids, PERIOD_1, v1[:, 0], v1[:, 1], v1[:, 2], v1[:, 3], v1[:, 4], v1[:, 5], v1[:, 6]
    )
    df2 = format_panel_rows(
        ids, PERIOD_2, v2[:, 0], v2[:, 1], v2[:, 2], v2[:, 3], v2[:, 4], v2[:, 5], v2[:, 6]
    )
    return pd.concat([df1, df2], ignore_index=True)


def write_csv_exact(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, float_format="%.10f")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "benchmarks" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    real_path = resolve_real_data_path()
    p1, p2, common_ids = load_balanced_fdic_panel(real_path)

    rng = np.random.default_rng(SEED)
    parity_df = build_parity_dataset(p1, p2, common_ids, rng)
    scale_df = build_scale_dataset(p1, p2, rng)

    parity_path = out_dir / "parity.csv"
    scale_path = out_dir / "scale.csv"
    write_csv_exact(parity_df, parity_path)
    write_csv_exact(scale_df, scale_path)

    summary = {
        "seed": SEED,
        "source_csv": str(real_path),
        "source_balanced_banks": len(common_ids),
        "periods": [PERIOD_1, PERIOD_2],
        "parity": {
            "path": str(parity_path),
            "n_dmus": PARITY_N,
            "n_rows": len(parity_df),
            "size_bytes": parity_path.stat().st_size,
            "kind": "real_fdic_call_report_slice",
        },
        "scale": {
            "path": str(scale_path),
            "n_dmus": SCALE_N,
            "n_rows": len(scale_df),
            "size_bytes": scale_path.stat().st_size,
            "kind": "fdic_moment_calibrated_multivariate_lognormal_panel",
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
