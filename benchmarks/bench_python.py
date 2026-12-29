#!/usr/bin/env python3
"""Independent Python reference & benchmark oracle for bankdea-rs.

Implements CCR/BCC/NIRS DEA (two-stage exact max-slack), FGL returns-to-scale,
Banker (1993) RTS F-tests, FGNZ (1994) Malmquist TFP (2-way and 3-way VRS),
Simar-Wilson (1998) smoothed homogeneous bootstrap, left-truncated normal MLE
(scipy.special.log_ndtr + scipy.optimize.minimize), and Simar-Wilson (2007)
Algorithms #1 and #2.

All LP solves use scipy.optimize.linprog (HiGHS).
Outputs structured JSON to benchmarks/python_results.json (or --output).
"""

from __future__ import annotations

import os

# Keep BLAS single-threaded for an honest single-process Python baseline.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize
from scipy.special import log_ndtr
from scipy.stats import chi2, norm
from scipy.stats import f as f_dist

INPUT_COLS = ["total_deposits", "total_equity", "interest_expense"]
OUTPUT_COLS = ["total_loans_net", "other_earning_assets", "interest_income"]
COV_COLS = ["log_total_assets", "tier1_leverage_ratio_pct", "loans_to_assets"]

HIGHS_OPTS = {
    "presolve": False,
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
}
HIGHS_FALLBACK_OPTS = {
    "presolve": True,
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
}


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def load_panel_csv(csv_path: Path) -> dict[str, Any]:
    df = pd.read_csv(csv_path)
    periods = sorted(df["period"].astype(str).unique().tolist())
    grouped: dict[str, pd.DataFrame] = {}
    for p in periods:
        sub = df[df["period"].astype(str) == p].copy()
        grouped[p] = sub

    cs = grouped[periods[0]].reset_index(drop=True)
    x_cs = cs[INPUT_COLS].to_numpy(dtype=np.float64)
    y_cs = cs[OUTPUT_COLS].to_numpy(dtype=np.float64)
    z_raw = cs[COV_COLS].to_numpy(dtype=np.float64)
    z_cs = np.column_stack([np.ones(len(cs), dtype=np.float64), z_raw])
    cov_names = ["intercept"] + COV_COLS

    panel_periods: list[tuple[np.ndarray, np.ndarray, list[str]]] = []
    if len(periods) >= 2:
        lookup = {p: grouped[p].set_index("dmu_id") for p in periods}
        common_ids = [
            str(dmu)
            for dmu in grouped[periods[0]]["dmu_id"].tolist()
            if all(dmu in lookup[p].index for p in periods)
        ]
        # Match dmu_id dtype used by pandas index
        raw_common = [
            dmu
            for dmu in grouped[periods[0]]["dmu_id"].tolist()
            if all(dmu in lookup[p].index for p in periods)
        ]
        for p in periods:
            sub = lookup[p].loc[raw_common]
            panel_periods.append(
                (
                    sub[INPUT_COLS].to_numpy(dtype=np.float64),
                    sub[OUTPUT_COLS].to_numpy(dtype=np.float64),
                    common_ids,
                )
            )

    return {
        "periods": periods,
        "ids": cs["dmu_id"].astype(str).tolist(),
        "x": x_cs,
        "y": y_cs,
        "z": z_cs,
        "cov_names": cov_names,
        "panel": panel_periods if len(panel_periods) >= 2 else None,
    }


def _solve_lp(
    c: np.ndarray,
    A_ub: np.ndarray | None,
    b_ub: np.ndarray | None,
    A_eq: np.ndarray | None,
    b_eq: np.ndarray | None,
) -> Any:
    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(0.0, None),
        method="highs-ds",
        options=HIGHS_OPTS,
    )
    if res.status != 0:
        res = linprog(
            c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=(0.0, None),
            method="highs",
            options=HIGHS_FALLBACK_OPTS,
        )
    return res


def solve_stage1_scores(
    X_eval: np.ndarray,
    Y_eval: np.ndarray,
    X_ref: np.ndarray,
    Y_ref: np.ndarray,
    orientation: str,
    rts: str,
    clamp_self: bool = False,
) -> np.ndarray:
    """Solves Stage 1 radial DEA scores for X_eval/Y_eval against X_ref/Y_ref."""
    n_eval = X_eval.shape[0]
    n_ref, m = X_ref.shape
    s = Y_ref.shape[1]

    in_scale = np.maximum(X_ref.max(axis=0), 1e-300)
    out_scale = np.maximum(Y_ref.max(axis=0), 1e-300)
    Xr = (X_ref / in_scale).T  # (m, n_ref)
    Yr = (Y_ref / out_scale).T  # (s, n_ref)
    Xe = X_eval / in_scale  # (n_eval, m)
    Ye = Y_eval / out_scale  # (n_eval, s)

    c = np.zeros(n_ref + 1, dtype=np.float64)
    c[n_ref] = 1.0 if orientation == "input" else -1.0

    # A_ub rows: [input rows <= ..., output rows <= ..., optional NIRS/NDRS row]
    extra_ub = 1 if rts in ("nirs", "ndrs") else 0
    A_ub = np.zeros((m + s + extra_ub, n_ref + 1), dtype=np.float64)
    A_ub[:m, :n_ref] = Xr
    A_ub[m : m + s, :n_ref] = -Yr
    if rts == "nirs":
        A_ub[m + s, :n_ref] = 1.0
    elif rts == "ndrs":
        A_ub[m + s, :n_ref] = -1.0

    b_ub = np.zeros(m + s + extra_ub, dtype=np.float64)
    if rts == "nirs":
        b_ub[m + s] = 1.0
    elif rts == "ndrs":
        b_ub[m + s] = -1.0

    if rts == "vrs":
        A_eq = np.ones((1, n_ref + 1), dtype=np.float64)
        A_eq[0, n_ref] = 0.0
        b_eq = np.array([1.0], dtype=np.float64)
    else:
        A_eq = None
        b_eq = None

    scores = np.full(n_eval, np.nan, dtype=np.float64)
    for i in range(n_eval):
        if orientation == "input":
            A_ub[:m, n_ref] = -Xe[i]
            b_ub[:m] = 0.0
            b_ub[m : m + s] = -Ye[i]
        else:
            A_ub[m : m + s, n_ref] = Ye[i]
            b_ub[:m] = Xe[i]
            b_ub[m : m + s] = 0.0

        res = _solve_lp(c, A_ub, b_ub, A_eq, b_eq)
        if res.status == 0 and np.isfinite(res.fun):
            val = float(res.fun if orientation == "input" else -res.fun)
            if val > 0.0:
                scores[i] = val
    if clamp_self:
        ok = np.isfinite(scores)
        if orientation == "input":
            scores[ok] = np.minimum(scores[ok], 1.0)
        else:
            scores[ok] = np.maximum(scores[ok], 1.0)
    return scores


def solve_dea_full(
    X: np.ndarray,
    Y: np.ndarray,
    dmu_ids: list[str],
    orientation: str,
    rts: str,
    compute_slacks: bool = True,
    compute_rts: bool = False,
    eff_tol: float = 1e-9,
    slack_tol: float = 1e-9,
    rts_tol: float = 1e-7,
) -> dict[str, Any]:
    n, m = X.shape
    s = Y.shape[1]
    scores = solve_stage1_scores(X, Y, X, Y, orientation, rts, clamp_self=True)
    if not np.all(np.isfinite(scores)):
        raise RuntimeError(f"Infeasible Stage 1 DEA LP encountered ({orientation}, {rts})")

    if orientation == "input":
        shephard = 1.0 / scores
        delta = shephard.copy()
    else:
        shephard = 1.0 / scores
        delta = scores.copy()

    total_slacks = np.zeros(n, dtype=np.float64)
    in_slacks = np.zeros((n, m), dtype=np.float64)
    out_slacks = np.zeros((n, s), dtype=np.float64)
    in_scale = np.maximum(X.max(axis=0), 1e-300)
    out_scale = np.maximum(Y.max(axis=0), 1e-300)

    if compute_slacks:
        Xs = X / in_scale
        Ys = Y / out_scale

        obj_scale = float(max(in_scale.max(), out_scale.max(), 1.0))
        n_vars = n + m + s
        c2 = np.zeros(n_vars, dtype=np.float64)
        c2[n : n + m] = -in_scale / obj_scale  # maximize sum(s^-) + sum(s^+) in original units
        c2[n + m : n_vars] = -out_scale / obj_scale
        n_eq = m + s + (1 if rts == "vrs" else 0)
        A_eq2 = np.zeros((n_eq, n_vars), dtype=np.float64)
        A_eq2[:m, :n] = Xs.T
        A_eq2[:m, n : n + m] = np.eye(m)
        A_eq2[m : m + s, :n] = Ys.T
        A_eq2[m : m + s, n + m : n_vars] = -np.eye(s)
        if rts == "vrs":
            A_eq2[m + s, :n] = 1.0

        A_ub2: np.ndarray | None = None
        b_ub2: np.ndarray | None = None
        if rts == "nirs":
            A_ub2 = np.zeros((1, n_vars), dtype=np.float64)
            A_ub2[0, :n] = 1.0
            b_ub2 = np.array([1.0], dtype=np.float64)
        elif rts == "ndrs":
            A_ub2 = np.zeros((1, n_vars), dtype=np.float64)
            A_ub2[0, :n] = -1.0
            b_ub2 = np.array([-1.0], dtype=np.float64)

        b_eq2 = np.zeros(n_eq, dtype=np.float64)
        if rts == "vrs":
            b_eq2[m + s] = 1.0

        for i in range(n):
            solved = False
            for rel_eps in (0.0, 1e-12, 1e-10):
                adj = (
                    scores[i] * (1.0 + rel_eps)
                    if orientation == "input"
                    else scores[i] * (1.0 - rel_eps)
                )
                if orientation == "input":
                    b_eq2[:m] = adj * Xs[i]
                    b_eq2[m : m + s] = Ys[i]
                else:
                    b_eq2[:m] = Xs[i]
                    b_eq2[m : m + s] = adj * Ys[i]
                r2 = linprog(
                    c2,
                    A_ub=A_ub2,
                    b_ub=b_ub2,
                    A_eq=A_eq2,
                    b_eq=b_eq2,
                    bounds=(0.0, None),
                    method="highs",
                    options=HIGHS_OPTS,
                )
                if r2.status == 0 and np.isfinite(r2.fun):
                    si = np.maximum(r2.x[n : n + m], 0.0) * in_scale
                    so = np.maximum(r2.x[n + m : n_vars], 0.0) * out_scale
                    in_slacks[i] = si
                    out_slacks[i] = so
                    total_slacks[i] = float(si.sum() + so.sum())
                    solved = True
                    break
            if not solved:
                raise RuntimeError(f"Stage 2 max-slack LP failed at DMU {i} ({orientation}, {rts})")

    scaled_slacks = (in_slacks / in_scale).sum(axis=1) + (out_slacks / out_scale).sum(axis=1)
    weakly = np.abs(scores - 1.0) <= eff_tol
    strongly = weakly & (scaled_slacks <= slack_tol)

    scale_eff: np.ndarray | None = None
    rts_labels: list[str] | None = None
    if compute_rts:
        crs_s = (
            scores
            if rts == "crs"
            else solve_stage1_scores(X, Y, X, Y, orientation, "crs", clamp_self=True)
        )
        vrs_s = (
            scores
            if rts == "vrs"
            else solve_stage1_scores(X, Y, X, Y, orientation, "vrs", clamp_self=True)
        )
        nirs_s = (
            scores
            if rts == "nirs"
            else solve_stage1_scores(X, Y, X, Y, orientation, "nirs", clamp_self=True)
        )
        raw_se = crs_s / vrs_s if orientation == "input" else vrs_s / crs_s
        scale_eff = np.clip(raw_se, 0.0, 1.0)
        rts_labels = []
        for i in range(n):
            if abs(scale_eff[i] - 1.0) <= rts_tol:
                rts_labels.append("Constant")
            elif abs(vrs_s[i] - nirs_s[i]) <= rts_tol:
                rts_labels.append("Decreasing")
            else:
                rts_labels.append("Increasing")

    dmus_out: list[dict[str, Any]] = []
    for i in range(n):
        dmus_out.append(
            {
                "dmu_index": i,
                "dmu_id": dmu_ids[i],
                "score": float(scores[i]),
                "shephard_distance": float(shephard[i]),
                "inefficiency_delta": float(delta[i]),
                "is_weakly_efficient": bool(weakly[i]),
                "is_strongly_efficient": bool(strongly[i]),
                "total_slack": float(total_slacks[i]),
                "input_slacks": [float(v) for v in in_slacks[i]],
                "output_slacks": [float(v) for v in out_slacks[i]],
                "scale_efficiency": float(scale_eff[i]) if scale_eff is not None else None,
                "rts_classification": rts_labels[i] if rts_labels is not None else None,
            }
        )

    return {
        "orientation": orientation.capitalize(),
        "rts": rts.capitalize(),
        "n_dmus": n,
        "mean_score": float(scores.mean()),
        "geometric_mean_score": float(np.exp(np.log(scores).mean())),
        "n_weakly_efficient": int(weakly.sum()),
        "n_strongly_efficient": int(strongly.sum()),
        "dmus": dmus_out,
    }


def banker_rts_test(
    X: np.ndarray, Y: np.ndarray, orientation: str = "input"
) -> dict[str, Any]:
    n = X.shape[0]
    crs_s = solve_stage1_scores(X, Y, X, Y, orientation, "crs", clamp_self=True)
    vrs_s = solve_stage1_scores(X, Y, X, Y, orientation, "vrs", clamp_self=True)
    if orientation == "input":
        d_crs = np.maximum(1.0 / crs_s - 1.0, 0.0)
        d_vrs = np.maximum(1.0 / vrs_s - 1.0, 0.0)
    else:
        d_crs = np.maximum(crs_s - 1.0, 0.0)
        d_vrs = np.maximum(vrs_s - 1.0, 0.0)

    num_e, den_e = float(d_crs.sum()), float(d_vrs.sum())
    f_exp = max(num_e / den_e, 1.0) if den_e > 1e-15 else (1.0 if num_e <= 1e-15 else 1e15)
    p_exp = float(f_dist.sf(f_exp, 2 * n, 2 * n))

    num_h, den_h = float((d_crs**2).sum()), float((d_vrs**2).sum())
    f_hn = max(num_h / den_h, 1.0) if den_h > 1e-15 else (1.0 if num_h <= 1e-15 else 1e15)
    p_hn = float(f_dist.sf(f_hn, n, n))

    return {
        "n_dmus": n,
        "f_stat_exponential": f_exp,
        "p_value_exponential": p_exp,
        "f_stat_half_normal": f_hn,
        "p_value_half_normal": p_hn,
    }


def solve_malmquist(
    panel: list[tuple[np.ndarray, np.ndarray, list[str]]],
    periods: list[str],
    orientation: str = "output",
    decompose_vrs: bool = True,
) -> dict[str, Any]:
    t_count = len(panel)
    to_bench = (lambda s: s) if orientation == "input" else (lambda s: 1.0 / s)

    crs_within = [
        to_bench(solve_stage1_scores(X, Y, X, Y, orientation, "crs", clamp_self=True))
        for X, Y, _ in panel
    ]
    vrs_within = (
        [
            to_bench(solve_stage1_scores(X, Y, X, Y, orientation, "vrs", clamp_self=True))
            for X, Y, _ in panel
        ]
        if decompose_vrs
        else None
    )

    transitions: list[dict[str, Any]] = []
    all_ec, all_tc, all_tfp, all_pec, all_sec = [], [], [], [], []
    for t in range(t_count - 1):
        Xt, Yt, ids = panel[t]
        Xt1, Yt1, _ = panel[t + 1]
        d_t_t = crs_within[t]
        d_t1_t1 = crs_within[t + 1]
        d_t_t1 = to_bench(solve_stage1_scores(Xt1, Yt1, Xt, Yt, orientation, "crs"))
        d_t1_t = to_bench(solve_stage1_scores(Xt, Yt, Xt1, Yt1, orientation, "crs"))

        dmus_out: list[dict[str, Any]] = []
        p_ec, p_tc, p_tfp, p_pec, p_sec = [], [], [], [], []
        n_feas = 0
        n_infeas = 0
        for i in range(len(ids)):
            vt1 = float(d_t_t1[i])
            vt = float(d_t1_t[i])
            if np.isfinite(vt1) and vt1 > 0.0 and np.isfinite(vt) and vt > 0.0:
                ec = float(d_t1_t1[i] / d_t_t[i])
                tc = float(math.sqrt((vt1 / d_t1_t1[i]) * (d_t_t[i] / vt)))
                tfp = ec * tc
                if vrs_within is not None:
                    pec = float(vrs_within[t + 1][i] / vrs_within[t][i])
                    sec = ec / pec
                    p_pec.append(pec)
                    p_sec.append(sec)
                    all_pec.append(pec)
                    all_sec.append(sec)
                else:
                    pec = None
                    sec = None
                p_ec.append(ec)
                p_tc.append(tc)
                p_tfp.append(tfp)
                all_ec.append(ec)
                all_tc.append(tc)
                all_tfp.append(tfp)
                n_feas += 1
                dmus_out.append(
                    {
                        "dmu_index": i,
                        "dmu_id": ids[i],
                        "is_feasible": True,
                        "d_t_t": float(d_t_t[i]),
                        "d_t1_t1": float(d_t1_t1[i]),
                        "d_t_t1": vt1,
                        "d_t1_t": vt,
                        "efficiency_change": ec,
                        "technical_change": tc,
                        "tfp_change": tfp,
                        "pure_efficiency_change": pec,
                        "scale_efficiency_change": sec,
                    }
                )
            else:
                n_infeas += 1
                dmus_out.append(
                    {
                        "dmu_index": i,
                        "dmu_id": ids[i],
                        "is_feasible": False,
                        "d_t_t": float(d_t_t[i]),
                        "d_t1_t1": float(d_t1_t1[i]),
                        "d_t_t1": vt1 if np.isfinite(vt1) else None,
                        "d_t1_t": vt if np.isfinite(vt) else None,
                        "efficiency_change": None,
                        "technical_change": None,
                        "tfp_change": None,
                        "pure_efficiency_change": None,
                        "scale_efficiency_change": None,
                    }
                )

        transitions.append(
            {
                "from_period": periods[t],
                "to_period": periods[t + 1],
                "n_feasible": n_feas,
                "n_infeasible": n_infeas,
                "geom_mean_ec": float(np.exp(np.log(p_ec).mean())),
                "geom_mean_tc": float(np.exp(np.log(p_tc).mean())),
                "geom_mean_tfp": float(np.exp(np.log(p_tfp).mean())),
                "geom_mean_pec": float(np.exp(np.log(p_pec).mean())) if decompose_vrs else None,
                "geom_mean_sec": float(np.exp(np.log(p_sec).mean())) if decompose_vrs else None,
                "dmus": dmus_out,
            }
        )

    return {
        "orientation": orientation.capitalize(),
        "decompose_vrs": decompose_vrs,
        "overall_geom_mean_ec": float(np.exp(np.log(all_ec).mean())),
        "overall_geom_mean_tc": float(np.exp(np.log(all_tc).mean())),
        "overall_geom_mean_tfp": float(np.exp(np.log(all_tfp).mean())),
        "overall_geom_mean_pec": float(np.exp(np.log(all_pec).mean())) if decompose_vrs else None,
        "overall_geom_mean_sec": float(np.exp(np.log(all_sec).mean())) if decompose_vrs else None,
        "transitions": transitions,
    }


def silverman_reflected_bandwidth(scores: np.ndarray) -> float:
    reflected = np.concatenate([scores, 2.0 - scores])
    sd = float(np.std(reflected, ddof=1))
    q75, q25 = np.quantile(reflected, [0.75, 0.25], method="linear")
    iqr_scaled = float(max(q75 - q25, 0.0) / 1.34)
    scale = min(sd, iqr_scaled) if iqr_scaled > 0.0 else sd
    return float(0.9 * scale * (len(reflected) ** (-0.2)))


# --- Optional exact-stream PRNG matching crates/bankdea-core/src/rng.rs for 1e-8
# --- deterministic bootstrap parity verification (--deterministic-rng).
_MASK64 = (1 << 64) - 1


def _rotl64(x: int, k: int) -> int:
    return ((x << k) | (x >> (64 - k))) & _MASK64


class _SplitMix64:
    def __init__(self, seed: int) -> None:
        self.state = seed & _MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & _MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        return (z ^ (z >> 31)) & _MASK64


class _RustXoshiro256PP:
    def __init__(self, master_seed: int, stream_id: int, rep: int) -> None:
        mixed = (
            master_seed
            ^ ((stream_id * 0xD1B54A32D192ED03) & _MASK64)
            ^ ((rep * 0x9E3779B97F4A7C15) & _MASK64)
        ) & _MASK64
        sm = _SplitMix64(mixed)
        self.s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()]
        self.spare: float | None = None

    def next_u64(self) -> int:
        s = self.s
        res = (_rotl64((s[0] + s[3]) & _MASK64, 23) + s[0]) & _MASK64
        t = (s[1] << 17) & _MASK64
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = _rotl64(s[3], 45)
        return res

    def next_f64_unit(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / float(1 << 53))

    def next_f64_open01(self) -> float:
        return ((self.next_u64() >> 11) + 0.5) * (1.0 / float(1 << 53))

    def next_usize_below(self, bound: int) -> int:
        threshold = (-bound) % bound
        while True:
            r = self.next_u64()
            if r >= threshold:
                return r % bound

    def next_standard_normal(self) -> float:
        if self.spare is not None:
            z = self.spare
            self.spare = None
            return z
        while True:
            u = 2.0 * self.next_f64_unit() - 1.0
            v = 2.0 * self.next_f64_unit() - 1.0
            s = u * u + v * v
            if 0.0 < s < 1.0:
                mul = math.sqrt(-2.0 * math.log(s) / s)
                self.spare = v * mul
                return u * mul

    def next_left_truncated_normal(self, mean: float, std_dev: float, lower: float) -> float:
        t = (lower - mean) / std_dev
        if t <= 0.0:
            while True:
                z = self.next_standard_normal()
                if z >= t:
                    return max(mean + std_dev * z, lower)
        alpha = 0.5 * (t + math.sqrt(t * t + 4.0))
        while True:
            u1 = self.next_f64_open01()
            z = t - math.log(1.0 - u1) / alpha
            u2 = self.next_f64_open01()
            diff = z - alpha
            if u2 <= math.exp(-0.5 * diff * diff):
                return max(mean + std_dev * z, lower)


def simar_wilson_1998_bootstrap(
    X: np.ndarray,
    Y: np.ndarray,
    dmu_ids: list[str],
    reps: int,
    seed: int,
    alpha: float = 0.05,
    orientation: str = "input",
    rts: str = "vrs",
    deterministic_rng: bool = False,
) -> dict[str, Any]:
    n = X.shape[0]
    orig = solve_stage1_scores(X, Y, X, Y, orientation, rts, clamp_self=True)
    h = silverman_reflected_bandwidth(orig)
    pop_var = float(np.var(orig, ddof=0))
    rescale = math.sqrt(1.0 + (h * h) / pop_var) if (pop_var > 1e-24 and h > 0.0) else 1.0

    all_scores = np.full((reps, n), np.nan, dtype=np.float64)
    np_rng = np.random.default_rng(seed) if not deterministic_rng else None

    for b in range(reps):
        if deterministic_rng:
            rr = _RustXoshiro256PP(seed, 0x535731393938, b)
            idx = np.array([rr.next_usize_below(n) for _ in range(n)], dtype=np.intp)
            beta_star = orig[idx]
            beta_bar = float(beta_star.mean())
            if pop_var <= 1e-24 or h <= 0.0:
                s_star = beta_star.copy()
            else:
                s_star = beta_star.copy()
                for j in range(n):
                    accepted = float(beta_star[j])
                    for _ in range(1000):
                        raw = float(beta_star[j]) + h * rr.next_standard_normal()
                        if orientation == "input":
                            tilde = raw if raw <= 1.0 else 2.0 - raw
                            cand = beta_bar + (tilde - beta_bar) / rescale
                            if 1e-8 < cand <= 1.0 + 1e-12:
                                accepted = min(cand, 1.0)
                                break
                        else:
                            tilde = raw if raw >= 1.0 else 2.0 - raw
                            cand = beta_bar + (tilde - beta_bar) / rescale
                            if cand >= 1.0 - 1e-12 and math.isfinite(cand):
                                accepted = max(cand, 1.0)
                                break
                    s_star[j] = accepted
        else:
            assert np_rng is not None
            beta_star = np_rng.choice(orig, size=n, replace=True)
            beta_bar = float(beta_star.mean())
            if pop_var <= 1e-24 or h <= 0.0:
                s_star = beta_star.copy()
            else:
                s_star = beta_star.copy()
                for j in range(n):
                    accepted = float(beta_star[j])
                    for _ in range(1000):
                        raw = float(beta_star[j]) + h * float(np_rng.standard_normal())
                        if orientation == "input":
                            tilde = raw if raw <= 1.0 else 2.0 - raw
                            cand = beta_bar + (tilde - beta_bar) / rescale
                            if 1e-8 < cand <= 1.0 + 1e-12:
                                accepted = min(cand, 1.0)
                                break
                        else:
                            tilde = raw if raw >= 1.0 else 2.0 - raw
                            cand = beta_bar + (tilde - beta_bar) / rescale
                            if cand >= 1.0 - 1e-12 and math.isfinite(cand):
                                accepted = max(cand, 1.0)
                                break
                    s_star[j] = accepted

        ratio = orig / s_star
        if orientation == "input":
            Xb = X * ratio[:, None]
            Yb = Y
        else:
            Xb = X
            Yb = Y * ratio[:, None]
        all_scores[b] = solve_stage1_scores(X, Y, Xb, Yb, orientation, rts)

    p_lo = 0.5 * alpha
    p_hi = 1.0 - p_lo
    dmus_out: list[dict[str, Any]] = []
    bc_arr = np.empty(n, dtype=np.float64)
    bias_arr = np.empty(n, dtype=np.float64)
    for i in range(n):
        col = all_scores[:, i]
        col = col[np.isfinite(col)]
        o = float(orig[i])
        mean_star = float(col.mean())
        bias = mean_star - o
        bc = 2.0 * o - mean_star
        var_b = float(np.var(col, ddof=1))
        se_b = math.sqrt(var_b)
        q_lo, q_hi = np.quantile(col, [p_lo, p_hi], method="linear")
        bc_arr[i] = bc
        bias_arr[i] = bias
        dmus_out.append(
            {
                "dmu_index": i,
                "dmu_id": dmu_ids[i],
                "original_score": o,
                "bias": bias,
                "bias_corrected_score": bc,
                "bootstrap_std_err": se_b,
                "ci_lower": float(2.0 * o - q_hi),
                "ci_upper": float(2.0 * o - q_lo),
                "bias_correction_recommended": bool(var_b < (bias * bias) / 3.0),
                "valid_replications": len(col),
            }
        )

    return {
        "orientation": orientation.capitalize(),
        "rts": rts.capitalize(),
        "bandwidth_used": h,
        "replications": reps,
        "alpha": alpha,
        "seed": seed,
        "mean_original_score": float(orig.mean()),
        "mean_bias_corrected_score": float(bc_arr.mean()),
        "mean_bias": float(bias_arr.mean()),
        "dmus": dmus_out,
    }


def _laplace_tail_cf(x: float, start_k: int) -> float:
    """Evaluates h_k(x) = k / (x + (k+1)/(x + ...)) via TINY-free modified Lentz on g_k(x)."""
    f = x
    c_val = x
    d_val = 0.0
    for m in range(1, 501):
        a_m = float(start_k + m)
        d_val = 1.0 / (x + a_m * d_val)
        c_val = x + a_m / c_val
        delta = c_val * d_val
        f *= delta
        if abs(delta - 1.0) <= 1e-15:
            break
    return float(start_k) / f


def _trunc_normal_obj_grad_hess(
    theta: np.ndarray, y: np.ndarray, Z: np.ndarray, c: float = 1.0
) -> tuple[float, np.ndarray, np.ndarray]:
    """Negative log-likelihood, gradient, and Hessian in (beta, log_sigma) coordinates.

    Uses exact cancellation-free Laplace continued-fraction algebra for a_i < -5.
    """
    k = Z.shape[1]
    beta = theta[:k]
    eta = float(theta[k])
    if eta > 50.0 or eta < -50.0:
        return 1e30, np.zeros(k + 1), np.eye(k + 1)
    sigma = math.exp(eta)
    inv_s = 1.0 / sigma
    inv_s2 = inv_s * inv_s
    half_ln_2pi = 0.5 * math.log(2.0 * math.pi)

    zb = Z @ beta
    a = (zb - c) * inv_s
    e = (y - zb) * inv_s

    n_obs = y.shape[0]
    ll_vec = np.empty(n_obs, dtype=np.float64)
    g_b_coef = np.empty(n_obs, dtype=np.float64)
    g_e_vec = np.empty(n_obs, dtype=np.float64)
    h_bb_w = np.empty(n_obs, dtype=np.float64)
    h_be_coef = np.empty(n_obs, dtype=np.float64)
    h_ee_vec = np.empty(n_obs, dtype=np.float64)

    reg = a >= -5.0
    if np.any(reg):
        ar = a[reg]
        er = e[reg]
        log_phi = log_ndtr(ar)
        log_pdf = -half_ln_2pi - 0.5 * ar * ar
        lam = np.exp(log_pdf - log_phi)
        kap = lam * (ar + lam)
        omk = np.maximum(1.0 - kap, 0.0)
        ll_vec[reg] = -half_ln_2pi - eta - 0.5 * er * er - log_phi
        g_b_coef[reg] = (er - lam) * inv_s
        g_e_vec[reg] = er * er - 1.0 + ar * lam
        h_bb_w[reg] = omk * inv_s2
        h_be_coef[reg] = -(2.0 * er - lam + ar * kap) * inv_s
        h_ee_vec[reg] = -2.0 * er * er - ar * lam + ar * ar * kap

    tail_idx = np.flatnonzero(~reg)
    for i in tail_idx:
        x = float(-a[i])
        d = float((y[i] - c) * inv_s)
        h1 = _laplace_tail_cf(x, 1)
        h2 = _laplace_tail_cf(x, 2)
        h3 = _laplace_tail_cf(x, 3)
        omk = max(h1 * (h2 - h1), 0.0)
        t_cf = max(h1 * h2 * (h3 - h1), 0.0)
        ll_vec[i] = -eta - 0.5 * d * d - d * x + math.log(x + h1)
        g_b_coef[i] = (d - h1) * inv_s
        g_e_vec[i] = d * d + 2.0 * d * x - 1.0 - x * h1
        h_bb_w[i] = omk * inv_s2
        h_be_coef[i] = -(2.0 * d - t_cf) * inv_s
        h_ee_vec[i] = -2.0 * d * d - 4.0 * d * x + x * t_cf

    ll = float(np.sum(ll_vec))
    g_b = g_b_coef @ Z
    g_e = float(np.sum(g_e_vec))
    grad = np.concatenate([g_b, [g_e]])

    H = np.zeros((k + 1, k + 1), dtype=np.float64)
    H[:k, :k] = -(Z.T * h_bb_w) @ Z
    h_be = h_be_coef @ Z
    H[:k, k] = h_be
    H[k, :k] = h_be
    H[k, k] = float(np.sum(h_ee_vec))

    return -ll, -grad, -H


def fit_left_truncated_normal_mle(
    y: np.ndarray,
    Z: np.ndarray,
    c: float = 1.0,
    init_beta: np.ndarray | None = None,
    init_sigma: float | None = None,
    compute_inference: bool = True,
) -> dict[str, Any]:
    m, k = Z.shape
    # Orthonormalize Z via reduced QR so the optimizer works in well-conditioned coordinates
    # (exact linear reparameterization: Z @ beta == Q @ gamma, gamma == R @ beta).
    Q, R = np.linalg.qr(Z, mode="reduced")
    if init_beta is None or init_sigma is None:
        gamma0 = Q.T @ y
        resid = y - Q @ gamma0
        sigma0 = max(math.sqrt(float(np.dot(resid, resid)) / float(m - k)), 1e-3)
    else:
        gamma0 = R @ np.asarray(init_beta, dtype=np.float64)
        sigma0 = max(float(init_sigma), 1e-6)

    theta0 = np.concatenate([gamma0, [math.log(sigma0)]])

    def fun(th: np.ndarray) -> float:
        return _trunc_normal_obj_grad_hess(th, y, Q, c)[0]

    def jac(th: np.ndarray) -> np.ndarray:
        return _trunc_normal_obj_grad_hess(th, y, Q, c)[1]

    def hess(th: np.ndarray) -> np.ndarray:
        return _trunc_normal_obj_grad_hess(th, y, Q, c)[2]

    theta = theta0.copy()
    grad_tol = 1e-10
    step_tol = 1e-11
    nll = float("inf")
    ng_q = np.zeros(k + 1, dtype=np.float64)
    nit = 0
    converged_q = False

    # Damped Newton-Raphson with Levenberg-Marquardt regularization and Armijo backtracking
    # in QR-orthonormalized coordinates (exact log_ndtr likelihood, gradient, and Hessian).
    for it in range(1, 201):
        nit = it
        nll, ng_q, nH_q = _trunc_normal_obj_grad_hess(theta, y, Q, c)
        gn_q = float(np.max(np.abs(ng_q)))
        if gn_q <= grad_tol:
            converged_q = True
            break

        try:
            dp = -np.linalg.solve(nH_q, ng_q)
        except np.linalg.LinAlgError:
            dp = None

        if dp is None or not np.all(np.isfinite(dp)) or float(np.dot(ng_q, dp)) >= 0.0:
            max_diag = float(np.max(np.abs(np.diag(nH_q))))
            mu = 1e-6 * max(max_diag, 1.0)
            dp = None
            for _ in range(24):
                try:
                    cand_dp = -np.linalg.solve(nH_q + mu * np.eye(k + 1), ng_q)
                    if np.all(np.isfinite(cand_dp)) and float(np.dot(ng_q, cand_dp)) < 0.0:
                        dp = cand_dp
                        break
                except np.linalg.LinAlgError:
                    pass
                mu *= 10.0
            if dp is None:
                gnorm2 = float(np.linalg.norm(ng_q))
                if gnorm2 <= 0.0 or not math.isfinite(gnorm2):
                    break
                dp = -ng_q / gnorm2

        dir_deriv = float(np.dot(ng_q, dp))
        alpha = 1.0
        if abs(float(dp[k])) > 3.0:
            alpha = min(1.0, 3.0 / abs(float(dp[k])))

        accepted = False
        theta_new = theta
        for _ in range(45):
            cand = theta + alpha * dp
            cand[k] = min(max(float(cand[k]), -20.0), 20.0)
            fn, gnew, _ = _trunc_normal_obj_grad_hess(cand, y, Q, c)
            if math.isfinite(fn) and fn <= nll + 1e-4 * alpha * dir_deriv:
                theta_new = cand
                accepted = True
                break
            if (
                abs(alpha - 1.0) < 1e-15
                and math.isfinite(fn)
                and fn <= nll + 1e-12 * (1.0 + abs(nll))
                and float(np.max(np.abs(gnew))) < gn_q
            ):
                theta_new = cand
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            if gn_q <= grad_tol * 1e3:
                converged_q = True
            break

        step_inf = float(np.max(np.abs(theta_new - theta)))
        theta = theta_new
        nll, ng_q, _ = _trunc_normal_obj_grad_hess(theta, y, Q, c)
        gn_q = float(np.max(np.abs(ng_q)))
        if gn_q <= grad_tol and step_inf <= step_tol:
            converged_q = True
            break
        if step_inf <= 1e-14 and gn_q <= 1e-7 * (1.0 + min(abs(nll), 1e3)):
            converged_q = True
            break

    # Fallback to scipy trust-ncg / BFGS only if custom Newton failed to converge.
    if not converged_q:
        res = minimize(
            fun,
            theta,
            method="trust-ncg",
            jac=jac,
            hess=hess,
            options={"gtol": 1e-12, "maxiter": 200},
        )
        if not res.success or float(np.max(np.abs(res.jac))) > 1e-10:
            res2 = minimize(
                fun,
                res.x if np.all(np.isfinite(res.x)) else theta0,
                method="BFGS",
                jac=jac,
                options={"gtol": 1e-12, "maxiter": 300},
            )
            if res2.fun <= res.fun or not res.success:
                res = res2
        if res.fun < nll and np.all(np.isfinite(res.x)):
            theta = res.x
            nit += int(res.nit)

    gamma_hat = theta[:k]
    beta_hat = np.linalg.solve(R, gamma_hat)
    sigma_hat = math.exp(float(theta[k]))
    nll, neg_g_eta, _neg_H_eta = _trunc_normal_obj_grad_hess(
        np.concatenate([beta_hat, [float(theta[k])]]), y, Z, c
    )
    ll = -nll

    grad_norm_z = float(np.max(np.abs(neg_g_eta)))
    grad_norm_q = float(np.max(np.abs(_trunc_normal_obj_grad_hess(theta, y, Q, c)[1])))
    out: dict[str, Any] = {
        "n_obs": m,
        "dof": m - k - 1,
        "converged": bool(converged_q or grad_norm_q <= 1e-7 or grad_norm_z <= 1e-7),
        "iterations": int(nit),
        "grad_norm": grad_norm_z,
        "grad_norm_qr": grad_norm_q,
        "log_likelihood": ll,
        "beta": [float(v) for v in beta_hat],
        "sigma": sigma_hat,
    }
    if not compute_inference:
        return out

    # Convert observed information (-Hessian) in well-conditioned Q-coordinates, then map via T^{-1} C_Q T^{-T}.
    inv_s = 1.0 / sigma_hat
    inv_s2 = inv_s * inv_s
    _, neg_gq, neg_Hq = _trunc_normal_obj_grad_hess(theta, y, Q, c)
    info_q = np.zeros((k + 1, k + 1), dtype=np.float64)
    info_q[:k, :k] = neg_Hq[:k, :k]
    info_q[:k, k] = neg_Hq[:k, k] * inv_s
    info_q[k, :k] = info_q[:k, k]
    info_q[k, k] = (neg_Hq[k, k] - neg_gq[k]) * inv_s2
    cov_q = np.linalg.inv(info_q)

    # Map C_Z = T^{-1} C_Q T^{-T} where T = diag(R, 1) without squaring kappa(Z).
    def _from_qr_cov(cq: np.ndarray) -> np.ndarray:
        m_mat = cq.copy()
        m_mat[:k, :] = np.linalg.solve(R, cq[:k, :])
        cz = m_mat.copy()
        cz[:, :k] = np.linalg.solve(R, m_mat[:, :k].T).T
        return 0.5 * (cz + cz.T)

    cov = _from_qr_cov(cov_q)
    se_beta = np.sqrt(np.maximum(np.diag(cov[:k, :k]), 0.0))
    se_sigma = float(math.sqrt(max(float(cov[k, k]), 0.0)))
    z_beta = beta_hat / se_beta
    p_beta = 2.0 * norm.cdf(-np.abs(z_beta))

    # Tail-stable observation scores in Q-coordinates for HC1 sandwich covariance.
    zb = Q @ gamma_hat
    a = (zb - c) * inv_s
    e = (y - zb) * inv_s
    g_b_coef = np.empty(m, dtype=np.float64)
    g_s_obs = np.empty(m, dtype=np.float64)
    reg = a >= -5.0
    if np.any(reg):
        ar = a[reg]
        er = e[reg]
        lam = np.exp(-0.5 * math.log(2.0 * math.pi) - 0.5 * ar * ar - log_ndtr(ar))
        g_b_coef[reg] = (er - lam) * inv_s
        g_s_obs[reg] = (er * er - 1.0 + ar * lam) * inv_s
    for i in np.flatnonzero(~reg):
        x = float(-a[i])
        d = float((y[i] - c) * inv_s)
        h1 = _laplace_tail_cf(x, 1)
        g_b_coef[i] = (d - h1) * inv_s
        g_s_obs[i] = (d * d + 2.0 * d * x - 1.0 - x * h1) * inv_s
    scores_q = np.hstack([g_b_coef[:, None] * Q, g_s_obs[:, None]])
    hc1_scale = float(m) / float(m - k - 1)
    sandwich = _from_qr_cov(hc1_scale * (cov_q @ (scores_q.T @ scores_q) @ cov_q))
    rse_beta = np.sqrt(np.maximum(np.diag(sandwich[:k, :k]), 0.0))
    rse_sigma = float(math.sqrt(max(float(sandwich[k, k]), 0.0)))
    rz_beta = beta_hat / rse_beta
    rp_beta = 2.0 * norm.cdf(-np.abs(rz_beta))

    n_params = k + 1
    aic = -2.0 * ll + 2.0 * n_params
    bic = -2.0 * ll + n_params * math.log(m)

    lr_stat = None
    lr_p = None
    ones_vec = np.ones(m, dtype=np.float64)
    spans_intercept = float(np.max(np.abs(ones_vec - Q @ (Q.T @ ones_vec)))) <= 1e-10
    if k > 1 and spans_intercept:
        null_fit = fit_left_truncated_normal_mle(
            y, np.ones((m, 1), dtype=np.float64), c=c, compute_inference=False
        )
        lr_stat = max(2.0 * (ll - null_fit["log_likelihood"]), 0.0)
        lr_p = float(chi2.sf(lr_stat, df=k - 1))

    out.update(
        {
            "aic": float(aic),
            "bic": float(bic),
            "lr_statistic": lr_stat,
            "lr_p_value": lr_p,
            "std_errors_beta": [float(v) for v in se_beta],
            "std_error_sigma": se_sigma,
            "z_stats_beta": [float(v) for v in z_beta],
            "p_values_beta": [float(v) for v in p_beta],
            "robust_std_errors_beta": [float(v) for v in rse_beta],
            "robust_std_error_sigma": rse_sigma,
            "robust_z_stats_beta": [float(v) for v in rz_beta],
            "robust_p_values_beta": [float(v) for v in rp_beta],
        }
    )
    return out


def _sample_left_trunc_normal_vec(
    rng: np.random.Generator, mu: np.ndarray, sigma: float, c: float = 1.0
) -> np.ndarray:
    """Vectorized Robert (1995) left-truncated normal sampler."""
    n = mu.shape[0]
    t = (c - mu) / sigma
    out = np.empty(n, dtype=np.float64)
    neg_mask = t <= 0.0
    neg_idx = np.flatnonzero(neg_mask)
    for i in neg_idx:
        ti = float(t[i])
        while True:
            z = float(rng.standard_normal())
            if z >= ti:
                out[i] = max(float(mu[i]) + sigma * z, c)
                break
    pos_idx = np.flatnonzero(~neg_mask)
    for i in pos_idx:
        ti = float(t[i])
        alpha = 0.5 * (ti + math.sqrt(ti * ti + 4.0))
        while True:
            u1 = float(rng.random())
            u2 = float(rng.random())
            z = ti - math.log(max(1.0 - u1, 1e-300)) / alpha
            diff = z - alpha
            if u2 <= math.exp(-0.5 * diff * diff):
                out[i] = max(float(mu[i]) + sigma * z, c)
                break
    return out


def _summarize_param_boot(
    name: str, estimate: float, draws: np.ndarray, alpha: float = 0.05
) -> dict[str, Any]:
    mean = float(draws.mean())
    bias = mean - estimate
    se = float(np.std(draws, ddof=1))
    p_lo = 0.5 * alpha
    p_hi = 1.0 - p_lo
    q_lo, q_hi = np.quantile(draws, [p_lo, p_hi], method="linear")
    reflected = 2.0 * estimate - draws
    n_le = int(np.sum(reflected <= 0.0))
    n_ge = int(np.sum(reflected >= 0.0))
    p_val = min(2.0 * (min(n_le, n_ge) + 1.0) / (len(draws) + 1.0), 1.0)
    return {
        "name": name,
        "estimate": float(estimate),
        "bootstrap_mean": mean,
        "bootstrap_bias": float(bias),
        "bootstrap_std_err": se,
        "ci_lower": float(2.0 * estimate - q_hi),
        "ci_upper": float(2.0 * estimate - q_lo),
        "quantile_lower": float(q_lo),
        "quantile_upper": float(q_hi),
        "p_value_two_sided": float(p_val),
    }


def _parametric_trunc_bootstrap(
    Z: np.ndarray,
    beta_hat: np.ndarray,
    sigma_hat: float,
    reps: int,
    seed: int,
    stream_id: int,
    deterministic_rng: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    m, _k = Z.shape
    mu = Z @ beta_hat
    betas: list[np.ndarray] = []
    sigmas: list[float] = []
    np_rng = np.random.default_rng(seed) if not deterministic_rng else None
    for b in range(reps):
        if deterministic_rng:
            rr = _RustXoshiro256PP(seed, stream_id, b)
            y_star = np.array(
                [rr.next_left_truncated_normal(float(mu[i]), sigma_hat, 1.0) for i in range(m)],
                dtype=np.float64,
            )
        else:
            assert np_rng is not None
            y_star = _sample_left_trunc_normal_vec(np_rng, mu, sigma_hat, 1.0)
        fit = fit_left_truncated_normal_mle(
            y_star, Z, c=1.0, init_beta=beta_hat, init_sigma=sigma_hat, compute_inference=False
        )
        if fit["converged"] and math.isfinite(fit["sigma"]):
            betas.append(np.asarray(fit["beta"], dtype=np.float64))
            sigmas.append(float(fit["sigma"]))
    return np.vstack(betas), np.asarray(sigmas, dtype=np.float64)


def simar_wilson_2007_algorithm1(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    cov_names: list[str],
    reps: int,
    seed: int,
    alpha: float = 0.05,
    orientation: str = "input",
    rts: str = "vrs",
    deterministic_rng: bool = False,
) -> dict[str, Any]:
    scores = solve_stage1_scores(X, Y, X, Y, orientation, rts, clamp_self=True)
    deltas = (1.0 / scores) if orientation == "input" else scores
    interior = np.flatnonzero(deltas > 1.0 + 1e-9)
    y_int = deltas[interior]
    Z_int = Z[interior]
    mle = fit_left_truncated_normal_mle(y_int, Z_int, c=1.0, compute_inference=True)
    beta_hat = np.asarray(mle["beta"], dtype=np.float64)
    sigma_hat = float(mle["sigma"])
    b_draws, s_draws = _parametric_trunc_bootstrap(
        Z_int, beta_hat, sigma_hat, reps, seed, 0x5357323030370001, deterministic_rng
    )
    coefs = [
        _summarize_param_boot(cov_names[j], float(beta_hat[j]), b_draws[:, j], alpha)
        for j in range(Z.shape[1])
    ]
    sig_inf = _summarize_param_boot("sigma", sigma_hat, s_draws, alpha)
    return {
        "n_total": X.shape[0],
        "n_interior": len(interior),
        "valid_replications": len(s_draws),
        "log_likelihood": float(mle["log_likelihood"]),
        "coefficients": coefs,
        "sigma": sig_inf,
    }


def simar_wilson_2007_algorithm2(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    cov_names: list[str],
    l1_reps: int,
    l2_reps: int,
    seed: int,
    alpha: float = 0.05,
    orientation: str = "input",
    rts: str = "vrs",
    deterministic_rng: bool = False,
) -> dict[str, Any]:
    n = X.shape[0]
    scores = solve_stage1_scores(X, Y, X, Y, orientation, rts, clamp_self=True)
    orig_delta = (1.0 / scores) if orientation == "input" else scores
    interior = np.flatnonzero(orig_delta > 1.0 + 1e-9)
    s1_mle = fit_left_truncated_normal_mle(
        orig_delta[interior], Z[interior], c=1.0, compute_inference=True
    )
    beta_s1 = np.asarray(s1_mle["beta"], dtype=np.float64)
    sigma_s1 = float(s1_mle["sigma"])
    mu_all = Z @ beta_s1

    l1_deltas = np.full((l1_reps, n), np.nan, dtype=np.float64)
    np_rng = np.random.default_rng(seed) if not deterministic_rng else None
    for b in range(l1_reps):
        if deterministic_rng:
            rr = _RustXoshiro256PP(seed, 0x5357323030370002, b)
            d_star = np.array(
                [rr.next_left_truncated_normal(float(mu_all[j]), sigma_s1, 1.0) for j in range(n)],
                dtype=np.float64,
            )
        else:
            assert np_rng is not None
            d_star = _sample_left_trunc_normal_vec(np_rng, mu_all, sigma_s1, 1.0)

        if orientation == "input":
            Xb = X * (d_star / orig_delta)[:, None]
            Yb = Y
        else:
            Xb = X
            Yb = Y * (orig_delta / d_star)[:, None]
        sc_b = solve_stage1_scores(X, Y, Xb, Yb, orientation, rts)
        l1_deltas[b] = (1.0 / sc_b) if orientation == "input" else sc_b

    bc_delta = np.empty(n, dtype=np.float64)
    for i in range(n):
        vals = l1_deltas[:, i]
        vals = vals[np.isfinite(vals)]
        bc_delta[i] = 2.0 * orig_delta[i] - float(vals.mean())

    s2_idx = np.flatnonzero(bc_delta > 1.0 + 1e-12)
    s2_mle = fit_left_truncated_normal_mle(
        bc_delta[s2_idx],
        Z[s2_idx],
        c=1.0,
        init_beta=beta_s1,
        init_sigma=sigma_s1,
        compute_inference=True,
    )
    beta_s2 = np.asarray(s2_mle["beta"], dtype=np.float64)
    sigma_s2 = float(s2_mle["sigma"])
    b_draws, s_draws = _parametric_trunc_bootstrap(
        Z[s2_idx], beta_s2, sigma_s2, l2_reps, seed, 0x5357323030370003, deterministic_rng
    )
    coefs = [
        _summarize_param_boot(cov_names[j], float(beta_s2[j]), b_draws[:, j], alpha)
        for j in range(Z.shape[1])
    ]
    sig_inf = _summarize_param_boot("sigma", sigma_s2, s_draws, alpha)
    return {
        "n_total": n,
        "n_stage1_interior": len(interior),
        "n_stage2_used": len(s2_idx),
        "l1_replications": l1_reps,
        "l2_valid_replications": len(s_draws),
        "stage1_log_likelihood": float(s1_mle["log_likelihood"]),
        "stage2_log_likelihood": float(s2_mle["log_likelihood"]),
        "stage2_mle": s2_mle,
        "bias_corrected_delta": [float(v) for v in bc_delta],
        "coefficients": coefs,
        "sigma": sig_inf,
    }


def run_parity_suite(
    data: dict[str, Any],
    reps: int,
    l1_reps: int,
    l2_reps: int,
    seed: int,
    deterministic_rng: bool,
) -> dict[str, Any]:
    X, Y, Z, ids = data["x"], data["y"], data["z"], data["ids"]
    cov_names = data["cov_names"]
    t0 = time.perf_counter()

    t = time.perf_counter()
    ccr_in = solve_dea_full(X, Y, ids, "input", "crs", compute_slacks=True, compute_rts=False)
    ccr_in_ms = (time.perf_counter() - t) * 1e3

    t = time.perf_counter()
    ccr_out = solve_dea_full(X, Y, ids, "output", "crs", compute_slacks=True, compute_rts=False)
    ccr_out_ms = (time.perf_counter() - t) * 1e3

    t = time.perf_counter()
    bcc_in = solve_dea_full(X, Y, ids, "input", "vrs", compute_slacks=True, compute_rts=True)
    bcc_in_ms = (time.perf_counter() - t) * 1e3

    t = time.perf_counter()
    bcc_out = solve_dea_full(X, Y, ids, "output", "vrs", compute_slacks=True, compute_rts=True)
    bcc_out_ms = (time.perf_counter() - t) * 1e3

    t = time.perf_counter()
    b_rts = banker_rts_test(X, Y, "input")
    banker_rts_ms = (time.perf_counter() - t) * 1e3

    malm_out = None
    malm_in = None
    malm_ms = 0.0
    if data["panel"] is not None:
        t = time.perf_counter()
        malm_out = solve_malmquist(data["panel"], data["periods"], "output", decompose_vrs=True)
        malm_in = solve_malmquist(data["panel"], data["periods"], "input", decompose_vrs=True)
        malm_ms = (time.perf_counter() - t) * 1e3

    t = time.perf_counter()
    sw98 = simar_wilson_1998_bootstrap(
        X, Y, ids, reps=reps, seed=seed, alpha=0.05, orientation="input", rts="vrs",
        deterministic_rng=deterministic_rng,
    )
    sw98_ms = (time.perf_counter() - t) * 1e3

    t = time.perf_counter()
    deltas = np.array([d["inefficiency_delta"] for d in bcc_in["dmus"]], dtype=np.float64)
    interior = np.flatnonzero(deltas > 1.0 + 1e-9)
    trunc_mle = fit_left_truncated_normal_mle(deltas[interior], Z[interior], c=1.0, compute_inference=True)
    sw07_a1 = simar_wilson_2007_algorithm1(
        X, Y, Z, cov_names, reps=l2_reps, seed=seed + 1, deterministic_rng=deterministic_rng
    )
    sw07_a2 = simar_wilson_2007_algorithm2(
        X, Y, Z, cov_names, l1_reps=l1_reps, l2_reps=l2_reps, seed=seed + 2,
        deterministic_rng=deterministic_rng,
    )
    sw07_ms = (time.perf_counter() - t) * 1e3

    elapsed_ms = (time.perf_counter() - t0) * 1e3
    return {
        "n_dmus": len(ids),
        "n_inputs": int(X.shape[1]),
        "n_outputs": int(Y.shape[1]),
        "n_periods": len(data["periods"]),
        "seed": seed,
        "deterministic_rng": deterministic_rng,
        "elapsed_ms": elapsed_ms,
        "stage_ms": {
            "ccr_input_ms": ccr_in_ms,
            "ccr_output_ms": ccr_out_ms,
            "bcc_input_ms": bcc_in_ms,
            "bcc_output_ms": bcc_out_ms,
            "banker_rts_ms": banker_rts_ms,
            "malmquist_both_ms": malm_ms,
            "bootstrap_sw98_ms": sw98_ms,
            "truncreg_sw07_ms": sw07_ms,
        },
        "ccr_input": ccr_in,
        "ccr_output": ccr_out,
        "bcc_input": bcc_in,
        "bcc_output": bcc_out,
        "banker_rts_test": b_rts,
        "malmquist_output": malm_out,
        "malmquist_input": malm_in,
        "bootstrap_sw98_vrs_input": sw98,
        "trunc_reg_mle": trunc_mle,
        "sw07_algorithm1": sw07_a1,
        "sw07_algorithm2": sw07_a2,
    }


def run_scale_bench(
    data: dict[str, Any],
    runs: int,
    boot_reps: int,
    l1_reps: int,
    l2_reps: int,
    seed: int,
) -> dict[str, Any]:
    X, Y, Z, ids = data["x"], data["y"], data["z"], data["ids"]
    cov_names = data["cov_names"]

    det_totals, ccr_list, bcc_list, banker_list, malm_list = [], [], [], [], []
    last_ccr = last_bcc = last_malm = None
    for _ in range(runs):
        t_all = time.perf_counter()

        t = time.perf_counter()
        last_ccr = solve_dea_full(X, Y, ids, "input", "crs", compute_slacks=True, compute_rts=False)
        ccr_ms = (time.perf_counter() - t) * 1e3

        t = time.perf_counter()
        last_bcc = solve_dea_full(X, Y, ids, "input", "vrs", compute_slacks=True, compute_rts=True)
        bcc_ms = (time.perf_counter() - t) * 1e3

        t = time.perf_counter()
        _ = banker_rts_test(X, Y, "input")
        banker_ms = (time.perf_counter() - t) * 1e3

        t = time.perf_counter()
        last_malm = solve_malmquist(data["panel"], data["periods"], "output", decompose_vrs=True)
        malm_ms = (time.perf_counter() - t) * 1e3

        det_totals.append((time.perf_counter() - t_all) * 1e3)
        ccr_list.append(ccr_ms)
        bcc_list.append(bcc_ms)
        banker_list.append(banker_ms)
        malm_list.append(malm_ms)

    # Run SW98 bootstrap and SW07 Alg #2 once to avoid multi-minute waits on N=1,000 HiGHS.
    t = time.perf_counter()
    last_sw98 = simar_wilson_1998_bootstrap(
        X, Y, ids, reps=boot_reps, seed=seed, alpha=0.05, orientation="input", rts="vrs",
        deterministic_rng=False,
    )
    med_boot_ms = float((time.perf_counter() - t) * 1e3)
    boot_times = [med_boot_ms]

    t = time.perf_counter()
    last_sw07 = simar_wilson_2007_algorithm2(
        X, Y, Z, cov_names, l1_reps=l1_reps, l2_reps=l2_reps, seed=seed + 1,
        deterministic_rng=False,
    )
    sw07_ms = (time.perf_counter() - t) * 1e3

    assert last_ccr is not None and last_bcc is not None and last_malm is not None
    assert last_sw98 is not None
    ms_per_boot_rep = med_boot_ms / float(boot_reps)

    return {
        "n_dmus": len(ids),
        "n_inputs": int(X.shape[1]),
        "n_outputs": int(Y.shape[1]),
        "n_periods": len(data["periods"]),
        "runs": runs,
        "deterministic_runs_ms": det_totals,
        "deterministic_median_ms": float(np.median(det_totals)),
        "stage_median_ms": {
            "ccr_ms": float(np.median(ccr_list)),
            "bcc_ms": float(np.median(bcc_list)),
            "banker_rts_ms": float(np.median(banker_list)),
            "malmquist_ms": float(np.median(malm_list)),
            "bootstrap_sw98_ms": med_boot_ms,
            "truncreg_sw07_ms": float(sw07_ms),
        },
        "bootstrap_reps_measured": boot_reps,
        "bootstrap_runs_ms": boot_times,
        "bootstrap_ms_per_rep": ms_per_boot_rep,
        "bootstrap_projected_b1000_ms": ms_per_boot_rep * 1000.0,
        "sw07_l1_measured": l1_reps,
        "sw07_l2_measured": l2_reps,
        "estimates": {
            "ccr_mean_score": last_ccr["mean_score"],
            "ccr_n_strongly_efficient": last_ccr["n_strongly_efficient"],
            "bcc_mean_score": last_bcc["mean_score"],
            "bcc_n_strongly_efficient": last_bcc["n_strongly_efficient"],
            "malmquist_geom_mean_tfp": last_malm["overall_geom_mean_tfp"],
            "malmquist_geom_mean_ec": last_malm["overall_geom_mean_ec"],
            "malmquist_geom_mean_tc": last_malm["overall_geom_mean_tc"],
            "sw98_bandwidth": last_sw98["bandwidth_used"],
            "sw98_mean_bias_corrected_score": last_sw98["mean_bias_corrected_score"],
            "sw98_mean_bias": last_sw98["mean_bias"],
            "sw07_stage2_log_likelihood": last_sw07["stage2_log_likelihood"],
            "sw07_coefficients": last_sw07["coefficients"],
        },
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Independent Python DEA/Malmquist/SW benchmark")
    ap.add_argument("--parity-csv", type=Path, default=repo_root / "benchmarks/data/parity.csv")
    ap.add_argument("--scale-csv", type=Path, default=repo_root / "benchmarks/data/scale.csv")
    ap.add_argument("--output", type=Path, default=repo_root / "benchmarks/python_results.json")
    ap.add_argument("--parity-reps", type=int, default=200)
    ap.add_argument("--parity-l1", type=int, default=50)
    ap.add_argument("--parity-l2", type=int, default=200)
    ap.add_argument("--scale-reps", type=int, default=5)
    ap.add_argument("--scale-l1", type=int, default=5)
    ap.add_argument("--scale-l2", type=int, default=100)
    ap.add_argument("--scale-runs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--deterministic-rng", action="store_true")
    ap.add_argument("--no-scale", action="store_true")
    args = ap.parse_args()

    parity_data = load_panel_csv(args.parity_csv)
    parity_res = run_parity_suite(
        parity_data,
        reps=args.parity_reps,
        l1_reps=args.parity_l1,
        l2_reps=args.parity_l2,
        seed=args.seed,
        deterministic_rng=args.deterministic_rng,
    )

    scale_res = None
    if not args.no_scale:
        scale_data = load_panel_csv(args.scale_csv)
        scale_res = run_scale_bench(
            scale_data,
            runs=args.scale_runs,
            boot_reps=args.scale_reps,
            l1_reps=args.scale_l1,
            l2_reps=args.scale_l2,
            seed=args.seed,
        )

    payload = {
        "engine": "python_scipy_highs",
        "solver": "scipy.optimize.linprog(highs-ds/highs) + scipy.optimize.minimize(trust-ncg/BFGS)",
        "peak_rss_mb": peak_rss_mb(),
        "scale_ms_median": float(scale_res["deterministic_median_ms"]) if scale_res else None,
        "parity": parity_res,
        "scale": scale_res,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    summary = {
        "output": str(args.output),
        "peak_rss_mb": payload["peak_rss_mb"],
        "scale_ms_median": payload["scale_ms_median"],
        "parity_elapsed_ms": parity_res["elapsed_ms"],
        "parity_stage_ms": parity_res["stage_ms"],
        "scale_deterministic_median_ms": scale_res["deterministic_median_ms"] if scale_res else None,
        "scale_stage_median_ms": scale_res["stage_median_ms"] if scale_res else None,
        "scale_bootstrap_reps_measured": scale_res["bootstrap_reps_measured"] if scale_res else None,
        "scale_bootstrap_projected_b1000_ms": (
            scale_res["bootstrap_projected_b1000_ms"] if scale_res else None
        ),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
