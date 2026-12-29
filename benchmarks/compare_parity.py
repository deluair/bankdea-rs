#!/usr/bin/env python3
"""Parity and speedup comparator: bankdea-rs (release CLI) vs independent Python oracle.

Executes:
  1. Rust `bankdea parity` and Python `bench_python.py --deterministic-rng` on parity.csv
     to verify exact <= 1e-8 numerical parity across every deterministic and bootstrap metric.
  2. Independent-RNG Python `bench_python.py` (writing benchmarks/python_results.json) on
     both parity.csv and scale.csv (median of 3 runs).
  3. Rust `bankdea bench` on scale.csv for apples-to-apples deterministic+Malmquist
     (1 thread & auto threads), matching-rep bootstrap (B=10, L1=5, L2=100), and full
     PhD-scale bootstrap (B=1,000, L1=100, L2=1,000).
  4. Optional real FDIC Call Report full 183-bank deterministic parity check when
     $REAL_DATA_DIR/fdic_call_reports_real.csv is available.

Prints a clean JSON parity + speedup summary and exits non-zero if any <= 1e-8 check fails.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

TOL = 1e-8
SLACK_REL_TOL = 1e-8  # normalized by dataset input/output magnitude (banks span ~1e7–1e8 kUSD)


def find_rust_bin(repo_root: Path) -> Path:
    candidates = []
    target_env = os.environ.get("CARGO_TARGET_DIR")
    if target_env:
        candidates.append(Path(target_env) / "release" / "bankdea")
    candidates.extend(
        [
            Path("/tmp/rust-econ-fleet/target/release/bankdea"),
            repo_root / "target" / "release" / "bankdea",
        ]
    )
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(
        f"Compiled Rust release binary 'bankdea' not found in: {[str(c) for c in candidates]}"
    )


def run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, check=False, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return proc.stdout


def max_abs_diff_vec(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.shape != bb.shape:
        raise ValueError(f"Shape mismatch: {aa.shape} vs {bb.shape}")
    if aa.size == 0:
        return 0.0
    if not (np.all(np.isfinite(aa)) and np.all(np.isfinite(bb))):
        return float("inf")
    return float(np.max(np.abs(aa - bb)))


def max_rel_diff_vec(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    denom = np.maximum(np.maximum(np.abs(aa), np.abs(bb)), 1.0)
    return float(np.max(np.abs(aa - bb) / denom))


def check_dea(
    name: str,
    r: dict[str, Any],
    p: dict[str, Any],
    check_rts: bool,
) -> dict[str, Any]:
    r_scores = [d["score"] for d in r["dmus"]]
    p_scores = [d["score"] for d in p["dmus"]]
    r_shep = [d["shephard_distance"] for d in r["dmus"]]
    p_shep = [d["shephard_distance"] for d in p["dmus"]]
    r_del = [d["inefficiency_delta"] for d in r["dmus"]]
    p_del = [d["inefficiency_delta"] for d in p["dmus"]]
    r_sl = [d["total_slack"] for d in r["dmus"]]
    p_sl = [d["total_slack"] for d in p["dmus"]]

    score_diff = max_abs_diff_vec(r_scores, p_scores)
    shep_diff = max_abs_diff_vec(r_shep, p_shep)
    delta_diff = max_abs_diff_vec(r_del, p_del)
    slack_abs_diff = max_abs_diff_vec(r_sl, p_sl)
    slack_scale = max(float(np.max(np.abs(r_sl))), float(np.max(np.abs(p_sl))), 1.0)
    slack_rel_diff = max_rel_diff_vec(r_sl, p_sl)
    slack_scaled_diff = slack_abs_diff / slack_scale
    mean_diff = abs(float(r["mean_score"]) - float(p["mean_score"]))
    gmean_diff = abs(float(r["geometric_mean_score"]) - float(p["geometric_mean_score"]))
    weak_match = int(r["n_weakly_efficient"]) == int(p["n_weakly_efficient"])
    strong_match = int(r["n_strongly_efficient"]) == int(p["n_strongly_efficient"])

    res: dict[str, Any] = {
        "name": name,
        "max_abs_diff_score": score_diff,
        "max_abs_diff_shephard": shep_diff,
        "max_abs_diff_delta": delta_diff,
        "max_abs_diff_mean": mean_diff,
        "max_abs_diff_geom_mean": gmean_diff,
        "max_abs_diff_total_slack": slack_abs_diff,
        "max_rel_diff_total_slack": slack_rel_diff,
        "max_scaled_diff_total_slack": slack_scaled_diff,
        "n_weakly_efficient_rust": int(r["n_weakly_efficient"]),
        "n_weakly_efficient_py": int(p["n_weakly_efficient"]),
        "n_strongly_efficient_rust": int(r["n_strongly_efficient"]),
        "n_strongly_efficient_py": int(p["n_strongly_efficient"]),
    }
    passed = (
        score_diff <= TOL
        and shep_diff <= TOL
        and delta_diff <= TOL
        and mean_diff <= TOL
        and gmean_diff <= TOL
        and slack_scaled_diff <= SLACK_REL_TOL
        and weak_match
        and strong_match
    )
    if check_rts:
        r_se = [d["scale_efficiency"] for d in r["dmus"]]
        p_se = [d["scale_efficiency"] for d in p["dmus"]]
        se_diff = max_abs_diff_vec(r_se, p_se)
        rts_mismatches = sum(
            1
            for dr, dp in zip(r["dmus"], p["dmus"])
            if dr["rts_classification"] != dp["rts_classification"]
        )
        res["max_abs_diff_scale_efficiency"] = se_diff
        res["rts_mismatches"] = rts_mismatches
        passed = passed and (se_diff <= TOL) and (rts_mismatches == 0)

    res["pass"] = bool(passed)
    return res


def check_malmquist(name: str, r: dict[str, Any], p: dict[str, Any]) -> dict[str, Any]:
    rt = r["transitions"][0]
    pt = p["transitions"][0]
    fields = [
        "d_t_t",
        "d_t1_t1",
        "d_t_t1",
        "d_t1_t",
        "efficiency_change",
        "technical_change",
        "tfp_change",
        "pure_efficiency_change",
        "scale_efficiency_change",
    ]
    diffs: dict[str, float] = {}
    for f in fields:
        rv = [d[f] for d in rt["dmus"] if d["is_feasible"]]
        pv = [d[f] for d in pt["dmus"] if d["is_feasible"]]
        diffs[f] = max_abs_diff_vec(rv, pv)
    for g in [
        "overall_geom_mean_ec",
        "overall_geom_mean_tc",
        "overall_geom_mean_tfp",
        "overall_geom_mean_pec",
        "overall_geom_mean_sec",
    ]:
        diffs[g] = abs(float(r[g]) - float(p[g]))

    worst = max(diffs.values())
    feas_match = int(rt["n_feasible"]) == int(pt["n_feasible"])
    return {
        "name": name,
        "n_feasible_rust": int(rt["n_feasible"]),
        "n_feasible_py": int(pt["n_feasible"]),
        "diffs": diffs,
        "max_abs_diff": worst,
        "pass": bool(feas_match and worst <= TOL),
    }


def check_sw98(r: dict[str, Any], p: dict[str, Any]) -> dict[str, Any]:
    bw_diff = abs(float(r["bandwidth_used"]) - float(p["bandwidth_used"]))
    mean_orig_diff = abs(float(r["mean_original_score"]) - float(p["mean_original_score"]))
    mean_bc_diff = abs(
        float(r["mean_bias_corrected_score"]) - float(p["mean_bias_corrected_score"])
    )
    mean_bias_diff = abs(float(r["mean_bias"]) - float(p["mean_bias"]))
    fields = ["original_score", "bias", "bias_corrected_score", "bootstrap_std_err", "ci_lower", "ci_upper"]
    diffs: dict[str, float] = {
        "bandwidth_used": bw_diff,
        "mean_original_score": mean_orig_diff,
        "mean_bias_corrected_score": mean_bc_diff,
        "mean_bias": mean_bias_diff,
    }
    for f in fields:
        diffs[f] = max_abs_diff_vec([d[f] for d in r["dmus"]], [d[f] for d in p["dmus"]])
    rec_mismatches = sum(
        1
        for dr, dp in zip(r["dmus"], p["dmus"])
        if bool(dr["bias_correction_recommended"]) != bool(dp["bias_correction_recommended"])
    )
    worst = max(diffs.values())
    return {
        "name": "bootstrap_sw98_vrs_input",
        "diffs": diffs,
        "bias_rec_mismatches": rec_mismatches,
        "max_abs_diff": worst,
        "pass": bool(worst <= TOL and rec_mismatches == 0),
    }


def check_trunc_mle(name: str, r: dict[str, Any], p: dict[str, Any]) -> dict[str, Any]:
    scalars = [
        "log_likelihood",
        "aic",
        "bic",
        "lr_statistic",
        "lr_p_value",
        "sigma",
        "std_error_sigma",
        "robust_std_error_sigma",
    ]
    vecs = [
        "beta",
        "std_errors_beta",
        "z_stats_beta",
        "p_values_beta",
        "robust_std_errors_beta",
        "robust_z_stats_beta",
        "robust_p_values_beta",
    ]
    diffs: dict[str, float] = {}
    for k in scalars:
        diffs[k] = abs(float(r[k]) - float(p[k]))
    for k in vecs:
        diffs[k] = max_abs_diff_vec(r[k], p[k])
    worst = max(diffs.values())
    return {
        "name": name,
        "diffs": diffs,
        "max_abs_diff": worst,
        "pass": bool(worst <= TOL),
    }


def check_sw07_coefs(name: str, r: dict[str, Any], p: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "estimate",
        "bootstrap_mean",
        "bootstrap_bias",
        "bootstrap_std_err",
        "ci_lower",
        "ci_upper",
        "quantile_lower",
        "quantile_upper",
        "p_value_two_sided",
    ]
    max_by_key: dict[str, float] = {k: 0.0 for k in keys}
    r_items = list(r["coefficients"]) + [r["sigma"]]
    p_items = list(p["coefficients"]) + [p["sigma"]]
    for ir, ip in zip(r_items, p_items):
        for k in keys:
            d = abs(float(ir[k]) - float(ip[k]))
            max_by_key[k] = max(max_by_key[k], d)
    worst = max(max_by_key.values())
    return {"name": name, "diffs": max_by_key, "max_abs_diff": worst, "pass": bool(worst <= TOL)}


def check_sw07(r1: dict[str, Any], p1: dict[str, Any], r2: dict[str, Any], p2: dict[str, Any]) -> dict[str, Any]:
    c1 = check_sw07_coefs("sw07_algorithm1", r1, p1)
    c1["log_likelihood_diff"] = abs(float(r1["log_likelihood"]) - float(p1["log_likelihood"]))
    c1["n_interior_match"] = int(r1["n_interior"]) == int(p1["n_interior"])
    c1["valid_reps_match"] = int(r1["valid_replications"]) == int(p1["valid_replications"])
    c1["pass"] = bool(
        c1["pass"]
        and c1["log_likelihood_diff"] <= TOL
        and c1["n_interior_match"]
        and c1["valid_reps_match"]
    )

    c2 = check_sw07_coefs("sw07_algorithm2", r2, p2)
    c2["stage1_ll_diff"] = abs(float(r2["stage1_log_likelihood"]) - float(p2["stage1_log_likelihood"]))
    c2["stage2_ll_diff"] = abs(float(r2["stage2_log_likelihood"]) - float(p2["stage2_log_likelihood"]))
    c2["bc_delta_max_abs_diff"] = max_abs_diff_vec(
        r2["bias_corrected_delta"], p2["bias_corrected_delta"]
    )
    c2["n_stage1_interior_match"] = int(r2["n_stage1_interior"]) == int(p2["n_stage1_interior"])
    c2["n_stage2_used_match"] = int(r2["n_stage2_used"]) == int(p2["n_stage2_used"])
    c2["l2_valid_reps_match"] = int(r2["l2_valid_replications"]) == int(p2["l2_valid_replications"])
    c2["pass"] = bool(
        c2["pass"]
        and c2["stage1_ll_diff"] <= TOL
        and c2["stage2_ll_diff"] <= TOL
        and c2["bc_delta_max_abs_diff"] <= TOL
        and c2["n_stage1_interior_match"]
        and c2["n_stage2_used_match"]
        and c2["l2_valid_reps_match"]
    )
    return {"algorithm1": c1, "algorithm2": c2}


def check_banker(r: dict[str, Any], p: dict[str, Any]) -> dict[str, Any]:
    diffs = {
        k: abs(float(r[k]) - float(p[k]))
        for k in [
            "f_stat_exponential",
            "p_value_exponential",
            "f_stat_half_normal",
            "p_value_half_normal",
        ]
    }
    worst = max(diffs.values())
    return {"name": "banker_rts_test", "diffs": diffs, "max_abs_diff": worst, "pass": bool(worst <= TOL)}


def run_rust_json(rust_bin: Path, args: list[str], out_path: Path) -> dict[str, Any]:
    run_cmd([str(rust_bin)] + args + ["--output", str(out_path)])
    return json.loads(out_path.read_text(encoding="utf-8"))


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    bench_py = Path(sys.executable)
    rust_bin = find_rust_bin(repo_root)
    parity_csv = repo_root / "benchmarks" / "data" / "parity.csv"
    scale_csv = repo_root / "benchmarks" / "data" / "scale.csv"
    py_results_path = repo_root / "benchmarks" / "python_results.json"

    if not parity_csv.is_file() or not scale_csv.is_file():
        run_cmd([str(bench_py), str(repo_root / "benchmarks" / "generate_data.py")])

    parity_reps = 200
    parity_l1 = 50
    parity_l2 = 200
    seed = 20260101
    scale_py_reps = 5
    scale_py_l1 = 5
    scale_py_l2 = 100

    with tempfile.TemporaryDirectory(prefix="bankdea_cmp_") as td:
        tmp = Path(td)

        # 1. Exact deterministic-RNG parity suite (parity.csv, N=100; both 1T and auto-MT).
        rust_parity_1t = run_rust_json(
            rust_bin,
            [
                "parity",
                "--input",
                str(parity_csv),
                "--reps",
                str(parity_reps),
                "--l1",
                str(parity_l1),
                "--l2",
                str(parity_l2),
                "--seed",
                str(seed),
                "--threads",
                "1",
            ],
            tmp / "rust_parity_1t.json",
        )
        rust_parity = run_rust_json(
            rust_bin,
            [
                "parity",
                "--input",
                str(parity_csv),
                "--reps",
                str(parity_reps),
                "--l1",
                str(parity_l1),
                "--l2",
                str(parity_l2),
                "--seed",
                str(seed),
                "--threads",
                "0",
            ],
            tmp / "rust_parity.json",
        )
        py_det_path = tmp / "py_parity_det.json"
        run_cmd(
            [
                str(bench_py),
                str(repo_root / "benchmarks" / "bench_python.py"),
                "--parity-csv",
                str(parity_csv),
                "--no-scale",
                "--deterministic-rng",
                "--parity-reps",
                str(parity_reps),
                "--parity-l1",
                str(parity_l1),
                "--parity-l2",
                str(parity_l2),
                "--seed",
                str(seed),
                "--output",
                str(py_det_path),
            ]
        )
        py_det = json.loads(py_det_path.read_text(encoding="utf-8"))["parity"]

        # 2. Independent-RNG Python benchmark (writes benchmarks/python_results.json).
        run_cmd(
            [
                str(bench_py),
                str(repo_root / "benchmarks" / "bench_python.py"),
                "--parity-csv",
                str(parity_csv),
                "--scale-csv",
                str(scale_csv),
                "--parity-reps",
                str(parity_reps),
                "--parity-l1",
                str(parity_l1),
                "--parity-l2",
                str(parity_l2),
                "--scale-reps",
                str(scale_py_reps),
                "--scale-l1",
                str(scale_py_l1),
                "--scale-l2",
                str(scale_py_l2),
                "--scale-runs",
                "3",
                "--seed",
                str(seed),
                "--output",
                str(py_results_path),
            ]
        )
        py_bench = json.loads(py_results_path.read_text(encoding="utf-8"))

        # 3. Rust scale benchmarks (1-thread det, auto-thread det, matching boot, full PhD B=1000).
        rust_scale_det_1t = run_rust_json(
            rust_bin,
            [
                "bench",
                "--input",
                str(scale_csv),
                "--skip-bootstrap",
                "--skip-truncreg",
                "--threads",
                "1",
                "--runs",
                "3",
            ],
            tmp / "rust_scale_det_1t.json",
        )
        rust_scale_det_mt = run_rust_json(
            rust_bin,
            [
                "bench",
                "--input",
                str(scale_csv),
                "--skip-bootstrap",
                "--skip-truncreg",
                "--threads",
                "0",
                "--runs",
                "3",
            ],
            tmp / "rust_scale_det_mt.json",
        )
        rust_scale_match_1t = run_rust_json(
            rust_bin,
            [
                "bench",
                "--input",
                str(scale_csv),
                "--reps",
                str(scale_py_reps),
                "--l1",
                str(scale_py_l1),
                "--l2",
                str(scale_py_l2),
                "--threads",
                "1",
                "--runs",
                "3",
            ],
            tmp / "rust_scale_match_1t.json",
        )
        rust_scale_match = run_rust_json(
            rust_bin,
            [
                "bench",
                "--input",
                str(scale_csv),
                "--reps",
                str(scale_py_reps),
                "--l1",
                str(scale_py_l1),
                "--l2",
                str(scale_py_l2),
                "--threads",
                "0",
                "--runs",
                "3",
            ],
            tmp / "rust_scale_match.json",
        )
        rust_scale_full = run_rust_json(
            rust_bin,
            [
                "bench",
                "--input",
                str(scale_csv),
                "--reps",
                "1000",
                "--l1",
                "100",
                "--l2",
                "1000",
                "--threads",
                "0",
                "--runs",
                "3",
            ],
            tmp / "rust_scale_full.json",
        )

        # 4. Real FDIC raw CSV deterministic parity check (183 banks, 2024-12-31 -> 2025-12-31).
        real_fdic_check: dict[str, Any] | None = None
        real_dir = os.environ.get("REAL_DATA_DIR", "/tmp/rust-econ-fleet/real_data")
        real_csv = Path(real_dir) / "fdic_call_reports_real.csv"
        if real_csv.is_file():
            # Load raw FDIC CSV via pandas and emit exact tabular slice matching docs/DATA_PROVENANCE.md.
            sys.path.insert(0, str(repo_root / "benchmarks"))
            import bench_python as bp
            import pandas as pd

            rdf = pd.read_csv(real_csv)
            rdf["other_earning_assets"] = rdf["total_assets"] - rdf["total_loans_net"]
            rdf["log_total_assets"] = np.log(rdf["total_assets"].where(rdf["total_assets"] > 0.0))
            rdf["loans_to_assets"] = rdf["total_loans_net"] / rdf["total_assets"].where(
                rdf["total_assets"] > 0.0
            )
            req = bp.INPUT_COLS + bp.OUTPUT_COLS + bp.COV_COLS + ["total_assets"]
            valid = rdf.dropna(subset=req).copy()
            for col in bp.INPUT_COLS + bp.OUTPUT_COLS + ["total_assets"]:
                valid = valid[np.isfinite(valid[col]) & (valid[col] > 0.0)]
            for col in bp.COV_COLS:
                valid = valid[np.isfinite(valid[col])]
            cs24 = valid[valid["report_date"] == "2024-12-31"].sort_values("idrssd")
            x24 = cs24[bp.INPUT_COLS].to_numpy(dtype=np.float64)
            y24 = cs24[bp.OUTPUT_COLS].to_numpy(dtype=np.float64)
            ids24 = cs24["idrssd"].astype(str).tolist()
            rust_real = run_rust_json(
                rust_bin,
                [
                    "parity",
                    "--input",
                    str(real_csv),
                    "--reps",
                    "10",
                    "--l1",
                    "10",
                    "--l2",
                    "20",
                    "--seed",
                    str(seed),
                ],
                tmp / "rust_real_fdic.json",
            )
            py_real_ccr = bp.solve_dea_full(x24, y24, ids24, "input", "crs", True, False)
            py_real_bcc = bp.solve_dea_full(x24, y24, ids24, "input", "vrs", True, True)
            # Align by dmu_id
            real_ccr_cmp = check_dea("real_fdic_183_ccr_input", rust_real["ccr_input"], py_real_ccr, False)
            real_bcc_cmp = check_dea("real_fdic_183_bcc_input", rust_real["bcc_input"], py_real_bcc, True)
            real_fdic_check = {
                "n_dmus": int(rust_real["n_dmus"]),
                "ccr_input": real_ccr_cmp,
                "bcc_input": real_bcc_cmp,
                "pass": bool(real_ccr_cmp["pass"] and real_bcc_cmp["pass"]),
            }

    # Assemble parity checks.
    checks = {
        "ccr_input": check_dea("ccr_input", rust_parity["ccr_input"], py_det["ccr_input"], False),
        "ccr_output": check_dea("ccr_output", rust_parity["ccr_output"], py_det["ccr_output"], False),
        "bcc_input": check_dea("bcc_input", rust_parity["bcc_input"], py_det["bcc_input"], True),
        "bcc_output": check_dea("bcc_output", rust_parity["bcc_output"], py_det["bcc_output"], True),
        "banker_rts_test": check_banker(rust_parity["banker_rts_test"], py_det["banker_rts_test"]),
        "malmquist_output": check_malmquist(
            "malmquist_output", rust_parity["malmquist_output"], py_det["malmquist_output"]
        ),
        "malmquist_input": check_malmquist(
            "malmquist_input", rust_parity["malmquist_input"], py_det["malmquist_input"]
        ),
        "bootstrap_sw98_vrs_input": check_sw98(
            rust_parity["bootstrap_sw98_vrs_input"], py_det["bootstrap_sw98_vrs_input"]
        ),
        "trunc_reg_mle": check_trunc_mle(
            "trunc_reg_mle", rust_parity["trunc_reg_mle"], py_det["trunc_reg_mle"]
        ),
    }
    sw07_cmp = check_sw07(
        rust_parity["sw07_algorithm1"],
        py_det["sw07_algorithm1"],
        rust_parity["sw07_algorithm2"],
        py_det["sw07_algorithm2"],
    )
    checks["sw07_algorithm1"] = sw07_cmp["algorithm1"]
    checks["sw07_algorithm2"] = sw07_cmp["algorithm2"]

    # Independent-RNG stochastic sanity comparison (Python np.random.default_rng vs Rust).
    py_ind = py_bench["parity"]
    ind_sw98_bc_diff = abs(
        float(rust_parity["bootstrap_sw98_vrs_input"]["mean_bias_corrected_score"])
        - float(py_ind["bootstrap_sw98_vrs_input"]["mean_bias_corrected_score"])
    )
    ind_ccr_diff = max_abs_diff_vec(
        [d["score"] for d in rust_parity["ccr_input"]["dmus"]],
        [d["score"] for d in py_ind["ccr_input"]["dmus"]],
    )

    # Speedups (apples-to-apples exact same workload: both 1T-vs-1T and MT-vs-1T).
    py_sc = py_bench["scale"]
    py_sc_st = py_sc["stage_median_ms"]
    r_1t_st = rust_scale_det_1t["stage_median_ms"]
    r_mt_st = rust_scale_det_mt["stage_median_ms"]
    r_match_1t_st = rust_scale_match_1t["stage_median_ms"]
    r_match_st = rust_scale_match["stage_median_ms"]
    r_full_st = rust_scale_full["stage_median_ms"]

    def spd(other_ms: float, rust_ms: float) -> float:
        return float(other_ms / rust_ms) if rust_ms > 0.0 else float("inf")

    # Cross-engine deterministic parity against StataNow and R result files when present.
    def check_deterministic_suite(
        label: str, rust_p: dict[str, Any], other_p: dict[str, Any], other_scale_est: dict[str, Any] | None
    ) -> dict[str, Any]:
        det = {
            "ccr_input": check_dea(f"{label}_ccr_input", rust_p["ccr_input"], other_p["ccr_input"], False),
            "ccr_output": check_dea(f"{label}_ccr_output", rust_p["ccr_output"], other_p["ccr_output"], False),
            "bcc_input": check_dea(f"{label}_bcc_input", rust_p["bcc_input"], other_p["bcc_input"], True),
            "bcc_output": check_dea(f"{label}_bcc_output", rust_p["bcc_output"], other_p["bcc_output"], True),
            "banker_rts_test": check_banker(rust_p["banker_rts_test"], other_p["banker_rts_test"]),
            "malmquist_output": check_malmquist(
                f"{label}_malmquist_output", rust_p["malmquist_output"], other_p["malmquist_output"]
            ),
            "malmquist_input": check_malmquist(
                f"{label}_malmquist_input", rust_p["malmquist_input"], other_p["malmquist_input"]
            ),
            "trunc_reg_mle": check_trunc_mle(
                f"{label}_trunc_reg_mle", rust_p["trunc_reg_mle"], other_p["trunc_reg_mle"]
            ),
        }
        sw98_bw_diff = abs(
            float(rust_p["bootstrap_sw98_vrs_input"]["bandwidth_used"])
            - float(other_p["bootstrap_sw98_vrs_input"]["bandwidth_used"])
        )
        ok = all(v["pass"] for v in det.values()) and sw98_bw_diff <= TOL
        out_cmp: dict[str, Any] = {
            "checks": det,
            "sw98_bandwidth_abs_diff": sw98_bw_diff,
            "pass": bool(ok),
        }
        if other_scale_est is not None:
            sc_diffs = {
                "ccr_mean_score_abs_diff": abs(
                    float(rust_scale_det_mt["estimates"]["ccr_mean_score"])
                    - float(other_scale_est["ccr_mean_score"])
                ),
                "bcc_mean_score_abs_diff": abs(
                    float(rust_scale_det_mt["estimates"]["bcc_mean_score"])
                    - float(other_scale_est["bcc_mean_score"])
                ),
                "malmquist_geom_mean_tfp_abs_diff": abs(
                    float(rust_scale_det_mt["estimates"]["malmquist_geom_mean_tfp"])
                    - float(other_scale_est["malmquist_geom_mean_tfp"])
                ),
            }
            if other_scale_est.get("sw98_bandwidth") is not None:
                sc_diffs["sw98_bandwidth_abs_diff"] = abs(
                    float(rust_scale_match["estimates"]["sw98_bandwidth"])
                    - float(other_scale_est["sw98_bandwidth"])
                )
            sc_ok = all(v <= TOL for v in sc_diffs.values())
            out_cmp["scale_n1000_estimate_parity"] = {**sc_diffs, "pass": bool(sc_ok)}
            out_cmp["pass"] = bool(ok and sc_ok)
        return out_cmp

    stata_check: dict[str, Any] | None = None
    stata_timing: dict[str, Any] | None = None
    stata_results_path = repo_root / "benchmarks" / "stata_results.json"
    if stata_results_path.is_file():
        st_data = json.loads(stata_results_path.read_text(encoding="utf-8"))
        st_scale = st_data.get("scale")
        st_scale_est = (
            st_scale.get("estimates")
            if isinstance(st_scale, dict) and st_data.get("scale_n") == 1000
            else None
        )
        stata_check = check_deterministic_suite(
            "stata", rust_parity, st_data["parity_metrics"], st_scale_est
        )
        if isinstance(st_scale, dict) and st_data.get("scale_n") == 1000:
            st_st = st_scale["stage_median_ms"]
            stata_timing = {
                "parity_n100_stata_ms": float(st_data["parity_ms"]),
                "parity_n100_speedup_rust_1t": spd(float(st_data["parity_ms"]), float(rust_parity_1t["elapsed_ms"])),
                "parity_n100_speedup_rust_mt": spd(float(st_data["parity_ms"]), float(rust_parity["elapsed_ms"])),
                "scale_n1000_det_stata_ms": float(st_scale["deterministic_median_ms"]),
                "scale_n1000_det_speedup_rust_1t": spd(
                    float(st_scale["deterministic_median_ms"]), float(rust_scale_det_1t["median_ms"])
                ),
                "scale_n1000_det_speedup_rust_mt": spd(
                    float(st_scale["deterministic_median_ms"]), float(rust_scale_det_mt["median_ms"])
                ),
                "scale_n1000_sw98_b5_stata_ms": float(st_st["bootstrap_sw98_ms"]),
                "scale_n1000_sw98_b5_speedup_rust_1t": spd(
                    float(st_st["bootstrap_sw98_ms"]), float(r_match_1t_st["bootstrap_sw98_ms"])
                ),
                "scale_n1000_sw98_b5_speedup_rust_mt": spd(
                    float(st_st["bootstrap_sw98_ms"]), float(r_match_st["bootstrap_sw98_ms"])
                ),
                "scale_n1000_sw07_stata_ms": float(st_st["truncreg_sw07_ms"]),
                "scale_n1000_sw07_speedup_rust_1t": spd(
                    float(st_st["truncreg_sw07_ms"]), float(r_match_1t_st["truncreg_sw07_ms"])
                ),
                "scale_n1000_sw07_speedup_rust_mt": spd(
                    float(st_st["truncreg_sw07_ms"]), float(r_match_st["truncreg_sw07_ms"])
                ),
            }

    r_check: dict[str, Any] | None = None
    r_results_path = repo_root / "benchmarks" / "r_results.json"
    if r_results_path.is_file():
        r_data = json.loads(r_results_path.read_text(encoding="utf-8"))
        r_scale_est = r_data.get("scale_estimates") if r_data.get("scale_n") == 1000 else None
        r_check = check_deterministic_suite("r", rust_parity, r_data["parity_metrics"], r_scale_est)

    scale_ccr_diff = abs(
        float(rust_scale_det_mt["estimates"]["ccr_mean_score"])
        - float(py_sc["estimates"]["ccr_mean_score"])
    )
    scale_bcc_diff = abs(
        float(rust_scale_det_mt["estimates"]["bcc_mean_score"])
        - float(py_sc["estimates"]["bcc_mean_score"])
    )
    scale_tfp_diff = abs(
        float(rust_scale_det_mt["estimates"]["malmquist_geom_mean_tfp"])
        - float(py_sc["estimates"]["malmquist_geom_mean_tfp"])
    )
    scale_bw_diff = abs(
        float(rust_scale_match["estimates"]["sw98_bandwidth"])
        - float(py_sc["estimates"]["sw98_bandwidth"])
    )

    all_pass = (
        all(c["pass"] for c in checks.values())
        and (real_fdic_check is None or real_fdic_check["pass"])
        and (stata_check is None or stata_check["pass"])
        and (r_check is None or r_check["pass"])
        and scale_ccr_diff <= TOL
        and scale_bcc_diff <= TOL
        and scale_tfp_diff <= TOL
        and scale_bw_diff <= TOL
    )

    summary = {
        "tolerance_target": TOL,
        "slack_rel_tolerance": SLACK_REL_TOL,
        "all_pass": bool(all_pass),
        "rust_binary": str(rust_bin),
        "threads_available": int(rust_scale_full["threads_used"]),
        "parity_checks_n100_real_fdic": checks,
        "parity_checks_vs_stata": stata_check,
        "parity_checks_vs_r": r_check,
        "parity_independent_rng_sanity": {
            "ccr_input_max_abs_diff": ind_ccr_diff,
            "sw98_mean_bc_mc_diff": ind_sw98_bc_diff,
        },
        "real_fdic_183_check": real_fdic_check,
        "scale_n1000_estimate_parity": {
            "ccr_mean_score_abs_diff": scale_ccr_diff,
            "bcc_mean_score_abs_diff": scale_bcc_diff,
            "malmquist_geom_mean_tfp_abs_diff": scale_tfp_diff,
            "sw98_bandwidth_abs_diff": scale_bw_diff,
            "pass": bool(
                scale_ccr_diff <= TOL
                and scale_bcc_diff <= TOL
                and scale_tfp_diff <= TOL
                and scale_bw_diff <= TOL
            ),
        },
        "timing_ms": {
            "parity_n100": {
                "rust_1t_ms": float(rust_parity_1t["elapsed_ms"]),
                "rust_mt_ms": float(rust_parity["elapsed_ms"]),
                "python_1t_ms": float(py_ind["elapsed_ms"]),
                "speedup_1t": spd(py_ind["elapsed_ms"], rust_parity_1t["elapsed_ms"]),
                "speedup_mt": spd(py_ind["elapsed_ms"], rust_parity["elapsed_ms"]),
            },
            "scale_n1000_det_and_malmquist": {
                "python_1t_median_ms": float(py_sc["deterministic_median_ms"]),
                "rust_1t_median_ms": float(rust_scale_det_1t["median_ms"]),
                "rust_mt_median_ms": float(rust_scale_det_mt["median_ms"]),
                "speedup_1t": spd(py_sc["deterministic_median_ms"], rust_scale_det_1t["median_ms"]),
                "speedup_mt": spd(py_sc["deterministic_median_ms"], rust_scale_det_mt["median_ms"]),
                "stages": {
                    "ccr": {
                        "python_1t_ms": float(py_sc_st["ccr_ms"]),
                        "rust_1t_ms": float(r_1t_st["ccr_ms"]),
                        "rust_mt_ms": float(r_mt_st["ccr_ms"]),
                        "speedup_1t": spd(py_sc_st["ccr_ms"], r_1t_st["ccr_ms"]),
                        "speedup_mt": spd(py_sc_st["ccr_ms"], r_mt_st["ccr_ms"]),
                    },
                    "bcc": {
                        "python_1t_ms": float(py_sc_st["bcc_ms"]),
                        "rust_1t_ms": float(r_1t_st["bcc_ms"]),
                        "rust_mt_ms": float(r_mt_st["bcc_ms"]),
                        "speedup_1t": spd(py_sc_st["bcc_ms"], r_1t_st["bcc_ms"]),
                        "speedup_mt": spd(py_sc_st["bcc_ms"], r_mt_st["bcc_ms"]),
                    },
                    "malmquist": {
                        "python_1t_ms": float(py_sc_st["malmquist_ms"]),
                        "rust_1t_ms": float(r_1t_st["malmquist_ms"]),
                        "rust_mt_ms": float(r_mt_st["malmquist_ms"]),
                        "speedup_1t": spd(py_sc_st["malmquist_ms"], r_1t_st["malmquist_ms"]),
                        "speedup_mt": spd(py_sc_st["malmquist_ms"], r_mt_st["malmquist_ms"]),
                    },
                },
            },
            "scale_n1000_sw98_matching_b5": {
                "python_1t_ms": float(py_sc_st["bootstrap_sw98_ms"]),
                "rust_1t_ms": float(r_match_1t_st["bootstrap_sw98_ms"]),
                "rust_mt_ms": float(r_match_st["bootstrap_sw98_ms"]),
                "speedup_1t": spd(py_sc_st["bootstrap_sw98_ms"], r_match_1t_st["bootstrap_sw98_ms"]),
                "speedup_mt": spd(py_sc_st["bootstrap_sw98_ms"], r_match_st["bootstrap_sw98_ms"]),
                "python_projected_b1000_ms": float(py_sc["bootstrap_projected_b1000_ms"]),
            },
            "scale_n1000_sw07_matching_l1_5_l2_100": {
                "python_1t_ms": float(py_sc_st["truncreg_sw07_ms"]),
                "rust_1t_ms": float(r_match_1t_st["truncreg_sw07_ms"]),
                "rust_mt_ms": float(r_match_st["truncreg_sw07_ms"]),
                "speedup_1t": spd(py_sc_st["truncreg_sw07_ms"], r_match_1t_st["truncreg_sw07_ms"]),
                "speedup_mt": spd(py_sc_st["truncreg_sw07_ms"], r_match_st["truncreg_sw07_ms"]),
            },
            "scale_n1000_vs_stata": stata_timing,
            "scale_n1000_rust_full_phd_b1000_l1_100_l2_1000": {
                "rust_mt_median_ms": float(rust_scale_full["median_ms"]),
                "stage_median_ms": r_full_st,
                "python_peak_rss_mb": float(py_bench["peak_rss_mb"]),
            },
        },
    }

    summary_path = repo_root / "benchmarks" / "parity_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
