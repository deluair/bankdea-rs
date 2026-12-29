"""Zero-extra-crate Python wrapper for the compiled ``bankdea`` Rust CLI binary.

Provides automatic temporary CSV/JSON marshaling and typed NumPy array results
for Economics and Finance researchers running:

- **CCR / BCC / NIRS / NDRS DEA** (radial scores, exact Stage 2 slacks,
  multipliers, peer weights, scale efficiency, and FGL returns-to-scale)
- **Fare-Grosskopf-Norris-Zhang (1994) Malmquist TFP** (2-way EC x TC and
  3-way VRS PEC x SEC x TC decompositions)
- **Simar & Wilson (1998)** smoothed homogeneous bootstrap bias correction
- **Simar & Wilson (2007)** Algorithms #1 and #2 truncated-normal regression
- **Full end-to-end ``estimate``** pipeline on tabular or FDIC Call Report CSVs

Only the Python standard library and ``numpy`` are required.

Quick Example & Doctest
-----------------------
>>> import numpy as np
>>> from bankdea_py import dea, malmquist, bootstrap
>>> X = np.array([
...     [100.0, 10.0],
...     [120.0, 14.0],
...     [ 80.0,  9.0],
...     [150.0, 18.0],
...     [110.0, 11.0],
... ])
>>> Y = np.array([
...     [ 75.0, 20.0],
...     [ 82.0, 22.0],
...     [ 60.0, 18.0],
...     [110.0, 28.0],
...     [ 72.0, 19.0],
... ])
>>> res = dea(X, Y, rts="vrs", orientation="input", scale_rts=True, threads=1)
>>> res.scores.shape, res.scores.dtype
((5,), dtype('float64'))
>>> bool(np.all((res.scores > 0.0) & (res.scores <= 1.0 + 1e-9)))
True
>>> int(res.n_strongly_efficient)
3
>>> np.round(res.scores, 4).tolist()
[1.0, 0.92, 1.0, 1.0, 0.8909]
>>> boot = bootstrap(X, Y, rts="vrs", reps=50, seed=42, threads=1)
>>> boot.bias_corrected_scores.shape
(5,)
>>> bool(np.all(boot.bias_corrected_scores <= res.scores + 1e-9))
True
>>> X_panel = np.stack([X, X * 1.02], axis=0)
>>> Y_panel = np.stack([Y, Y * 1.07], axis=0)
>>> malm = malmquist(X_panel, Y_panel, orientation="output", threads=1)
>>> round(malm.overall_geom_mean_tfp, 4)
1.049
>>> from bankdea_py import truncreg
>>> rng = np.random.default_rng(7)
>>> X_tr = rng.uniform(50.0, 150.0, size=(30, 2))
>>> Z_tr = rng.normal(size=(30, 1))
>>> eff_tr = np.clip(0.85 - 0.05 * Z_tr[:, 0] + rng.uniform(-0.08, 0.08, 30), 0.55, 1.0)
>>> Y_tr = (X_tr @ np.array([[0.6, 0.3], [0.4, 0.5]])) * eff_tr[:, None]
>>> reg = truncreg(
...     X_tr, Y_tr, Z_tr,
...     covariate_names=["z_size"],
...     algorithm=2, l1=20, l2=50, seed=42, threads=1,
... )
>>> reg.covariate_names, reg.beta.shape
(['intercept', 'z_size'], (2,))
>>> bool(np.all(np.isfinite(reg.beta)) and reg.sigma > 0.0)
True
"""

from __future__ import annotations

import csv
import doctest
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "BankdeaClient",
    "BankdeaError",
    "BootstrapResult",
    "DeaResult",
    "EstimateResult",
    "MalmquistResult",
    "TruncRegResult",
    "bootstrap",
    "dea",
    "estimate",
    "find_bankdea_binary",
    "info",
    "malmquist",
    "truncreg",
]


class BankdeaError(RuntimeError):
    """Raised when the underlying ``bankdea`` CLI binary returns a non-zero exit code."""


@dataclass(frozen=True)
class DeaResult:
    """Typed DEA result container with NumPy arrays for per-DMU outputs."""

    orientation: str
    rts: str
    dmu_ids: np.ndarray
    scores: np.ndarray
    shephard_distances: np.ndarray
    inefficiency_delta: np.ndarray
    is_weakly_efficient: np.ndarray
    is_strongly_efficient: np.ndarray
    total_slacks: np.ndarray
    input_slacks: np.ndarray
    output_slacks: np.ndarray
    input_multipliers: np.ndarray
    output_multipliers: np.ndarray
    rts_intercepts: np.ndarray
    scale_efficiency: np.ndarray | None
    rts_classification: np.ndarray | None
    peers: list[list[dict[str, Any]]]
    mean_score: float
    geometric_mean_score: float
    n_weakly_efficient: int
    n_strongly_efficient: int
    raw: dict[str, Any]


@dataclass(frozen=True)
class MalmquistResult:
    """Typed Malmquist TFP index result with period-transition NumPy arrays."""

    orientation: str
    decompose_vrs: bool
    overall_geom_mean_ec: float
    overall_geom_mean_tc: float
    overall_geom_mean_tfp: float
    overall_geom_mean_pec: float | None
    overall_geom_mean_sec: float | None
    from_periods: np.ndarray
    to_periods: np.ndarray
    n_feasible: np.ndarray
    n_infeasible: np.ndarray
    geom_mean_ec: np.ndarray
    geom_mean_tc: np.ndarray
    geom_mean_tfp: np.ndarray
    geom_mean_pec: np.ndarray | None
    geom_mean_sec: np.ndarray | None
    transitions: list[dict[str, Any]]
    raw: dict[str, Any]


@dataclass(frozen=True)
class BootstrapResult:
    """Typed Simar & Wilson (1998) smoothed homogeneous bootstrap result."""

    orientation: str
    rts: str
    bandwidth_used: float
    replications: int
    alpha: float
    seed: int
    mean_original_score: float
    mean_bias_corrected_score: float
    mean_bias: float
    bias_corrected_scores: np.ndarray
    raw: dict[str, Any]


@dataclass(frozen=True)
class TruncRegResult:
    """Typed Simar & Wilson (2007) Algorithm #1 / #2 truncated regression result."""

    algorithm: int
    n_total: int
    n_interior: int
    n_stage2_used: int | None
    l1_replications: int | None
    valid_replications: int
    log_likelihood: float
    covariate_names: list[str]
    beta: np.ndarray
    bootstrap_mean: np.ndarray
    bootstrap_bias: np.ndarray
    bootstrap_std_err: np.ndarray
    ci_lower: np.ndarray
    ci_upper: np.ndarray
    quantile_lower: np.ndarray
    quantile_upper: np.ndarray
    p_values: np.ndarray
    sigma: float
    sigma_std_err: float
    sigma_ci_lower: float
    sigma_ci_upper: float
    sigma_p_value: float
    raw: dict[str, Any]


@dataclass(frozen=True)
class EstimateResult:
    """Typed end-to-end ``bankdea estimate`` pipeline result."""

    input_path: str
    schema_mode: str
    n_dmus: int
    n_inputs: int
    n_outputs: int
    n_periods: int
    n_covariates: int
    threads_used: int
    load_ms: float
    elapsed_ms: float
    stage_elapsed_ms: dict[str, float]
    ccr_mean_score: float
    ccr_scores: np.ndarray
    ccr_total_slacks: np.ndarray
    bcc_mean_score: float
    bcc_scores: np.ndarray
    bcc_total_slacks: np.ndarray
    scale_efficiency: np.ndarray | None
    rts_counts: dict[str, int] | None
    banker_rts_test: dict[str, float]
    malmquist: MalmquistResult | None
    bootstrap_sw98: BootstrapResult | None
    truncreg_sw07: TruncRegResult | None
    raw: dict[str, Any]


def _exe_names() -> tuple[str, ...]:
    if os.name == "nt":
        return ("bankdea.exe", "bankdea-cli.exe", "bankdea", "bankdea-cli")
    return ("bankdea", "bankdea-cli")


def find_bankdea_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled ``bankdea`` Rust executable.

    Resolution order:
    1. Explicit ``binary`` path argument.
    2. ``BANKDEA_BIN`` environment variable.
    3. ``CARGO_TARGET_DIR/{release,debug}/bankdea``.
    4. Repository-relative ``target/{release,debug}/bankdea`` (and parent workspace targets).
    5. Current working directory ``target/{release,debug}/bankdea``.
    6. ``PATH`` lookup for ``bankdea`` or ``bankdea-cli``.
    """
    if binary is not None:
        p = Path(binary).expanduser().resolve()
        if p.is_file() and os.access(p, os.X_OK):
            return p
        raise FileNotFoundError(f"Explicit bankdea binary is not executable: {p}")

    env_bin = os.environ.get("BANKDEA_BIN")
    if env_bin:
        p = Path(env_bin).expanduser().resolve()
        if p.is_file() and os.access(p, os.X_OK):
            return p
        raise FileNotFoundError(f"BANKDEA_BIN points to a non-executable path: {p}")

    names = _exe_names()
    candidates: list[Path] = []

    target_dir = os.environ.get("CARGO_TARGET_DIR")
    if target_dir:
        td = Path(target_dir).expanduser()
        for profile in ("release", "debug"):
            for name in names:
                candidates.append(td / profile / name)

    here = Path(__file__).resolve()
    repo_root = here.parents[2] if len(here.parents) >= 3 else here.parent
    search_roots = [repo_root, Path.cwd()]
    if len(repo_root.parents) >= 2:
        search_roots.append(repo_root.parents[1])

    for root in search_roots:
        for profile in ("release", "debug"):
            for name in names:
                candidates.append(root / "target" / profile / name)

    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand

    for name in names:
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    raise FileNotFoundError(
        "Compiled 'bankdea' Rust binary not found. Build it with `cargo build --release` "
        "in the bankdea-rs repository, add it to PATH, or set BANKDEA_BIN=/path/to/bankdea."
    )


def _as_2d_float(
    arr: Any,
    name: str,
    *,
    require_nonnegative: bool = False,
) -> tuple[np.ndarray, list[str] | None]:
    col_names: list[str] | None = None
    if hasattr(arr, "columns"):
        col_names = [str(c) for c in arr.columns]
    elif hasattr(arr, "name") and getattr(arr, "name", None) is not None:
        col_names = [str(arr.name)]

    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[:, np.newaxis]
    if mat.ndim != 2:
        raise ValueError(f"'{name}' must be a 1D or 2D numeric array, got shape {mat.shape}")
    if mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError(f"'{name}' must be non-empty, got shape {mat.shape}")
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"'{name}' contains NaN or infinite values")
    if require_nonnegative and np.any(mat < 0.0):
        raise ValueError(f"'{name}' contains negative values; DEA inputs/outputs must be >= 0")
    return mat, col_names


def _resolve_col_names(
    ncols: int,
    explicit: Sequence[str] | None,
    inferred: list[str] | None,
    prefix: str,
) -> list[str]:
    if explicit is not None:
        names = [str(c) for c in explicit]
        if len(names) != ncols:
            raise ValueError(f"Expected {ncols} names for '{prefix}', got {len(names)}")
        return names
    if inferred is not None and len(inferred) == ncols:
        return inferred
    return [f"{prefix}{j + 1}" for j in range(ncols)]


def _sanitize_unique_columns(groups: list[list[str]], reserved: set[str]) -> list[list[str]]:
    """Ensure CSV headers are distinct and contain no commas or reserved collisions."""
    used = set(reserved)
    sanitized: list[list[str]] = []
    for group in groups:
        out: list[str] = []
        for raw in group:
            clean = raw.strip().replace(",", "_").replace("\n", "_").replace("\r", "_")
            if not clean:
                clean = "col"
            cand = clean
            suffix = 2
            while cand in used:
                cand = f"{clean}_{suffix}"
                suffix += 1
            used.add(cand)
            out.append(cand)
        sanitized.append(out)
    return sanitized


def _write_csv(
    path: Path,
    headers: Sequence[str],
    str_cols: list[Sequence[str]],
    num_blocks: list[np.ndarray],
) -> None:
    n_rows = len(str_cols[0]) if str_cols else num_blocks[0].shape[0]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(headers)
        for i in range(n_rows):
            row: list[str] = [col[i] for col in str_cols]
            for blk in num_blocks:
                row.extend(repr(float(v)) for v in blk[i])
            writer.writerow(row)


def _run_cli_json(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, check=False, text=True, capture_output=True)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or "(no diagnostic output)"
        raise BankdeaError(
            f"bankdea exited with status {proc.returncode}: {detail}\n"
            f"Command: {' '.join(cmd)}"
        )
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise BankdeaError(
            f"Failed to parse JSON output from bankdea: {exc}\n"
            f"Stdout snippet: {proc.stdout[:500]!r}"
        ) from exc
    if not isinstance(payload, dict):
        raise BankdeaError(f"Expected JSON object from bankdea, got {type(payload).__name__}")
    return payload


def _opt_float_array(values: Sequence[float | None]) -> np.ndarray:
    return np.array(
        [np.nan if v is None else float(v) for v in values],
        dtype=np.float64,
    )


def _parse_dea_result(payload: dict[str, Any]) -> DeaResult:
    dmus = payload["dmus"]
    dmu_ids = np.array([str(d["dmu_id"]) for d in dmus], dtype=str)
    scores = np.array([float(d["score"]) for d in dmus], dtype=np.float64)
    shephard = np.array([float(d["shephard_distance"]) for d in dmus], dtype=np.float64)
    delta = np.array([float(d["inefficiency_delta"]) for d in dmus], dtype=np.float64)
    weak = np.array([bool(d["is_weakly_efficient"]) for d in dmus], dtype=bool)
    strong = np.array([bool(d["is_strongly_efficient"]) for d in dmus], dtype=bool)
    total_slacks = np.array([float(d["total_slack"]) for d in dmus], dtype=np.float64)
    input_slacks = np.array([d["input_slacks"] for d in dmus], dtype=np.float64)
    output_slacks = np.array([d["output_slacks"] for d in dmus], dtype=np.float64)
    input_mult = np.array([d["input_multipliers"] for d in dmus], dtype=np.float64)
    output_mult = np.array([d["output_multipliers"] for d in dmus], dtype=np.float64)
    rts_intercepts = np.array([float(d["rts_intercept"]) for d in dmus], dtype=np.float64)

    has_se = any(d.get("scale_efficiency") is not None for d in dmus)
    scale_eff = (
        _opt_float_array([d.get("scale_efficiency") for d in dmus]) if has_se else None
    )
    has_rts = any(d.get("rts_classification") is not None for d in dmus)
    rts_cls = (
        np.array(
            ["" if d.get("rts_classification") is None else str(d["rts_classification"]) for d in dmus],
            dtype=str,
        )
        if has_rts
        else None
    )
    peers = [list(d.get("peers", [])) for d in dmus]

    return DeaResult(
        orientation=str(payload["orientation"]),
        rts=str(payload["rts"]),
        dmu_ids=dmu_ids,
        scores=scores,
        shephard_distances=shephard,
        inefficiency_delta=delta,
        is_weakly_efficient=weak,
        is_strongly_efficient=strong,
        total_slacks=total_slacks,
        input_slacks=input_slacks,
        output_slacks=output_slacks,
        input_multipliers=input_mult,
        output_multipliers=output_mult,
        rts_intercepts=rts_intercepts,
        scale_efficiency=scale_eff,
        rts_classification=rts_cls,
        peers=peers,
        mean_score=float(payload["mean_score"]),
        geometric_mean_score=float(payload["geometric_mean_score"]),
        n_weakly_efficient=int(payload["n_weakly_efficient"]),
        n_strongly_efficient=int(payload["n_strongly_efficient"]),
        raw=payload,
    )


def _parse_malmquist_result(payload: dict[str, Any]) -> MalmquistResult:
    trs = payload.get("transitions", [])
    has_pec = any(tr.get("geom_mean_pec") is not None for tr in trs)
    has_sec = any(tr.get("geom_mean_sec") is not None for tr in trs)
    return MalmquistResult(
        orientation=str(payload["orientation"]),
        decompose_vrs=bool(payload["decompose_vrs"]),
        overall_geom_mean_ec=float(payload["overall_geom_mean_ec"]),
        overall_geom_mean_tc=float(payload["overall_geom_mean_tc"]),
        overall_geom_mean_tfp=float(payload["overall_geom_mean_tfp"]),
        overall_geom_mean_pec=(
            None
            if payload.get("overall_geom_mean_pec") is None
            else float(payload["overall_geom_mean_pec"])
        ),
        overall_geom_mean_sec=(
            None
            if payload.get("overall_geom_mean_sec") is None
            else float(payload["overall_geom_mean_sec"])
        ),
        from_periods=np.array([str(tr["from_period"]) for tr in trs], dtype=str),
        to_periods=np.array([str(tr["to_period"]) for tr in trs], dtype=str),
        n_feasible=np.array([int(tr["n_feasible"]) for tr in trs], dtype=np.int64),
        n_infeasible=np.array([int(tr["n_infeasible"]) for tr in trs], dtype=np.int64),
        geom_mean_ec=np.array([float(tr["geom_mean_ec"]) for tr in trs], dtype=np.float64),
        geom_mean_tc=np.array([float(tr["geom_mean_tc"]) for tr in trs], dtype=np.float64),
        geom_mean_tfp=np.array([float(tr["geom_mean_tfp"]) for tr in trs], dtype=np.float64),
        geom_mean_pec=(
            _opt_float_array([tr.get("geom_mean_pec") for tr in trs]) if has_pec else None
        ),
        geom_mean_sec=(
            _opt_float_array([tr.get("geom_mean_sec") for tr in trs]) if has_sec else None
        ),
        transitions=list(trs),
        raw=payload,
    )


def _parse_bootstrap_result(payload: dict[str, Any]) -> BootstrapResult:
    if "bias_corrected_scores" in payload:
        bc_scores = np.array(payload["bias_corrected_scores"], dtype=np.float64)
    elif "dmus" in payload:
        bc_scores = np.array(
            [float(d["bias_corrected_score"]) for d in payload["dmus"]],
            dtype=np.float64,
        )
    else:
        bc_scores = np.array([], dtype=np.float64)
    return BootstrapResult(
        orientation=str(payload["orientation"]),
        rts=str(payload["rts"]),
        bandwidth_used=float(payload["bandwidth_used"]),
        replications=int(payload["replications"]),
        alpha=float(payload["alpha"]),
        seed=int(payload["seed"]),
        mean_original_score=float(payload["mean_original_score"]),
        mean_bias_corrected_score=float(payload["mean_bias_corrected_score"]),
        mean_bias=float(payload["mean_bias"]),
        bias_corrected_scores=bc_scores,
        raw=payload,
    )


def _parse_truncreg_result(payload: dict[str, Any]) -> TruncRegResult:
    alg = int(payload["algorithm"])
    coefs = payload["coefficients"]
    sig = payload["sigma"]
    if alg == 1:
        n_int = int(payload["n_interior"])
        n_s2 = None
        l1_reps = None
        valid_reps = int(payload["valid_replications"])
        ll = float(payload["log_likelihood"])
    else:
        n_int = int(payload["n_stage1_interior"])
        n_s2 = int(payload["n_stage2_used"])
        l1_reps = int(payload["l1_replications"])
        valid_reps = int(payload["l2_valid_replications"])
        ll = float(payload["stage2_log_likelihood"])

    n_total = int(payload.get("n_total", n_s2 if n_s2 is not None else n_int))
    return TruncRegResult(
        algorithm=alg,
        n_total=n_total,
        n_interior=n_int,
        n_stage2_used=n_s2,
        l1_replications=l1_reps,
        valid_replications=valid_reps,
        log_likelihood=ll,
        covariate_names=[str(c["name"]) for c in coefs],
        beta=np.array([float(c["estimate"]) for c in coefs], dtype=np.float64),
        bootstrap_mean=np.array([float(c["bootstrap_mean"]) for c in coefs], dtype=np.float64),
        bootstrap_bias=np.array([float(c["bootstrap_bias"]) for c in coefs], dtype=np.float64),
        bootstrap_std_err=np.array([float(c["bootstrap_std_err"]) for c in coefs], dtype=np.float64),
        ci_lower=np.array([float(c["ci_lower"]) for c in coefs], dtype=np.float64),
        ci_upper=np.array([float(c["ci_upper"]) for c in coefs], dtype=np.float64),
        quantile_lower=np.array([float(c["quantile_lower"]) for c in coefs], dtype=np.float64),
        quantile_upper=np.array([float(c["quantile_upper"]) for c in coefs], dtype=np.float64),
        p_values=np.array([float(c["p_value_two_sided"]) for c in coefs], dtype=np.float64),
        sigma=float(sig["estimate"]),
        sigma_std_err=float(sig["bootstrap_std_err"]),
        sigma_ci_lower=float(sig["ci_lower"]),
        sigma_ci_upper=float(sig["ci_upper"]),
        sigma_p_value=float(sig["p_value_two_sided"]),
        raw=payload,
    )


def info(*, binary: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Return ``bankdea info`` metadata (version, parallelism, solver tolerances).

    >>> meta = info()
    >>> meta["package"]
    'bankdea-cli'
    """
    bin_path = find_bankdea_binary(binary)
    return _run_cli_json([str(bin_path), "info"])


def dea(
    inputs: Any,
    outputs: Any,
    *,
    dmu_ids: Sequence[Any] | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    orientation: str = "input",
    rts: str = "vrs",
    compute_slacks: bool = True,
    scale_rts: bool = False,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> DeaResult:
    """Solve exact two-stage CCR/BCC/NIRS/NDRS DEA via the compiled Rust binary.

    Parameters
    ----------
    inputs : array-like of shape ``(N, m)`` (or ``(N,)``)
        Non-negative input matrix (accepts NumPy arrays, lists, or pandas DataFrames).
    outputs : array-like of shape ``(N, s)`` (or ``(N,)``)
        Non-negative output matrix.
    dmu_ids : sequence of length ``N``, optional
        DMU identifiers (auto-generated as ``DMU_1..DMU_N`` if omitted).
    orientation : ``{"input", "output"}``, default ``"input"``
        Radial envelopment orientation.
    rts : ``{"crs", "vrs", "nirs", "ndrs"}``, default ``"vrs"``
        Returns-to-scale technology assumption.
    compute_slacks : bool, default ``True``
        Solve exact Stage 2 max-slack LPs.
    scale_rts : bool, default ``False``
        Compute scale efficiency and Fare-Grosskopf-Lovell (1985) RTS classification.
    threads : int, default ``0``
        Worker thread count (``0`` = auto-detect via ``available_parallelism``).
    binary : path-like, optional
        Explicit path to the compiled ``bankdea`` executable.
    """
    x_mat, inferred_x = _as_2d_float(inputs, "inputs", require_nonnegative=True)
    y_mat, inferred_y = _as_2d_float(outputs, "outputs", require_nonnegative=True)
    n_dmus = x_mat.shape[0]
    if y_mat.shape[0] != n_dmus:
        raise ValueError(f"Row mismatch: inputs has {n_dmus} rows, outputs has {y_mat.shape[0]}")

    ids = (
        [str(i) for i in dmu_ids]
        if dmu_ids is not None
        else [f"DMU_{i + 1}" for i in range(n_dmus)]
    )
    if len(ids) != n_dmus:
        raise ValueError(f"dmu_ids length ({len(ids)}) must match N ({n_dmus})")

    raw_x_names = _resolve_col_names(x_mat.shape[1], input_names, inferred_x, "x_")
    raw_y_names = _resolve_col_names(y_mat.shape[1], output_names, inferred_y, "y_")
    x_cols, y_cols = _sanitize_unique_columns([raw_x_names, raw_y_names], {"__dmu_id"})

    bin_path = find_bankdea_binary(binary)
    with tempfile.TemporaryDirectory(prefix="bankdea_py_") as tmp_dir:
        csv_path = Path(tmp_dir) / "dea_input.csv"
        _write_csv(csv_path, ["__dmu_id", *x_cols, *y_cols], [ids], [x_mat, y_mat])
        cmd = [
            str(bin_path),
            "dea",
            "--input",
            str(csv_path),
            "--id-col",
            "__dmu_id",
            "--inputs",
            ",".join(x_cols),
            "--outputs",
            ",".join(y_cols),
            "--orientation",
            str(orientation),
            "--rts",
            str(rts),
            "--threads",
            str(int(threads)),
        ]
        if not compute_slacks:
            cmd.append("--no-slacks")
        if scale_rts:
            cmd.append("--scale-rts")
        payload = _run_cli_json(cmd)

    return _parse_dea_result(payload)


def malmquist(
    inputs: Any,
    outputs: Any,
    *,
    dmu_ids: Sequence[Any] | None = None,
    periods: Sequence[Any] | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    orientation: str = "output",
    decompose_vrs: bool = True,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> MalmquistResult:
    """Compute Fare-Grosskopf-Norris-Zhang (1994) Malmquist TFP indices.

    Supports two panel layouts:
    - **3D panel arrays**: ``inputs`` of shape ``(T, N, m)`` and ``outputs`` of shape
      ``(T, N, s)``, with optional ``dmu_ids`` (length ``N``) and ``periods`` (length ``T``).
    - **Stacked long 2D arrays**: ``inputs`` of shape ``(N*T, m)`` and ``outputs`` of shape
      ``(N*T, s)``, with required ``dmu_ids`` (length ``N*T``) and ``periods`` (length ``N*T``).
    """
    x_raw = np.asarray(inputs, dtype=np.float64)
    y_raw = np.asarray(outputs, dtype=np.float64)

    if x_raw.ndim == 3 and y_raw.ndim == 3:
        t_len, n_dmus, m = x_raw.shape
        if y_raw.shape[:2] != (t_len, n_dmus):
            raise ValueError(
                f"3D panel shape mismatch: inputs {x_raw.shape} vs outputs {y_raw.shape}"
            )
        if t_len < 2:
            raise ValueError(f"Malmquist requires at least 2 periods, got T={t_len}")
        if n_dmus == 0 or m == 0 or y_raw.shape[2] == 0:
            raise ValueError(
                f"3D panel arrays must be non-empty, got inputs {x_raw.shape}, outputs {y_raw.shape}"
            )
        base_ids = (
            [str(i) for i in dmu_ids]
            if dmu_ids is not None
            else [f"DMU_{i + 1}" for i in range(n_dmus)]
        )
        base_periods = (
            [str(p) for p in periods]
            if periods is not None
            else [str(t + 1) for t in range(t_len)]
        )
        if len(base_ids) != n_dmus:
            raise ValueError(f"dmu_ids length ({len(base_ids)}) must match N ({n_dmus})")
        if len(base_periods) != t_len:
            raise ValueError(f"periods length ({len(base_periods)}) must match T ({t_len})")

        x_mat = x_raw.reshape(t_len * n_dmus, m)
        y_mat = y_raw.reshape(t_len * n_dmus, y_raw.shape[2])
        if not (np.all(np.isfinite(x_mat)) and np.all(np.isfinite(y_mat))):
            raise ValueError("Panel inputs/outputs contain NaN or infinite values")
        if np.any(x_mat < 0.0) or np.any(y_mat < 0.0):
            raise ValueError("Panel inputs/outputs must be non-negative")

        row_ids = base_ids * t_len
        row_periods = [p for p in base_periods for _ in range(n_dmus)]
        inferred_x = None
        inferred_y = None
    else:
        x_mat, inferred_x = _as_2d_float(inputs, "inputs", require_nonnegative=True)
        y_mat, inferred_y = _as_2d_float(outputs, "outputs", require_nonnegative=True)
        n_rows = x_mat.shape[0]
        if y_mat.shape[0] != n_rows:
            raise ValueError(
                f"Row mismatch: inputs has {n_rows} rows, outputs has {y_mat.shape[0]}"
            )
        if dmu_ids is None or periods is None:
            raise ValueError(
                "Stacked 2D panel input requires both `dmu_ids` and `periods` of length N*T"
            )
        row_ids = [str(i) for i in dmu_ids]
        row_periods = [str(p) for p in periods]
        if len(row_ids) != n_rows or len(row_periods) != n_rows:
            raise ValueError("`dmu_ids` and `periods` must match the number of rows in inputs")

    raw_x_names = _resolve_col_names(x_mat.shape[1], input_names, inferred_x, "x_")
    raw_y_names = _resolve_col_names(y_mat.shape[1], output_names, inferred_y, "y_")
    x_cols, y_cols = _sanitize_unique_columns(
        [raw_x_names, raw_y_names], {"__dmu_id", "__period"}
    )

    bin_path = find_bankdea_binary(binary)
    with tempfile.TemporaryDirectory(prefix="bankdea_py_") as tmp_dir:
        csv_path = Path(tmp_dir) / "malmquist_input.csv"
        _write_csv(
            csv_path,
            ["__dmu_id", "__period", *x_cols, *y_cols],
            [row_ids, row_periods],
            [x_mat, y_mat],
        )
        cmd = [
            str(bin_path),
            "malmquist",
            "--input",
            str(csv_path),
            "--id-col",
            "__dmu_id",
            "--period-col",
            "__period",
            "--inputs",
            ",".join(x_cols),
            "--outputs",
            ",".join(y_cols),
            "--orientation",
            str(orientation),
            "--threads",
            str(int(threads)),
        ]
        if not decompose_vrs:
            cmd.append("--no-vrs-decomp")
        payload = _run_cli_json(cmd)

    return _parse_malmquist_result(payload)


def bootstrap(
    inputs: Any,
    outputs: Any,
    *,
    dmu_ids: Sequence[Any] | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    orientation: str = "input",
    rts: str = "vrs",
    reps: int = 1_000,
    bandwidth: str | float = "ref",
    alpha: float = 0.05,
    seed: int = 20260101,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> BootstrapResult:
    """Run Simar & Wilson (1998) smoothed homogeneous bootstrap bias correction."""
    x_mat, inferred_x = _as_2d_float(inputs, "inputs", require_nonnegative=True)
    y_mat, inferred_y = _as_2d_float(outputs, "outputs", require_nonnegative=True)
    n_dmus = x_mat.shape[0]
    if y_mat.shape[0] != n_dmus:
        raise ValueError(f"Row mismatch: inputs has {n_dmus} rows, outputs has {y_mat.shape[0]}")

    ids = (
        [str(i) for i in dmu_ids]
        if dmu_ids is not None
        else [f"DMU_{i + 1}" for i in range(n_dmus)]
    )
    if len(ids) != n_dmus:
        raise ValueError(f"dmu_ids length ({len(ids)}) must match N ({n_dmus})")

    raw_x_names = _resolve_col_names(x_mat.shape[1], input_names, inferred_x, "x_")
    raw_y_names = _resolve_col_names(y_mat.shape[1], output_names, inferred_y, "y_")
    x_cols, y_cols = _sanitize_unique_columns([raw_x_names, raw_y_names], {"__dmu_id"})

    bin_path = find_bankdea_binary(binary)
    with tempfile.TemporaryDirectory(prefix="bankdea_py_") as tmp_dir:
        csv_path = Path(tmp_dir) / "bootstrap_input.csv"
        _write_csv(csv_path, ["__dmu_id", *x_cols, *y_cols], [ids], [x_mat, y_mat])
        cmd = [
            str(bin_path),
            "bootstrap",
            "--input",
            str(csv_path),
            "--id-col",
            "__dmu_id",
            "--inputs",
            ",".join(x_cols),
            "--outputs",
            ",".join(y_cols),
            "--orientation",
            str(orientation),
            "--rts",
            str(rts),
            "--reps",
            str(int(reps)),
            "--bandwidth",
            str(bandwidth),
            "--alpha",
            repr(float(alpha)),
            "--seed",
            str(int(seed)),
            "--threads",
            str(int(threads)),
        ]
        payload = _run_cli_json(cmd)

    return _parse_bootstrap_result(payload)


def truncreg(
    inputs: Any,
    outputs: Any,
    covariates: Any,
    *,
    dmu_ids: Sequence[Any] | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    covariate_names: Sequence[str] | None = None,
    include_intercept: bool = True,
    orientation: str = "input",
    rts: str = "vrs",
    algorithm: int = 2,
    reps: int = 2_000,
    l1: int = 100,
    l2: int = 2_000,
    alpha: float = 0.05,
    seed: int = 20260101,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> TruncRegResult:
    """Run Simar & Wilson (2007) Algorithm #1 or #2 second-stage truncated regression."""
    if algorithm not in (1, 2):
        raise ValueError(f"algorithm must be 1 or 2, got {algorithm}")

    x_mat, inferred_x = _as_2d_float(inputs, "inputs", require_nonnegative=True)
    y_mat, inferred_y = _as_2d_float(outputs, "outputs", require_nonnegative=True)
    z_mat, inferred_z = _as_2d_float(covariates, "covariates", require_nonnegative=False)
    n_dmus = x_mat.shape[0]
    if y_mat.shape[0] != n_dmus or z_mat.shape[0] != n_dmus:
        raise ValueError(
            f"Row mismatch: inputs={n_dmus}, outputs={y_mat.shape[0]}, covariates={z_mat.shape[0]}"
        )

    ids = (
        [str(i) for i in dmu_ids]
        if dmu_ids is not None
        else [f"DMU_{i + 1}" for i in range(n_dmus)]
    )
    if len(ids) != n_dmus:
        raise ValueError(f"dmu_ids length ({len(ids)}) must match N ({n_dmus})")

    raw_x_names = _resolve_col_names(x_mat.shape[1], input_names, inferred_x, "x_")
    raw_y_names = _resolve_col_names(y_mat.shape[1], output_names, inferred_y, "y_")
    raw_z_names = _resolve_col_names(z_mat.shape[1], covariate_names, inferred_z, "z_")
    x_cols, y_cols, z_cols = _sanitize_unique_columns(
        [raw_x_names, raw_y_names, raw_z_names], {"__dmu_id"}
    )
    z_name_map = dict(zip(z_cols, raw_z_names))

    bin_path = find_bankdea_binary(binary)
    with tempfile.TemporaryDirectory(prefix="bankdea_py_") as tmp_dir:
        csv_path = Path(tmp_dir) / "truncreg_input.csv"
        _write_csv(
            csv_path,
            ["__dmu_id", *x_cols, *y_cols, *z_cols],
            [ids],
            [x_mat, y_mat, z_mat],
        )
        cmd = [
            str(bin_path),
            "truncreg",
            "--input",
            str(csv_path),
            "--id-col",
            "__dmu_id",
            "--inputs",
            ",".join(x_cols),
            "--outputs",
            ",".join(y_cols),
            "--covariates",
            ",".join(z_cols),
            "--orientation",
            str(orientation),
            "--rts",
            str(rts),
            "--algorithm",
            str(int(algorithm)),
            "--alpha",
            repr(float(alpha)),
            "--seed",
            str(int(seed)),
            "--threads",
            str(int(threads)),
        ]
        if not include_intercept:
            cmd.append("--no-intercept")
        if algorithm == 1:
            cmd.extend(["--reps", str(int(reps))])
        else:
            cmd.extend(["--l1", str(int(l1)), "--l2", str(int(l2))])
        payload = _run_cli_json(cmd)

    parsed = _parse_truncreg_result(payload)
    mapped_names = [z_name_map.get(nm, nm) for nm in parsed.covariate_names]
    if mapped_names == parsed.covariate_names:
        return parsed
    return TruncRegResult(
        algorithm=parsed.algorithm,
        n_total=parsed.n_total,
        n_interior=parsed.n_interior,
        n_stage2_used=parsed.n_stage2_used,
        l1_replications=parsed.l1_replications,
        valid_replications=parsed.valid_replications,
        log_likelihood=parsed.log_likelihood,
        covariate_names=mapped_names,
        beta=parsed.beta,
        bootstrap_mean=parsed.bootstrap_mean,
        bootstrap_bias=parsed.bootstrap_bias,
        bootstrap_std_err=parsed.bootstrap_std_err,
        ci_lower=parsed.ci_lower,
        ci_upper=parsed.ci_upper,
        quantile_lower=parsed.quantile_lower,
        quantile_upper=parsed.quantile_upper,
        p_values=parsed.p_values,
        sigma=parsed.sigma,
        sigma_std_err=parsed.sigma_std_err,
        sigma_ci_lower=parsed.sigma_ci_lower,
        sigma_ci_upper=parsed.sigma_ci_upper,
        sigma_p_value=parsed.sigma_p_value,
        raw=parsed.raw,
    )


def estimate(
    csv_path: str | os.PathLike[str],
    *,
    inputs: Sequence[str] | None = None,
    outputs: Sequence[str] | None = None,
    covariates: Sequence[str] | None = None,
    id_col: str | None = None,
    period_col: str | None = None,
    period: str | None = None,
    orientation: str = "input",
    include_intercept: bool = True,
    compute_slacks: bool = True,
    decompose_vrs: bool = True,
    skip_malmquist: bool = False,
    skip_bootstrap: bool = False,
    skip_truncreg: bool = False,
    reps: int = 1_000,
    l1: int = 100,
    l2: int = 1_000,
    bandwidth: str | float = "ref",
    alpha: float = 0.05,
    seed: int = 20260101,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> EstimateResult:
    """Run the full end-to-end ``bankdea estimate`` pipeline on a CSV dataset."""
    in_path = Path(csv_path).expanduser().resolve()
    if not in_path.is_file():
        raise FileNotFoundError(f"Input CSV file not found: {in_path}")

    bin_path = find_bankdea_binary(binary)
    cmd = [
        str(bin_path),
        "estimate",
        "--input",
        str(in_path),
        "--orientation",
        str(orientation),
        "--reps",
        str(int(reps)),
        "--l1",
        str(int(l1)),
        "--l2",
        str(int(l2)),
        "--bandwidth",
        str(bandwidth),
        "--alpha",
        repr(float(alpha)),
        "--seed",
        str(int(seed)),
        "--threads",
        str(int(threads)),
    ]
    if inputs is not None:
        cmd.extend(["--inputs", ",".join(inputs)])
    if outputs is not None:
        cmd.extend(["--outputs", ",".join(outputs)])
    if covariates is not None:
        cmd.extend(["--covariates", ",".join(covariates)])
    if id_col is not None:
        cmd.extend(["--id-col", str(id_col)])
    if period_col is not None:
        cmd.extend(["--period-col", str(period_col)])
    if period is not None:
        cmd.extend(["--period", str(period)])
    if not include_intercept:
        cmd.append("--no-intercept")
    if not compute_slacks:
        cmd.append("--no-slacks")
    if not decompose_vrs:
        cmd.append("--no-vrs-decomp")
    if skip_malmquist:
        cmd.append("--skip-malmquist")
    if skip_bootstrap:
        cmd.append("--skip-bootstrap")
    if skip_truncreg:
        cmd.append("--skip-truncreg")

    payload = _run_cli_json(cmd)
    ccr = payload["ccr"]
    bcc = payload["bcc"]
    bcc_se = bcc.get("scale_efficiency")

    return EstimateResult(
        input_path=str(payload["input"]),
        schema_mode=str(payload["schema_mode"]),
        n_dmus=int(payload["n_dmus"]),
        n_inputs=int(payload["n_inputs"]),
        n_outputs=int(payload["n_outputs"]),
        n_periods=int(payload["n_periods"]),
        n_covariates=int(payload["n_covariates"]),
        threads_used=int(payload["threads_used"]),
        load_ms=float(payload["load_ms"]),
        elapsed_ms=float(payload["elapsed_ms"]),
        stage_elapsed_ms={k: float(v) for k, v in payload["stage_elapsed_ms"].items()},
        ccr_mean_score=float(ccr["mean_score"]),
        ccr_scores=np.array(ccr["scores"], dtype=np.float64),
        ccr_total_slacks=np.array(ccr["total_slacks"], dtype=np.float64),
        bcc_mean_score=float(bcc["mean_score"]),
        bcc_scores=np.array(bcc["scores"], dtype=np.float64),
        bcc_total_slacks=np.array(bcc["total_slacks"], dtype=np.float64),
        scale_efficiency=_opt_float_array(bcc_se) if bcc_se is not None else None,
        rts_counts=(
            {k: int(v) for k, v in bcc["rts_counts"].items()}
            if bcc.get("rts_counts") is not None
            else None
        ),
        banker_rts_test={k: float(v) for k, v in payload["banker_rts_test"].items()},
        malmquist=(
            _parse_malmquist_result(payload["malmquist"])
            if payload.get("malmquist") is not None
            else None
        ),
        bootstrap_sw98=(
            _parse_bootstrap_result(payload["bootstrap_sw98"])
            if payload.get("bootstrap_sw98") is not None
            else None
        ),
        truncreg_sw07=(
            _parse_truncreg_result(payload["truncreg_sw07"])
            if payload.get("truncreg_sw07") is not None
            else None
        ),
        raw=payload,
    )


class BankdeaClient:
    """Reusable client holding a resolved ``bankdea`` binary path and thread count."""

    def __init__(
        self,
        binary: str | os.PathLike[str] | None = None,
        *,
        threads: int = 0,
    ) -> None:
        self.binary = find_bankdea_binary(binary)
        self.threads = int(threads)

    def info(self) -> dict[str, Any]:
        return info(binary=self.binary)

    def dea(self, inputs: Any, outputs: Any, **kwargs: Any) -> DeaResult:
        kwargs.setdefault("threads", self.threads)
        return dea(inputs, outputs, binary=self.binary, **kwargs)

    def malmquist(self, inputs: Any, outputs: Any, **kwargs: Any) -> MalmquistResult:
        kwargs.setdefault("threads", self.threads)
        return malmquist(inputs, outputs, binary=self.binary, **kwargs)

    def bootstrap(self, inputs: Any, outputs: Any, **kwargs: Any) -> BootstrapResult:
        kwargs.setdefault("threads", self.threads)
        return bootstrap(inputs, outputs, binary=self.binary, **kwargs)

    def truncreg(
        self, inputs: Any, outputs: Any, covariates: Any, **kwargs: Any
    ) -> TruncRegResult:
        kwargs.setdefault("threads", self.threads)
        return truncreg(inputs, outputs, covariates, binary=self.binary, **kwargs)

    def estimate(self, csv_path: str | os.PathLike[str], **kwargs: Any) -> EstimateResult:
        kwargs.setdefault("threads", self.threads)
        return estimate(csv_path, binary=self.binary, **kwargs)


def _run_example() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parity_csv = repo_root / "benchmarks" / "data" / "parity.csv"
    client = BankdeaClient()
    meta = client.info()
    print(f"bankdea binary : {client.binary} (v{meta['version']}, {meta['available_parallelism']} threads)")

    if parity_csv.is_file():
        est = client.estimate(parity_csv, reps=200, l1=50, l2=200, seed=20260101)
        print(f"Dataset        : {parity_csv.name} (N={est.n_dmus}, m={est.n_inputs}, s={est.n_outputs}, T={est.n_periods})")
        print(f"CCR mean score : {est.ccr_mean_score:.6f}")
        print(f"BCC mean score : {est.bcc_mean_score:.6f}")
        if est.malmquist is not None:
            print(
                f"Malmquist TFP  : {est.malmquist.overall_geom_mean_tfp:.6f} "
                f"(EC={est.malmquist.overall_geom_mean_ec:.6f}, TC={est.malmquist.overall_geom_mean_tc:.6f})"
            )
        if est.bootstrap_sw98 is not None:
            print(
                f"SW98 BC mean   : {est.bootstrap_sw98.mean_bias_corrected_score:.6f} "
                f"(h={est.bootstrap_sw98.bandwidth_used:.6f})"
            )
        if est.truncreg_sw07 is not None:
            print(f"SW07 Alg #2 LL : {est.truncreg_sw07.log_likelihood:.6f}")
            for name, b, se, lo, hi, pv in zip(
                est.truncreg_sw07.covariate_names,
                est.truncreg_sw07.beta,
                est.truncreg_sw07.bootstrap_std_err,
                est.truncreg_sw07.ci_lower,
                est.truncreg_sw07.ci_upper,
                est.truncreg_sw07.p_values,
            ):
                print(f"  {name:<26} {b:+.6f} (SE={se:.6f}, 95% CI=[{lo:+.5f}, {hi:+.5f}], p={pv:.4f})")
        print(f"Elapsed        : {est.elapsed_ms:.2f} ms")
    else:
        rng = np.random.default_rng(42)
        x = rng.uniform(50.0, 200.0, size=(25, 2))
        y = x @ np.array([[0.7, 0.2], [0.5, 0.4]]) * rng.uniform(0.75, 1.0, size=(25, 1))
        res = client.dea(x, y, rts="vrs", scale_rts=True)
        print(f"Synthetic DEA  : N=25, mean BCC={res.mean_score:.6f}, strong={res.n_strongly_efficient}")


if __name__ == "__main__":
    if "--doctest" in sys.argv:
        failures, attempted = doctest.testmod(verbose="-v" in sys.argv)
        if failures > 0:
            sys.exit(1)
        print(f"bankdea_py doctests passed ({attempted} tests, 0 failures).")
    else:
        _run_example()
