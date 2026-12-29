//! Zero-dependency production CLI for `bankdea-core`.
//!
//! Commands:
//! - `estimate`: end-to-end CCR/BCC DEA, RTS test, Malmquist TFP, SW98 & SW07 estimation
//! - `parity`: deterministic full-precision parity suite emitting machine-readable JSON
//! - `bench`: cold + warm multi-run timing benchmark with median ms and key estimates
//! - `demo`: self-contained synthetic commercial-banking DEA/Malmquist/bootstrap demo
//! - `dea`, `malmquist`, `bootstrap`, `truncreg`, `info`, `help`: direct component commands

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use bankdea_core::io::{
    load_dea_dataset_from_csv, load_environmental_data_from_csv, load_panel_dataset_from_csv,
    read_csv, to_json_pretty, CsvTable, JsonValue,
};
use bankdea_core::linalg::{kahan_sum, quantile_type7, DenseMatrix};
use bankdea_core::{
    fit_left_truncated_normal_mle, simar_wilson_1998_bootstrap, simar_wilson_2007_algorithm1,
    simar_wilson_2007_algorithm2, solve_dea, solve_malmquist, test_rts_banker, Algorithm1Config,
    Algorithm2Config, BandwidthMethod, BankerRtsTestResult, BootstrapConfig, BootstrapResult,
    CoefficientInference, DeaConfig, DeaDataset, DeaResult, EnvironmentalData, MalmquistConfig,
    MalmquistResult, Orientation, PanelDeaDataset, ReturnsToScale, RtsClassification,
    TruncRegConfig, TruncRegResult, Xoshiro256PlusPlus,
};

fn print_usage() {
    eprintln!(
        "bankdea {} — Data Envelopment Analysis (CCR/BCC), Malmquist TFP & Simar-Wilson Bootstrap\n\
         \n\
         USAGE:\n\
         \x20 bankdea <COMMAND> [OPTIONS]\n\
         \n\
         PRODUCTION COMMANDS:\n\
         \x20 estimate   Run full DEA/Malmquist/Simar-Wilson estimation on CSV, emit JSON + elapsed_ms\n\
         \x20 parity     Run deterministic exact parity suite on CSV, write full metrics JSON\n\
         \x20 bench      Run cold + N warm timed benchmark runs, emit median ms + key estimates JSON\n\
         \x20 demo       Run self-contained synthetic commercial-bank example with formatted summary\n\
         \n\
         COMPONENT COMMANDS:\n\
         \x20 dea        Run CCR/BCC/NIRS/NDRS DEA efficiency, slacks, peers & RTS\n\
         \x20 malmquist  Run Fare-Grosskopf-Norris-Zhang (1994) Malmquist TFP index\n\
         \x20 bootstrap  Run Simar-Wilson (1998) smoothed homogeneous bootstrap\n\
         \x20 truncreg   Run Simar-Wilson (2007) Algorithm #1 / #2 truncated regression\n\
         \x20 info       Print workspace capabilities and default solver tolerances as JSON\n\
         \x20 help       Show this message\n\
         \n\
         OPTIONS:\n\
         \x20 --input <PATH> | --csv <PATH>       Input CSV file path\n\
         \x20 --output <PATH>                     Output JSON file path (also prints JSON to stdout)\n\
         \x20 --threads <N>                       Worker threads (0 = auto via available_parallelism)\n\
         \x20 --runs <R>                          Warm benchmark runs for `bench` (default: 3)\n\
         \x20 --id-col <COL>                      DMU identifier column name (auto-detected if omitted)\n\
         \x20 --period-col <COL>                  Period column name (auto-detected if omitted)\n\
         \x20 --period <VAL>                      Specific period slice for cross-sectional DEA\n\
         \x20 --inputs <C1,C2,...>                Comma-separated input columns (auto-detected if omitted)\n\
         \x20 --outputs <C1,C2,...>               Comma-separated output columns (auto-detected if omitted)\n\
         \x20 --covariates <C1,C2,...>            Comma-separated environmental covariate columns\n\
         \x20 --no-intercept                      Omit intercept in truncated regression\n\
         \x20 --orientation <input|output>        Radial orientation (default: input)\n\
         \x20 --rts <crs|vrs|nirs|ndrs>           Returns-to-scale technology (default: vrs)\n\
         \x20 --no-slacks                         Skip Stage 2 max-slack LP\n\
         \x20 --scale-rts                         Include scale efficiency & FGL RTS classification\n\
         \x20 --no-vrs-decomp                     Skip VRS PEC/SEC decomposition in malmquist\n\
         \x20 --skip-malmquist                    Skip Malmquist panel pass in estimate/bench\n\
         \x20 --skip-bootstrap                    Skip Simar-Wilson (1998) bootstrap in estimate/bench\n\
         \x20 --skip-truncreg                     Skip Simar-Wilson (2007) regression in estimate/bench\n\
         \x20 --reps <B>                          Bootstrap replications (default: 1000)\n\
         \x20 --l1 <L1>                           SW07 Algorithm #2 first-stage reps (default: 100)\n\
         \x20 --l2 <L2>                           SW07 Algorithm #2 second-stage reps (default: 1000)\n\
         \x20 --algorithm <1|2>                   SW07 algorithm for `truncreg` (default: 2)\n\
         \x20 --bandwidth <silv|ref|norm|sj|NUM>  SW98 bandwidth rule (default: ref)\n\
         \x20 --alpha <A>                         Significance level (default: 0.05)\n\
         \x20 --seed <U64>                        Deterministic RNG seed (default: 20260101)",
        env!("CARGO_PKG_VERSION")
    );
}

#[derive(Debug, Clone)]
struct CliArgs {
    command: String,
    input_path: Option<PathBuf>,
    output_path: Option<PathBuf>,
    id_col: Option<String>,
    period_col: Option<String>,
    period_filter: Option<String>,
    input_cols: Vec<String>,
    output_cols: Vec<String>,
    covariate_cols: Vec<String>,
    include_intercept: bool,
    orientation: Orientation,
    rts: ReturnsToScale,
    compute_slacks: bool,
    compute_rts: bool,
    decompose_vrs: bool,
    skip_malmquist: bool,
    skip_bootstrap: bool,
    skip_truncreg: bool,
    reps: Option<usize>,
    l1_reps: Option<usize>,
    l2_reps: Option<usize>,
    algorithm: u8,
    bandwidth: BandwidthMethod,
    alpha: f64,
    seed: u64,
    num_threads: usize,
    runs: usize,
}

fn effective_threads(requested: usize) -> usize {
    if requested > 0 {
        requested
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    }
}

fn parse_orientation(value: &str) -> Result<Orientation, String> {
    match value.to_ascii_lowercase().as_str() {
        "input" | "in" => Ok(Orientation::Input),
        "output" | "out" => Ok(Orientation::Output),
        _ => Err(format!(
            "unknown orientation '{value}' (expected input|output)"
        )),
    }
}

fn parse_rts(value: &str) -> Result<ReturnsToScale, String> {
    match value.to_ascii_lowercase().as_str() {
        "crs" | "ccr" => Ok(ReturnsToScale::Crs),
        "vrs" | "bcc" => Ok(ReturnsToScale::Vrs),
        "nirs" => Ok(ReturnsToScale::Nirs),
        "ndrs" => Ok(ReturnsToScale::Ndrs),
        _ => Err(format!(
            "unknown rts '{value}' (expected crs|vrs|nirs|ndrs)"
        )),
    }
}

fn parse_bandwidth(value: &str) -> Result<BandwidthMethod, String> {
    match value.to_ascii_lowercase().as_str() {
        "silv" | "silverman" => Ok(BandwidthMethod::Silverman),
        "ref" | "silverman_reflected" => Ok(BandwidthMethod::SilvermanReflected),
        "norm" | "normal" => Ok(BandwidthMethod::NormalReference),
        "sj" | "sheather_jones" => Ok(BandwidthMethod::SheatherJones),
        other => {
            let h: f64 = other.parse().map_err(|_| {
                format!("unknown bandwidth '{other}' (expected silv|ref|norm|sj|<float>)")
            })?;
            Ok(BandwidthMethod::Fixed(h))
        }
    }
}

fn split_csv_list(s: &str) -> Vec<String> {
    s.split(',')
        .map(|part| part.trim().to_string())
        .filter(|part| !part.is_empty())
        .collect()
}

fn parse_cli_args(raw_args: &[String]) -> Result<CliArgs, String> {
    let command = raw_args[0].clone();
    let mut parsed = CliArgs {
        command,
        input_path: None,
        output_path: None,
        id_col: None,
        period_col: None,
        period_filter: None,
        input_cols: Vec::new(),
        output_cols: Vec::new(),
        covariate_cols: Vec::new(),
        include_intercept: true,
        orientation: Orientation::Input,
        rts: ReturnsToScale::Vrs,
        compute_slacks: true,
        compute_rts: false,
        decompose_vrs: true,
        skip_malmquist: false,
        skip_bootstrap: false,
        skip_truncreg: false,
        reps: None,
        l1_reps: None,
        l2_reps: None,
        algorithm: 2,
        bandwidth: BandwidthMethod::SilvermanReflected,
        alpha: 0.05,
        seed: 2026_0101,
        num_threads: 0,
        runs: 3,
    };

    let mut i = 1;
    while i < raw_args.len() {
        match raw_args[i].as_str() {
            "--help" | "-h" => {
                parsed.command = "help".to_string();
                return Ok(parsed);
            }
            "--input" | "--csv" | "-i" => {
                let val = raw_args.get(i + 1).ok_or("missing value for --input")?;
                parsed.input_path = Some(PathBuf::from(val));
                i += 2;
            }
            "--output" | "-o" => {
                let val = raw_args.get(i + 1).ok_or("missing value for --output")?;
                parsed.output_path = Some(PathBuf::from(val));
                i += 2;
            }
            "--id-col" => {
                let val = raw_args.get(i + 1).ok_or("missing value for --id-col")?;
                parsed.id_col = Some(val.clone());
                i += 2;
            }
            "--period-col" => {
                let val = raw_args
                    .get(i + 1)
                    .ok_or("missing value for --period-col")?;
                parsed.period_col = Some(val.clone());
                i += 2;
            }
            "--period" => {
                let val = raw_args.get(i + 1).ok_or("missing value for --period")?;
                parsed.period_filter = Some(val.clone());
                i += 2;
            }
            "--inputs" => {
                let val = raw_args.get(i + 1).ok_or("missing value for --inputs")?;
                parsed.input_cols = split_csv_list(val);
                i += 2;
            }
            "--outputs" => {
                let val = raw_args.get(i + 1).ok_or("missing value for --outputs")?;
                parsed.output_cols = split_csv_list(val);
                i += 2;
            }
            "--covariates" => {
                let val = raw_args
                    .get(i + 1)
                    .ok_or("missing value for --covariates")?;
                parsed.covariate_cols = split_csv_list(val);
                i += 2;
            }
            "--no-intercept" => {
                parsed.include_intercept = false;
                i += 1;
            }
            "--orientation" => {
                let val = raw_args
                    .get(i + 1)
                    .ok_or("missing value for --orientation")?;
                parsed.orientation = parse_orientation(val)?;
                i += 2;
            }
            "--rts" => {
                let val = raw_args.get(i + 1).ok_or("missing value for --rts")?;
                parsed.rts = parse_rts(val)?;
                i += 2;
            }
            "--no-slacks" => {
                parsed.compute_slacks = false;
                i += 1;
            }
            "--scale-rts" => {
                parsed.compute_rts = true;
                i += 1;
            }
            "--no-vrs-decomp" => {
                parsed.decompose_vrs = false;
                i += 1;
            }
            "--skip-malmquist" => {
                parsed.skip_malmquist = true;
                i += 1;
            }
            "--skip-bootstrap" => {
                parsed.skip_bootstrap = true;
                i += 1;
            }
            "--skip-truncreg" => {
                parsed.skip_truncreg = true;
                i += 1;
            }
            "--reps" => {
                let val = raw_args.get(i + 1).ok_or("missing value for --reps")?;
                let v: usize = val
                    .parse()
                    .map_err(|_| format!("invalid integer for --reps: '{val}'"))?;
                parsed.reps = Some(v);
                i += 2;
            }
            "--l1" => {
                let val = raw_args.get(i + 1).ok_or("missing value for --l1")?;
                let v: usize = val
                    .parse()
                    .map_err(|_| format!("invalid integer for --l1: '{val}'"))?;
                parsed.l1_reps = Some(v);
                i += 2;
            }
            "--l2" => {
                let val = raw_args.get(i + 1).ok_or("missing value for --l2")?;
                let v: usize = val
                    .parse()
                    .map_err(|_| format!("invalid integer for --l2: '{val}'"))?;
                parsed.l2_reps = Some(v);
                i += 2;
            }
            "--algorithm" => {
                let val = raw_args.get(i + 1).ok_or("missing value for --algorithm")?;
                let alg: u8 = val
                    .parse()
                    .map_err(|_| format!("invalid algorithm '{val}' (expected 1 or 2)"))?;
                if alg != 1 && alg != 2 {
                    return Err(format!("invalid algorithm '{alg}' (expected 1 or 2)"));
                }
                parsed.algorithm = alg;
                i += 2;
            }
            "--bandwidth" => {
                let val = raw_args.get(i + 1).ok_or("missing value for --bandwidth")?;
                parsed.bandwidth = parse_bandwidth(val)?;
                i += 2;
            }
            "--alpha" => {
                let val = raw_args.get(i + 1).ok_or("missing value for --alpha")?;
                parsed.alpha = val
                    .parse()
                    .map_err(|_| format!("invalid float for --alpha: '{val}'"))?;
                i += 2;
            }
            "--seed" => {
                let val = raw_args.get(i + 1).ok_or("missing value for --seed")?;
                parsed.seed = val
                    .parse()
                    .map_err(|_| format!("invalid u64 for --seed: '{val}'"))?;
                i += 2;
            }
            "--threads" => {
                let val = raw_args.get(i + 1).ok_or("missing value for --threads")?;
                parsed.num_threads = val
                    .parse()
                    .map_err(|_| format!("invalid integer for --threads: '{val}'"))?;
                i += 2;
            }
            "--runs" => {
                let val = raw_args.get(i + 1).ok_or("missing value for --runs")?;
                let r: usize = val
                    .parse()
                    .map_err(|_| format!("invalid integer for --runs: '{val}'"))?;
                if r == 0 {
                    return Err("--runs must be at least 1".to_string());
                }
                parsed.runs = r;
                i += 2;
            }
            other => {
                return Err(format!("unrecognized option '{other}'"));
            }
        }
    }

    Ok(parsed)
}

fn emit_json(payload: &JsonValue, output_path: Option<&Path>) -> Result<(), String> {
    let text = to_json_pretty(payload);
    if let Some(path) = output_path {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create output directory: {e}"))?;
            }
        }
        fs::write(path, format!("{text}\n"))
            .map_err(|e| format!("failed to write JSON to '{}': {e}", path.display()))?;
    }
    println!("{text}");
    Ok(())
}

/// Unified dataset bundle loaded automatically from either raw FDIC Call Reports CSV
/// or standard single-period / panel DEA CSV files.
struct LoadedBankData {
    schema_mode: &'static str,
    cross_section: DeaDataset,
    panel: Option<PanelDeaDataset>,
    env: Option<EnvironmentalData>,
    period_labels: Vec<String>,
}

fn is_indexed_prefix(lower: &str, prefixes: &[&str]) -> bool {
    for &p in prefixes {
        if let Some(rest) = lower.strip_prefix(p) {
            if !rest.is_empty()
                && rest.chars().all(|c| c.is_ascii_digit() || c == '_')
                && rest.chars().any(|c| c.is_ascii_digit())
            {
                return true;
            }
        }
    }
    false
}

fn sort_period_labels(labels: &mut [String]) {
    let all_int = labels.iter().all(|s| s.parse::<i64>().is_ok());
    if all_int {
        labels.sort_by_key(|s| s.parse::<i64>().unwrap_or(0));
    } else {
        labels.sort();
    }
}

fn has_column(headers: &[String], name: &str) -> bool {
    headers.iter().any(|h| h == name)
}

fn find_first_matching_header(headers: &[String], candidates: &[&str]) -> Option<String> {
    for &cand in candidates {
        if let Some(h) = headers.iter().find(|h| h.eq_ignore_ascii_case(cand)) {
            return Some(h.clone());
        }
    }
    None
}

fn is_raw_fdic_call_report_csv(headers: &[String], args: &CliArgs) -> bool {
    if !args.input_cols.is_empty() || !args.output_cols.is_empty() {
        return false;
    }
    has_column(headers, "total_assets")
        && has_column(headers, "total_deposits")
        && has_column(headers, "total_equity")
        && has_column(headers, "total_loans_net")
        && has_column(headers, "interest_income")
        && has_column(headers, "interest_expense")
        && !has_column(headers, "other_earning_assets")
}

fn load_raw_fdic_call_reports(table: &CsvTable, args: &CliArgs) -> Result<LoadedBankData, String> {
    let id_col = args.id_col.as_deref().unwrap_or("idrssd");
    let idx_id = table.column_index(id_col).map_err(|e| e.to_string())?;
    let idx_date = args
        .period_col
        .as_deref()
        .and_then(|c| table.column_index(c).ok())
        .or_else(|| table.column_index("report_date").ok());
    let idx_assets = table
        .column_index("total_assets")
        .map_err(|e| e.to_string())?;
    let idx_dep = table
        .column_index("total_deposits")
        .map_err(|e| e.to_string())?;
    let idx_eq = table
        .column_index("total_equity")
        .map_err(|e| e.to_string())?;
    let idx_loans = table
        .column_index("total_loans_net")
        .map_err(|e| e.to_string())?;
    let idx_ii = table
        .column_index("interest_income")
        .map_err(|e| e.to_string())?;
    let idx_ie = table
        .column_index("interest_expense")
        .map_err(|e| e.to_string())?;
    let idx_t1 = table.column_index("tier1_leverage_ratio_pct").ok();

    type FdicBankRow = ([f64; 3], [f64; 3], Vec<f64>);
    let mut by_period: BTreeMap<String, BTreeMap<String, FdicBankRow>> = BTreeMap::new();

    for row in table.rows() {
        let period = idx_date
            .map(|c| row[c].trim().to_string())
            .unwrap_or_else(|| "single".to_string());
        let Ok(assets) = row[idx_assets].trim().parse::<f64>() else {
            continue;
        };
        let Ok(dep) = row[idx_dep].trim().parse::<f64>() else {
            continue;
        };
        let Ok(eq) = row[idx_eq].trim().parse::<f64>() else {
            continue;
        };
        let Ok(loans) = row[idx_loans].trim().parse::<f64>() else {
            continue;
        };
        let Ok(ii) = row[idx_ii].trim().parse::<f64>() else {
            continue;
        };
        let Ok(ie) = row[idx_ie].trim().parse::<f64>() else {
            continue;
        };
        let other_ea = assets - loans;
        if !(assets.is_finite()
            && assets > 0.0
            && dep.is_finite()
            && dep > 0.0
            && eq.is_finite()
            && eq > 0.0
            && ie.is_finite()
            && ie > 0.0
            && loans.is_finite()
            && loans > 0.0
            && other_ea.is_finite()
            && other_ea > 0.0
            && ii.is_finite()
            && ii > 0.0)
        {
            continue;
        }
        let mut covs = Vec::with_capacity(3);
        covs.push(assets.ln());
        if let Some(c_t1) = idx_t1 {
            let Ok(t1) = row[c_t1].trim().parse::<f64>() else {
                continue;
            };
            if !t1.is_finite() {
                continue;
            }
            covs.push(t1);
        }
        covs.push(loans / assets);

        let bank_id = row[idx_id].trim().to_string();
        by_period
            .entry(period)
            .or_default()
            .insert(bank_id, ([dep, eq, ie], [loans, other_ea, ii], covs));
    }

    if by_period.is_empty() {
        return Err("no strictly positive valid bank observations found in FDIC CSV".to_string());
    }

    let in_names = vec![
        "total_deposits".to_string(),
        "total_equity".to_string(),
        "interest_expense".to_string(),
    ];
    let out_names = vec![
        "total_loans_net".to_string(),
        "other_earning_assets".to_string(),
        "interest_income".to_string(),
    ];
    let mut cov_names = vec!["log_total_assets".to_string()];
    if idx_t1.is_some() {
        cov_names.push("tier1_leverage_ratio_pct".to_string());
    }
    cov_names.push("loans_to_assets".to_string());

    let mut all_periods: Vec<String> = by_period.keys().cloned().collect();
    sort_period_labels(&mut all_periods);

    // Choose canonical cross-section & 2-period Malmquist slice matching docs/DATA_PROVENANCE.md.
    let (cs_period, panel_pair): (String, Option<(String, String)>) =
        if let Some(ref req) = args.period_filter {
            if !by_period.contains_key(req) {
                return Err(format!("requested --period '{req}' not found in CSV"));
            }
            let next_pair = all_periods.iter().position(|p| p == req).and_then(|pos| {
                all_periods
                    .get(pos + 1)
                    .map(|nxt| (req.clone(), nxt.clone()))
            });
            (req.clone(), next_pair)
        } else if by_period.contains_key("2024-12-31") && by_period.contains_key("2025-12-31") {
            (
                "2024-12-31".to_string(),
                Some(("2024-12-31".to_string(), "2025-12-31".to_string())),
            )
        } else if all_periods.len() == 2 {
            (
                all_periods[0].clone(),
                Some((all_periods[0].clone(), all_periods[1].clone())),
            )
        } else if all_periods.len() > 2 {
            let p1 = all_periods[all_periods.len() - 2].clone();
            let p2 = all_periods[all_periods.len() - 1].clone();
            (p1.clone(), Some((p1, p2)))
        } else {
            (all_periods[0].clone(), None)
        };

    let cs_map = by_period
        .get(&cs_period)
        .ok_or_else(|| format!("missing cross-section period '{cs_period}'"))?;
    let n_cs = cs_map.len();
    let k_cov = cov_names.len();
    let mut ids_cs = Vec::with_capacity(n_cs);
    let mut x_cs = Vec::with_capacity(n_cs * 3);
    let mut y_cs = Vec::with_capacity(n_cs * 3);
    let mut z_cs = Vec::with_capacity(n_cs * k_cov);
    for (id, (x, y, z)) in cs_map {
        ids_cs.push(id.clone());
        x_cs.extend_from_slice(x);
        y_cs.extend_from_slice(y);
        z_cs.extend_from_slice(z);
    }

    let cross_section = DeaDataset::new(ids_cs, in_names.clone(), out_names.clone(), x_cs, y_cs)
        .map_err(|e| e.to_string())?;
    let raw_z = DenseMatrix::from_row_major(n_cs, k_cov, z_cs).map_err(|e| e.to_string())?;
    let env = if args.include_intercept {
        EnvironmentalData::with_intercept(cov_names, &raw_z).map_err(|e| e.to_string())?
    } else {
        EnvironmentalData::new(cov_names, raw_z, false).map_err(|e| e.to_string())?
    };

    let mut period_labels = vec![cs_period];
    let panel = if let Some((p_from, p_to)) = panel_pair {
        if let (Some(m1), Some(m2)) = (by_period.get(&p_from), by_period.get(&p_to)) {
            let common: Vec<String> = m1
                .keys()
                .filter(|id| m2.contains_key(*id))
                .cloned()
                .collect();
            if common.len() >= 3 {
                let mut x1 = Vec::with_capacity(common.len() * 3);
                let mut y1 = Vec::with_capacity(common.len() * 3);
                let mut x2 = Vec::with_capacity(common.len() * 3);
                let mut y2 = Vec::with_capacity(common.len() * 3);
                for id in &common {
                    let (rx1, ry1, _) = &m1[id];
                    let (rx2, ry2, _) = &m2[id];
                    x1.extend_from_slice(rx1);
                    y1.extend_from_slice(ry1);
                    x2.extend_from_slice(rx2);
                    y2.extend_from_slice(ry2);
                }
                let ds1 =
                    DeaDataset::new(common.clone(), in_names.clone(), out_names.clone(), x1, y1)
                        .map_err(|e| e.to_string())?;
                let ds2 = DeaDataset::new(common, in_names, out_names, x2, y2)
                    .map_err(|e| e.to_string())?;
                period_labels = vec![p_from.clone(), p_to.clone()];
                Some(
                    PanelDeaDataset::new(vec![p_from, p_to], vec![ds1, ds2])
                        .map_err(|e| e.to_string())?,
                )
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    Ok(LoadedBankData {
        schema_mode: "fdic_call_reports",
        cross_section,
        panel,
        env: Some(env),
        period_labels,
    })
}

fn load_tabular_dea_csv(table: &CsvTable, args: &CliArgs) -> Result<LoadedBankData, String> {
    let headers = table.headers();
    if table.rows().is_empty() {
        return Err("input CSV contains zero data rows".to_string());
    }

    let id_col = args.id_col.clone().or_else(|| {
        find_first_matching_header(
            headers,
            &[
                "dmu_id",
                "bank_id",
                "idrssd",
                "dmu",
                "firm_id",
                "entity_id",
                "id",
            ],
        )
    });
    let id_idx = match id_col {
        Some(ref c) => Some(table.column_index(c).map_err(|e| e.to_string())?),
        None => None,
    };

    let period_col = args.period_col.clone().or_else(|| {
        find_first_matching_header(
            headers,
            &[
                "period",
                "report_date",
                "year",
                "time",
                "quarter",
                "date",
                "t",
            ],
        )
    });
    let period_idx = match period_col {
        Some(ref c) => Some(table.column_index(c).map_err(|e| e.to_string())?),
        None => None,
    };

    let input_cols: Vec<String> = if !args.input_cols.is_empty() {
        args.input_cols.clone()
    } else {
        let known_in = [
            "total_deposits",
            "total_equity",
            "interest_expense",
            "deposits",
            "equity",
            "int_exp",
            "labor",
            "capital",
            "funds",
            "fixed_assets",
            "operating_expense",
            "noninterest_expense",
        ];
        let mut found: Vec<String> = headers
            .iter()
            .filter(|h| known_in.iter().any(|k| h.eq_ignore_ascii_case(k)))
            .cloned()
            .collect();
        if found.is_empty() {
            found = headers
                .iter()
                .filter(|h| {
                    let lo = h.to_ascii_lowercase();
                    is_indexed_prefix(&lo, &["x", "x_", "in", "in_", "input", "input_"])
                })
                .cloned()
                .collect();
        }
        found
    };

    let output_cols: Vec<String> = if !args.output_cols.is_empty() {
        args.output_cols.clone()
    } else {
        let known_out = [
            "total_loans_net",
            "other_earning_assets",
            "interest_income",
            "loans",
            "other_ea",
            "securities",
            "int_inc",
            "net_loans",
            "noninterest_income",
            "fee_income",
        ];
        let mut found: Vec<String> = headers
            .iter()
            .filter(|h| known_out.iter().any(|k| h.eq_ignore_ascii_case(k)))
            .cloned()
            .collect();
        if found.is_empty() {
            found = headers
                .iter()
                .filter(|h| {
                    let lo = h.to_ascii_lowercase();
                    is_indexed_prefix(&lo, &["y", "y_", "out", "out_", "output", "output_"])
                })
                .cloned()
                .collect();
        }
        found
    };

    if input_cols.is_empty() || output_cols.is_empty() {
        return Err(format!(
            "could not auto-detect input/output columns from headers {:?}; pass --inputs and --outputs explicitly",
            headers
        ));
    }

    let used_set: HashSet<String> = input_cols
        .iter()
        .chain(output_cols.iter())
        .map(|s| s.to_ascii_lowercase())
        .collect();

    let cov_cols: Vec<String> = if !args.covariate_cols.is_empty() {
        args.covariate_cols.clone()
    } else {
        let known_cov = [
            "log_total_assets",
            "tier1_leverage_ratio_pct",
            "loans_to_assets",
            "total_rbc_ratio_pct",
            "log_assets",
            "tier1_ratio",
            "capital_ratio",
            "equity_ratio",
            "size",
            "npl_ratio",
        ];
        let mut found: Vec<String> = headers
            .iter()
            .filter(|h| {
                !used_set.contains(&h.to_ascii_lowercase())
                    && known_cov.iter().any(|k| h.eq_ignore_ascii_case(k))
            })
            .cloned()
            .collect();
        if found.is_empty() {
            found = headers
                .iter()
                .filter(|h| {
                    let lo = h.to_ascii_lowercase();
                    !used_set.contains(&lo)
                        && is_indexed_prefix(&lo, &["z", "z_", "env", "env_", "cov", "cov_"])
                })
                .cloned()
                .collect();
        }
        found
    };

    let in_indices: Vec<usize> = input_cols
        .iter()
        .map(|c| table.column_index(c).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let out_indices: Vec<usize> = output_cols
        .iter()
        .map(|c| table.column_index(c).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let cov_indices: Vec<usize> = cov_cols
        .iter()
        .map(|c| table.column_index(c).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;

    let m = in_indices.len();
    let s = out_indices.len();
    let k_cov = cov_indices.len();

    type TabularRow = (String, Vec<f64>, Vec<f64>, Vec<f64>);
    let mut grouped: BTreeMap<String, Vec<TabularRow>> = BTreeMap::new();

    for (row_idx, row) in table.rows().iter().enumerate() {
        let period = period_idx
            .map(|c| row[c].trim().to_string())
            .unwrap_or_else(|| "1".to_string());
        let id = id_idx
            .map(|c| row[c].trim().to_string())
            .unwrap_or_else(|| format!("DMU_{}", row_idx + 1));

        let mut x = Vec::with_capacity(m);
        for (&ci, name) in in_indices.iter().zip(input_cols.iter()) {
            let v: f64 = row[ci].trim().parse().map_err(|_| {
                format!(
                    "invalid f64 '{}' at line {} col '{}'",
                    row[ci],
                    row_idx + 2,
                    name
                )
            })?;
            x.push(v);
        }
        let mut y = Vec::with_capacity(s);
        for (&ci, name) in out_indices.iter().zip(output_cols.iter()) {
            let v: f64 = row[ci].trim().parse().map_err(|_| {
                format!(
                    "invalid f64 '{}' at line {} col '{}'",
                    row[ci],
                    row_idx + 2,
                    name
                )
            })?;
            y.push(v);
        }
        let mut z = Vec::with_capacity(k_cov);
        for (&ci, name) in cov_indices.iter().zip(cov_cols.iter()) {
            let v: f64 = row[ci].trim().parse().map_err(|_| {
                format!(
                    "invalid f64 '{}' at line {} col '{}'",
                    row[ci],
                    row_idx + 2,
                    name
                )
            })?;
            z.push(v);
        }

        grouped.entry(period).or_default().push((id, x, y, z));
    }

    let mut period_labels: Vec<String> = grouped.keys().cloned().collect();
    sort_period_labels(&mut period_labels);

    let cs_period = if let Some(ref req) = args.period_filter {
        if !grouped.contains_key(req) {
            return Err(format!("requested --period '{req}' not found in CSV"));
        }
        req.clone()
    } else {
        period_labels[0].clone()
    };

    let cs_rows = grouped
        .get(&cs_period)
        .ok_or_else(|| format!("missing period '{cs_period}'"))?;
    let n_cs = cs_rows.len();
    let mut ids_cs = Vec::with_capacity(n_cs);
    let mut x_cs = Vec::with_capacity(n_cs * m);
    let mut y_cs = Vec::with_capacity(n_cs * s);
    let mut z_cs = Vec::with_capacity(n_cs * k_cov);
    for (id, x, y, z) in cs_rows {
        ids_cs.push(id.clone());
        x_cs.extend_from_slice(x);
        y_cs.extend_from_slice(y);
        z_cs.extend_from_slice(z);
    }

    let cross_section = DeaDataset::new(
        ids_cs.clone(),
        input_cols.clone(),
        output_cols.clone(),
        x_cs,
        y_cs,
    )
    .map_err(|e| e.to_string())?;

    let env = if k_cov > 0 {
        let raw_z = DenseMatrix::from_row_major(n_cs, k_cov, z_cs).map_err(|e| e.to_string())?;
        let e_data = if args.include_intercept {
            EnvironmentalData::with_intercept(cov_cols, &raw_z).map_err(|e| e.to_string())?
        } else {
            EnvironmentalData::new(cov_cols, raw_z, false).map_err(|e| e.to_string())?
        };
        Some(e_data)
    } else {
        None
    };

    let panel = if period_labels.len() >= 2 {
        // Intersect DMUs across all periods while preserving period-0 row ordering.
        type PeriodLookup<'a> = HashMap<&'a str, (&'a [f64], &'a [f64])>;
        let mut period_maps: Vec<PeriodLookup<'_>> = Vec::with_capacity(period_labels.len());
        for pl in &period_labels {
            let rows = &grouped[pl];
            let mut map = HashMap::with_capacity(rows.len());
            for (id, x, y, _) in rows {
                map.insert(id.as_str(), (x.as_slice(), y.as_slice()));
            }
            period_maps.push(map);
        }

        let first_rows = &grouped[&period_labels[0]];
        let common_ids: Vec<String> = first_rows
            .iter()
            .filter(|(id, _, _, _)| period_maps.iter().all(|pm| pm.contains_key(id.as_str())))
            .map(|(id, _, _, _)| id.clone())
            .collect();

        if common_ids.len() >= 2 {
            let mut periods = Vec::with_capacity(period_labels.len());
            for pm in &period_maps {
                let mut px = Vec::with_capacity(common_ids.len() * m);
                let mut py = Vec::with_capacity(common_ids.len() * s);
                for id in &common_ids {
                    if let Some(&(x, y)) = pm.get(id.as_str()) {
                        px.extend_from_slice(x);
                        py.extend_from_slice(y);
                    }
                }
                periods.push(
                    DeaDataset::new(
                        common_ids.clone(),
                        input_cols.clone(),
                        output_cols.clone(),
                        px,
                        py,
                    )
                    .map_err(|e| e.to_string())?,
                );
            }
            Some(PanelDeaDataset::new(period_labels.clone(), periods).map_err(|e| e.to_string())?)
        } else {
            None
        }
    } else {
        None
    };

    Ok(LoadedBankData {
        schema_mode: "tabular_dea",
        cross_section,
        panel,
        env,
        period_labels,
    })
}

fn load_bank_data(path: &Path, args: &CliArgs) -> Result<LoadedBankData, String> {
    let table = read_csv(path).map_err(|e| e.to_string())?;
    if is_raw_fdic_call_report_csv(table.headers(), args) {
        load_raw_fdic_call_reports(&table, args)
    } else {
        load_tabular_dea_csv(&table, args)
    }
}

fn coef_to_json(c: &CoefficientInference) -> JsonValue {
    JsonValue::Object(vec![
        ("name".to_string(), JsonValue::String(c.name.clone())),
        ("estimate".to_string(), JsonValue::Number(c.estimate)),
        (
            "bootstrap_mean".to_string(),
            JsonValue::Number(c.bootstrap_mean),
        ),
        (
            "bootstrap_bias".to_string(),
            JsonValue::Number(c.bootstrap_bias),
        ),
        (
            "bootstrap_std_err".to_string(),
            JsonValue::Number(c.bootstrap_std_err),
        ),
        ("ci_lower".to_string(), JsonValue::Number(c.ci_lower)),
        ("ci_upper".to_string(), JsonValue::Number(c.ci_upper)),
        (
            "quantile_lower".to_string(),
            JsonValue::Number(c.quantile_lower),
        ),
        (
            "quantile_upper".to_string(),
            JsonValue::Number(c.quantile_upper),
        ),
        (
            "p_value_two_sided".to_string(),
            JsonValue::Number(c.p_value_two_sided),
        ),
    ])
}

fn num_array(vals: &[f64]) -> JsonValue {
    JsonValue::Array(vals.iter().map(|&v| JsonValue::Number(v)).collect())
}

fn opt_num(v: Option<f64>) -> JsonValue {
    match v {
        Some(x) => JsonValue::Number(x),
        None => JsonValue::Null,
    }
}

fn dea_summary_json(res: &DeaResult, include_arrays: bool) -> JsonValue {
    let mut entries = vec![
        (
            "orientation".to_string(),
            JsonValue::String(format!("{:?}", res.orientation)),
        ),
        (
            "rts".to_string(),
            JsonValue::String(format!("{:?}", res.rts)),
        ),
        ("n_dmus".to_string(), JsonValue::Int(res.dmus.len() as i64)),
        ("mean_score".to_string(), JsonValue::Number(res.mean_score)),
        (
            "geometric_mean_score".to_string(),
            JsonValue::Number(res.geometric_mean_score),
        ),
        (
            "n_weakly_efficient".to_string(),
            JsonValue::Int(res.n_weakly_efficient as i64),
        ),
        (
            "n_strongly_efficient".to_string(),
            JsonValue::Int(res.n_strongly_efficient as i64),
        ),
    ];

    let has_se = res.dmus.iter().any(|d| d.scale_efficiency.is_some());
    if has_se {
        let ses: Vec<f64> = res.dmus.iter().filter_map(|d| d.scale_efficiency).collect();
        let mean_se = if ses.is_empty() {
            f64::NAN
        } else {
            kahan_sum(&ses) / (ses.len() as f64)
        };
        let mut n_crs = 0i64;
        let mut n_irs = 0i64;
        let mut n_drs = 0i64;
        for d in &res.dmus {
            match d.rts_classification {
                Some(RtsClassification::Constant) => n_crs += 1,
                Some(RtsClassification::Increasing) => n_irs += 1,
                Some(RtsClassification::Decreasing) => n_drs += 1,
                None => {}
            }
        }
        entries.push((
            "mean_scale_efficiency".to_string(),
            JsonValue::Number(mean_se),
        ));
        entries.push((
            "rts_counts".to_string(),
            JsonValue::Object(vec![
                ("constant".to_string(), JsonValue::Int(n_crs)),
                ("increasing".to_string(), JsonValue::Int(n_irs)),
                ("decreasing".to_string(), JsonValue::Int(n_drs)),
            ]),
        ));
    }

    if include_arrays {
        let scores: Vec<f64> = res.dmus.iter().map(|d| d.score).collect();
        let total_slacks: Vec<f64> = res.dmus.iter().map(|d| d.total_slack).collect();
        entries.push(("scores".to_string(), num_array(&scores)));
        entries.push(("total_slacks".to_string(), num_array(&total_slacks)));
        if has_se {
            entries.push((
                "scale_efficiency".to_string(),
                JsonValue::Array(
                    res.dmus
                        .iter()
                        .map(|d| opt_num(d.scale_efficiency))
                        .collect(),
                ),
            ));
        }
    }

    JsonValue::Object(entries)
}

fn dea_full_parity_json(res: &DeaResult) -> JsonValue {
    let dmus_json: Vec<JsonValue> = res
        .dmus
        .iter()
        .map(|d| {
            let peers_json: Vec<JsonValue> = d
                .peers
                .iter()
                .map(|p| {
                    JsonValue::Object(vec![
                        ("dmu_index".to_string(), JsonValue::Int(p.dmu_index as i64)),
                        ("dmu_id".to_string(), JsonValue::String(p.dmu_id.clone())),
                        ("weight".to_string(), JsonValue::Number(p.weight)),
                    ])
                })
                .collect();
            JsonValue::Object(vec![
                ("dmu_index".to_string(), JsonValue::Int(d.dmu_index as i64)),
                ("dmu_id".to_string(), JsonValue::String(d.dmu_id.clone())),
                ("score".to_string(), JsonValue::Number(d.score)),
                (
                    "shephard_distance".to_string(),
                    JsonValue::Number(d.shephard_distance),
                ),
                (
                    "inefficiency_delta".to_string(),
                    JsonValue::Number(d.inefficiency_delta),
                ),
                (
                    "is_weakly_efficient".to_string(),
                    JsonValue::Bool(d.is_weakly_efficient),
                ),
                (
                    "is_strongly_efficient".to_string(),
                    JsonValue::Bool(d.is_strongly_efficient),
                ),
                ("total_slack".to_string(), JsonValue::Number(d.total_slack)),
                ("input_slacks".to_string(), num_array(&d.input_slacks)),
                ("output_slacks".to_string(), num_array(&d.output_slacks)),
                (
                    "input_multipliers".to_string(),
                    num_array(&d.input_multipliers),
                ),
                (
                    "output_multipliers".to_string(),
                    num_array(&d.output_multipliers),
                ),
                (
                    "rts_intercept".to_string(),
                    JsonValue::Number(d.rts_intercept),
                ),
                ("scale_efficiency".to_string(), opt_num(d.scale_efficiency)),
                (
                    "rts_classification".to_string(),
                    match d.rts_classification {
                        Some(r) => JsonValue::String(format!("{r:?}")),
                        None => JsonValue::Null,
                    },
                ),
                ("peers".to_string(), JsonValue::Array(peers_json)),
            ])
        })
        .collect();

    JsonValue::Object(vec![
        (
            "orientation".to_string(),
            JsonValue::String(format!("{:?}", res.orientation)),
        ),
        (
            "rts".to_string(),
            JsonValue::String(format!("{:?}", res.rts)),
        ),
        ("mean_score".to_string(), JsonValue::Number(res.mean_score)),
        (
            "geometric_mean_score".to_string(),
            JsonValue::Number(res.geometric_mean_score),
        ),
        (
            "n_weakly_efficient".to_string(),
            JsonValue::Int(res.n_weakly_efficient as i64),
        ),
        (
            "n_strongly_efficient".to_string(),
            JsonValue::Int(res.n_strongly_efficient as i64),
        ),
        ("dmus".to_string(), JsonValue::Array(dmus_json)),
    ])
}

fn banker_rts_json(b: &BankerRtsTestResult) -> JsonValue {
    JsonValue::Object(vec![
        ("n_dmus".to_string(), JsonValue::Int(b.n_dmus as i64)),
        (
            "f_stat_exponential".to_string(),
            JsonValue::Number(b.f_stat_exponential),
        ),
        (
            "p_value_exponential".to_string(),
            JsonValue::Number(b.p_value_exponential),
        ),
        (
            "f_stat_half_normal".to_string(),
            JsonValue::Number(b.f_stat_half_normal),
        ),
        (
            "p_value_half_normal".to_string(),
            JsonValue::Number(b.p_value_half_normal),
        ),
    ])
}

fn malmquist_json(res: &MalmquistResult, include_dmus: bool) -> JsonValue {
    let transitions: Vec<JsonValue> = res
        .transitions
        .iter()
        .map(|tr| {
            let mut fields = vec![
                (
                    "from_period".to_string(),
                    JsonValue::String(tr.from_period.clone()),
                ),
                (
                    "to_period".to_string(),
                    JsonValue::String(tr.to_period.clone()),
                ),
                (
                    "n_feasible".to_string(),
                    JsonValue::Int(tr.n_feasible as i64),
                ),
                (
                    "n_infeasible".to_string(),
                    JsonValue::Int(tr.n_infeasible as i64),
                ),
                (
                    "geom_mean_ec".to_string(),
                    JsonValue::Number(tr.geom_mean_ec),
                ),
                (
                    "geom_mean_tc".to_string(),
                    JsonValue::Number(tr.geom_mean_tc),
                ),
                (
                    "geom_mean_tfp".to_string(),
                    JsonValue::Number(tr.geom_mean_tfp),
                ),
                ("geom_mean_pec".to_string(), opt_num(tr.geom_mean_pec)),
                ("geom_mean_sec".to_string(), opt_num(tr.geom_mean_sec)),
            ];
            if include_dmus {
                let dmus: Vec<JsonValue> = tr
                    .dmus
                    .iter()
                    .map(|d| {
                        JsonValue::Object(vec![
                            ("dmu_index".to_string(), JsonValue::Int(d.dmu_index as i64)),
                            ("dmu_id".to_string(), JsonValue::String(d.dmu_id.clone())),
                            ("is_feasible".to_string(), JsonValue::Bool(d.is_feasible)),
                            ("d_t_t".to_string(), JsonValue::Number(d.d_t_t)),
                            ("d_t1_t1".to_string(), JsonValue::Number(d.d_t1_t1)),
                            ("d_t_t1".to_string(), opt_num(d.d_t_t1)),
                            ("d_t1_t".to_string(), opt_num(d.d_t1_t)),
                            (
                                "efficiency_change".to_string(),
                                opt_num(d.efficiency_change),
                            ),
                            ("technical_change".to_string(), opt_num(d.technical_change)),
                            ("tfp_change".to_string(), opt_num(d.tfp_change)),
                            (
                                "pure_efficiency_change".to_string(),
                                opt_num(d.pure_efficiency_change),
                            ),
                            (
                                "scale_efficiency_change".to_string(),
                                opt_num(d.scale_efficiency_change),
                            ),
                        ])
                    })
                    .collect();
                fields.push(("dmus".to_string(), JsonValue::Array(dmus)));
            }
            JsonValue::Object(fields)
        })
        .collect();

    JsonValue::Object(vec![
        (
            "orientation".to_string(),
            JsonValue::String(format!("{:?}", res.orientation)),
        ),
        (
            "decompose_vrs".to_string(),
            JsonValue::Bool(res.decompose_vrs),
        ),
        (
            "overall_geom_mean_ec".to_string(),
            JsonValue::Number(res.overall_geom_mean_ec),
        ),
        (
            "overall_geom_mean_tc".to_string(),
            JsonValue::Number(res.overall_geom_mean_tc),
        ),
        (
            "overall_geom_mean_tfp".to_string(),
            JsonValue::Number(res.overall_geom_mean_tfp),
        ),
        (
            "overall_geom_mean_pec".to_string(),
            opt_num(res.overall_geom_mean_pec),
        ),
        (
            "overall_geom_mean_sec".to_string(),
            opt_num(res.overall_geom_mean_sec),
        ),
        ("transitions".to_string(), JsonValue::Array(transitions)),
    ])
}

fn bootstrap_json(res: &BootstrapResult, include_dmus: bool) -> JsonValue {
    let mut entries = vec![
        (
            "orientation".to_string(),
            JsonValue::String(format!("{:?}", res.orientation)),
        ),
        (
            "rts".to_string(),
            JsonValue::String(format!("{:?}", res.rts)),
        ),
        (
            "bandwidth_used".to_string(),
            JsonValue::Number(res.bandwidth_used),
        ),
        (
            "replications".to_string(),
            JsonValue::Int(res.replications as i64),
        ),
        ("alpha".to_string(), JsonValue::Number(res.alpha)),
        ("seed".to_string(), JsonValue::Int(res.seed as i64)),
        (
            "mean_original_score".to_string(),
            JsonValue::Number(res.mean_original_score),
        ),
        (
            "mean_bias_corrected_score".to_string(),
            JsonValue::Number(res.mean_bias_corrected_score),
        ),
        ("mean_bias".to_string(), JsonValue::Number(res.mean_bias)),
    ];

    if include_dmus {
        let dmus: Vec<JsonValue> = res
            .dmus
            .iter()
            .map(|d| {
                JsonValue::Object(vec![
                    ("dmu_index".to_string(), JsonValue::Int(d.dmu_index as i64)),
                    ("dmu_id".to_string(), JsonValue::String(d.dmu_id.clone())),
                    (
                        "original_score".to_string(),
                        JsonValue::Number(d.original_score),
                    ),
                    ("bias".to_string(), JsonValue::Number(d.bias)),
                    (
                        "bias_corrected_score".to_string(),
                        JsonValue::Number(d.bias_corrected_score),
                    ),
                    (
                        "bootstrap_std_err".to_string(),
                        JsonValue::Number(d.bootstrap_std_err),
                    ),
                    ("ci_lower".to_string(), JsonValue::Number(d.ci_lower)),
                    ("ci_upper".to_string(), JsonValue::Number(d.ci_upper)),
                    (
                        "bias_correction_recommended".to_string(),
                        JsonValue::Bool(d.bias_correction_recommended),
                    ),
                    (
                        "valid_replications".to_string(),
                        JsonValue::Int(d.valid_replications as i64),
                    ),
                ])
            })
            .collect();
        entries.push(("dmus".to_string(), JsonValue::Array(dmus)));
    } else {
        let bc: Vec<f64> = res.dmus.iter().map(|d| d.bias_corrected_score).collect();
        entries.push(("bias_corrected_scores".to_string(), num_array(&bc)));
    }

    JsonValue::Object(entries)
}

fn trunc_reg_mle_json(fit: &TruncRegResult, cov_names: &[String]) -> JsonValue {
    JsonValue::Object(vec![
        (
            "covariate_names".to_string(),
            JsonValue::Array(
                cov_names
                    .iter()
                    .map(|s| JsonValue::String(s.clone()))
                    .collect(),
            ),
        ),
        ("n_obs".to_string(), JsonValue::Int(fit.n_obs as i64)),
        ("dof".to_string(), JsonValue::Int(fit.dof as i64)),
        ("converged".to_string(), JsonValue::Bool(fit.converged)),
        (
            "iterations".to_string(),
            JsonValue::Int(fit.iterations as i64),
        ),
        ("grad_norm".to_string(), JsonValue::Number(fit.grad_norm)),
        (
            "log_likelihood".to_string(),
            JsonValue::Number(fit.log_likelihood),
        ),
        ("aic".to_string(), JsonValue::Number(fit.aic)),
        ("bic".to_string(), JsonValue::Number(fit.bic)),
        ("lr_statistic".to_string(), opt_num(fit.lr_statistic)),
        ("lr_p_value".to_string(), opt_num(fit.lr_p_value)),
        ("beta".to_string(), num_array(&fit.beta)),
        ("sigma".to_string(), JsonValue::Number(fit.sigma)),
        (
            "std_errors_beta".to_string(),
            num_array(&fit.std_errors_beta),
        ),
        (
            "std_error_sigma".to_string(),
            JsonValue::Number(fit.std_error_sigma),
        ),
        ("z_stats_beta".to_string(), num_array(&fit.z_stats_beta)),
        ("p_values_beta".to_string(), num_array(&fit.p_values_beta)),
        (
            "robust_std_errors_beta".to_string(),
            num_array(&fit.robust_std_errors_beta),
        ),
        (
            "robust_std_error_sigma".to_string(),
            JsonValue::Number(fit.robust_std_error_sigma),
        ),
        (
            "robust_z_stats_beta".to_string(),
            num_array(&fit.robust_z_stats_beta),
        ),
        (
            "robust_p_values_beta".to_string(),
            num_array(&fit.robust_p_values_beta),
        ),
    ])
}

/// Core estimation pipeline shared by `estimate` and `bench`.
struct PipelineOutput {
    ccr: DeaResult,
    bcc: DeaResult,
    banker_rts: BankerRtsTestResult,
    malmquist: Option<MalmquistResult>,
    bootstrap_sw98: Option<BootstrapResult>,
    sw07_alg2: Option<bankdea_core::Algorithm2Result>,
    ccr_ms: f64,
    bcc_ms: f64,
    banker_rts_ms: f64,
    malmquist_ms: f64,
    bootstrap_ms: f64,
    truncreg_ms: f64,
    total_ms: f64,
}

fn run_full_pipeline(
    data: &LoadedBankData,
    args: &CliArgs,
    boot_reps: usize,
    l1_reps: usize,
    l2_reps: usize,
) -> Result<PipelineOutput, String> {
    let t_total = Instant::now();

    let t0 = Instant::now();
    let ccr = solve_dea(
        &data.cross_section,
        &DeaConfig {
            orientation: args.orientation,
            rts: ReturnsToScale::Crs,
            compute_slacks: args.compute_slacks,
            compute_rts_classification: false,
            num_threads: args.num_threads,
            ..DeaConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let ccr_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    let bcc = solve_dea(
        &data.cross_section,
        &DeaConfig {
            orientation: args.orientation,
            rts: ReturnsToScale::Vrs,
            compute_slacks: args.compute_slacks,
            compute_rts_classification: true,
            num_threads: args.num_threads,
            ..DeaConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let bcc_ms = t1.elapsed().as_secs_f64() * 1e3;

    let t2 = Instant::now();
    let banker_rts = test_rts_banker(
        &data.cross_section,
        args.orientation,
        &DeaConfig {
            orientation: args.orientation,
            num_threads: args.num_threads,
            ..DeaConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let banker_rts_ms = t2.elapsed().as_secs_f64() * 1e3;

    let t3 = Instant::now();
    let malmquist = if !args.skip_malmquist {
        if let Some(ref panel) = data.panel {
            Some(
                solve_malmquist(
                    panel,
                    &MalmquistConfig {
                        orientation: Orientation::Output,
                        decompose_vrs: args.decompose_vrs,
                        num_threads: args.num_threads,
                        ..MalmquistConfig::default()
                    },
                )
                .map_err(|e| e.to_string())?,
            )
        } else {
            None
        }
    } else {
        None
    };
    let malmquist_ms = t3.elapsed().as_secs_f64() * 1e3;

    let t4 = Instant::now();
    let bootstrap_sw98 = if !args.skip_bootstrap && boot_reps >= 2 {
        Some(
            simar_wilson_1998_bootstrap(
                &data.cross_section,
                &BootstrapConfig {
                    orientation: args.orientation,
                    rts: ReturnsToScale::Vrs,
                    replications: boot_reps,
                    alpha: args.alpha,
                    bandwidth: args.bandwidth,
                    seed: args.seed,
                    num_threads: args.num_threads,
                    ..BootstrapConfig::default()
                },
            )
            .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let bootstrap_ms = t4.elapsed().as_secs_f64() * 1e3;

    let t5 = Instant::now();
    let sw07_alg2 = if !args.skip_truncreg {
        if let Some(ref env) = data.env {
            Some(
                simar_wilson_2007_algorithm2(
                    &data.cross_section,
                    env,
                    &Algorithm2Config {
                        orientation: args.orientation,
                        rts: ReturnsToScale::Vrs,
                        l1_replications: l1_reps,
                        l2_replications: l2_reps,
                        alpha: args.alpha,
                        seed: args.seed.wrapping_add(1),
                        num_threads: args.num_threads,
                        ..Algorithm2Config::default()
                    },
                )
                .map_err(|e| e.to_string())?,
            )
        } else {
            None
        }
    } else {
        None
    };
    let truncreg_ms = t5.elapsed().as_secs_f64() * 1e3;
    let total_ms = t_total.elapsed().as_secs_f64() * 1e3;

    Ok(PipelineOutput {
        ccr,
        bcc,
        banker_rts,
        malmquist,
        bootstrap_sw98,
        sw07_alg2,
        ccr_ms,
        bcc_ms,
        banker_rts_ms,
        malmquist_ms,
        bootstrap_ms,
        truncreg_ms,
        total_ms,
    })
}

fn run_estimate(args: &CliArgs) -> Result<(), String> {
    let input_path = args
        .input_path
        .as_deref()
        .ok_or("estimate requires --input <PATH>")?;
    let t_load = Instant::now();
    let data = load_bank_data(input_path, args)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let boot_reps = args.reps.unwrap_or(1_000);
    let l1_reps = args.l1_reps.unwrap_or(100);
    let l2_reps = args.l2_reps.unwrap_or(1_000);
    let out = run_full_pipeline(&data, args, boot_reps, l1_reps, l2_reps)?;

    let sw07_json = match &out.sw07_alg2 {
        Some(res) => JsonValue::Object(vec![
            ("algorithm".to_string(), JsonValue::Int(2)),
            (
                "n_stage1_interior".to_string(),
                JsonValue::Int(res.n_stage1_interior as i64),
            ),
            (
                "n_stage2_used".to_string(),
                JsonValue::Int(res.n_stage2_used as i64),
            ),
            (
                "l1_replications".to_string(),
                JsonValue::Int(res.l1_replications as i64),
            ),
            (
                "l2_valid_replications".to_string(),
                JsonValue::Int(res.l2_valid_replications as i64),
            ),
            (
                "stage1_log_likelihood".to_string(),
                JsonValue::Number(res.stage1_mle.log_likelihood),
            ),
            (
                "stage2_log_likelihood".to_string(),
                JsonValue::Number(res.stage2_mle.log_likelihood),
            ),
            (
                "stage2_aic".to_string(),
                JsonValue::Number(res.stage2_mle.aic),
            ),
            (
                "stage2_bic".to_string(),
                JsonValue::Number(res.stage2_mle.bic),
            ),
            (
                "coefficients".to_string(),
                JsonValue::Array(res.coefficients.iter().map(coef_to_json).collect()),
            ),
            ("sigma".to_string(), coef_to_json(&res.sigma_inference)),
        ]),
        None => JsonValue::Null,
    };

    let payload = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("estimate".to_string()),
        ),
        (
            "input".to_string(),
            JsonValue::String(input_path.display().to_string()),
        ),
        (
            "schema_mode".to_string(),
            JsonValue::String(data.schema_mode.to_string()),
        ),
        (
            "n_dmus".to_string(),
            JsonValue::Int(data.cross_section.n_dmus() as i64),
        ),
        (
            "n_inputs".to_string(),
            JsonValue::Int(data.cross_section.n_inputs() as i64),
        ),
        (
            "n_outputs".to_string(),
            JsonValue::Int(data.cross_section.n_outputs() as i64),
        ),
        (
            "n_periods".to_string(),
            JsonValue::Int(data.period_labels.len() as i64),
        ),
        (
            "n_covariates".to_string(),
            JsonValue::Int(
                data.env
                    .as_ref()
                    .map(|e| e.n_covariates() as i64)
                    .unwrap_or(0),
            ),
        ),
        (
            "threads_used".to_string(),
            JsonValue::Int(effective_threads(args.num_threads) as i64),
        ),
        ("load_ms".to_string(), JsonValue::Number(load_ms)),
        ("elapsed_ms".to_string(), JsonValue::Number(out.total_ms)),
        (
            "stage_elapsed_ms".to_string(),
            JsonValue::Object(vec![
                ("ccr_ms".to_string(), JsonValue::Number(out.ccr_ms)),
                ("bcc_ms".to_string(), JsonValue::Number(out.bcc_ms)),
                (
                    "banker_rts_ms".to_string(),
                    JsonValue::Number(out.banker_rts_ms),
                ),
                (
                    "malmquist_ms".to_string(),
                    JsonValue::Number(out.malmquist_ms),
                ),
                (
                    "bootstrap_sw98_ms".to_string(),
                    JsonValue::Number(out.bootstrap_ms),
                ),
                (
                    "truncreg_sw07_ms".to_string(),
                    JsonValue::Number(out.truncreg_ms),
                ),
            ]),
        ),
        ("ccr".to_string(), dea_summary_json(&out.ccr, true)),
        ("bcc".to_string(), dea_summary_json(&out.bcc, true)),
        (
            "banker_rts_test".to_string(),
            banker_rts_json(&out.banker_rts),
        ),
        (
            "malmquist".to_string(),
            match &out.malmquist {
                Some(m) => malmquist_json(m, false),
                None => JsonValue::Null,
            },
        ),
        (
            "bootstrap_sw98".to_string(),
            match &out.bootstrap_sw98 {
                Some(b) => bootstrap_json(b, false),
                None => JsonValue::Null,
            },
        ),
        ("truncreg_sw07".to_string(), sw07_json),
    ]);

    emit_json(&payload, args.output_path.as_deref())?;
    Ok(())
}

fn run_parity(args: &CliArgs) -> Result<(), String> {
    let input_path = args
        .input_path
        .as_deref()
        .ok_or("parity requires --input <PATH>")?;
    let t_start = Instant::now();
    let data = load_bank_data(input_path, args)?;

    let ccr_input = solve_dea(
        &data.cross_section,
        &DeaConfig {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Crs,
            compute_slacks: true,
            compute_rts_classification: false,
            num_threads: args.num_threads,
            ..DeaConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;

    let ccr_output = solve_dea(
        &data.cross_section,
        &DeaConfig {
            orientation: Orientation::Output,
            rts: ReturnsToScale::Crs,
            compute_slacks: true,
            compute_rts_classification: false,
            num_threads: args.num_threads,
            ..DeaConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;

    let bcc_input = solve_dea(
        &data.cross_section,
        &DeaConfig {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Vrs,
            compute_slacks: true,
            compute_rts_classification: true,
            num_threads: args.num_threads,
            ..DeaConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;

    let bcc_output = solve_dea(
        &data.cross_section,
        &DeaConfig {
            orientation: Orientation::Output,
            rts: ReturnsToScale::Vrs,
            compute_slacks: true,
            compute_rts_classification: true,
            num_threads: args.num_threads,
            ..DeaConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;

    let banker_rts = test_rts_banker(
        &data.cross_section,
        Orientation::Input,
        &DeaConfig {
            orientation: Orientation::Input,
            num_threads: args.num_threads,
            ..DeaConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;

    let (malm_out_json, malm_in_json) = if let Some(ref panel) = data.panel {
        let mo = solve_malmquist(
            panel,
            &MalmquistConfig {
                orientation: Orientation::Output,
                decompose_vrs: true,
                num_threads: args.num_threads,
                ..MalmquistConfig::default()
            },
        )
        .map_err(|e| e.to_string())?;
        let mi = solve_malmquist(
            panel,
            &MalmquistConfig {
                orientation: Orientation::Input,
                decompose_vrs: true,
                num_threads: args.num_threads,
                ..MalmquistConfig::default()
            },
        )
        .map_err(|e| e.to_string())?;
        (malmquist_json(&mo, true), malmquist_json(&mi, true))
    } else {
        (JsonValue::Null, JsonValue::Null)
    };

    let boot_reps = args.reps.unwrap_or(200);
    let sw98 = simar_wilson_1998_bootstrap(
        &data.cross_section,
        &BootstrapConfig {
            orientation: Orientation::Input,
            rts: ReturnsToScale::Vrs,
            replications: boot_reps,
            alpha: args.alpha,
            bandwidth: args.bandwidth,
            seed: args.seed,
            num_threads: args.num_threads,
            ..BootstrapConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;

    let (trunc_mle_json, sw07_a1_json, sw07_a2_json) = if let Some(ref env) = data.env {
        // Direct interior truncated normal MLE on BCC input-oriented inefficiency delta >= 1.
        let tcfg = TruncRegConfig::default();
        let threshold = tcfg.truncation_point + tcfg.boundary_tol;
        let interior: Vec<usize> = bcc_input
            .dmus
            .iter()
            .enumerate()
            .filter(|(_, d)| d.inefficiency_delta > threshold)
            .map(|(i, _)| i)
            .collect();
        let mle_j = if interior.len() > env.n_covariates() + 1 {
            let y_int: Vec<f64> = interior
                .iter()
                .map(|&i| bcc_input.dmus[i].inefficiency_delta)
                .collect();
            let k = env.n_covariates();
            let mut z_data = Vec::with_capacity(interior.len() * k);
            for &idx in &interior {
                let row = env.matrix().row(idx).map_err(|e| e.to_string())?;
                z_data.extend_from_slice(row);
            }
            let z_int = DenseMatrix::from_row_major(interior.len(), k, z_data)
                .map_err(|e| e.to_string())?;
            let fit =
                fit_left_truncated_normal_mle(&y_int, &z_int, &tcfg).map_err(|e| e.to_string())?;
            trunc_reg_mle_json(&fit, env.covariate_names())
        } else {
            JsonValue::Null
        };

        let l1_reps = args.l1_reps.unwrap_or(100);
        let l2_reps = args.l2_reps.unwrap_or(500);
        let a1 = simar_wilson_2007_algorithm1(
            &data.cross_section,
            env,
            &Algorithm1Config {
                orientation: Orientation::Input,
                rts: ReturnsToScale::Vrs,
                replications: l2_reps,
                alpha: args.alpha,
                seed: args.seed.wrapping_add(1),
                num_threads: args.num_threads,
                ..Algorithm1Config::default()
            },
        )
        .map_err(|e| e.to_string())?;
        let a2 = simar_wilson_2007_algorithm2(
            &data.cross_section,
            env,
            &Algorithm2Config {
                orientation: Orientation::Input,
                rts: ReturnsToScale::Vrs,
                l1_replications: l1_reps,
                l2_replications: l2_reps,
                alpha: args.alpha,
                seed: args.seed.wrapping_add(2),
                num_threads: args.num_threads,
                ..Algorithm2Config::default()
            },
        )
        .map_err(|e| e.to_string())?;

        let a1_j = JsonValue::Object(vec![
            ("n_total".to_string(), JsonValue::Int(a1.n_total as i64)),
            (
                "n_interior".to_string(),
                JsonValue::Int(a1.n_interior as i64),
            ),
            (
                "valid_replications".to_string(),
                JsonValue::Int(a1.valid_replications as i64),
            ),
            (
                "log_likelihood".to_string(),
                JsonValue::Number(a1.mle.log_likelihood),
            ),
            (
                "coefficients".to_string(),
                JsonValue::Array(a1.coefficients.iter().map(coef_to_json).collect()),
            ),
            ("sigma".to_string(), coef_to_json(&a1.sigma_inference)),
        ]);

        let a2_j = JsonValue::Object(vec![
            ("n_total".to_string(), JsonValue::Int(a2.n_total as i64)),
            (
                "n_stage1_interior".to_string(),
                JsonValue::Int(a2.n_stage1_interior as i64),
            ),
            (
                "n_stage2_used".to_string(),
                JsonValue::Int(a2.n_stage2_used as i64),
            ),
            (
                "l1_replications".to_string(),
                JsonValue::Int(a2.l1_replications as i64),
            ),
            (
                "l2_valid_replications".to_string(),
                JsonValue::Int(a2.l2_valid_replications as i64),
            ),
            (
                "stage1_log_likelihood".to_string(),
                JsonValue::Number(a2.stage1_mle.log_likelihood),
            ),
            (
                "stage2_log_likelihood".to_string(),
                JsonValue::Number(a2.stage2_mle.log_likelihood),
            ),
            (
                "stage2_mle".to_string(),
                trunc_reg_mle_json(&a2.stage2_mle, env.covariate_names()),
            ),
            (
                "bias_corrected_delta".to_string(),
                num_array(&a2.bias_corrected_delta),
            ),
            (
                "coefficients".to_string(),
                JsonValue::Array(a2.coefficients.iter().map(coef_to_json).collect()),
            ),
            ("sigma".to_string(), coef_to_json(&a2.sigma_inference)),
        ]);

        (mle_j, a1_j, a2_j)
    } else {
        (JsonValue::Null, JsonValue::Null, JsonValue::Null)
    };

    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1e3;

    let payload = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("parity".to_string()),
        ),
        (
            "input".to_string(),
            JsonValue::String(input_path.display().to_string()),
        ),
        (
            "schema_mode".to_string(),
            JsonValue::String(data.schema_mode.to_string()),
        ),
        (
            "n_dmus".to_string(),
            JsonValue::Int(data.cross_section.n_dmus() as i64),
        ),
        (
            "n_inputs".to_string(),
            JsonValue::Int(data.cross_section.n_inputs() as i64),
        ),
        (
            "n_outputs".to_string(),
            JsonValue::Int(data.cross_section.n_outputs() as i64),
        ),
        (
            "n_periods".to_string(),
            JsonValue::Int(data.period_labels.len() as i64),
        ),
        ("seed".to_string(), JsonValue::Int(args.seed as i64)),
        ("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)),
        ("ccr_input".to_string(), dea_full_parity_json(&ccr_input)),
        ("ccr_output".to_string(), dea_full_parity_json(&ccr_output)),
        ("bcc_input".to_string(), dea_full_parity_json(&bcc_input)),
        ("bcc_output".to_string(), dea_full_parity_json(&bcc_output)),
        ("banker_rts_test".to_string(), banker_rts_json(&banker_rts)),
        ("malmquist_output".to_string(), malm_out_json),
        ("malmquist_input".to_string(), malm_in_json),
        (
            "bootstrap_sw98_vrs_input".to_string(),
            bootstrap_json(&sw98, true),
        ),
        ("trunc_reg_mle".to_string(), trunc_mle_json),
        ("sw07_algorithm1".to_string(), sw07_a1_json),
        ("sw07_algorithm2".to_string(), sw07_a2_json),
    ]);

    emit_json(&payload, args.output_path.as_deref())?;
    Ok(())
}

fn median_of(values: &[f64]) -> Result<f64, String> {
    let mut copy = values.to_vec();
    quantile_type7(&mut copy, 0.5).map_err(|e| e.to_string())
}

fn run_bench(args: &CliArgs) -> Result<(), String> {
    let input_path = args
        .input_path
        .as_deref()
        .ok_or("bench requires --input <PATH>")?;
    let t_load = Instant::now();
    let data = load_bank_data(input_path, args)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let boot_reps = args.reps.unwrap_or(1_000);
    let l1_reps = args.l1_reps.unwrap_or(100);
    let l2_reps = args.l2_reps.unwrap_or(1_000);

    // 1. Cold end-to-end run.
    let cold = run_full_pipeline(&data, args, boot_reps, l1_reps, l2_reps)?;

    // 2. Warm timed runs.
    let mut warm_totals = Vec::with_capacity(args.runs);
    let mut warm_ccr = Vec::with_capacity(args.runs);
    let mut warm_bcc = Vec::with_capacity(args.runs);
    let mut warm_banker = Vec::with_capacity(args.runs);
    let mut warm_malm = Vec::with_capacity(args.runs);
    let mut warm_boot = Vec::with_capacity(args.runs);
    let mut warm_trunc = Vec::with_capacity(args.runs);
    let mut last_out = cold;
    let cold_ms = last_out.total_ms;
    let cold_stages = JsonValue::Object(vec![
        ("ccr_ms".to_string(), JsonValue::Number(last_out.ccr_ms)),
        ("bcc_ms".to_string(), JsonValue::Number(last_out.bcc_ms)),
        (
            "banker_rts_ms".to_string(),
            JsonValue::Number(last_out.banker_rts_ms),
        ),
        (
            "malmquist_ms".to_string(),
            JsonValue::Number(last_out.malmquist_ms),
        ),
        (
            "bootstrap_sw98_ms".to_string(),
            JsonValue::Number(last_out.bootstrap_ms),
        ),
        (
            "truncreg_sw07_ms".to_string(),
            JsonValue::Number(last_out.truncreg_ms),
        ),
    ]);

    for _ in 0..args.runs {
        let run_out = run_full_pipeline(&data, args, boot_reps, l1_reps, l2_reps)?;
        warm_totals.push(run_out.total_ms);
        warm_ccr.push(run_out.ccr_ms);
        warm_bcc.push(run_out.bcc_ms);
        warm_banker.push(run_out.banker_rts_ms);
        warm_malm.push(run_out.malmquist_ms);
        warm_boot.push(run_out.bootstrap_ms);
        warm_trunc.push(run_out.truncreg_ms);
        last_out = run_out;
    }

    let median_ms = median_of(&warm_totals)?;
    let min_ms = warm_totals.iter().copied().fold(f64::INFINITY, f64::min);
    let max_ms = warm_totals
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mean_ms = kahan_sum(&warm_totals) / (warm_totals.len() as f64);

    let key_estimates = JsonValue::Object(vec![
        (
            "ccr_mean_score".to_string(),
            JsonValue::Number(last_out.ccr.mean_score),
        ),
        (
            "ccr_n_strongly_efficient".to_string(),
            JsonValue::Int(last_out.ccr.n_strongly_efficient as i64),
        ),
        (
            "bcc_mean_score".to_string(),
            JsonValue::Number(last_out.bcc.mean_score),
        ),
        (
            "bcc_n_strongly_efficient".to_string(),
            JsonValue::Int(last_out.bcc.n_strongly_efficient as i64),
        ),
        (
            "malmquist_geom_mean_tfp".to_string(),
            opt_num(last_out.malmquist.as_ref().map(|m| m.overall_geom_mean_tfp)),
        ),
        (
            "malmquist_geom_mean_ec".to_string(),
            opt_num(last_out.malmquist.as_ref().map(|m| m.overall_geom_mean_ec)),
        ),
        (
            "malmquist_geom_mean_tc".to_string(),
            opt_num(last_out.malmquist.as_ref().map(|m| m.overall_geom_mean_tc)),
        ),
        (
            "sw98_bandwidth".to_string(),
            opt_num(last_out.bootstrap_sw98.as_ref().map(|b| b.bandwidth_used)),
        ),
        (
            "sw98_mean_bias_corrected_score".to_string(),
            opt_num(
                last_out
                    .bootstrap_sw98
                    .as_ref()
                    .map(|b| b.mean_bias_corrected_score),
            ),
        ),
        (
            "sw98_mean_bias".to_string(),
            opt_num(last_out.bootstrap_sw98.as_ref().map(|b| b.mean_bias)),
        ),
        (
            "sw07_stage2_log_likelihood".to_string(),
            opt_num(
                last_out
                    .sw07_alg2
                    .as_ref()
                    .map(|r| r.stage2_mle.log_likelihood),
            ),
        ),
        (
            "sw07_coefficients".to_string(),
            match &last_out.sw07_alg2 {
                Some(r) => JsonValue::Array(r.coefficients.iter().map(coef_to_json).collect()),
                None => JsonValue::Null,
            },
        ),
    ]);

    let threads_used = effective_threads(args.num_threads);
    let threads_1_ms = if threads_used > 1 {
        let mut single_args = args.clone();
        single_args.num_threads = 1;
        let t1_out = run_full_pipeline(&data, &single_args, boot_reps, l1_reps, l2_reps)?;
        t1_out.total_ms
    } else {
        median_ms
    };
    let thread_speedup = if median_ms > 0.0 {
        threads_1_ms / median_ms
    } else {
        1.0
    };

    let payload = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("bench".to_string()),
        ),
        (
            "input".to_string(),
            JsonValue::String(input_path.display().to_string()),
        ),
        (
            "schema_mode".to_string(),
            JsonValue::String(data.schema_mode.to_string()),
        ),
        (
            "n_dmus".to_string(),
            JsonValue::Int(data.cross_section.n_dmus() as i64),
        ),
        (
            "n_inputs".to_string(),
            JsonValue::Int(data.cross_section.n_inputs() as i64),
        ),
        (
            "n_outputs".to_string(),
            JsonValue::Int(data.cross_section.n_outputs() as i64),
        ),
        (
            "n_periods".to_string(),
            JsonValue::Int(data.period_labels.len() as i64),
        ),
        (
            "bootstrap_reps".to_string(),
            JsonValue::Int(if args.skip_bootstrap {
                0
            } else {
                boot_reps as i64
            }),
        ),
        ("warm_runs".to_string(), JsonValue::Int(args.runs as i64)),
        (
            "threads_used".to_string(),
            JsonValue::Int(threads_used as i64),
        ),
        ("load_ms".to_string(), JsonValue::Number(load_ms)),
        ("cold_ms".to_string(), JsonValue::Number(cold_ms)),
        ("cold_stage_ms".to_string(), cold_stages),
        ("warm_runs_ms".to_string(), num_array(&warm_totals)),
        ("median_ms".to_string(), JsonValue::Number(median_ms)),
        ("scale_ms_median".to_string(), JsonValue::Number(median_ms)),
        (
            "threads_scaling".to_string(),
            JsonValue::Object(vec![
                ("threads_1_ms".to_string(), JsonValue::Number(threads_1_ms)),
                ("threads_n".to_string(), JsonValue::Int(threads_used as i64)),
                ("threads_n_ms".to_string(), JsonValue::Number(median_ms)),
                ("speedup".to_string(), JsonValue::Number(thread_speedup)),
            ]),
        ),
        ("mean_ms".to_string(), JsonValue::Number(mean_ms)),
        ("min_ms".to_string(), JsonValue::Number(min_ms)),
        ("max_ms".to_string(), JsonValue::Number(max_ms)),
        (
            "stage_median_ms".to_string(),
            JsonValue::Object(vec![
                (
                    "ccr_ms".to_string(),
                    JsonValue::Number(median_of(&warm_ccr)?),
                ),
                (
                    "bcc_ms".to_string(),
                    JsonValue::Number(median_of(&warm_bcc)?),
                ),
                (
                    "banker_rts_ms".to_string(),
                    JsonValue::Number(median_of(&warm_banker)?),
                ),
                (
                    "malmquist_ms".to_string(),
                    JsonValue::Number(median_of(&warm_malm)?),
                ),
                (
                    "bootstrap_sw98_ms".to_string(),
                    JsonValue::Number(median_of(&warm_boot)?),
                ),
                (
                    "truncreg_sw07_ms".to_string(),
                    JsonValue::Number(median_of(&warm_trunc)?),
                ),
            ]),
        ),
        ("estimates".to_string(), key_estimates),
    ]);

    emit_json(&payload, args.output_path.as_deref())?;
    Ok(())
}

fn build_demo_banking_panel(n: usize, seed: u64) -> Result<LoadedBankData, String> {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut ids = Vec::with_capacity(n);
    let mut x1 = Vec::with_capacity(n * 3);
    let mut y1 = Vec::with_capacity(n * 3);
    let mut x2 = Vec::with_capacity(n * 3);
    let mut y2 = Vec::with_capacity(n * 3);
    let mut z_data = Vec::with_capacity(n * 2);

    for i in 0..n {
        ids.push(format!("BANK_{:03}", i + 1));
        let log_size = rng.next_standard_normal();
        let cap_ratio = rng.next_standard_normal();
        z_data.push(log_size);
        z_data.push(cap_ratio);

        let mu_delta = 1.22 + 0.18 * log_size - 0.14 * cap_ratio;
        let delta_t1 = rng
            .next_left_truncated_normal(mu_delta, 0.18, 1.0)
            .map_err(|e| e.to_string())?;
        let delta_t2 = (delta_t1 * (0.98 + 0.04 * rng.next_f64_unit())).max(1.0);

        let scale = (2.8 * rng.next_f64_unit() + 9.0).exp();
        let dep1 = scale * (0.85 + 0.30 * rng.next_f64_unit());
        let eq1 = 0.11 * scale * (0.80 + 0.40 * rng.next_f64_unit());
        let ie1 = 0.035 * scale * (0.80 + 0.40 * rng.next_f64_unit());

        let eff1 = 1.0 / delta_t1;
        let loans1 = eff1 * (0.68 * dep1 + 1.40 * eq1) * (0.92 + 0.16 * rng.next_f64_unit());
        let oea1 = eff1 * (0.34 * dep1 + 0.75 * eq1) * (0.92 + 0.16 * rng.next_f64_unit());
        let ii1 = eff1 * (1.75 * ie1 + 0.025 * dep1) * (0.92 + 0.16 * rng.next_f64_unit());

        x1.extend_from_slice(&[dep1, eq1, ie1]);
        y1.extend_from_slice(&[loans1, oea1, ii1]);

        // Period 2: +4.5% technical frontier shift + modest bank growth.
        let growth_in = 1.02 + 0.03 * rng.next_f64_unit();
        let dep2 = dep1 * growth_in;
        let eq2 = eq1 * (1.01 + 0.04 * rng.next_f64_unit());
        let ie2 = ie1 * (1.01 + 0.04 * rng.next_f64_unit());
        let tech_shift = 1.045;
        let rel_eff = delta_t1 / delta_t2;
        x2.extend_from_slice(&[dep2, eq2, ie2]);
        y2.extend_from_slice(&[
            loans1 * growth_in * tech_shift * rel_eff,
            oea1 * growth_in * tech_shift * rel_eff,
            ii1 * growth_in * tech_shift * rel_eff,
        ]);
    }

    let in_names = vec![
        "total_deposits".to_string(),
        "total_equity".to_string(),
        "interest_expense".to_string(),
    ];
    let out_names = vec![
        "total_loans_net".to_string(),
        "other_earning_assets".to_string(),
        "interest_income".to_string(),
    ];

    let ds1 = DeaDataset::new(ids.clone(), in_names.clone(), out_names.clone(), x1, y1)
        .map_err(|e| e.to_string())?;
    let ds2 = DeaDataset::new(ids, in_names, out_names, x2, y2).map_err(|e| e.to_string())?;
    let raw_z = DenseMatrix::from_row_major(n, 2, z_data).map_err(|e| e.to_string())?;
    let env = EnvironmentalData::with_intercept(
        vec!["log_size_std".to_string(), "capital_ratio_std".to_string()],
        &raw_z,
    )
    .map_err(|e| e.to_string())?;
    let panel = PanelDeaDataset::new(
        vec!["2024".to_string(), "2025".to_string()],
        vec![ds1.clone(), ds2],
    )
    .map_err(|e| e.to_string())?;

    Ok(LoadedBankData {
        schema_mode: "synthetic_banking_demo",
        cross_section: ds1,
        panel: Some(panel),
        env: Some(env),
        period_labels: vec!["2024".to_string(), "2025".to_string()],
    })
}

fn run_demo(args: &CliArgs) -> Result<(), String> {
    let n_banks = 60usize;
    let boot_reps = args.reps.unwrap_or(200);
    let l1_reps = args.l1_reps.unwrap_or(50);
    let l2_reps = args.l2_reps.unwrap_or(200);

    let data = build_demo_banking_panel(n_banks, args.seed)?;
    let out = run_full_pipeline(&data, args, boot_reps, l1_reps, l2_reps)?;

    let mut n_crs = 0usize;
    let mut n_irs = 0usize;
    let mut n_drs = 0usize;
    let mut se_vals = Vec::with_capacity(n_banks);
    for d in &out.bcc.dmus {
        if let Some(se) = d.scale_efficiency {
            se_vals.push(se);
        }
        match d.rts_classification {
            Some(RtsClassification::Constant) => n_crs += 1,
            Some(RtsClassification::Increasing) => n_irs += 1,
            Some(RtsClassification::Decreasing) => n_drs += 1,
            None => {}
        }
    }
    let mean_se = kahan_sum(&se_vals) / (se_vals.len().max(1) as f64);

    println!("==========================================================================");
    println!(
        " bankdea {} — Synthetic Commercial Banking DEA / Malmquist / SW Demo",
        env!("CARGO_PKG_VERSION")
    );
    println!("==========================================================================");
    println!(
        " Panel   : N = {} banks | 3 inputs x 3 outputs | 2 periods (2024 -> 2025)",
        n_banks
    );
    println!(
        " Threads : {} | Seed: {} | Total elapsed: {:.2} ms",
        effective_threads(args.num_threads),
        args.seed,
        out.total_ms
    );
    println!("--------------------------------------------------------------------------");
    println!(
        " CCR (CRS) Input DEA : mean = {:.6} | geom = {:.6} | strong eff = {:>2}/{} ({:.2} ms)",
        out.ccr.mean_score,
        out.ccr.geometric_mean_score,
        out.ccr.n_strongly_efficient,
        n_banks,
        out.ccr_ms
    );
    println!(
        " BCC (VRS) Input DEA : mean = {:.6} | geom = {:.6} | strong eff = {:>2}/{} ({:.2} ms)",
        out.bcc.mean_score,
        out.bcc.geometric_mean_score,
        out.bcc.n_strongly_efficient,
        n_banks,
        out.bcc_ms
    );
    println!(
        " Scale Efficiency    : mean SE = {:.6} | RTS: CRS={}, IRS={}, DRS={}",
        mean_se, n_crs, n_irs, n_drs
    );
    println!(
        " Banker (1993) RTS F : F_exp = {:.4} (p = {:.4e}) | F_hn = {:.4} (p = {:.4e})",
        out.banker_rts.f_stat_exponential,
        out.banker_rts.p_value_exponential,
        out.banker_rts.f_stat_half_normal,
        out.banker_rts.p_value_half_normal
    );

    if let Some(ref m) = out.malmquist {
        println!("--------------------------------------------------------------------------");
        println!(
            " Malmquist TFP (2024->2025, {:.2} ms): TFP = {:.6} = EC ({:.6}) x TC ({:.6})",
            out.malmquist_ms,
            m.overall_geom_mean_tfp,
            m.overall_geom_mean_ec,
            m.overall_geom_mean_tc
        );
        if let (Some(pec), Some(sec)) = (m.overall_geom_mean_pec, m.overall_geom_mean_sec) {
            println!(
                " VRS 3-Way Decomp    : PEC = {:.6} | SEC = {:.6} | TC = {:.6}",
                pec, sec, m.overall_geom_mean_tc
            );
        }
    }

    if let Some(ref sw98) = out.bootstrap_sw98 {
        println!("--------------------------------------------------------------------------");
        println!(
            " Simar-Wilson (1998) : B = {} | h = {:.6} | {:.2} ms",
            sw98.replications, sw98.bandwidth_used, out.bootstrap_ms
        );
        println!(
            "   Original mean = {:.6} | Bias-corrected mean = {:.6} | Mean bias = {:+.6}",
            sw98.mean_original_score, sw98.mean_bias_corrected_score, sw98.mean_bias
        );
    }

    if let Some(ref sw07) = out.sw07_alg2 {
        println!("--------------------------------------------------------------------------");
        println!(
            " Simar-Wilson (2007) Alg #2 : L1 = {}, L2 = {}/{} | LL = {:.4} | {:.2} ms",
            sw07.l1_replications,
            sw07.l2_valid_replications,
            l2_reps,
            sw07.stage2_mle.log_likelihood,
            out.truncreg_ms
        );
        println!(
            "   {:<20} {:>10} {:>10} {:>23} {:>10}",
            "Parameter", "Estimate", "Boot SE", "95% Centered CI", "p-value"
        );
        for c in &sw07.coefficients {
            println!(
                "   {:<20} {:>10.5} {:>10.5} [{:>9.5}, {:>9.5}] {:>10.4}",
                c.name,
                c.estimate,
                c.bootstrap_std_err,
                c.ci_lower,
                c.ci_upper,
                c.p_value_two_sided
            );
        }
        let s = &sw07.sigma_inference;
        println!(
            "   {:<20} {:>10.5} {:>10.5} [{:>9.5}, {:>9.5}] {:>10.4}",
            s.name, s.estimate, s.bootstrap_std_err, s.ci_lower, s.ci_upper, s.p_value_two_sided
        );
    }
    println!("==========================================================================");
    Ok(())
}

fn print_info_json(
    orientation: Orientation,
    rts: ReturnsToScale,
    output: Option<&Path>,
) -> Result<(), String> {
    let dea_cfg = DeaConfig {
        orientation,
        rts,
        ..DeaConfig::default()
    };
    let malm_cfg = MalmquistConfig::default();
    let boot_cfg = BootstrapConfig::default();
    let sw07_cfg = Algorithm2Config::default();

    let payload = JsonValue::Object(vec![
        (
            "package".to_string(),
            JsonValue::String(env!("CARGO_PKG_NAME").to_string()),
        ),
        (
            "version".to_string(),
            JsonValue::String(env!("CARGO_PKG_VERSION").to_string()),
        ),
        (
            "available_parallelism".to_string(),
            JsonValue::Int(effective_threads(0) as i64),
        ),
        (
            "orientation".to_string(),
            JsonValue::String(format!("{:?}", dea_cfg.orientation)),
        ),
        (
            "rts".to_string(),
            JsonValue::String(format!("{:?}", dea_cfg.rts)),
        ),
        (
            "simplex_feasibility_tol".to_string(),
            JsonValue::Number(dea_cfg.simplex.feasibility_tol),
        ),
        (
            "simplex_optimality_tol".to_string(),
            JsonValue::Number(dea_cfg.simplex.optimality_tol),
        ),
        (
            "malmquist_decompose_vrs".to_string(),
            JsonValue::Bool(malm_cfg.decompose_vrs),
        ),
        (
            "sw98_default_replications".to_string(),
            JsonValue::Int(boot_cfg.replications as i64),
        ),
        (
            "sw07_default_l1_replications".to_string(),
            JsonValue::Int(sw07_cfg.l1_replications as i64),
        ),
        (
            "sw07_default_l2_replications".to_string(),
            JsonValue::Int(sw07_cfg.l2_replications as i64),
        ),
    ]);
    emit_json(&payload, output)
}

fn run() -> Result<(), String> {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    if raw_args.is_empty() {
        print_usage();
        return Ok(());
    }

    let args = parse_cli_args(&raw_args)?;
    let id_col_default = args.id_col.as_deref().unwrap_or("dmu_id");
    let period_col_default = args.period_col.as_deref().unwrap_or("period");

    match args.command.as_str() {
        "help" | "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        "info" => print_info_json(args.orientation, args.rts, args.output_path.as_deref()),
        "estimate" => run_estimate(&args),
        "parity" => run_parity(&args),
        "bench" => run_bench(&args),
        "demo" => run_demo(&args),
        "dea" => {
            let path = args
                .input_path
                .as_deref()
                .ok_or("missing required --input/--csv <PATH>")?;
            let in_refs: Vec<&str> = args.input_cols.iter().map(String::as_str).collect();
            let out_refs: Vec<&str> = args.output_cols.iter().map(String::as_str).collect();
            let dataset = load_dea_dataset_from_csv(path, id_col_default, &in_refs, &out_refs)
                .map_err(|e| e.to_string())?;
            let cfg = DeaConfig {
                orientation: args.orientation,
                rts: args.rts,
                compute_slacks: args.compute_slacks,
                compute_rts_classification: args.compute_rts,
                num_threads: args.num_threads,
                ..DeaConfig::default()
            };
            let res = solve_dea(&dataset, &cfg).map_err(|e| e.to_string())?;
            let payload = dea_full_parity_json(&res);
            emit_json(&payload, args.output_path.as_deref())?;
            Ok(())
        }
        "malmquist" => {
            let path = args
                .input_path
                .as_deref()
                .ok_or("missing required --input/--csv <PATH>")?;
            let in_refs: Vec<&str> = args.input_cols.iter().map(String::as_str).collect();
            let out_refs: Vec<&str> = args.output_cols.iter().map(String::as_str).collect();
            let panel = load_panel_dataset_from_csv(
                path,
                id_col_default,
                period_col_default,
                &in_refs,
                &out_refs,
            )
            .map_err(|e| e.to_string())?;
            let cfg = MalmquistConfig {
                orientation: args.orientation,
                decompose_vrs: args.decompose_vrs,
                num_threads: args.num_threads,
                ..MalmquistConfig::default()
            };
            let res = solve_malmquist(&panel, &cfg).map_err(|e| e.to_string())?;
            let payload = malmquist_json(&res, false);
            emit_json(&payload, args.output_path.as_deref())?;
            Ok(())
        }
        "bootstrap" => {
            let path = args
                .input_path
                .as_deref()
                .ok_or("missing required --input/--csv <PATH>")?;
            let in_refs: Vec<&str> = args.input_cols.iter().map(String::as_str).collect();
            let out_refs: Vec<&str> = args.output_cols.iter().map(String::as_str).collect();
            let dataset = load_dea_dataset_from_csv(path, id_col_default, &in_refs, &out_refs)
                .map_err(|e| e.to_string())?;
            let cfg = BootstrapConfig {
                orientation: args.orientation,
                rts: args.rts,
                replications: args.reps.unwrap_or(1_000),
                alpha: args.alpha,
                bandwidth: args.bandwidth,
                seed: args.seed,
                num_threads: args.num_threads,
                ..BootstrapConfig::default()
            };
            let res = simar_wilson_1998_bootstrap(&dataset, &cfg).map_err(|e| e.to_string())?;
            let payload = bootstrap_json(&res, false);
            emit_json(&payload, args.output_path.as_deref())?;
            Ok(())
        }
        "truncreg" => {
            let path = args
                .input_path
                .as_deref()
                .ok_or("missing required --input/--csv <PATH>")?;
            let in_refs: Vec<&str> = args.input_cols.iter().map(String::as_str).collect();
            let out_refs: Vec<&str> = args.output_cols.iter().map(String::as_str).collect();
            let cov_refs: Vec<&str> = args.covariate_cols.iter().map(String::as_str).collect();
            let dataset = load_dea_dataset_from_csv(path, id_col_default, &in_refs, &out_refs)
                .map_err(|e| e.to_string())?;
            let env = load_environmental_data_from_csv(path, &cov_refs, args.include_intercept)
                .map_err(|e| e.to_string())?;

            let payload = if args.algorithm == 1 {
                let cfg = Algorithm1Config {
                    orientation: args.orientation,
                    rts: args.rts,
                    replications: args.reps.unwrap_or(2_000),
                    alpha: args.alpha,
                    seed: args.seed,
                    num_threads: args.num_threads,
                    ..Algorithm1Config::default()
                };
                let res = simar_wilson_2007_algorithm1(&dataset, &env, &cfg)
                    .map_err(|e| e.to_string())?;
                JsonValue::Object(vec![
                    ("algorithm".to_string(), JsonValue::Int(1)),
                    ("n_total".to_string(), JsonValue::Int(res.n_total as i64)),
                    (
                        "n_interior".to_string(),
                        JsonValue::Int(res.n_interior as i64),
                    ),
                    (
                        "valid_replications".to_string(),
                        JsonValue::Int(res.valid_replications as i64),
                    ),
                    (
                        "log_likelihood".to_string(),
                        JsonValue::Number(res.mle.log_likelihood),
                    ),
                    (
                        "coefficients".to_string(),
                        JsonValue::Array(res.coefficients.iter().map(coef_to_json).collect()),
                    ),
                    ("sigma".to_string(), coef_to_json(&res.sigma_inference)),
                ])
            } else {
                let cfg = Algorithm2Config {
                    orientation: args.orientation,
                    rts: args.rts,
                    l1_replications: args.l1_reps.unwrap_or(100),
                    l2_replications: args.l2_reps.unwrap_or(2_000),
                    alpha: args.alpha,
                    seed: args.seed,
                    num_threads: args.num_threads,
                    ..Algorithm2Config::default()
                };
                let res = simar_wilson_2007_algorithm2(&dataset, &env, &cfg)
                    .map_err(|e| e.to_string())?;
                JsonValue::Object(vec![
                    ("algorithm".to_string(), JsonValue::Int(2)),
                    ("n_total".to_string(), JsonValue::Int(res.n_total as i64)),
                    (
                        "n_stage1_interior".to_string(),
                        JsonValue::Int(res.n_stage1_interior as i64),
                    ),
                    (
                        "n_stage2_used".to_string(),
                        JsonValue::Int(res.n_stage2_used as i64),
                    ),
                    (
                        "l1_replications".to_string(),
                        JsonValue::Int(res.l1_replications as i64),
                    ),
                    (
                        "l2_valid_replications".to_string(),
                        JsonValue::Int(res.l2_valid_replications as i64),
                    ),
                    (
                        "stage2_log_likelihood".to_string(),
                        JsonValue::Number(res.stage2_mle.log_likelihood),
                    ),
                    (
                        "coefficients".to_string(),
                        JsonValue::Array(res.coefficients.iter().map(coef_to_json).collect()),
                    ),
                    ("sigma".to_string(), coef_to_json(&res.sigma_inference)),
                ])
            };
            emit_json(&payload, args.output_path.as_deref())?;
            Ok(())
        }
        other => Err(format!("unknown command '{other}' (run `bankdea help`)")),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
