//! Integration tests for the `bankdea` CLI binary.
//!
//! Covers `demo`, `estimate`, `parity`, `bench`, component subcommands (`dea`, `malmquist`,
//! `bootstrap`, `truncreg`, `info`, `help`), and invalid-argument non-zero exit codes.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn bankdea_bin() -> &'static str {
    env!("CARGO_BIN_EXE_bankdea")
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

fn parity_csv_path() -> PathBuf {
    workspace_root().join("benchmarks/data/parity.csv")
}

fn unique_tmp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "bankdea_cli_test_{name}_{}.json",
        std::process::id()
    ))
}

#[test]
fn cli_demo_succeeds_and_prints_formatted_summary() {
    let out = Command::new(bankdea_bin())
        .args([
            "demo",
            "--reps",
            "25",
            "--l1",
            "10",
            "--l2",
            "25",
            "--threads",
            "2",
        ])
        .output()
        .expect("execute bankdea demo");

    assert!(
        out.status.success(),
        "demo failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("CCR (CRS) Input DEA"), "missing CCR line");
    assert!(stdout.contains("BCC (VRS) Input DEA"), "missing BCC line");
    assert!(stdout.contains("Scale Efficiency"), "missing SE line");
    assert!(
        stdout.contains("Banker (1993) RTS F"),
        "missing Banker RTS line"
    );
    assert!(stdout.contains("Malmquist TFP"), "missing Malmquist line");
    assert!(stdout.contains("Simar-Wilson (1998)"), "missing SW98 line");
    assert!(
        stdout.contains("Simar-Wilson (2007) Alg #2"),
        "missing SW07 line"
    );
}

#[test]
fn cli_estimate_emits_valid_json_and_writes_output_file() {
    let parity = parity_csv_path();
    let out_file = unique_tmp_path("estimate");
    let _ = fs::remove_file(&out_file);

    let out = Command::new(bankdea_bin())
        .args([
            "estimate",
            "--input",
            parity.to_str().expect("utf8 path"),
            "--output",
            out_file.to_str().expect("utf8 path"),
            "--reps",
            "25",
            "--l1",
            "10",
            "--l2",
            "25",
            "--threads",
            "2",
        ])
        .output()
        .expect("execute bankdea estimate");

    assert!(
        out.status.success(),
        "estimate failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"command\": \"estimate\""));
    assert!(stdout.contains("\"elapsed_ms\":"));
    assert!(stdout.contains("\"ccr\":"));
    assert!(stdout.contains("\"bcc\":"));
    assert!(stdout.contains("\"malmquist\":"));
    assert!(stdout.contains("\"bootstrap_sw98\":"));
    assert!(stdout.contains("\"truncreg_sw07\":"));

    let written = fs::read_to_string(&out_file).expect("read estimate output file");
    assert!(written.contains("\"n_dmus\": 100"));
    assert!(written.contains("\"n_periods\": 2"));
    let _ = fs::remove_file(&out_file);
}

#[test]
fn cli_parity_emits_full_metrics_json() {
    let parity = parity_csv_path();
    let out_file = unique_tmp_path("parity");
    let _ = fs::remove_file(&out_file);

    let out = Command::new(bankdea_bin())
        .args([
            "parity",
            "--input",
            parity.to_str().expect("utf8 path"),
            "--output",
            out_file.to_str().expect("utf8 path"),
            "--reps",
            "25",
            "--l1",
            "10",
            "--l2",
            "25",
            "--threads",
            "2",
        ])
        .output()
        .expect("execute bankdea parity");

    assert!(
        out.status.success(),
        "parity failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let written = fs::read_to_string(&out_file).expect("read parity output file");
    for required_key in [
        "\"command\": \"parity\"",
        "\"ccr_input\":",
        "\"ccr_output\":",
        "\"bcc_input\":",
        "\"bcc_output\":",
        "\"banker_rts_test\":",
        "\"malmquist_output\":",
        "\"malmquist_input\":",
        "\"bootstrap_sw98_vrs_input\":",
        "\"trunc_reg_mle\":",
        "\"sw07_algorithm1\":",
        "\"sw07_algorithm2\":",
    ] {
        assert!(written.contains(required_key), "missing key {required_key}");
    }
    let _ = fs::remove_file(&out_file);
}

#[test]
fn cli_bench_emits_cold_warm_median_ms_and_estimates() {
    let parity = parity_csv_path();
    let out = Command::new(bankdea_bin())
        .args([
            "bench",
            "--input",
            parity.to_str().expect("utf8 path"),
            "--reps",
            "15",
            "--l1",
            "8",
            "--l2",
            "15",
            "--runs",
            "2",
            "--threads",
            "2",
        ])
        .output()
        .expect("execute bankdea bench");

    assert!(
        out.status.success(),
        "bench failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    for required_key in [
        "\"command\": \"bench\"",
        "\"warm_runs\": 2",
        "\"cold_ms\":",
        "\"median_ms\":",
        "\"warm_runs_ms\":",
        "\"estimates\":",
        "\"ccr_mean_score\":",
        "\"malmquist_geom_mean_tfp\":",
    ] {
        assert!(stdout.contains(required_key), "missing key {required_key}");
    }
}

#[test]
fn cli_info_help_and_component_commands_succeed() {
    let info_out = Command::new(bankdea_bin())
        .arg("info")
        .output()
        .expect("bankdea info");
    assert!(info_out.status.success());
    let info_str = String::from_utf8_lossy(&info_out.stdout);
    assert!(info_str.contains("\"package\": \"bankdea-cli\""));

    let help_out = Command::new(bankdea_bin())
        .arg("help")
        .output()
        .expect("bankdea help");
    assert!(help_out.status.success());
    let help_err = String::from_utf8_lossy(&help_out.stderr);
    assert!(help_err.contains("USAGE:"));

    let parity = parity_csv_path();
    let malm_out = Command::new(bankdea_bin())
        .args([
            "malmquist",
            "--input",
            parity.to_str().expect("utf8"),
            "--inputs",
            "total_deposits,total_equity,interest_expense",
            "--outputs",
            "total_loans_net,other_earning_assets,interest_income",
        ])
        .output()
        .expect("bankdea malmquist");
    assert!(
        malm_out.status.success(),
        "malmquist failed: {}",
        String::from_utf8_lossy(&malm_out.stderr)
    );
    let malm_str = String::from_utf8_lossy(&malm_out.stdout);
    assert!(malm_str.contains("\"overall_geom_mean_tfp\":"));
}

#[test]
fn cli_invalid_arguments_return_nonzero_exit_code() {
    let parity = parity_csv_path();
    let parity_str = parity.to_str().expect("utf8 path");

    let bad_invocations: Vec<Vec<&str>> = vec![
        vec!["unknown_subcommand"],
        vec!["estimate"], // missing --input
        vec!["parity"],   // missing --input
        vec!["bench"],    // missing --input
        vec!["dea"],      // missing --input
        vec!["estimate", "--input", "/nonexistent/path/to/missing.csv"],
        vec!["estimate", "--input", parity_str, "--unknown-flag"],
        vec![
            "estimate",
            "--input",
            parity_str,
            "--orientation",
            "sideways",
        ],
        vec!["estimate", "--input", parity_str, "--rts", "invalid_rts"],
        vec!["bench", "--input", parity_str, "--runs", "0"],
        vec!["truncreg", "--input", parity_str, "--algorithm", "3"],
        vec!["bootstrap", "--input", parity_str, "--reps", "1"],
        vec!["estimate", "--input", parity_str, "--reps", "not_an_int"],
        vec!["estimate", "--input", parity_str, "--alpha", "1.5"],
        vec!["estimate", "--input", parity_str, "--bandwidth", "not_a_bw"],
    ];

    for args in bad_invocations {
        let out = Command::new(bankdea_bin())
            .args(&args)
            .output()
            .expect("execute invalid cli invocation");
        assert!(
            !out.status.success(),
            "expected non-zero exit code for args {:?}, but got success",
            args
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "expected error message on stderr for args {:?}, got: {}",
            args,
            stderr
        );
    }
}
