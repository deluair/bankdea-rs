//! Pure base Rust implementation of Data Envelopment Analysis (CCR/BCC),
//! Färe–Grosskopf–Norris–Zhang (1994) Malmquist Total Factor Productivity,
//! and Simar & Wilson (1998, 2007) bootstrap bias correction and second-stage
//! truncated normal regression.
//!
//! # Design Guarantees
//!
//! - **Zero external dependencies**: relies strictly on the Rust standard library
//!   (`std`, including `std::thread::scope` for multi-core parallelism).
//! - **Zero panics in library code**: all fallible operations return
//!   [`Result<T, BankdeaError>`](crate::error::BankdeaError) without `unwrap()` or `expect()`.
//! - **IEEE-754 `f64` numerical stability**: Ruiz equilibration, direct LU basis
//!   factorization, Bland anti-cycling, Kahan summation, Welford variance, and
//!   tail-stable Mills-ratio continued fractions.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod bootstrap;
pub mod data;
pub mod dea;
pub mod error;
pub mod io;
pub mod linalg;
pub mod malmquist;
pub mod rng;
pub mod simplex;
pub mod trunc_reg;

pub use bootstrap::{
    select_bandwidth, simar_wilson_1998_bootstrap, simar_wilson_2002_rts_test, BandwidthMethod,
    BootstrapConfig, BootstrapDmuResult, BootstrapResult, SimarWilsonRtsTestResult,
};
pub use data::{DeaDataset, EnvironmentalData, PanelDeaDataset};
pub use dea::{
    permutation_test_group_efficiency, solve_dea, solve_dea_against_reference,
    solve_scale_efficiency, test_rts_banker, BankerRtsTestResult, DeaConfig, DeaDmuResult,
    DeaResult, Orientation, PeerWeight, PermutationTestResult, ReturnsToScale, RtsClassification,
    ScaleEfficiencyResult,
};
pub use error::{BankdeaError, Result};
pub use io::{CsvRecord, CsvStreamReader, CsvTable, JsonValue};
pub use malmquist::{
    solve_malmquist, MalmquistConfig, MalmquistDmuResult, MalmquistPeriodResult, MalmquistResult,
};
pub use rng::{SplitMix64, Xoshiro256PlusPlus, Xoshiro256StarStar};
pub use simplex::{
    ConstraintSense, LpProblem, LpSense, LpSolution, LpStatus, SimplexConfig, SimplexSolver,
};
pub use trunc_reg::{
    cluster_robust_trunc_reg_inference, fit_left_truncated_normal_mle,
    simar_wilson_2007_algorithm1, simar_wilson_2007_algorithm2, truncated_normal_loglik_grad_hess,
    Algorithm1Config, Algorithm1Result, Algorithm2Config, Algorithm2Result, ClusterRobustInference,
    CoefficientInference, TruncRegConfig, TruncRegResult,
};
