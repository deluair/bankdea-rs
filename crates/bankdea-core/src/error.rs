//! Structured error types for `bankdea-core`.

use std::fmt;

/// Convenience result alias used across `bankdea-core`.
pub type Result<T> = std::result::Result<T, BankdeaError>;

/// Exhaustive error type for all `bankdea-core` operations.
#[derive(Debug)]
pub enum BankdeaError {
    /// Generic invalid input data or argument error.
    InvalidInput(String),
    /// Matrix or vector dimension mismatch.
    DimensionMismatch {
        /// Expected dimension size.
        expected: usize,
        /// Observed dimension size.
        actual: usize,
        /// Operation or field where mismatch occurred.
        context: &'static str,
    },
    /// Dataset contains zero DMUs, inputs, outputs, or periods.
    EmptyDataset,
    /// Non-positive or negative numeric entry where positive/non-negative is required.
    NonPositiveValue {
        /// Zero-based DMU index.
        dmu: usize,
        /// Zero-based input/output variable index.
        variable: usize,
        /// Offending floating-point value.
        value: f64,
        /// Variable category (e.g. `"input"` or `"output"`).
        kind: &'static str,
    },
    /// Encountered `NaN` or `±Inf` in input or intermediate computation.
    NonFiniteValue {
        /// Context where non-finite value was detected.
        context: &'static str,
    },
    /// Linear system or covariance matrix is singular or near-singular.
    SingularMatrix {
        /// Context of the linear algebra operation.
        context: &'static str,
    },
    /// Linear program has no feasible solution.
    LpInfeasible {
        /// Context describing which LP failed feasibility.
        context: String,
    },
    /// Linear program objective is unbounded.
    LpUnbounded {
        /// Context describing which LP was unbounded.
        context: String,
    },
    /// Revised simplex exceeded its maximum pivot iteration budget.
    LpMaxIterations {
        /// Iterations executed before aborting.
        iterations: usize,
        /// Context describing which LP hit the iteration cap.
        context: String,
    },
    /// Numerical verification failed (e.g. primal/dual residual or duality gap violation).
    NumericalFailure(String),
    /// Iterative nonlinear estimator (e.g. truncated normal MLE) failed to converge.
    ConvergenceFailure {
        /// Iterations executed.
        iterations: usize,
        /// Final gradient or step residual norm.
        residual: f64,
        /// Estimator context.
        context: &'static str,
    },
    /// Insufficient degrees of freedom or interior observations for estimation.
    InsufficientObservations {
        /// Minimum observations required.
        required: usize,
        /// Actual observations available.
        actual: usize,
        /// Estimator context.
        context: &'static str,
    },
    /// Panel dataset is unbalanced across periods (DMU count, ordering, or variable mismatch).
    UnbalancedPanel(String),
    /// Invalid solver or estimator configuration parameter.
    InvalidConfig(String),
    /// Standard I/O error.
    Io(std::io::Error),
    /// CSV or text parsing error.
    ParseError {
        /// One-based line number where parsing failed.
        line: usize,
        /// Human-readable parse error detail.
        message: String,
    },
    /// Placeholder error returned by scaffolded Stage 1 functions before implementation.
    NotImplemented(&'static str),
}

impl fmt::Display for BankdeaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::DimensionMismatch {
                expected,
                actual,
                context,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::EmptyDataset => write!(f, "dataset must contain at least one observation and variable"),
            Self::NonPositiveValue {
                dmu,
                variable,
                value,
                kind,
            } => write!(
                f,
                "invalid {kind} value {value} at DMU {dmu}, variable {variable}"
            ),
            Self::NonFiniteValue { context } => {
                write!(f, "non-finite floating-point value encountered in {context}")
            }
            Self::SingularMatrix { context } => {
                write!(f, "singular or near-singular matrix in {context}")
            }
            Self::LpInfeasible { context } => write!(f, "linear program infeasible ({context})"),
            Self::LpUnbounded { context } => write!(f, "linear program unbounded ({context})"),
            Self::LpMaxIterations {
                iterations,
                context,
            } => write!(
                f,
                "linear program exceeded maximum iterations ({iterations}) in {context}"
            ),
            Self::NumericalFailure(msg) => write!(f, "numerical verification failure: {msg}"),
            Self::ConvergenceFailure {
                iterations,
                residual,
                context,
            } => write!(
                f,
                "convergence failure in {context} after {iterations} iterations (residual={residual:.3e})"
            ),
            Self::InsufficientObservations {
                required,
                actual,
                context,
            } => write!(
                f,
                "insufficient observations in {context}: required at least {required}, got {actual}"
            ),
            Self::UnbalancedPanel(msg) => write!(f, "unbalanced panel dataset: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid configuration: {msg}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::ParseError { line, message } => {
                write!(f, "parse error at line {line}: {message}")
            }
            Self::NotImplemented(item) => write!(f, "not yet implemented: {item}"),
        }
    }
}

impl std::error::Error for BankdeaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for BankdeaError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}
