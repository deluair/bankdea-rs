//! Validated dataset structures for single-period DEA, balanced panel Malmquist TFP,
//! and second-stage environmental covariates.

use crate::error::{BankdeaError, Result};
use crate::linalg::DenseMatrix;

/// Single-period DEA dataset storing $N$ DMUs with $m$ inputs and $s$ outputs
/// in flat row-major arrays.
#[derive(Debug, Clone)]
pub struct DeaDataset {
    dmu_ids: Vec<String>,
    input_names: Vec<String>,
    output_names: Vec<String>,
    n_dmus: usize,
    n_inputs: usize,
    n_outputs: usize,
    /// Row-major `n_dmus x n_inputs` matrix (`inputs[i * n_inputs + r]`).
    inputs: Vec<f64>,
    /// Row-major `n_dmus x n_outputs` matrix (`outputs[i * n_outputs + k]`).
    outputs: Vec<f64>,
}

impl DeaDataset {
    /// Constructs and validates a [`DeaDataset`].
    ///
    /// Enforces:
    /// - $N \ge 1$, $m \ge 1$, $s \ge 1$,
    /// - exact buffer lengths (`inputs.len() == N * m`, `outputs.len() == N * s`),
    /// - finite, non-negative values with at least one strictly positive input and
    ///   one strictly positive output per DMU.
    pub fn new(
        dmu_ids: Vec<String>,
        input_names: Vec<String>,
        output_names: Vec<String>,
        inputs: Vec<f64>,
        outputs: Vec<f64>,
    ) -> Result<Self> {
        let n_dmus = dmu_ids.len();
        let n_inputs = input_names.len();
        let n_outputs = output_names.len();

        if n_dmus == 0 || n_inputs == 0 || n_outputs == 0 {
            return Err(BankdeaError::EmptyDataset);
        }
        let expected_in = n_dmus
            .checked_mul(n_inputs)
            .ok_or_else(|| BankdeaError::InvalidInput("input matrix size overflow".to_string()))?;
        let expected_out = n_dmus
            .checked_mul(n_outputs)
            .ok_or_else(|| BankdeaError::InvalidInput("output matrix size overflow".to_string()))?;

        if inputs.len() != expected_in {
            return Err(BankdeaError::DimensionMismatch {
                expected: expected_in,
                actual: inputs.len(),
                context: "DeaDataset::new inputs",
            });
        }
        if outputs.len() != expected_out {
            return Err(BankdeaError::DimensionMismatch {
                expected: expected_out,
                actual: outputs.len(),
                context: "DeaDataset::new outputs",
            });
        }

        for i in 0..n_dmus {
            let mut in_sum = 0.0_f64;
            for r in 0..n_inputs {
                let v = inputs[i * n_inputs + r];
                if !v.is_finite() {
                    return Err(BankdeaError::NonFiniteValue {
                        context: "DeaDataset inputs",
                    });
                }
                if v < 0.0 {
                    return Err(BankdeaError::NonPositiveValue {
                        dmu: i,
                        variable: r,
                        value: v,
                        kind: "input",
                    });
                }
                in_sum += v;
            }
            if in_sum <= 0.0 {
                return Err(BankdeaError::InvalidInput(format!(
                    "DMU {i} ({}) has zero total inputs",
                    dmu_ids[i]
                )));
            }

            let mut out_sum = 0.0_f64;
            for k in 0..n_outputs {
                let v = outputs[i * n_outputs + k];
                if !v.is_finite() {
                    return Err(BankdeaError::NonFiniteValue {
                        context: "DeaDataset outputs",
                    });
                }
                if v < 0.0 {
                    return Err(BankdeaError::NonPositiveValue {
                        dmu: i,
                        variable: k,
                        value: v,
                        kind: "output",
                    });
                }
                out_sum += v;
            }
            if out_sum <= 0.0 {
                return Err(BankdeaError::InvalidInput(format!(
                    "DMU {i} ({}) has zero total outputs",
                    dmu_ids[i]
                )));
            }
        }

        Ok(Self {
            dmu_ids,
            input_names,
            output_names,
            n_dmus,
            n_inputs,
            n_outputs,
            inputs,
            outputs,
        })
    }

    /// Constructs a [`DeaDataset`] with auto-generated DMU and variable labels.
    pub fn from_matrices(inputs: &DenseMatrix, outputs: &DenseMatrix) -> Result<Self> {
        if inputs.nrows() != outputs.nrows() {
            return Err(BankdeaError::DimensionMismatch {
                expected: inputs.nrows(),
                actual: outputs.nrows(),
                context: "DeaDataset::from_matrices row count",
            });
        }
        let n_dmus = inputs.nrows();
        let dmu_ids = (0..n_dmus).map(|i| format!("DMU_{}", i + 1)).collect();
        let input_names = (0..inputs.ncols())
            .map(|r| format!("x_{}", r + 1))
            .collect();
        let output_names = (0..outputs.ncols())
            .map(|k| format!("y_{}", k + 1))
            .collect();
        Self::new(
            dmu_ids,
            input_names,
            output_names,
            inputs.as_slice().to_vec(),
            outputs.as_slice().to_vec(),
        )
    }

    /// Validates that every input and output entry is strictly positive (`> 0.0`).
    pub fn validate_strictly_positive(&self) -> Result<()> {
        for i in 0..self.n_dmus {
            for r in 0..self.n_inputs {
                let v = self.inputs[i * self.n_inputs + r];
                if v <= 0.0 {
                    return Err(BankdeaError::NonPositiveValue {
                        dmu: i,
                        variable: r,
                        value: v,
                        kind: "input",
                    });
                }
            }
            for k in 0..self.n_outputs {
                let v = self.outputs[i * self.n_outputs + k];
                if v <= 0.0 {
                    return Err(BankdeaError::NonPositiveValue {
                        dmu: i,
                        variable: k,
                        value: v,
                        kind: "output",
                    });
                }
            }
        }
        Ok(())
    }

    /// Returns the number of DMUs ($N$).
    pub fn n_dmus(&self) -> usize {
        self.n_dmus
    }

    /// Returns the number of inputs ($m$).
    pub fn n_inputs(&self) -> usize {
        self.n_inputs
    }

    /// Returns the number of outputs ($s$).
    pub fn n_outputs(&self) -> usize {
        self.n_outputs
    }

    /// Returns the slice of DMU identifiers.
    pub fn dmu_ids(&self) -> &[String] {
        &self.dmu_ids
    }

    /// Returns the slice of input variable names.
    pub fn input_names(&self) -> &[String] {
        &self.input_names
    }

    /// Returns the slice of output variable names.
    pub fn output_names(&self) -> &[String] {
        &self.output_names
    }

    /// Returns the flat row-major input slice (`n_dmus * n_inputs`).
    pub fn inputs_slice(&self) -> &[f64] {
        &self.inputs
    }

    /// Returns the flat row-major output slice (`n_dmus * n_outputs`).
    pub fn outputs_slice(&self) -> &[f64] {
        &self.outputs
    }

    /// Returns the input slice of length $m$ for DMU `dmu_index`.
    pub fn dmu_inputs(&self, dmu_index: usize) -> Result<&[f64]> {
        if dmu_index >= self.n_dmus {
            return Err(BankdeaError::DimensionMismatch {
                expected: self.n_dmus,
                actual: dmu_index,
                context: "DeaDataset::dmu_inputs index",
            });
        }
        let start = dmu_index * self.n_inputs;
        Ok(&self.inputs[start..start + self.n_inputs])
    }

    /// Returns the output slice of length $s$ for DMU `dmu_index`.
    pub fn dmu_outputs(&self, dmu_index: usize) -> Result<&[f64]> {
        if dmu_index >= self.n_dmus {
            return Err(BankdeaError::DimensionMismatch {
                expected: self.n_dmus,
                actual: dmu_index,
                context: "DeaDataset::dmu_outputs index",
            });
        }
        let start = dmu_index * self.n_outputs;
        Ok(&self.outputs[start..start + self.n_outputs])
    }
}

/// Balanced multi-period DEA panel dataset for Malmquist TFP analysis ($T \ge 2$).
#[derive(Debug, Clone)]
pub struct PanelDeaDataset {
    period_labels: Vec<String>,
    periods: Vec<DeaDataset>,
}

impl PanelDeaDataset {
    /// Constructs and validates a balanced [`PanelDeaDataset`].
    ///
    /// Requires $T \ge 2$ periods with identical DMU count, DMU identifier order,
    /// input count, and output count across all periods.
    pub fn new(period_labels: Vec<String>, periods: Vec<DeaDataset>) -> Result<Self> {
        if period_labels.len() != periods.len() {
            return Err(BankdeaError::DimensionMismatch {
                expected: period_labels.len(),
                actual: periods.len(),
                context: "PanelDeaDataset::new period count",
            });
        }
        if periods.len() < 2 {
            return Err(BankdeaError::InsufficientObservations {
                required: 2,
                actual: periods.len(),
                context: "PanelDeaDataset::new periods",
            });
        }
        let base = &periods[0];
        for (t, ds) in periods.iter().enumerate().skip(1) {
            if ds.n_dmus() != base.n_dmus()
                || ds.n_inputs() != base.n_inputs()
                || ds.n_outputs() != base.n_outputs()
            {
                return Err(BankdeaError::UnbalancedPanel(format!(
                    "period {} ({}) has dimensions ({}, {}, {}) vs period 0 ({}, {}, {})",
                    t,
                    period_labels[t],
                    ds.n_dmus(),
                    ds.n_inputs(),
                    ds.n_outputs(),
                    base.n_dmus(),
                    base.n_inputs(),
                    base.n_outputs()
                )));
            }
            if ds.dmu_ids() != base.dmu_ids() {
                return Err(BankdeaError::UnbalancedPanel(format!(
                    "period {} ({}) DMU ordering does not match period 0",
                    t, period_labels[t]
                )));
            }
        }
        Ok(Self {
            period_labels,
            periods,
        })
    }

    /// Returns the number of time periods ($T$).
    pub fn n_periods(&self) -> usize {
        self.periods.len()
    }

    /// Returns the number of DMUs ($N$) in each period.
    pub fn n_dmus(&self) -> usize {
        self.periods[0].n_dmus()
    }

    /// Returns the number of inputs ($m$).
    pub fn n_inputs(&self) -> usize {
        self.periods[0].n_inputs()
    }

    /// Returns the number of outputs ($s$).
    pub fn n_outputs(&self) -> usize {
        self.periods[0].n_outputs()
    }

    /// Returns period labels.
    pub fn period_labels(&self) -> &[String] {
        &self.period_labels
    }

    /// Returns the slice of single-period [`DeaDataset`] snapshots.
    pub fn periods(&self) -> &[DeaDataset] {
        &self.periods
    }

    /// Returns the dataset for period `t`.
    pub fn period(&self, t: usize) -> Result<&DeaDataset> {
        self.periods.get(t).ok_or(BankdeaError::DimensionMismatch {
            expected: self.periods.len(),
            actual: t,
            context: "PanelDeaDataset::period index",
        })
    }
}

/// Second-stage environmental covariate design matrix $Z \in \mathbb{R}^{N \times k}$
/// for Simar & Wilson (2007) truncated regression.
#[derive(Debug, Clone)]
pub struct EnvironmentalData {
    covariate_names: Vec<String>,
    matrix: DenseMatrix,
    has_intercept: bool,
}

impl EnvironmentalData {
    /// Constructs an [`EnvironmentalData`] design matrix directly from `matrix` ($N \times k$).
    pub fn new(
        covariate_names: Vec<String>,
        matrix: DenseMatrix,
        has_intercept: bool,
    ) -> Result<Self> {
        if matrix.nrows() == 0 || matrix.ncols() == 0 {
            return Err(BankdeaError::EmptyDataset);
        }
        if covariate_names.len() != matrix.ncols() {
            return Err(BankdeaError::DimensionMismatch {
                expected: matrix.ncols(),
                actual: covariate_names.len(),
                context: "EnvironmentalData::new covariate names",
            });
        }
        for &v in matrix.as_slice() {
            if !v.is_finite() {
                return Err(BankdeaError::NonFiniteValue {
                    context: "EnvironmentalData matrix",
                });
            }
        }
        Ok(Self {
            covariate_names,
            matrix,
            has_intercept,
        })
    }

    /// Prepends an intercept column of `1.0`s (`"intercept"`) to a raw covariate matrix.
    pub fn with_intercept(
        mut covariate_names: Vec<String>,
        raw_matrix: &DenseMatrix,
    ) -> Result<Self> {
        if raw_matrix.nrows() == 0 {
            return Err(BankdeaError::EmptyDataset);
        }
        if covariate_names.len() != raw_matrix.ncols() {
            return Err(BankdeaError::DimensionMismatch {
                expected: raw_matrix.ncols(),
                actual: covariate_names.len(),
                context: "EnvironmentalData::with_intercept covariate names",
            });
        }
        let n = raw_matrix.nrows();
        let k_raw = raw_matrix.ncols();
        let k_new = k_raw + 1;
        let mut data = Vec::with_capacity(n * k_new);
        for i in 0..n {
            data.push(1.0);
            let row = raw_matrix.row(i)?;
            data.extend_from_slice(row);
        }
        covariate_names.insert(0, "intercept".to_string());
        let matrix = DenseMatrix::from_row_major(n, k_new, data)?;
        Self::new(covariate_names, matrix, true)
    }

    /// Returns the number of observations ($N$).
    pub fn n_obs(&self) -> usize {
        self.matrix.nrows()
    }

    /// Returns the number of columns ($k$, including intercept if present).
    pub fn n_covariates(&self) -> usize {
        self.matrix.ncols()
    }

    /// Returns whether column 0 is an intercept column.
    pub fn has_intercept(&self) -> bool {
        self.has_intercept
    }

    /// Returns covariate column names.
    pub fn covariate_names(&self) -> &[String] {
        &self.covariate_names
    }

    /// Returns the underlying $N \times k$ [`DenseMatrix`].
    pub fn matrix(&self) -> &DenseMatrix {
        &self.matrix
    }
}
