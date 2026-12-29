//! Pure base Rust dense linear algebra, compensated summation, online statistics,
//! and tail-stable Gaussian special functions.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::error::{BankdeaError, Result};

/// Dimension threshold above which dense matrix kernels switch to cache-tiled/blocked algorithms.
const BLOCK_THRESHOLD: usize = 64;
/// Row tile size for cache-blocked matrix multiplication.
const GEMM_BM: usize = 64;
/// Inner-dimension tile size for cache-blocked matrix multiplication.
const GEMM_BK: usize = 32;
/// Column tile size for cache-blocked matrix multiplication.
const GEMM_BN: usize = 64;
/// Panel width for right-looking blocked LU, Cholesky, and Compact-WY Householder QR.
const PANEL_NB: usize = 32;

/// Row-major dense floating-point matrix ($m \times n$).
#[derive(Debug, Clone, PartialEq)]
pub struct DenseMatrix {
    nrows: usize,
    ncols: usize,
    data: Vec<f64>,
}

impl DenseMatrix {
    /// Allocates an `nrows x ncols` matrix filled with `0.0`.
    pub fn zeros(nrows: usize, ncols: usize) -> Result<Self> {
        let len = nrows
            .checked_mul(ncols)
            .ok_or_else(|| BankdeaError::InvalidInput("matrix dimension overflow".to_string()))?;
        Ok(Self {
            nrows,
            ncols,
            data: vec![0.0; len],
        })
    }

    /// Constructs a matrix from a flat row-major vector.
    pub fn from_row_major(nrows: usize, ncols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = nrows
            .checked_mul(ncols)
            .ok_or_else(|| BankdeaError::InvalidInput("matrix dimension overflow".to_string()))?;
        if data.len() != expected {
            return Err(BankdeaError::DimensionMismatch {
                expected,
                actual: data.len(),
                context: "DenseMatrix::from_row_major",
            });
        }
        Ok(Self { nrows, ncols, data })
    }

    /// Returns row count.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns column count.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns the flat row-major slice.
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Returns the mutable flat row-major slice.
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Bounds-checked element read at `(row, col)`.
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.nrows || col >= self.ncols {
            return Err(BankdeaError::DimensionMismatch {
                expected: self.nrows * self.ncols,
                actual: row.saturating_mul(self.ncols).saturating_add(col),
                context: "DenseMatrix::get",
            });
        }
        Ok(self.data[row * self.ncols + col])
    }

    /// Bounds-checked element write at `(row, col)`.
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        if row >= self.nrows || col >= self.ncols {
            return Err(BankdeaError::DimensionMismatch {
                expected: self.nrows * self.ncols,
                actual: row.saturating_mul(self.ncols).saturating_add(col),
                context: "DenseMatrix::set",
            });
        }
        self.data[row * self.ncols + col] = value;
        Ok(())
    }

    /// Returns a slice referencing row `row`.
    pub fn row(&self, row: usize) -> Result<&[f64]> {
        if row >= self.nrows {
            return Err(BankdeaError::DimensionMismatch {
                expected: self.nrows,
                actual: row,
                context: "DenseMatrix::row",
            });
        }
        let start = row * self.ncols;
        Ok(&self.data[start..start + self.ncols])
    }

    /// Returns the transpose $A^\top$.
    pub fn transpose(&self) -> Result<Self> {
        let m = self.nrows;
        let n = self.ncols;
        let mut out = Self::zeros(n, m)?;
        if m > BLOCK_THRESHOLD && n > BLOCK_THRESHOLD {
            const TB: usize = 32;
            let mut ii = 0usize;
            while ii < m {
                let i_end = (ii + TB).min(m);
                let mut jj = 0usize;
                while jj < n {
                    let j_end = (jj + TB).min(n);
                    for i in ii..i_end {
                        let src_off = i * n;
                        for j in jj..j_end {
                            out.data[j * m + i] = self.data[src_off + j];
                        }
                    }
                    jj += TB;
                }
                ii += TB;
            }
        } else {
            for i in 0..m {
                for j in 0..n {
                    out.data[j * m + i] = self.data[i * n + j];
                }
            }
        }
        Ok(out)
    }

    /// Computes matrix-vector product $y = A x$ with Neumaier-compensated inner products.
    pub fn mat_vec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.ncols {
            return Err(BankdeaError::DimensionMismatch {
                expected: self.ncols,
                actual: x.len(),
                context: "DenseMatrix::mat_vec",
            });
        }
        let mut out = Vec::with_capacity(self.nrows);
        for i in 0..self.nrows {
            let row = &self.data[i * self.ncols..(i + 1) * self.ncols];
            out.push(dot_kahan(row, x)?);
        }
        Ok(out)
    }

    /// Computes matrix-matrix product $C = A B$.
    ///
    /// Uses Neumaier-compensated inner products for matrices up to `64x64`, and
    /// switches to L1-resident cache-tiled 4-row register-blocked GEMM when any
    /// dimension exceeds `64`.
    pub fn mat_mul(&self, other: &Self) -> Result<Self> {
        if self.ncols != other.nrows {
            return Err(BankdeaError::DimensionMismatch {
                expected: self.ncols,
                actual: other.nrows,
                context: "DenseMatrix::mat_mul",
            });
        }
        let m = self.nrows;
        let k = self.ncols;
        let n = other.ncols;
        let mut out = Self::zeros(m, n)?;
        if m == 0 || k == 0 || n == 0 {
            return Ok(out);
        }
        if m > BLOCK_THRESHOLD || k > BLOCK_THRESHOLD || n > BLOCK_THRESHOLD {
            gemm_blocked_add(
                m,
                k,
                n,
                &self.data,
                k,
                &other.data,
                n,
                &mut out.data,
                n,
                1.0,
            );
            return Ok(out);
        }
        for i in 0..m {
            let a_row = &self.data[i * k..(i + 1) * k];
            for j in 0..n {
                let mut sum = 0.0_f64;
                let mut comp = 0.0_f64;
                for r in 0..k {
                    let prod = a_row[r] * other.data[r * n + j];
                    let t = sum + prod;
                    if sum.abs() >= prod.abs() {
                        comp += (sum - t) + prod;
                    } else {
                        comp += (prod - t) + sum;
                    }
                    sum = t;
                }
                out.data[i * n + j] = sum + comp;
            }
        }
        Ok(out)
    }

    /// Computes symmetric Gram matrix $A^\top A \in \mathbb{R}^{n \times n}$.
    ///
    /// Uses Neumaier-compensated accumulation for matrices up to `64x64` and
    /// cache-tiled symmetric rank-$k$ updates when dimensions exceed `64`.
    pub fn xt_x(&self) -> Result<Self> {
        let m = self.nrows;
        let n = self.ncols;
        let mut out = Self::zeros(n, n)?;
        if m == 0 || n == 0 {
            return Ok(out);
        }
        if m > BLOCK_THRESHOLD || n > BLOCK_THRESHOLD {
            let mut i0 = 0usize;
            while i0 < m {
                let i_end = (i0 + GEMM_BM).min(m);
                let mut j1_0 = 0usize;
                while j1_0 < n {
                    let j1_end = (j1_0 + GEMM_BN).min(n);
                    let mut j2_0 = j1_0;
                    while j2_0 < n {
                        let j2_end = (j2_0 + GEMM_BN).min(n);
                        for i in i0..i_end {
                            let a_row = &self.data[i * n..(i + 1) * n];
                            let b_tile = &a_row[j2_0..j2_end];
                            let mut j1 = j1_0;
                            if j2_0 > j1_0 {
                                // Strictly off-diagonal column tile: 4-row unrolled contiguous AXPY.
                                while j1 + 4 <= j1_end {
                                    let a0 = a_row[j1];
                                    let a1 = a_row[j1 + 1];
                                    let a2 = a_row[j1 + 2];
                                    let a3 = a_row[j1 + 3];
                                    let (r0, rest) = out.data[j1 * n..].split_at_mut(n);
                                    let (r1, rest) = rest.split_at_mut(n);
                                    let (r2, r3) = rest.split_at_mut(n);
                                    axpy_pos_fast4(a0, b_tile, &mut r0[j2_0..j2_end]);
                                    axpy_pos_fast4(a1, b_tile, &mut r1[j2_0..j2_end]);
                                    axpy_pos_fast4(a2, b_tile, &mut r2[j2_0..j2_end]);
                                    axpy_pos_fast4(a3, b_tile, &mut r3[j2_0..j2_end]);
                                    j1 += 4;
                                }
                                while j1 < j1_end {
                                    let a0 = a_row[j1];
                                    axpy_pos_fast4(
                                        a0,
                                        b_tile,
                                        &mut out.data[j1 * n + j2_0..j1 * n + j2_end],
                                    );
                                    j1 += 1;
                                }
                            } else {
                                // Diagonal tile: upper triangle j2 >= j1.
                                for j1_cur in j1_0..j1_end {
                                    let a0 = a_row[j1_cur];
                                    if a0 != 0.0 {
                                        axpy_pos_fast4(
                                            a0,
                                            &a_row[j1_cur..j2_end],
                                            &mut out.data[j1_cur * n + j1_cur..j1_cur * n + j2_end],
                                        );
                                    }
                                }
                            }
                        }
                        j2_0 += GEMM_BN;
                    }
                    j1_0 += GEMM_BN;
                }
                i0 += GEMM_BM;
            }
            for j1 in 0..n {
                for j2 in (j1 + 1)..n {
                    out.data[j2 * n + j1] = out.data[j1 * n + j2];
                }
            }
            return Ok(out);
        }
        for j1 in 0..n {
            for j2 in j1..n {
                let mut sum = 0.0_f64;
                let mut comp = 0.0_f64;
                for i in 0..m {
                    let prod = self.data[i * n + j1] * self.data[i * n + j2];
                    let t = sum + prod;
                    if sum.abs() >= prod.abs() {
                        comp += (sum - t) + prod;
                    } else {
                        comp += (prod - t) + sum;
                    }
                    sum = t;
                }
                let val = sum + comp;
                out.data[j1 * n + j2] = val;
                out.data[j2 * n + j1] = val;
            }
        }
        Ok(out)
    }

    /// Computes $A^\top y \in \mathbb{R}^n$ with cache-friendly row-major traversal
    /// and per-column Neumaier-compensated summation.
    pub fn xt_y(&self, y: &[f64]) -> Result<Vec<f64>> {
        if y.len() != self.nrows {
            return Err(BankdeaError::DimensionMismatch {
                expected: self.nrows,
                actual: y.len(),
                context: "DenseMatrix::xt_y",
            });
        }
        let m = self.nrows;
        let n = self.ncols;
        let mut out = vec![0.0_f64; n];
        let mut comp = vec![0.0_f64; n];
        for (i, &yi) in y.iter().enumerate().take(m) {
            if yi == 0.0 {
                continue;
            }
            let row = &self.data[i * n..(i + 1) * n];
            for j in 0..n {
                let prod = row[j] * yi;
                let sum = out[j];
                let t = sum + prod;
                if sum.abs() >= prod.abs() {
                    comp[j] += (sum - t) + prod;
                } else {
                    comp[j] += (prod - t) + sum;
                }
                out[j] = t;
            }
        }
        for j in 0..n {
            out[j] += comp[j];
        }
        Ok(out)
    }
}

/// LU factorization with partial pivoting ($P A = L U$) for square linear systems
/// and revised simplex BTRAN/FTRAN solves.
#[derive(Debug, Clone)]
pub struct LuFactorization {
    n: usize,
    lu: Vec<f64>,
    piv: Vec<usize>,
    parity: f64,
}

impl LuFactorization {
    /// Allocates an empty reusable [`LuFactorization`] workspace with capacity for up to `max_n x max_n`.
    pub(crate) fn empty_with_capacity(max_n: usize) -> Self {
        Self {
            n: 0,
            lu: Vec::with_capacity(max_n.saturating_mul(max_n)),
            piv: Vec::with_capacity(max_n),
            parity: 1.0,
        }
    }

    /// Computes the partial-pivoted LU factorization of square matrix `a`.
    pub fn factorize(a: &DenseMatrix) -> Result<Self> {
        if a.nrows != a.ncols {
            return Err(BankdeaError::DimensionMismatch {
                expected: a.nrows,
                actual: a.ncols,
                context: "LuFactorization::factorize square check",
            });
        }
        Self::factorize_slice(a.nrows, &a.data)
    }

    /// Computes partial-pivoted LU directly from a row-major `n x n` slice.
    pub fn factorize_slice(n: usize, data: &[f64]) -> Result<Self> {
        let mut out = Self::empty_with_capacity(n);
        out.factorize_slice_into(n, data)?;
        Ok(out)
    }

    /// Factorizes a row-major `n x n` slice in-place into `self`, reusing internal buffers
    /// with zero heap allocations when capacity is already `>= n * n`.
    pub(crate) fn factorize_slice_into(&mut self, n: usize, data: &[f64]) -> Result<()> {
        if n == 0 {
            return Err(BankdeaError::EmptyDataset);
        }
        let expected = n
            .checked_mul(n)
            .ok_or_else(|| BankdeaError::InvalidInput("LU dimension overflow".to_string()))?;
        if data.len() != expected {
            return Err(BankdeaError::DimensionMismatch {
                expected,
                actual: data.len(),
                context: "LuFactorization::factorize_slice",
            });
        }

        let mut max_elem = 0.0_f64;
        for &v in data {
            if !v.is_finite() {
                return Err(BankdeaError::NonFiniteValue {
                    context: "LuFactorization::factorize_slice",
                });
            }
            let av = v.abs();
            if av > max_elem {
                max_elem = av;
            }
        }
        if max_elem == 0.0 {
            return Err(BankdeaError::SingularMatrix {
                context: "LuFactorization::factorize_slice",
            });
        }
        let piv_tol = (1e-15 * max_elem).max(f64::MIN_POSITIVE);

        self.n = n;
        if self.lu.len() != expected {
            self.lu.resize(expected, 0.0);
        }
        self.lu.copy_from_slice(data);
        if self.piv.len() != n {
            self.piv.resize(n, 0);
        }
        for (idx, slot) in self.piv.iter_mut().enumerate() {
            *slot = idx;
        }
        self.parity = 1.0_f64;

        let lu = &mut self.lu[..expected];
        let piv = &mut self.piv[..n];

        if n > BLOCK_THRESHOLD {
            lu_blocked_into(n, lu, piv, &mut self.parity, piv_tol)?;
            return Ok(());
        }

        if n <= 8 {
            for k in 0..n {
                let mut pivot_row = k;
                let mut max_abs = lu[k * n + k].abs();
                for r in (k + 1)..n {
                    let v = lu[r * n + k].abs();
                    if v > max_abs {
                        max_abs = v;
                        pivot_row = r;
                    }
                }
                if max_abs <= piv_tol || !max_abs.is_finite() {
                    return Err(BankdeaError::SingularMatrix {
                        context: "LuFactorization::factorize_slice",
                    });
                }

                if pivot_row != k {
                    let row_k = k * n;
                    let row_p = pivot_row * n;
                    for c in 0..n {
                        lu.swap(row_k + c, row_p + c);
                    }
                    piv.swap(k, pivot_row);
                    self.parity = -self.parity;
                }

                let inv_pivot = 1.0 / lu[k * n + k];
                let k_off = k * n;
                for i in (k + 1)..n {
                    let i_off = i * n;
                    let entry = lu[i_off + k];
                    if entry == 0.0 {
                        continue;
                    }
                    let factor = entry * inv_pivot;
                    lu[i_off + k] = factor;
                    for c in (k + 1)..n {
                        lu[i_off + c] -= factor * lu[k_off + c];
                    }
                }
            }
            return Ok(());
        }

        for k in 0..n {
            let mut pivot_row = k;
            let mut max_abs = lu[k * n + k].abs();
            for r in (k + 1)..n {
                let v = lu[r * n + k].abs();
                if v > max_abs {
                    max_abs = v;
                    pivot_row = r;
                }
            }
            if max_abs <= piv_tol || !max_abs.is_finite() {
                return Err(BankdeaError::SingularMatrix {
                    context: "LuFactorization::factorize_slice",
                });
            }

            if pivot_row != k {
                let (top, bottom) = lu.split_at_mut(pivot_row * n);
                top[k * n..(k + 1) * n].swap_with_slice(&mut bottom[..n]);
                piv.swap(k, pivot_row);
                self.parity = -self.parity;
            }

            let pivot = lu[k * n + k];
            let inv_pivot = 1.0 / pivot;
            for i in (k + 1)..n {
                let entry = lu[i * n + k];
                if entry == 0.0 {
                    continue;
                }
                let factor = entry * inv_pivot;
                lu[i * n + k] = factor;
                if k + 1 < n {
                    let (upper, lower) = lu.split_at_mut(i * n);
                    let row_k = &upper[k * n + k + 1..(k + 1) * n];
                    let row_i = &mut lower[k + 1..n];
                    axpy_neg_fast4(factor, row_k, row_i);
                }
            }
        }

        Ok(())
    }

    /// Returns the dimension $n$ of the factorized $n \times n$ matrix.
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Returns pivot row permutation indices.
    pub fn pivots(&self) -> &[usize] {
        &self.piv
    }

    /// Solves $A x = b$ (FTRAN in revised simplex) into a caller-provided slice `out`.
    pub fn solve_into(&self, rhs: &[f64], out: &mut [f64]) -> Result<()> {
        if rhs.len() != self.n || out.len() != self.n {
            return Err(BankdeaError::DimensionMismatch {
                expected: self.n,
                actual: if rhs.len() != self.n {
                    rhs.len()
                } else {
                    out.len()
                },
                context: "LuFactorization::solve_into",
            });
        }
        let n = self.n;
        for i in 0..n {
            out[i] = rhs[self.piv[i]];
        }
        if n <= 8 {
            // Fast unchunked forward/back substitution for small simplex bases (p <= 8).
            for i in 1..n {
                let row_off = i * n;
                let mut sum = out[i];
                for j in 0..i {
                    sum -= self.lu[row_off + j] * out[j];
                }
                out[i] = sum;
            }
            for i in (0..n).rev() {
                let row_off = i * n;
                let mut sum = out[i];
                for j in (i + 1)..n {
                    sum -= self.lu[row_off + j] * out[j];
                }
                let val = sum / self.lu[row_off + i];
                if !val.is_finite() {
                    return Err(BankdeaError::SingularMatrix {
                        context: "LuFactorization::solve_into",
                    });
                }
                out[i] = val;
            }
            return Ok(());
        }
        // Forward substitution: L y = P b (unit lower triangular, contiguous row dot products).
        for i in 1..n {
            let row_off = i * n;
            let corr = dot_fast4(&self.lu[row_off..row_off + i], &out[..i]);
            out[i] -= corr;
        }
        // Back substitution: U x = y (contiguous row dot products).
        for i in (0..n).rev() {
            let row_off = i * n;
            let corr = if i + 1 < n {
                dot_fast4(&self.lu[row_off + i + 1..row_off + n], &out[i + 1..n])
            } else {
                0.0
            };
            let sum = out[i] - corr;
            let diag = self.lu[row_off + i];
            let val = sum / diag;
            if !val.is_finite() {
                return Err(BankdeaError::SingularMatrix {
                    context: "LuFactorization::solve_into",
                });
            }
            out[i] = val;
        }
        Ok(())
    }

    /// Solves $A x = b$ (FTRAN in revised simplex).
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        let mut out = vec![0.0_f64; self.n];
        self.solve_into(rhs, &mut out)?;
        Ok(out)
    }

    /// Solves $A^\top x = b$ (BTRAN in revised simplex) using caller-provided workspace `work` and output `out`.
    ///
    /// Uses contiguous row-wise vector SAXPY updates with zero-skipping so sparse DEA cost
    /// vectors ($c_B$ having a single non-zero entry) execute in near-zero memory traffic.
    pub fn solve_transpose_into(
        &self,
        rhs: &[f64],
        work: &mut [f64],
        out: &mut [f64],
    ) -> Result<()> {
        let n = self.n;
        if rhs.len() != n || work.len() != n || out.len() != n {
            return Err(BankdeaError::DimensionMismatch {
                expected: n,
                actual: rhs.len(),
                context: "LuFactorization::solve_transpose_into",
            });
        }
        work.copy_from_slice(rhs);
        if n <= 8 {
            for j in 0..n {
                let diag = self.lu[j * n + j];
                if !diag.is_finite() || diag == 0.0 {
                    return Err(BankdeaError::SingularMatrix {
                        context: "LuFactorization::solve_transpose_into",
                    });
                }
                let wj = work[j];
                if wj != 0.0 {
                    let yj = wj / diag;
                    if !yj.is_finite() {
                        return Err(BankdeaError::SingularMatrix {
                            context: "LuFactorization::solve_transpose_into",
                        });
                    }
                    work[j] = yj;
                    let row_off = j * n;
                    for c in (j + 1)..n {
                        work[c] -= yj * self.lu[row_off + c];
                    }
                }
            }
            for i in (1..n).rev() {
                let wi = work[i];
                if wi != 0.0 {
                    let row_off = i * n;
                    for c in 0..i {
                        work[c] -= wi * self.lu[row_off + c];
                    }
                }
            }
            for i in 0..n {
                out[self.piv[i]] = work[i];
            }
            return Ok(());
        }
        // Since P A = L U => A^T = U^T L^T P:
        // 1. Solve U^T y = b via contiguous row updates across U[j, j+1..n].
        for j in 0..n {
            let wj = work[j];
            let diag = self.lu[j * n + j];
            if !diag.is_finite() || diag == 0.0 {
                return Err(BankdeaError::SingularMatrix {
                    context: "LuFactorization::solve_transpose_into",
                });
            }
            if wj != 0.0 {
                let yj = wj / diag;
                if !yj.is_finite() {
                    return Err(BankdeaError::SingularMatrix {
                        context: "LuFactorization::solve_transpose_into",
                    });
                }
                work[j] = yj;
                if j + 1 < n {
                    let u_row = &self.lu[j * n + j + 1..(j + 1) * n];
                    axpy_neg_fast4(yj, u_row, &mut work[j + 1..n]);
                }
            }
        }
        // 2. Solve L^T w = y (backward substitution, unit diagonal) via contiguous row updates across L[i, 0..i].
        for i in (1..n).rev() {
            let wi = work[i];
            if wi != 0.0 {
                let l_row = &self.lu[i * n..i * n + i];
                axpy_neg_fast4(wi, l_row, &mut work[..i]);
            }
        }
        // 3. Undo row permutation: P x = w => x[piv[i]] = w[i].
        for i in 0..n {
            out[self.piv[i]] = work[i];
        }
        Ok(())
    }

    /// Solves $A^\top x = b$ (BTRAN in revised simplex).
    pub fn solve_transpose(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        let mut work = vec![0.0_f64; self.n];
        let mut out = vec![0.0_f64; self.n];
        self.solve_transpose_into(rhs, &mut work, &mut out)?;
        Ok(out)
    }

    /// Computes the explicit matrix inverse $A^{-1}$.
    pub fn inverse(&self) -> Result<DenseMatrix> {
        let n = self.n;
        let mut inv = DenseMatrix::zeros(n, n)?;
        let mut e = vec![0.0_f64; n];
        let mut col = vec![0.0_f64; n];
        for j in 0..n {
            e[j] = 1.0;
            self.solve_into(&e, &mut col)?;
            e[j] = 0.0;
            for i in 0..n {
                inv.data[i * n + j] = col[i];
            }
        }
        Ok(inv)
    }

    /// Computes $\det(A)$ from the diagonal of $U$ and pivot parity.
    pub fn determinant(&self) -> f64 {
        let mut prod = self.parity;
        for i in 0..self.n {
            prod *= self.lu[i * self.n + i];
        }
        prod
    }
}

/// Cholesky factorization ($A = L L^\top$) for symmetric positive-definite matrices
/// (e.g., negated truncated normal Hessian $-H$).
#[derive(Debug, Clone)]
pub struct CholeskyFactorization {
    n: usize,
    lower: Vec<f64>,
}

impl CholeskyFactorization {
    /// Factorizes an `n x n` row-major symmetric positive-definite slice `a_data` into
    /// preallocated lower-triangular buffer `lower` (`len == n * n`) with zero allocations.
    pub(crate) fn factorize_slice_into(n: usize, a_data: &[f64], lower: &mut [f64]) -> Result<()> {
        if n == 0 {
            return Err(BankdeaError::EmptyDataset);
        }
        if a_data.len() != n * n || lower.len() != n * n {
            return Err(BankdeaError::DimensionMismatch {
                expected: n * n,
                actual: a_data.len().min(lower.len()),
                context: "CholeskyFactorization::factorize_slice_into",
            });
        }
        for &v in a_data {
            if !v.is_finite() {
                return Err(BankdeaError::NonFiniteValue {
                    context: "CholeskyFactorization::factorize",
                });
            }
        }
        lower.fill(0.0);
        if n > BLOCK_THRESHOLD {
            return cholesky_blocked_into(n, a_data, lower);
        }
        for i in 0..n {
            for j in 0..=i {
                let a_ij = 0.5 * (a_data[i * n + j] + a_data[j * n + i]);
                let sum = if j > 0 {
                    dot_fast4(&lower[i * n..i * n + j], &lower[j * n..j * n + j])
                } else {
                    0.0
                };
                let diff = a_ij - sum;
                if i == j {
                    if diff <= 0.0 || !diff.is_finite() {
                        return Err(BankdeaError::SingularMatrix {
                            context: "CholeskyFactorization::factorize non-PD",
                        });
                    }
                    lower[i * n + i] = diff.sqrt();
                } else {
                    let diag = lower[j * n + j];
                    if diag == 0.0 || !diag.is_finite() {
                        return Err(BankdeaError::SingularMatrix {
                            context: "CholeskyFactorization::factorize zero diagonal",
                        });
                    }
                    lower[i * n + j] = diff / diag;
                }
            }
        }
        Ok(())
    }

    /// Solves $L L^\top x = b$ using caller-supplied `lower` (`n x n`), workspace `work_y` (`n`),
    /// and output slice `out_x` (`n`) with zero heap allocations.
    pub(crate) fn solve_lower_into(
        n: usize,
        lower: &[f64],
        rhs: &[f64],
        work_y: &mut [f64],
        out_x: &mut [f64],
    ) -> Result<()> {
        if rhs.len() != n || work_y.len() != n || out_x.len() != n || lower.len() != n * n {
            return Err(BankdeaError::DimensionMismatch {
                expected: n,
                actual: rhs.len(),
                context: "CholeskyFactorization::solve_lower_into",
            });
        }
        for i in 0..n {
            let corr = if i > 0 {
                dot_fast4(&lower[i * n..i * n + i], &work_y[..i])
            } else {
                0.0
            };
            let val = (rhs[i] - corr) / lower[i * n + i];
            if !val.is_finite() {
                return Err(BankdeaError::SingularMatrix {
                    context: "CholeskyFactorization::solve forward",
                });
            }
            work_y[i] = val;
        }
        out_x.copy_from_slice(work_y);
        for i in (0..n).rev() {
            let diag = lower[i * n + i];
            let xi = out_x[i] / diag;
            if !xi.is_finite() {
                return Err(BankdeaError::SingularMatrix {
                    context: "CholeskyFactorization::solve backward",
                });
            }
            out_x[i] = xi;
            if i > 0 && xi != 0.0 {
                axpy_neg_fast4(xi, &lower[i * n..i * n + i], &mut out_x[..i]);
            }
        }
        Ok(())
    }

    /// Computes the lower-triangular Cholesky factor $L$ of symmetric positive-definite `a`.
    pub fn factorize(a: &DenseMatrix) -> Result<Self> {
        if a.nrows != a.ncols {
            return Err(BankdeaError::DimensionMismatch {
                expected: a.nrows,
                actual: a.ncols,
                context: "CholeskyFactorization::factorize square check",
            });
        }
        let n = a.nrows;
        if n == 0 {
            return Err(BankdeaError::EmptyDataset);
        }
        let mut lower = vec![0.0_f64; n * n];
        Self::factorize_slice_into(n, &a.data, &mut lower)?;
        Ok(Self { n, lower })
    }

    /// Returns matrix dimension $n$.
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Solves $A x = L L^\top x = b$.
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        let n = self.n;
        if rhs.len() != n {
            return Err(BankdeaError::DimensionMismatch {
                expected: n,
                actual: rhs.len(),
                context: "CholeskyFactorization::solve",
            });
        }
        let mut y = vec![0.0_f64; n];
        let mut x = vec![0.0_f64; n];
        Self::solve_lower_into(n, &self.lower, rhs, &mut y, &mut x)?;
        Ok(x)
    }

    /// Computes $A^{-1} = (L^\top)^{-1} L^{-1}$.
    pub fn inverse(&self) -> Result<DenseMatrix> {
        let n = self.n;
        let mut inv = DenseMatrix::zeros(n, n)?;
        let mut e = vec![0.0_f64; n];
        let mut y = vec![0.0_f64; n];
        let mut col = vec![0.0_f64; n];
        for j in 0..n {
            e[j] = 1.0;
            Self::solve_lower_into(n, &self.lower, &e, &mut y, &mut col)?;
            e[j] = 0.0;
            for i in 0..n {
                inv.data[i * n + j] = col[i];
            }
        }
        Ok(inv)
    }
}

/// Welford one-pass numerically stable online accumulator for mean and variance.
#[derive(Debug, Clone, Default)]
pub struct WelfordAccumulator {
    count: usize,
    mean: f64,
    m2: f64,
}

impl WelfordAccumulator {
    /// Creates an empty accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Incorporates a new observation `x`.
    pub fn push(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    /// Returns number of pushed samples.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Returns sample mean (`None` if empty).
    pub fn mean(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.mean)
        }
    }

    /// Returns unbiased sample variance with $n - 1$ degrees of freedom (`None` if $n < 2$).
    pub fn sample_variance(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some((self.m2 / ((self.count - 1) as f64)).max(0.0))
        }
    }

    /// Returns population variance with $n$ denominator (`None` if empty).
    pub fn population_variance(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some((self.m2 / (self.count as f64)).max(0.0))
        }
    }
}

/// Fast unchunked dot product for short vectors (typically `p = 4..=8` in DEA dual checks).
#[inline(always)]
pub(crate) fn dot_small(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    match x.len() {
        4 => (x[0] * y[0] + x[1] * y[1]) + (x[2] * y[2] + x[3] * y[3]),
        5 => ((x[0] * y[0] + x[1] * y[1]) + (x[2] * y[2] + x[3] * y[3])) + x[4] * y[4],
        6 => {
            ((x[0] * y[0] + x[1] * y[1]) + (x[2] * y[2] + x[3] * y[3]))
                + (x[4] * y[4] + x[5] * y[5])
        }
        7 => {
            ((x[0] * y[0] + x[1] * y[1]) + (x[2] * y[2] + x[3] * y[3]))
                + ((x[4] * y[4] + x[5] * y[5]) + x[6] * y[6])
        }
        8 => {
            ((x[0] * y[0] + x[1] * y[1]) + (x[2] * y[2] + x[3] * y[3]))
                + ((x[4] * y[4] + x[5] * y[5]) + (x[6] * y[6] + x[7] * y[7]))
        }
        _ => dot_fast4(x, y),
    }
}

/// 4x-unrolled inner product $x^\top y$ using four independent accumulators and pairwise
/// reduction so LLVM emits packed SIMD instructions on x86_64 AVX2 and Apple Silicon NEON.
#[inline(always)]
pub(crate) fn dot_fast4(x: &[f64], y: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (xc, xr) = x.as_chunks::<4>();
    let (yc, yr) = y.as_chunks::<4>();
    for (a, b) in xc.iter().zip(yc.iter()) {
        s0 += a[0] * b[0];
        s1 += a[1] * b[1];
        s2 += a[2] * b[2];
        s3 += a[3] * b[3];
    }
    let mut rem = (s0 + s1) + (s2 + s3);
    for (&a, &b) in xr.iter().zip(yr.iter()) {
        rem += a * b;
    }
    rem
}

/// 4x-unrolled in-place vector update $y \leftarrow y - \alpha x$ for auto-vectorized
/// Gaussian elimination and triangular solves.
#[inline(always)]
pub(crate) fn axpy_neg_fast4(alpha: f64, x: &[f64], y: &mut [f64]) {
    let (xc, xr) = x.as_chunks::<4>();
    let (yc, yr) = y.as_chunks_mut::<4>();
    for (a, b) in xc.iter().zip(yc.iter_mut()) {
        b[0] -= alpha * a[0];
        b[1] -= alpha * a[1];
        b[2] -= alpha * a[2];
        b[3] -= alpha * a[3];
    }
    for (&a, b) in xr.iter().zip(yr.iter_mut()) {
        *b -= alpha * a;
    }
}

/// 4x-unrolled in-place vector update $y \leftarrow y + \alpha x$ for cache-blocked GEMM
/// and explicit-inverse BTRAN updates.
#[inline(always)]
pub(crate) fn axpy_pos_fast4(alpha: f64, x: &[f64], y: &mut [f64]) {
    let (xc, xr) = x.as_chunks::<4>();
    let (yc, yr) = y.as_chunks_mut::<4>();
    for (a, b) in xc.iter().zip(yc.iter_mut()) {
        b[0] += alpha * a[0];
        b[1] += alpha * a[1];
        b[2] += alpha * a[2];
        b[3] += alpha * a[3];
    }
    for (&a, b) in xr.iter().zip(yr.iter_mut()) {
        *b += alpha * a;
    }
}

/// L1-resident cache-tiled 4-row register-blocked matrix multiplication:
/// $C \leftarrow C + \alpha A B$, where `a` is `m x k` (stride `lda`), `b` is `k x n`
/// (stride `ldb`), and `c` is `m x n` (stride `ldc`).
#[allow(clippy::too_many_arguments)]
fn gemm_blocked_add(
    m: usize,
    k: usize,
    n: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    alpha: f64,
) {
    let mut b_pack = [0.0_f64; GEMM_BK * GEMM_BN];

    let mut j0 = 0usize;
    while j0 < n {
        let bn = (n - j0).min(GEMM_BN);
        let mut r0 = 0usize;
        while r0 < k {
            let bk = (k - r0).min(GEMM_BK);
            // Pack B[r0..r0+bk, j0..j0+bn] into contiguous L1-resident buffer.
            for r in 0..bk {
                let src = &b[(r0 + r) * ldb + j0..(r0 + r) * ldb + j0 + bn];
                let dst = &mut b_pack[r * bn..(r + 1) * bn];
                dst.copy_from_slice(src);
            }

            let mut i0 = 0usize;
            while i0 < m {
                let bm = (m - i0).min(GEMM_BM);
                let mut i = i0;
                let i_end = i0 + bm;
                while i + 4 <= i_end {
                    let a0_row = &a[i * lda + r0..i * lda + r0 + bk];
                    let a1_row = &a[(i + 1) * lda + r0..(i + 1) * lda + r0 + bk];
                    let a2_row = &a[(i + 2) * lda + r0..(i + 2) * lda + r0 + bk];
                    let a3_row = &a[(i + 3) * lda + r0..(i + 3) * lda + r0 + bk];

                    let (c0_full, rest) = c[i * ldc..].split_at_mut(ldc);
                    let (c1_full, rest) = rest.split_at_mut(ldc);
                    let (c2_full, c3_full) = rest.split_at_mut(ldc);
                    let c0 = &mut c0_full[j0..j0 + bn];
                    let c1 = &mut c1_full[j0..j0 + bn];
                    let c2 = &mut c2_full[j0..j0 + bn];
                    let c3 = &mut c3_full[j0..j0 + bn];

                    for r in 0..bk {
                        let b_row = &b_pack[r * bn..(r + 1) * bn];
                        let s0 = alpha * a0_row[r];
                        let s1 = alpha * a1_row[r];
                        let s2 = alpha * a2_row[r];
                        let s3 = alpha * a3_row[r];
                        let (bc, br) = b_row.as_chunks::<4>();
                        let (c0c, c0r) = c0.as_chunks_mut::<4>();
                        let (c1c, c1r) = c1.as_chunks_mut::<4>();
                        let (c2c, c2r) = c2.as_chunks_mut::<4>();
                        let (c3c, c3r) = c3.as_chunks_mut::<4>();
                        for ((((bv, o0), o1), o2), o3) in bc
                            .iter()
                            .zip(c0c.iter_mut())
                            .zip(c1c.iter_mut())
                            .zip(c2c.iter_mut())
                            .zip(c3c.iter_mut())
                        {
                            o0[0] += s0 * bv[0];
                            o0[1] += s0 * bv[1];
                            o0[2] += s0 * bv[2];
                            o0[3] += s0 * bv[3];

                            o1[0] += s1 * bv[0];
                            o1[1] += s1 * bv[1];
                            o1[2] += s1 * bv[2];
                            o1[3] += s1 * bv[3];

                            o2[0] += s2 * bv[0];
                            o2[1] += s2 * bv[1];
                            o2[2] += s2 * bv[2];
                            o2[3] += s2 * bv[3];

                            o3[0] += s3 * bv[0];
                            o3[1] += s3 * bv[1];
                            o3[2] += s3 * bv[2];
                            o3[3] += s3 * bv[3];
                        }
                        for ((((bv, o0), o1), o2), o3) in br
                            .iter()
                            .zip(c0r.iter_mut())
                            .zip(c1r.iter_mut())
                            .zip(c2r.iter_mut())
                            .zip(c3r.iter_mut())
                        {
                            *o0 += s0 * *bv;
                            *o1 += s1 * *bv;
                            *o2 += s2 * *bv;
                            *o3 += s3 * *bv;
                        }
                    }
                    i += 4;
                }
                while i < i_end {
                    let a_row = &a[i * lda + r0..i * lda + r0 + bk];
                    let c_row = &mut c[i * ldc + j0..i * ldc + j0 + bn];
                    for (r, &ar) in a_row.iter().enumerate() {
                        let s = alpha * ar;
                        if s != 0.0 {
                            axpy_pos_fast4(s, &b_pack[r * bn..(r + 1) * bn], c_row);
                        }
                    }
                    i += 1;
                }
                i0 += GEMM_BM;
            }
            r0 += GEMM_BK;
        }
        j0 += GEMM_BN;
    }
}

/// Right-looking panel-blocked partial-pivoted LU factorization (LAPACK `DGETRF`) for $n > 64$.
fn lu_blocked_into(
    n: usize,
    lu: &mut [f64],
    piv: &mut [usize],
    parity: &mut f64,
    piv_tol: f64,
) -> Result<()> {
    let mut k0 = 0usize;
    while k0 < n {
        let jb = (n - k0).min(PANEL_NB);
        let k_end = k0 + jb;

        // 1. Panel factorization (DGETF2) on columns k0..k_end, rows k0..n.
        for k in k0..k_end {
            let mut pivot_row = k;
            let mut max_abs = lu[k * n + k].abs();
            for r in (k + 1)..n {
                let v = lu[r * n + k].abs();
                if v > max_abs {
                    max_abs = v;
                    pivot_row = r;
                }
            }
            if max_abs <= piv_tol || !max_abs.is_finite() {
                return Err(BankdeaError::SingularMatrix {
                    context: "LuFactorization::factorize_slice",
                });
            }
            if pivot_row != k {
                let (top, bottom) = lu.split_at_mut(pivot_row * n);
                top[k * n..(k + 1) * n].swap_with_slice(&mut bottom[..n]);
                piv.swap(k, pivot_row);
                *parity = -*parity;
            }
            let inv_pivot = 1.0 / lu[k * n + k];
            for i in (k + 1)..n {
                let entry = lu[i * n + k];
                if entry == 0.0 {
                    continue;
                }
                let factor = entry * inv_pivot;
                lu[i * n + k] = factor;
                if k + 1 < k_end {
                    let (upper, lower) = lu.split_at_mut(i * n);
                    let row_k = &upper[k * n + k + 1..k * n + k_end];
                    let row_i = &mut lower[k + 1..k_end];
                    axpy_neg_fast4(factor, row_k, row_i);
                }
            }
        }

        if k_end < n {
            let trail_n = n - k_end;
            // 2. Triangular solve L_11 U_12 = A_12 (unit lower triangular).
            for i in (k0 + 1)..k_end {
                let (upper, lower) = lu.split_at_mut(i * n);
                let (l_part, u_row_i) = lower[..n].split_at_mut(k_end);
                for r in k0..i {
                    let factor = l_part[r];
                    if factor != 0.0 {
                        let u_row_r = &upper[r * n + k_end..r * n + n];
                        axpy_neg_fast4(factor, u_row_r, u_row_i);
                    }
                }
            }

            // 3. Trailing matrix update A_22 -= L_21 U_12 via cache-tiled 4-row blocked GEMM.
            let (top_panel, bottom_rows) = lu.split_at_mut(k_end * n);
            let u12 = &top_panel[k0 * n + k_end..];
            let mut j0 = 0usize;
            let mut u_pack = [0.0_f64; PANEL_NB * GEMM_BN];
            while j0 < trail_n {
                let bn = (trail_n - j0).min(GEMM_BN);
                for r in 0..jb {
                    let src = &u12[r * n + j0..r * n + j0 + bn];
                    u_pack[r * bn..(r + 1) * bn].copy_from_slice(src);
                }
                let mut i = 0usize;
                while i + 4 <= trail_n {
                    let (r0_full, rest) = bottom_rows[i * n..].split_at_mut(n);
                    let (r1_full, rest) = rest.split_at_mut(n);
                    let (r2_full, r3_full) = rest.split_at_mut(n);
                    let (l0_full, a0_full) = r0_full.split_at_mut(k_end);
                    let (l1_full, a1_full) = r1_full.split_at_mut(k_end);
                    let (l2_full, a2_full) = r2_full.split_at_mut(k_end);
                    let (l3_full, a3_full) = r3_full.split_at_mut(k_end);
                    let l0 = &l0_full[k0..k_end];
                    let l1 = &l1_full[k0..k_end];
                    let l2 = &l2_full[k0..k_end];
                    let l3 = &l3_full[k0..k_end];
                    let c0 = &mut a0_full[j0..j0 + bn];
                    let c1 = &mut a1_full[j0..j0 + bn];
                    let c2 = &mut a2_full[j0..j0 + bn];
                    let c3 = &mut a3_full[j0..j0 + bn];

                    for r in 0..jb {
                        let u_row = &u_pack[r * bn..(r + 1) * bn];
                        let s0 = l0[r];
                        let s1 = l1[r];
                        let s2 = l2[r];
                        let s3 = l3[r];
                        let (uc, ur) = u_row.as_chunks::<4>();
                        let (c0c, c0r) = c0.as_chunks_mut::<4>();
                        let (c1c, c1r) = c1.as_chunks_mut::<4>();
                        let (c2c, c2r) = c2.as_chunks_mut::<4>();
                        let (c3c, c3r) = c3.as_chunks_mut::<4>();
                        for ((((uv, o0), o1), o2), o3) in uc
                            .iter()
                            .zip(c0c.iter_mut())
                            .zip(c1c.iter_mut())
                            .zip(c2c.iter_mut())
                            .zip(c3c.iter_mut())
                        {
                            o0[0] -= s0 * uv[0];
                            o0[1] -= s0 * uv[1];
                            o0[2] -= s0 * uv[2];
                            o0[3] -= s0 * uv[3];

                            o1[0] -= s1 * uv[0];
                            o1[1] -= s1 * uv[1];
                            o1[2] -= s1 * uv[2];
                            o1[3] -= s1 * uv[3];

                            o2[0] -= s2 * uv[0];
                            o2[1] -= s2 * uv[1];
                            o2[2] -= s2 * uv[2];
                            o2[3] -= s2 * uv[3];

                            o3[0] -= s3 * uv[0];
                            o3[1] -= s3 * uv[1];
                            o3[2] -= s3 * uv[2];
                            o3[3] -= s3 * uv[3];
                        }
                        for ((((uv, o0), o1), o2), o3) in ur
                            .iter()
                            .zip(c0r.iter_mut())
                            .zip(c1r.iter_mut())
                            .zip(c2r.iter_mut())
                            .zip(c3r.iter_mut())
                        {
                            *o0 -= s0 * *uv;
                            *o1 -= s1 * *uv;
                            *o2 -= s2 * *uv;
                            *o3 -= s3 * *uv;
                        }
                    }
                    i += 4;
                }
                while i < trail_n {
                    let (l_full, a_full) = bottom_rows[i * n..(i + 1) * n].split_at_mut(k_end);
                    let l_row = &l_full[k0..k_end];
                    let c_row = &mut a_full[j0..j0 + bn];
                    for (r, &lr) in l_row.iter().enumerate() {
                        if lr != 0.0 {
                            axpy_neg_fast4(lr, &u_pack[r * bn..(r + 1) * bn], c_row);
                        }
                    }
                    i += 1;
                }
                j0 += GEMM_BN;
            }
        }
        k0 = k_end;
    }
    Ok(())
}

/// Right-looking panel-blocked Cholesky factorization (LAPACK `DPOTRF`, zero extra allocations)
/// for symmetric positive-definite matrices with $n > 64$.
fn cholesky_blocked_into(n: usize, a_data: &[f64], lower: &mut [f64]) -> Result<()> {
    // Initialize lower triangle of `lower` with exact symmetrized entries of A.
    for i in 0..n {
        let row_off = i * n;
        for j in 0..=i {
            lower[row_off + j] = 0.5 * (a_data[row_off + j] + a_data[j * n + i]);
        }
    }

    let mut k0 = 0usize;
    while k0 < n {
        let jb = (n - k0).min(PANEL_NB);
        let k_end = k0 + jb;

        // 1. Unblocked Cholesky on diagonal block L_11 (k0..k_end).
        for i in k0..k_end {
            let i_off = i * n;
            for j in k0..=i {
                let sum = if j > k0 {
                    dot_fast4(&lower[i_off + k0..i_off + j], &lower[j * n + k0..j * n + j])
                } else {
                    0.0
                };
                let diff = lower[i_off + j] - sum;
                if i == j {
                    if diff <= 0.0 || !diff.is_finite() {
                        return Err(BankdeaError::SingularMatrix {
                            context: "CholeskyFactorization::factorize non-PD",
                        });
                    }
                    lower[i_off + i] = diff.sqrt();
                } else {
                    let diag = lower[j * n + j];
                    if diag == 0.0 || !diag.is_finite() {
                        return Err(BankdeaError::SingularMatrix {
                            context: "CholeskyFactorization::factorize zero diagonal",
                        });
                    }
                    lower[i_off + j] = diff / diag;
                }
            }
        }

        if k_end < n {
            // 2. Triangular solve L_21 L_11^T = A_21 for rows i in k_end..n.
            let (top_block, bottom_block) = lower.split_at_mut(k_end * n);
            let trail_n = n - k_end;
            for i in 0..trail_n {
                let row_i = &mut bottom_block[i * n + k0..i * n + k_end];
                for j in 0..jb {
                    let l11_row = &top_block[(k0 + j) * n + k0..(k0 + j) * n + k0 + j + 1];
                    let corr = if j > 0 {
                        dot_fast4(&row_i[..j], &l11_row[..j])
                    } else {
                        0.0
                    };
                    let diag = l11_row[j];
                    if diag == 0.0 || !diag.is_finite() {
                        return Err(BankdeaError::SingularMatrix {
                            context: "CholeskyFactorization::factorize zero diagonal",
                        });
                    }
                    row_i[j] = (row_i[j] - corr) / diag;
                }
            }

            // 3. Trailing symmetric rank-jb update: A_22 -= L_21 L_21^T (4x4 register-blocked SYRK).
            let mut ii = 0usize;
            while ii < trail_n {
                let i_end = (ii + 4).min(trail_n);
                let mut jj = 0usize;
                while jj <= ii {
                    let j_end = (jj + 4).min(trail_n);
                    if i_end - ii == 4 && j_end - jj == 4 && jj < ii {
                        // Full 4x4 strictly lower-triangular tile: 16 dot products from 8 contiguous slices.
                        let l_i0 = &bottom_block[ii * n + k0..ii * n + k_end];
                        let l_i1 = &bottom_block[(ii + 1) * n + k0..(ii + 1) * n + k_end];
                        let l_i2 = &bottom_block[(ii + 2) * n + k0..(ii + 2) * n + k_end];
                        let l_i3 = &bottom_block[(ii + 3) * n + k0..(ii + 3) * n + k_end];
                        let l_j0 = &bottom_block[jj * n + k0..jj * n + k_end];
                        let l_j1 = &bottom_block[(jj + 1) * n + k0..(jj + 1) * n + k_end];
                        let l_j2 = &bottom_block[(jj + 2) * n + k0..(jj + 2) * n + k_end];
                        let l_j3 = &bottom_block[(jj + 3) * n + k0..(jj + 3) * n + k_end];

                        let mut d = [[0.0_f64; 4]; 4];
                        let li = [l_i0, l_i1, l_i2, l_i3];
                        let lj = [l_j0, l_j1, l_j2, l_j3];
                        for r in 0..jb {
                            let a0 = li[0][r];
                            let a1 = li[1][r];
                            let a2 = li[2][r];
                            let a3 = li[3][r];
                            let b0 = lj[0][r];
                            let b1 = lj[1][r];
                            let b2 = lj[2][r];
                            let b3 = lj[3][r];
                            d[0][0] += a0 * b0;
                            d[0][1] += a0 * b1;
                            d[0][2] += a0 * b2;
                            d[0][3] += a0 * b3;
                            d[1][0] += a1 * b0;
                            d[1][1] += a1 * b1;
                            d[1][2] += a1 * b2;
                            d[1][3] += a1 * b3;
                            d[2][0] += a2 * b0;
                            d[2][1] += a2 * b1;
                            d[2][2] += a2 * b2;
                            d[2][3] += a2 * b3;
                            d[3][0] += a3 * b0;
                            d[3][1] += a3 * b1;
                            d[3][2] += a3 * b2;
                            d[3][3] += a3 * b3;
                        }
                        for di in 0..4 {
                            let dst = &mut bottom_block[(ii + di) * n + k_end + jj..];
                            dst[0] -= d[di][0];
                            dst[1] -= d[di][1];
                            dst[2] -= d[di][2];
                            dst[3] -= d[di][3];
                        }
                    } else {
                        for i in ii..i_end {
                            let j_lim = j_end.min(i + 1);
                            for j in jj..j_lim {
                                let prod = dot_fast4(
                                    &bottom_block[i * n + k0..i * n + k_end],
                                    &bottom_block[j * n + k0..j * n + k_end],
                                );
                                bottom_block[i * n + k_end + j] -= prod;
                            }
                        }
                    }
                    jj += 4;
                }
                ii += 4;
            }
        }
        k0 = k_end;
    }
    Ok(())
}

/// 4x-unrolled scaled copy $\text{dst} \leftarrow \alpha \cdot \text{src}$.
#[inline(always)]
pub(crate) fn scale_copy_fast4(alpha: f64, src: &[f64], dst: &mut [f64]) {
    let (sc, sr) = src.as_chunks::<4>();
    let (dc, dr) = dst.as_chunks_mut::<4>();
    for (a, b) in sc.iter().zip(dc.iter_mut()) {
        b[0] = alpha * a[0];
        b[1] = alpha * a[1];
        b[2] = alpha * a[2];
        b[3] = alpha * a[3];
    }
    for (&a, b) in sr.iter().zip(dr.iter_mut()) {
        *b = alpha * a;
    }
}

/// 4x-unrolled inner product $x^\top y$ with dimension validation.
pub fn dot_unrolled(x: &[f64], y: &[f64]) -> Result<f64> {
    if x.len() != y.len() {
        return Err(BankdeaError::DimensionMismatch {
            expected: x.len(),
            actual: y.len(),
            context: "dot_unrolled",
        });
    }
    Ok(dot_fast4(x, y))
}

/// Neumaier-compensated Kahan summation for accurate `f64` totals.
pub fn kahan_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &x in values {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Compensated inner product $x^\top y$.
pub fn dot_kahan(x: &[f64], y: &[f64]) -> Result<f64> {
    if x.len() != y.len() {
        return Err(BankdeaError::DimensionMismatch {
            expected: x.len(),
            actual: y.len(),
            context: "dot_kahan",
        });
    }
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for (&a, &b) in x.iter().zip(y.iter()) {
        let prod = a * b;
        let t = sum + prod;
        if sum.abs() >= prod.abs() {
            comp += (sum - t) + prod;
        } else {
            comp += (prod - t) + sum;
        }
        sum = t;
    }
    Ok(sum + comp)
}

/// Numerically stable $\ln \sum_i \exp(x_i)$.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(BankdeaError::EmptyDataset);
    }
    let mut max_val = f64::NEG_INFINITY;
    for &v in values {
        if !v.is_finite() {
            return Err(BankdeaError::NonFiniteValue {
                context: "log_sum_exp",
            });
        }
        if v > max_val {
            max_val = v;
        }
    }
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &v in values {
        let e = (v - max_val).exp();
        let t = sum + e;
        if sum.abs() >= e.abs() {
            comp += (sum - t) + e;
        } else {
            comp += (e - t) + sum;
        }
        sum = t;
    }
    Ok(max_val + (sum + comp).ln())
}

/// Log-space geometric mean $\exp(\frac{1}{n} \sum \ln x_i)$ for strictly positive values
/// (zero heap allocations, Neumaier-compensated log sum).
pub fn geometric_mean(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(BankdeaError::EmptyDataset);
    }
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(BankdeaError::NonFiniteValue {
                context: "geometric_mean",
            });
        }
        if v <= 0.0 {
            return Err(BankdeaError::NonPositiveValue {
                dmu: i,
                variable: 0,
                value: v,
                kind: "geometric_mean value",
            });
        }
        let lv = v.ln();
        let t = sum + lv;
        if sum.abs() >= lv.abs() {
            comp += (sum - t) + lv;
        } else {
            comp += (lv - t) + sum;
        }
        sum = t;
    }
    Ok(((sum + comp) / (values.len() as f64)).exp())
}

/// Hyndman–Fan Type 7 quantile matching R's `quantile(x, probs = p, type = 7)`.
pub fn quantile_type7(sorted_or_unsorted: &mut [f64], prob: f64) -> Result<f64> {
    if sorted_or_unsorted.is_empty() {
        return Err(BankdeaError::EmptyDataset);
    }
    if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
        return Err(BankdeaError::InvalidInput(format!(
            "quantile probability must lie in [0, 1], got {prob}"
        )));
    }
    for &v in sorted_or_unsorted.iter() {
        if !v.is_finite() {
            return Err(BankdeaError::NonFiniteValue {
                context: "quantile_type7",
            });
        }
    }
    sorted_or_unsorted.sort_by(f64::total_cmp);
    quantile_type7_presorted(sorted_or_unsorted, prob)
}

/// Hyndman–Fan Type 7 quantile on an already-sorted slice.
pub fn quantile_type7_presorted(sorted: &[f64], prob: f64) -> Result<f64> {
    if sorted.is_empty() {
        return Err(BankdeaError::EmptyDataset);
    }
    if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
        return Err(BankdeaError::InvalidInput(format!(
            "quantile probability must lie in [0, 1], got {prob}"
        )));
    }
    let n = sorted.len();
    if n == 1 {
        return Ok(sorted[0]);
    }
    let h = prob * ((n - 1) as f64);
    let lo = (h.floor() as usize).min(n - 1);
    let hi = (h.ceil() as usize).min(n - 1);
    let frac = h - (lo as f64);
    Ok(sorted[lo] + frac * (sorted[hi] - sorted[lo]))
}

/// Complementary error function $\operatorname{erfc}(x)$ accurate to $< 10^{-15}$
/// using Cody's (1969) Chebyshev rational approximations.
pub fn erfc_accurate(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x.is_sign_positive() { 0.0 } else { 2.0 };
    }

    // Cody (1969), "Rational Chebyshev Approximations for the Error Function",
    // Math. Comp. 23(107):631-637 (Netlib SPECFUN CALERF double-precision coefficients).
    #[allow(clippy::excessive_precision)]
    const A: [f64; 5] = [
        3.161_123_743_870_565_6e0,
        1.138_641_541_510_501_6e2,
        3.774_852_376_853_020_2e2,
        3.209_377_589_138_469_5e3,
        1.857_777_061_846_031_5e-1,
    ];
    #[allow(clippy::excessive_precision)]
    const B: [f64; 4] = [
        2.360_129_095_234_412_1e1,
        2.440_246_379_344_441_7e2,
        1.282_616_526_077_372_3e3,
        2.844_236_833_439_170_6e3,
    ];
    #[allow(clippy::excessive_precision)]
    const C: [f64; 9] = [
        5.641_884_969_886_700_9e-1,
        8.883_149_794_388_375_9e0,
        6.611_919_063_714_162_9e1,
        2.986_351_381_974_001_3e2,
        8.819_522_212_417_690_9e2,
        1.712_047_612_634_070_6e3,
        2.051_078_377_826_071_5e3,
        1.230_339_354_797_997_3e3,
        2.153_115_354_744_038_5e-8,
    ];
    #[allow(clippy::excessive_precision)]
    const D: [f64; 8] = [
        1.574_492_611_070_983_5e1,
        1.176_939_508_913_124_9e2,
        5.371_811_018_620_098_6e2,
        1.621_389_574_566_690_2e3,
        3.290_799_235_733_459_6e3,
        4.362_619_090_143_247_2e3,
        3.439_367_674_143_721_6e3,
        1.230_339_354_803_749_4e3,
    ];
    #[allow(clippy::excessive_precision)]
    const P: [f64; 6] = [
        3.053_266_349_612_323_4e-1,
        3.603_448_999_498_044_4e-1,
        1.257_817_261_112_292_5e-1,
        1.608_378_514_874_227_7e-2,
        6.587_491_615_298_378_0e-4,
        1.631_538_713_730_209_8e-2,
    ];
    #[allow(clippy::excessive_precision)]
    const Q: [f64; 5] = [
        2.568_520_192_289_822_4e0,
        1.872_952_849_923_460_5e0,
        5.279_051_029_514_284_1e-1,
        6.051_834_131_244_131_9e-2,
        2.335_204_976_268_691_9e-3,
    ];
    #[allow(clippy::excessive_precision)]
    const SQRPI: f64 = 5.641_895_835_477_562_869_5e-1; // 1 / sqrt(pi)

    let y = x.abs();
    if y <= 0.46875 {
        let ysq = if y > 1.11e-16 { y * y } else { 0.0 };
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_val = x * (xnum + A[3]) / (xden + B[3]);
        1.0 - erf_val
    } else if y <= 4.0 {
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        let mut res = (xnum + C[7]) / (xden + D[7]);
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        res *= (-ysq * ysq).exp() * (-del).exp();
        if x < 0.0 {
            2.0 - res
        } else {
            res
        }
    } else {
        if y >= 27.3 {
            return if x < 0.0 { 2.0 } else { 0.0 };
        }
        let ysq = 1.0 / (y * y);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let mut res = ysq * (xnum + P[4]) / (xden + Q[4]);
        res = (SQRPI - res) / y;
        let y16 = (y * 16.0).trunc() / 16.0;
        let del = (y - y16) * (y + y16);
        res *= (-y16 * y16).exp() * (-del).exp();
        if x < 0.0 {
            2.0 - res
        } else {
            res
        }
    }
}

/// Standard normal probability density function $\phi(x) = (2\pi)^{-1/2} e^{-x^2/2}$.
pub fn std_normal_pdf(x: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Standard normal cumulative distribution function $\Phi(x)$.
pub fn std_normal_cdf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    0.5 * erfc_accurate(-x * FRAC_1_SQRT_2)
}

/// Jointly evaluates $(\phi(x), \Phi(x))$ sharing the single Cody (1969) split-argument
/// exponential $\exp(-x^2/2)$ whenever $|x|/\sqrt{2} \in (0.46875, 27.3)$.
#[inline]
pub(crate) fn std_normal_pdf_and_cdf(x: f64) -> (f64, f64) {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    #[allow(clippy::excessive_precision)]
    const A: [f64; 5] = [
        3.161_123_743_870_565_6e0,
        1.138_641_541_510_501_6e2,
        3.774_852_376_853_020_2e2,
        3.209_377_589_138_469_5e3,
        1.857_777_061_846_031_5e-1,
    ];
    #[allow(clippy::excessive_precision)]
    const B: [f64; 4] = [
        2.360_129_095_234_412_1e1,
        2.440_246_379_344_441_7e2,
        1.282_616_526_077_372_3e3,
        2.844_236_833_439_170_6e3,
    ];
    #[allow(clippy::excessive_precision)]
    const C: [f64; 9] = [
        5.641_884_969_886_700_9e-1,
        8.883_149_794_388_375_9e0,
        6.611_919_063_714_162_9e1,
        2.986_351_381_974_001_3e2,
        8.819_522_212_417_690_9e2,
        1.712_047_612_634_070_6e3,
        2.051_078_377_826_071_5e3,
        1.230_339_354_797_997_3e3,
        2.153_115_354_744_038_5e-8,
    ];
    #[allow(clippy::excessive_precision)]
    const D: [f64; 8] = [
        1.574_492_611_070_983_5e1,
        1.176_939_508_913_124_9e2,
        5.371_811_018_620_098_6e2,
        1.621_389_574_566_690_2e3,
        3.290_799_235_733_459_6e3,
        4.362_619_090_143_247_2e3,
        3.439_367_674_143_721_6e3,
        1.230_339_354_803_749_4e3,
    ];
    #[allow(clippy::excessive_precision)]
    const P: [f64; 6] = [
        3.053_266_349_612_323_4e-1,
        3.603_448_999_498_044_4e-1,
        1.257_817_261_112_292_5e-1,
        1.608_378_514_874_227_7e-2,
        6.587_491_615_298_378_0e-4,
        1.631_538_713_730_209_8e-2,
    ];
    #[allow(clippy::excessive_precision)]
    const Q: [f64; 5] = [
        2.568_520_192_289_822_4e0,
        1.872_952_849_923_460_5e0,
        5.279_051_029_514_284_1e-1,
        6.051_834_131_244_131_9e-2,
        2.335_204_976_268_691_9e-3,
    ];
    #[allow(clippy::excessive_precision)]
    const SQRPI: f64 = 5.641_895_835_477_562_869_5e-1;

    if x.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    let u = -x * FRAC_1_SQRT_2;
    let y = u.abs();
    if y <= 0.46875 {
        let ysq = if y > 1.11e-16 { y * y } else { 0.0 };
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_val = u * (xnum + A[3]) / (xden + B[3]);
        (INV_SQRT_2PI * (-0.5 * x * x).exp(), 0.5 * (1.0 - erf_val))
    } else if y <= 4.0 {
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        let exp_neg_y2 = (-ysq * ysq).exp() * (-del).exp();
        let res = ((xnum + C[7]) / (xden + D[7])) * exp_neg_y2;
        let erfc_u = if u < 0.0 { 2.0 - res } else { res };
        (INV_SQRT_2PI * exp_neg_y2, 0.5 * erfc_u)
    } else if y >= 27.3 {
        (0.0, if u < 0.0 { 1.0 } else { 0.0 })
    } else {
        let ysq = 1.0 / (y * y);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let res0 = (SQRPI - ysq * (xnum + P[4]) / (xden + Q[4])) / y;
        let y16 = (y * 16.0).trunc() / 16.0;
        let del = (y - y16) * (y + y16);
        let exp_neg_y2 = (-y16 * y16).exp() * (-del).exp();
        let res = res0 * exp_neg_y2;
        let erfc_u = if u < 0.0 { 2.0 - res } else { res };
        (INV_SQRT_2PI * exp_neg_y2, 0.5 * erfc_u)
    }
}

/// Evaluates the positive continued-fraction tail correction
/// $h_k(x) = \cfrac{k}{x + \cfrac{k+1}{x + \cfrac{k+2}{x + \cdots}}}$ for $x > 0$
/// via modified Lentz's algorithm on $g_k(x) = x + \cfrac{k+1}{x + \cdots}$, returning $k / g_k(x)$.
///
/// Starting Lentz at $b_0 = x > 0$ avoids any `TINY` perturbation when $x \gg 1$,
/// preserving full 53-bit IEEE-754 accuracy up to $x \sim 10^{150}$.
///
/// For $k = 1$, $\lambda(-x) = x + h_1(x)$ and $R(x) = 1 / (x + h_1(x))$.
/// For $k = 2$, $1 - \kappa(-x) = h_1(x) (h_2(x) - h_1(x))$, free of cancellation.
pub(crate) fn laplace_tail_cf(x: f64, start_k: usize) -> f64 {
    const EPS: f64 = 1e-15;
    const MAX_ITER: usize = 500;

    if x <= 0.0 || !x.is_finite() {
        return f64::NAN;
    }

    let mut f = x;
    let mut c = x;
    let mut d = 0.0_f64;
    for m in 1..=MAX_ITER {
        let a_m = (start_k + m) as f64;
        d = 1.0 / (x + a_m * d);
        c = x + a_m / c;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() <= EPS {
            break;
        }
    }
    (start_k as f64) / f
}

/// Tail-stable logarithm of standard normal CDF $\ln \Phi(a)$ (no underflow for $a \ll 0$).
pub fn std_normal_log_cdf(a: f64) -> f64 {
    if a.is_nan() {
        return f64::NAN;
    }
    if a.is_infinite() {
        return if a.is_sign_positive() {
            0.0
        } else {
            f64::NEG_INFINITY
        };
    }
    if a >= 5.0 {
        (-std_normal_cdf(-a)).ln_1p()
    } else if a >= -5.0 {
        std_normal_cdf(a).ln()
    } else {
        let x = -a;
        let h1 = laplace_tail_cf(x, 1);
        -0.5 * (2.0 * PI).ln() - 0.5 * x * x - (x + h1).ln()
    }
}

/// Standard normal quantile function $\Phi^{-1}(p)$ for $p \in (0, 1)$, accurate to $< 10^{-15}$.
pub fn std_normal_inv_cdf(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(BankdeaError::InvalidInput(format!(
            "std_normal_inv_cdf requires p in (0, 1), got {p}"
        )));
    }
    // Acklam's (2003) rational approximation followed by two Halley refinement steps.
    #[allow(clippy::excessive_precision)]
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_690e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Halley refinement for full 53-bit IEEE-754 precision (tail-symmetric to avoid near-1 cancellation).
    for _ in 0..2 {
        let err = if p <= 0.5 {
            std_normal_cdf(x) - p
        } else {
            (1.0 - p) - std_normal_cdf(-x)
        };
        let pdf = std_normal_pdf(x);
        if pdf > 0.0 {
            let u = err / pdf;
            x -= u / (1.0 + 0.5 * x * u);
        }
    }
    Ok(x)
}

/// Mills ratio $R(x) = \Phi(-x) / \phi(x)$ for $x > 0$ via Laplace continued fraction.
pub fn mills_ratio(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 5.0 {
        std_normal_cdf(-x) / std_normal_pdf(x)
    } else {
        let h1 = laplace_tail_cf(x, 1);
        1.0 / (x + h1)
    }
}

/// Inverse Mills ratio $\lambda(a) = \phi(a) / \Phi(a)$, tail-stable for all finite `f64`.
pub fn inv_mills_ratio(a: f64) -> f64 {
    if a.is_nan() {
        return f64::NAN;
    }
    if a >= -5.0 {
        std_normal_pdf(a) / std_normal_cdf(a)
    } else {
        let x = -a;
        x + laplace_tail_cf(x, 1)
    }
}

/// Negative derivative of inverse Mills ratio $\kappa(a) = -\lambda'(a) = \lambda(a)(a + \lambda(a)) \in (0, 1)$.
pub fn inv_mills_neg_deriv(a: f64) -> f64 {
    if a.is_nan() {
        return f64::NAN;
    }
    if a >= -5.0 {
        let lam = inv_mills_ratio(a);
        (lam * (a + lam)).clamp(0.0, 1.0)
    } else {
        let x = -a;
        let h1 = laplace_tail_cf(x, 1);
        ((x + h1) * h1).clamp(0.0, 1.0)
    }
}

/// Cancellation-free evaluation of $1 - \kappa(a) = 1 - \lambda(a)(a + \lambda(a)) \in (0, 1)$.
///
/// Prevents loss of positive-definiteness in the truncated normal Hessian for $a \ll -5$.
pub fn one_minus_inv_mills_neg_deriv(a: f64) -> f64 {
    if a.is_nan() {
        return f64::NAN;
    }
    if a >= -5.0 {
        (1.0 - inv_mills_neg_deriv(a)).max(0.0)
    } else {
        let x = -a;
        let h1 = laplace_tail_cf(x, 1);
        let h2 = laplace_tail_cf(x, 2);
        // Exact identity: 1 - (x + h1) h1 = h1 (h2 - h1) > 0.
        (h1 * (h2 - h1)).max(0.0)
    }
}

/// Householder QR factorization ($A = Q R$) for tall full-column-rank matrices ($m \ge n$),
/// avoiding normal-equation condition-number squaring in least-squares regression.
#[derive(Debug, Clone)]
pub struct QrFactorization {
    nrows: usize,
    ncols: usize,
    /// Flat contiguous unit Householder reflector vectors `u_k` (`k = 0..ncols`) of length `nrows - k`.
    reflector_data: Vec<f64>,
    /// Start/end offsets into `reflector_data` (`len == ncols + 1`).
    reflector_offsets: Vec<usize>,
    /// Upper-triangular factor $R \in \mathbb{R}^{n \times n}$ stored row-major.
    r_upper: Vec<f64>,
}

impl QrFactorization {
    /// Computes the full-column-rank Householder QR factorization of `a` ($m \ge n \ge 1$).
    pub fn factorize(a: &DenseMatrix) -> Result<Self> {
        let m = a.nrows();
        let n = a.ncols();
        if m == 0 || n == 0 {
            return Err(BankdeaError::EmptyDataset);
        }
        if m < n {
            return Err(BankdeaError::InsufficientObservations {
                required: n,
                actual: m,
                context: "QrFactorization::factorize nrows >= ncols",
            });
        }
        for &v in a.as_slice() {
            if !v.is_finite() {
                return Err(BankdeaError::NonFiniteValue {
                    context: "QrFactorization::factorize",
                });
            }
        }

        // Convert to column-major workspace for cache-contiguous Householder reflections.
        let mut cols = vec![0.0_f64; m * n];
        let mut orig_col_norms = vec![0.0_f64; n];
        for j in 0..n {
            for i in 0..m {
                cols[j * m + i] = a.data[i * n + j];
            }
            let cn = slice_l2_norm(&cols[j * m..(j + 1) * m]);
            if cn <= f64::MIN_POSITIVE || !cn.is_finite() {
                return Err(BankdeaError::SingularMatrix {
                    context: "QrFactorization::factorize zero column",
                });
            }
            orig_col_norms[j] = cn;
        }

        let total_ref_len = n * m - (n * (n - 1)) / 2;
        let mut reflector_data = vec![0.0_f64; total_ref_len];
        let mut reflector_offsets = Vec::with_capacity(n + 1);
        reflector_offsets.push(0);
        let mut cur_off = 0usize;

        if m > BLOCK_THRESHOLD && n > BLOCK_THRESHOLD {
            // Blocked Compact-WY Householder QR (LAPACK DGEQRF / Schreiber & Van Loan 1989).
            let mut t_mat = [0.0_f64; PANEL_NB * PANEL_NB];
            let mut z_vec = [0.0_f64; PANEL_NB];
            let mut w_mat = vec![0.0_f64; PANEL_NB * n];
            let mut tw_mat = vec![0.0_f64; PANEL_NB * n];

            let mut k0 = 0usize;
            while k0 < n {
                let jb = (n - k0).min(PANEL_NB);
                let k_end = k0 + jb;
                let mut ref_active = [false; PANEL_NB];

                // 1. Panel QR (DGEQR2) on columns k0..k_end.
                for (r, active_flag) in ref_active.iter_mut().enumerate().take(jb) {
                    let k = k0 + r;
                    let len_k = m - k;
                    let next_off = cur_off + len_k;
                    reflector_offsets.push(next_off);

                    let col_k = &cols[k * m + k..(k + 1) * m];
                    let norm_x = slice_l2_norm(col_k);
                    let col_rank_tol = (1e-12 * orig_col_norms[k]).max(f64::MIN_POSITIVE);
                    if norm_x <= col_rank_tol || !norm_x.is_finite() {
                        return Err(BankdeaError::SingularMatrix {
                            context: "QrFactorization::factorize rank deficient",
                        });
                    }
                    let x0 = col_k[0];
                    let alpha = if x0 >= 0.0 { -norm_x } else { norm_x };
                    let u = &mut reflector_data[cur_off..next_off];
                    u.copy_from_slice(col_k);
                    u[0] -= alpha;
                    let norm_u = slice_l2_norm(u);
                    if norm_u <= f64::MIN_POSITIVE {
                        cols[k * m + k] = x0;
                        u.fill(0.0);
                        cur_off = next_off;
                        continue;
                    }
                    *active_flag = true;
                    let inv_norm_u = 1.0 / norm_u;
                    for ui in u.iter_mut() {
                        *ui *= inv_norm_u;
                    }

                    cols[k * m + k] = alpha;
                    cols[k * m + k + 1..(k + 1) * m].fill(0.0);

                    let u_ref = &reflector_data[cur_off..next_off];
                    for j in (k + 1)..k_end {
                        let sub = &mut cols[j * m + k..(j + 1) * m];
                        let dot = dot_fast4(u_ref, sub);
                        axpy_neg_fast4(2.0 * dot, u_ref, sub);
                    }
                    cur_off = next_off;
                }

                // 2. Apply Compact-WY block reflector Q_panel^T = I - V T^T V^T to trailing columns k_end..n.
                if k_end < n {
                    let trail_n = n - k_end;
                    t_mat.fill(0.0);
                    // Build upper-triangular T (jb x jb) where H_0..H_{jb-1} = I - V T V^T.
                    for r in 0..jb {
                        if !ref_active[r] {
                            continue;
                        }
                        t_mat[r * PANEL_NB + r] = 2.0;
                        let u_r = &reflector_data
                            [reflector_offsets[k0 + r]..reflector_offsets[k0 + r + 1]];
                        for p in 0..r {
                            if !ref_active[p] {
                                z_vec[p] = 0.0;
                                continue;
                            }
                            let u_p = &reflector_data
                                [reflector_offsets[k0 + p]..reflector_offsets[k0 + p + 1]];
                            // u_p starts at row (k0 + p), u_r starts at row (k0 + r).
                            z_vec[p] = dot_fast4(&u_p[(r - p)..], u_r);
                        }
                        for i in 0..r {
                            let mut acc = 0.0_f64;
                            for p in i..r {
                                acc += t_mat[i * PANEL_NB + p] * z_vec[p];
                            }
                            t_mat[i * PANEL_NB + r] = -2.0 * acc;
                        }
                    }

                    // Step 2a: W = V^T C (jb x trail_n), stored row-major in w_mat[r * trail_n + c].
                    for r in 0..jb {
                        let w_row = &mut w_mat[r * trail_n..(r + 1) * trail_n];
                        if !ref_active[r] {
                            w_row.fill(0.0);
                            continue;
                        }
                        let k = k0 + r;
                        let u_r = &reflector_data[reflector_offsets[k]..reflector_offsets[k + 1]];
                        let mut c_idx = 0usize;
                        while c_idx + 4 <= trail_n {
                            let j0 = k_end + c_idx;
                            let s0 = &cols[j0 * m + k..(j0 + 1) * m];
                            let s1 = &cols[(j0 + 1) * m + k..(j0 + 2) * m];
                            let s2 = &cols[(j0 + 2) * m + k..(j0 + 3) * m];
                            let s3 = &cols[(j0 + 3) * m + k..(j0 + 4) * m];
                            let mut d0 = 0.0_f64;
                            let mut d1 = 0.0_f64;
                            let mut d2 = 0.0_f64;
                            let mut d3 = 0.0_f64;
                            for idx in 0..u_r.len() {
                                let ur = u_r[idx];
                                d0 += ur * s0[idx];
                                d1 += ur * s1[idx];
                                d2 += ur * s2[idx];
                                d3 += ur * s3[idx];
                            }
                            w_row[c_idx] = d0;
                            w_row[c_idx + 1] = d1;
                            w_row[c_idx + 2] = d2;
                            w_row[c_idx + 3] = d3;
                            c_idx += 4;
                        }
                        while c_idx < trail_n {
                            let j = k_end + c_idx;
                            w_row[c_idx] = dot_fast4(u_r, &cols[j * m + k..(j + 1) * m]);
                            c_idx += 1;
                        }
                    }

                    // Step 2b: TW = T^T W (lower-triangular multiply, jb x trail_n).
                    for r in 0..jb {
                        let tw_row = &mut tw_mat[r * trail_n..(r + 1) * trail_n];
                        tw_row.fill(0.0);
                        for i in 0..=r {
                            let tir = t_mat[i * PANEL_NB + r];
                            if tir != 0.0 {
                                axpy_pos_fast4(tir, &w_mat[i * trail_n..(i + 1) * trail_n], tw_row);
                            }
                        }
                    }

                    // Step 2c: C -= V * TW (4-column register-blocked trailing update).
                    let mut c_idx = 0usize;
                    while c_idx + 4 <= trail_n {
                        let j0 = k_end + c_idx;
                        let (c0_full, rest) = cols[j0 * m..].split_at_mut(m);
                        let (c1_full, rest) = rest.split_at_mut(m);
                        let (c2_full, c3_full) = rest.split_at_mut(m);
                        for r in 0..jb {
                            if !ref_active[r] {
                                continue;
                            }
                            let k = k0 + r;
                            let u_r =
                                &reflector_data[reflector_offsets[k]..reflector_offsets[k + 1]];
                            let tw_row = &tw_mat[r * trail_n..(r + 1) * trail_n];
                            let w0 = tw_row[c_idx];
                            let w1 = tw_row[c_idx + 1];
                            let w2 = tw_row[c_idx + 2];
                            let w3 = tw_row[c_idx + 3];
                            let (uc, ur) = u_r.as_chunks::<4>();
                            let (o0c, o0r) = c0_full[k..m].as_chunks_mut::<4>();
                            let (o1c, o1r) = c1_full[k..m].as_chunks_mut::<4>();
                            let (o2c, o2r) = c2_full[k..m].as_chunks_mut::<4>();
                            let (o3c, o3r) = c3_full[k..m].as_chunks_mut::<4>();
                            for ((((uv, a0), a1), a2), a3) in uc
                                .iter()
                                .zip(o0c.iter_mut())
                                .zip(o1c.iter_mut())
                                .zip(o2c.iter_mut())
                                .zip(o3c.iter_mut())
                            {
                                a0[0] -= w0 * uv[0];
                                a0[1] -= w0 * uv[1];
                                a0[2] -= w0 * uv[2];
                                a0[3] -= w0 * uv[3];

                                a1[0] -= w1 * uv[0];
                                a1[1] -= w1 * uv[1];
                                a1[2] -= w1 * uv[2];
                                a1[3] -= w1 * uv[3];

                                a2[0] -= w2 * uv[0];
                                a2[1] -= w2 * uv[1];
                                a2[2] -= w2 * uv[2];
                                a2[3] -= w2 * uv[3];

                                a3[0] -= w3 * uv[0];
                                a3[1] -= w3 * uv[1];
                                a3[2] -= w3 * uv[2];
                                a3[3] -= w3 * uv[3];
                            }
                            for ((((uv, a0), a1), a2), a3) in ur
                                .iter()
                                .zip(o0r.iter_mut())
                                .zip(o1r.iter_mut())
                                .zip(o2r.iter_mut())
                                .zip(o3r.iter_mut())
                            {
                                *a0 -= w0 * *uv;
                                *a1 -= w1 * *uv;
                                *a2 -= w2 * *uv;
                                *a3 -= w3 * *uv;
                            }
                        }
                        c_idx += 4;
                    }
                    while c_idx < trail_n {
                        let j = k_end + c_idx;
                        for r in 0..jb {
                            if !ref_active[r] {
                                continue;
                            }
                            let k = k0 + r;
                            let w = tw_mat[r * trail_n + c_idx];
                            if w != 0.0 {
                                let u_r =
                                    &reflector_data[reflector_offsets[k]..reflector_offsets[k + 1]];
                                axpy_neg_fast4(w, u_r, &mut cols[j * m + k..(j + 1) * m]);
                            }
                        }
                        c_idx += 1;
                    }
                }
                k0 = k_end;
            }
        } else {
            for k in 0..n {
                let len_k = m - k;
                let next_off = cur_off + len_k;
                reflector_offsets.push(next_off);

                let col_k = &cols[k * m + k..(k + 1) * m];
                let norm_x = slice_l2_norm(col_k);
                let col_rank_tol = (1e-12 * orig_col_norms[k]).max(f64::MIN_POSITIVE);
                if norm_x <= col_rank_tol || !norm_x.is_finite() {
                    return Err(BankdeaError::SingularMatrix {
                        context: "QrFactorization::factorize rank deficient",
                    });
                }
                let x0 = col_k[0];
                let alpha = if x0 >= 0.0 { -norm_x } else { norm_x };
                let u = &mut reflector_data[cur_off..next_off];
                u.copy_from_slice(col_k);
                u[0] -= alpha;
                let norm_u = slice_l2_norm(u);
                if norm_u <= f64::MIN_POSITIVE {
                    // Already zero below diagonal.
                    cols[k * m + k] = x0;
                    u.fill(0.0);
                    cur_off = next_off;
                    continue;
                }
                let inv_norm_u = 1.0 / norm_u;
                for ui in u.iter_mut() {
                    *ui *= inv_norm_u;
                }

                cols[k * m + k] = alpha;
                cols[k * m + k + 1..(k + 1) * m].fill(0.0);

                let u_ref = &reflector_data[cur_off..next_off];
                // Apply H_k = I - 2 u u^T to trailing columns j = (k+1)..n.
                for j in (k + 1)..n {
                    let sub = &mut cols[j * m + k..(j + 1) * m];
                    let dot = dot_kahan(u_ref, sub)?;
                    let two_w = 2.0 * dot;
                    axpy_neg_fast4(two_w, u_ref, sub);
                }
                cur_off = next_off;
            }
        }

        let mut r_upper = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in i..n {
                r_upper[i * n + j] = cols[j * m + i];
            }
        }

        Ok(Self {
            nrows: m,
            ncols: n,
            reflector_data,
            reflector_offsets,
            r_upper,
        })
    }

    /// Returns row count $m$.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns column count $n$.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns the upper-triangular factor $R \in \mathbb{R}^{n \times n}$.
    pub fn r_matrix(&self) -> Result<DenseMatrix> {
        DenseMatrix::from_row_major(self.ncols, self.ncols, self.r_upper.clone())
    }

    /// Computes the thin orthonormal factor $Q \in \mathbb{R}^{m \times n}$ satisfying $Q^\top Q = I_n$ and $Q R = A$.
    pub fn q_matrix(&self) -> Result<DenseMatrix> {
        let m = self.nrows;
        let n = self.ncols;
        let mut q_data = vec![0.0_f64; m * n];
        let mut col = vec![0.0_f64; m];
        for j in 0..n {
            col.fill(0.0);
            col[j] = 1.0;
            for k in (0..=j).rev() {
                let u =
                    &self.reflector_data[self.reflector_offsets[k]..self.reflector_offsets[k + 1]];
                let sub = &mut col[k..m];
                let w = dot_kahan(u, sub)?;
                if w != 0.0 {
                    axpy_neg_fast4(2.0 * w, u, sub);
                }
            }
            for i in 0..m {
                q_data[i * n + j] = col[i];
            }
        }
        DenseMatrix::from_row_major(m, n, q_data)
    }

    /// Solves the upper-triangular system $R x = \text{rhs}$ into caller-provided `out`.
    pub fn solve_r_into(&self, rhs: &[f64], out: &mut [f64]) -> Result<()> {
        let n = self.ncols;
        if rhs.len() != n || out.len() != n {
            return Err(BankdeaError::DimensionMismatch {
                expected: n,
                actual: if rhs.len() != n { rhs.len() } else { out.len() },
                context: "QrFactorization::solve_r_into",
            });
        }
        for i in (0..n).rev() {
            let corr = if i + 1 < n {
                dot_fast4(&self.r_upper[i * n + i + 1..(i + 1) * n], &out[i + 1..n])
            } else {
                0.0
            };
            let diag = self.r_upper[i * n + i];
            let val = (rhs[i] - corr) / diag;
            if !val.is_finite() {
                return Err(BankdeaError::SingularMatrix {
                    context: "QrFactorization::solve_r_into",
                });
            }
            out[i] = val;
        }
        Ok(())
    }

    /// Solves the upper-triangular system $R x = \text{rhs}$.
    pub fn solve_r(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        let mut out = vec![0.0_f64; self.ncols];
        self.solve_r_into(rhs, &mut out)?;
        Ok(out)
    }

    /// Multiplies $\text{out} = R x$ for an $n$-vector `x`.
    pub fn mul_r(&self, x: &[f64]) -> Result<Vec<f64>> {
        let n = self.ncols;
        if x.len() != n {
            return Err(BankdeaError::DimensionMismatch {
                expected: n,
                actual: x.len(),
                context: "QrFactorization::mul_r",
            });
        }
        let mut out = vec![0.0_f64; n];
        for (i, slot) in out.iter_mut().enumerate().take(n) {
            *slot = dot_fast4(&self.r_upper[i * n + i..(i + 1) * n], &x[i..n]);
        }
        Ok(out)
    }

    /// Solves the linear least-squares problem $\min_x \|A x - b\|_2$.
    pub fn solve_least_squares(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        if rhs.len() != self.nrows {
            return Err(BankdeaError::DimensionMismatch {
                expected: self.nrows,
                actual: rhs.len(),
                context: "QrFactorization::solve_least_squares",
            });
        }
        for &v in rhs {
            if !v.is_finite() {
                return Err(BankdeaError::NonFiniteValue {
                    context: "QrFactorization::solve_least_squares rhs",
                });
            }
        }

        let m = self.nrows;
        let n = self.ncols;
        let mut qt_b = rhs.to_vec();
        for k in 0..n {
            let u = &self.reflector_data[self.reflector_offsets[k]..self.reflector_offsets[k + 1]];
            let sub = &mut qt_b[k..m];
            let w = dot_kahan(u, sub)?;
            if w != 0.0 {
                axpy_neg_fast4(2.0 * w, u, sub);
            }
        }

        let mut x = vec![0.0_f64; n];
        for i in (0..n).rev() {
            let corr = if i + 1 < n {
                dot_fast4(&self.r_upper[i * n + i + 1..(i + 1) * n], &x[i + 1..n])
            } else {
                0.0
            };
            let sum = qt_b[i] - corr;
            let diag = self.r_upper[i * n + i];
            let val = sum / diag;
            if !val.is_finite() {
                return Err(BankdeaError::SingularMatrix {
                    context: "QrFactorization::solve_least_squares backsub",
                });
            }
            x[i] = val;
        }
        Ok(x)
    }
}

fn slice_l2_norm(values: &[f64]) -> f64 {
    let mut scale = 0.0_f64;
    let mut ssq = 1.0_f64;
    let mut has_nonzero = false;
    for &v in values {
        let av = v.abs();
        if av > 0.0 {
            if !has_nonzero {
                scale = av;
                ssq = 1.0;
                has_nonzero = true;
            } else if scale < av {
                let ratio = scale / av;
                ssq = 1.0 + ssq * ratio * ratio;
                scale = av;
            } else {
                let ratio = av / scale;
                ssq += ratio * ratio;
            }
        }
    }
    if has_nonzero {
        scale * ssq.sqrt()
    } else {
        0.0
    }
}

/// Eigendecomposition $A = V \operatorname{diag}(\lambda) V^\top$ of a real symmetric matrix,
/// with eigenvalues sorted in descending order ($\lambda_0 \ge \dots \ge \lambda_{n-1}$).
#[derive(Debug, Clone)]
pub struct JacobiEigen {
    /// Eigenvalues sorted descending.
    pub eigenvalues: Vec<f64>,
    /// Orthonormal eigenvector matrix $V$ (column $j$ corresponds to `eigenvalues[j]`).
    pub eigenvectors: DenseMatrix,
    /// Number of cyclic Jacobi sweeps executed.
    pub sweeps: usize,
}

/// Computes all eigenvalues and eigenvectors of a real symmetric matrix via
/// Rutishauser's cancellation-stabilized cyclic Jacobi rotations.
pub fn jacobi_eigen_symmetric(a: &DenseMatrix) -> Result<JacobiEigen> {
    let n = a.nrows();
    if n == 0 {
        return Err(BankdeaError::EmptyDataset);
    }
    if a.ncols() != n {
        return Err(BankdeaError::DimensionMismatch {
            expected: n,
            actual: a.ncols(),
            context: "jacobi_eigen_symmetric square check",
        });
    }

    let mut max_abs = 0.0_f64;
    for &v in a.as_slice() {
        if !v.is_finite() {
            return Err(BankdeaError::NonFiniteValue {
                context: "jacobi_eigen_symmetric",
            });
        }
        if v.abs() > max_abs {
            max_abs = v.abs();
        }
    }

    let sym_tol = 1e-10 * (1.0 + max_abs);
    let mut s = vec![0.0_f64; n * n];
    for i in 0..n {
        s[i * n + i] = a.data[i * n + i];
        for j in (i + 1)..n {
            let aij = a.data[i * n + j];
            let aji = a.data[j * n + i];
            if (aij - aji).abs() > sym_tol {
                return Err(BankdeaError::InvalidInput(format!(
                    "matrix is not symmetric at ({i}, {j}): |{aij} - {aji}| > {sym_tol:.3e}"
                )));
            }
            let avg = 0.5 * (aij + aji);
            s[i * n + j] = avg;
            s[j * n + i] = avg;
        }
    }

    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    if n == 1 {
        return Ok(JacobiEigen {
            eigenvalues: vec![s[0]],
            eigenvectors: DenseMatrix::from_row_major(1, 1, v)?,
            sweeps: 0,
        });
    }

    let conv_tol = 1e-14 * (1.0 + max_abs);
    let max_sweeps = 100usize;
    let mut sweeps = 0usize;
    let mut converged = false;

    for sweep in 1..=max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let av = s[p * n + q].abs();
                if av > max_off {
                    max_off = av;
                }
            }
        }
        if max_off <= conv_tol {
            converged = true;
            break;
        }
        sweeps = sweep;

        for p in 0..n {
            for q in (p + 1)..n {
                let spq = s[p * n + q];
                if spq.abs() <= 1e-15 * (s[p * n + p].abs() + s[q * n + q].abs()).max(1e-300) {
                    s[p * n + q] = 0.0;
                    s[q * n + p] = 0.0;
                    continue;
                }

                let diff = s[q * n + q] - s[p * n + p];
                let t = if diff.abs() <= 1e-30 * spq.abs() {
                    if spq >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    }
                } else {
                    let tau = diff / (2.0 * spq);
                    let root = (1.0 + tau * tau).sqrt();
                    if tau >= 0.0 {
                        1.0 / (tau + root)
                    } else {
                        -1.0 / (-tau + root)
                    }
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let sn = t * c;
                let rho = sn / (1.0 + c);

                s[p * n + p] -= t * spq;
                s[q * n + q] += t * spq;
                s[p * n + q] = 0.0;
                s[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let srp = s[r * n + p];
                        let srq = s[r * n + q];
                        let new_rp = srp - sn * (srq + rho * srp);
                        let new_rq = srq + sn * (srp - rho * srq);
                        s[r * n + p] = new_rp;
                        s[p * n + r] = new_rp;
                        s[r * n + q] = new_rq;
                        s[q * n + r] = new_rq;
                    }
                }

                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = vrp - sn * (vrq + rho * vrp);
                    v[r * n + q] = vrq + sn * (vrp - rho * vrq);
                }
            }
        }
    }

    if !converged {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let av = s[p * n + q].abs();
                if av > max_off {
                    max_off = av;
                }
            }
        }
        if max_off > conv_tol * 1e2 {
            return Err(BankdeaError::ConvergenceFailure {
                iterations: max_sweeps,
                residual: max_off,
                context: "jacobi_eigen_symmetric",
            });
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a_idx, &b_idx| s[b_idx * n + b_idx].total_cmp(&s[a_idx * n + a_idx]));

    let eigenvalues: Vec<f64> = order.iter().map(|&idx| s[idx * n + idx]).collect();
    let mut eig_vecs = vec![0.0_f64; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        for r in 0..n {
            eig_vecs[r * n + new_col] = v[r * n + old_col];
        }
    }

    Ok(JacobiEigen {
        eigenvalues,
        eigenvectors: DenseMatrix::from_row_major(n, n, eig_vecs)?,
        sweeps,
    })
}

/// Natural logarithm of the Gamma function $\ln \Gamma(z)$ for $z > 0$, accurate to $< 10^{-15}$
/// via Lanczos ($g = 7, n = 9$) rational series and Euler reflection.
pub fn ln_gamma(z: f64) -> Result<f64> {
    if !z.is_finite() || z <= 0.0 {
        return Err(BankdeaError::InvalidInput(format!(
            "ln_gamma requires finite z > 0, got {z}"
        )));
    }
    #[allow(clippy::excessive_precision)]
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_571_6e-6,
        1.505_632_735_149_311_6e-7,
    ];

    if z < 0.5 {
        let sin_pi_z = (PI * z).sin();
        if sin_pi_z <= 0.0 {
            return Err(BankdeaError::NumericalFailure(format!(
                "ln_gamma reflection encountered non-positive sin(pi*z) at z={z}"
            )));
        }
        return Ok(PI.ln() - sin_pi_z.ln() - ln_gamma(1.0 - z)?);
    }

    let zm1 = z - 1.0;
    let mut acc = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        acc += c / (zm1 + (i as f64));
    }
    let t = zm1 + 7.5;
    Ok(0.5 * (2.0 * PI).ln() + (zm1 + 0.5) * t.ln() - t + acc.ln())
}

/// Natural logarithm of the Beta function $\ln B(a, b) = \ln \Gamma(a) + \ln \Gamma(b) - \ln \Gamma(a + b)$.
pub fn ln_beta(a: f64, b: f64) -> Result<f64> {
    if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
        return Err(BankdeaError::InvalidInput(format!(
            "ln_beta requires finite a > 0, b > 0, got a={a}, b={b}"
        )));
    }
    Ok(ln_gamma(a)? + ln_gamma(b)? - ln_gamma(a + b)?)
}

/// Exact Stirling remainder $\Delta(z) = \ln\Gamma(z) - [(z - \frac{1}{2})\ln z - z + \frac{1}{2}\ln(2\pi)]$
/// for $z \ge 10$, accurate to full 53-bit IEEE-754 precision ($< 10^{-15}$).
fn stirling_delta(z: f64) -> f64 {
    let iz = 1.0 / z;
    let iz2 = iz * iz;
    iz * (1.0 / 12.0
        + iz2
            * (-1.0 / 360.0
                + iz2
                    * (1.0 / 1260.0
                        + iz2
                            * (-1.0 / 1680.0
                                + iz2
                                    * (1.0 / 1188.0
                                        + iz2 * (-691.0 / 360_360.0 + iz2 * (1.0 / 156.0)))))))
}

/// Cancellation-free evaluation of $\ln(e^{-x} x^a / \Gamma(a))$ for $a > 0, x > 0$.
fn gamma_log_prefactor(a: f64, x: f64, lg_a: f64) -> f64 {
    if a >= 10.0 {
        let u = (x - a) / a;
        let core = if u.abs() < 0.5 {
            // a * (ln(1 + u) - u) avoids catastrophic cancellation when x ~ a.
            let mut sum = 0.0_f64;
            let mut pow = -u * u;
            for k in 2..=32 {
                let term = pow / (k as f64);
                sum += term;
                if term.abs() <= 1e-16 * sum.abs() {
                    break;
                }
                pow *= -u;
            }
            a * sum
        } else {
            a - x + a * (x / a).ln()
        };
        core + 0.5 * a.ln() - 0.5 * (2.0 * PI).ln() - stirling_delta(a)
    } else {
        -x + a * x.ln() - lg_a
    }
}

fn gamma_inc_series(a: f64, x: f64, lg_a: f64) -> f64 {
    let mut ap = a;
    let mut term = 1.0 / a;
    let mut sum = term;
    for _ in 0..5_000 {
        ap += 1.0;
        term *= x / ap;
        sum += term;
        if term.abs() <= sum.abs() * 1e-15 {
            break;
        }
    }
    let log_pref = gamma_log_prefactor(a, x, lg_a);
    if log_pref < -745.0 {
        0.0
    } else {
        (log_pref.exp() * sum).clamp(0.0, 1.0)
    }
}

fn gamma_inc_cf_upper(a: f64, x: f64, lg_a: f64) -> f64 {
    const TINY: f64 = 1e-30;
    const EPS: f64 = 1e-15;

    let mut b = x + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = if b.abs() < TINY { 1.0 / TINY } else { 1.0 / b };
    let mut h = d;

    for i in 1..=5_000 {
        let i_f = i as f64;
        let an = -i_f * (i_f - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + an / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= EPS {
            break;
        }
    }

    let log_pref = gamma_log_prefactor(a, x, lg_a);
    if log_pref < -745.0 {
        0.0
    } else {
        (log_pref.exp() * h).clamp(0.0, 1.0)
    }
}

/// Regularized lower incomplete gamma function $P(a, x) = \frac{1}{\Gamma(a)} \int_0^x t^{a-1} e^{-t}\,dt$.
pub fn regularized_lower_gamma(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || !x.is_finite() || a <= 0.0 || x < 0.0 {
        return Err(BankdeaError::InvalidInput(format!(
            "regularized_lower_gamma requires a > 0, x >= 0, got a={a}, x={x}"
        )));
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    let lg_a = ln_gamma(a)?;
    if x < a + 1.0 {
        Ok(gamma_inc_series(a, x, lg_a))
    } else {
        Ok((1.0 - gamma_inc_cf_upper(a, x, lg_a)).clamp(0.0, 1.0))
    }
}

/// Regularized upper incomplete gamma function $Q(a, x) = 1 - P(a, x)$ (tail-accurate without `1 - P` cancellation).
pub fn regularized_upper_gamma(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || !x.is_finite() || a <= 0.0 || x < 0.0 {
        return Err(BankdeaError::InvalidInput(format!(
            "regularized_upper_gamma requires a > 0, x >= 0, got a={a}, x={x}"
        )));
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    let lg_a = ln_gamma(a)?;
    if x < a + 1.0 {
        Ok((1.0 - gamma_inc_series(a, x, lg_a)).clamp(0.0, 1.0))
    } else {
        Ok(gamma_inc_cf_upper(a, x, lg_a))
    }
}

fn betacf(x: f64, a: f64, b: f64) -> f64 {
    const TINY: f64 = 1e-30;
    const EPS: f64 = 1e-15;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=5_000 {
        let m_f = m as f64;
        let m2 = 2.0 * m_f;
        let aa_even = m_f * (b - m_f) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa_odd = -(a + m_f) * (qab + m_f) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function $I_x(a, b)$ for $x \in [0, 1], a > 0, b > 0$,
/// accurate to $< 10^{-13}$ via DLMF 8.17.22 continued fraction and symmetry reflection.
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> Result<f64> {
    if !x.is_finite()
        || !a.is_finite()
        || !b.is_finite()
        || !(0.0..=1.0).contains(&x)
        || a <= 0.0
        || b <= 0.0
    {
        return Err(BankdeaError::InvalidInput(format!(
            "regularized_incomplete_beta requires x in [0, 1], a > 0, b > 0, got x={x}, a={a}, b={b}"
        )));
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }
    let log_bt = if a >= 10.0 && b >= 10.0 {
        // DiDonato & Morris (1992) Stirling decomposition eliminates large-(a, b) cancellation
        // in a*ln(x) + b*ln(1-x) - ln B(a, b) for large-df F-tests (e.g., N >= 1,000 Banker RTS).
        let ab = a + b;
        let p = a / ab;
        let q = b / ab;
        let t1 = if (x - p).abs() < 0.5 * p {
            a * ((x - p) / p).ln_1p()
        } else {
            a * (x / p).ln()
        };
        let t2 = if (p - x).abs() < 0.5 * q {
            b * ((p - x) / q).ln_1p()
        } else {
            b * ((1.0 - x) / q).ln()
        };
        t1 + t2 + 0.5 * ((a * b) / ab).ln() - 0.5 * (2.0 * PI).ln() + stirling_delta(ab)
            - stirling_delta(a)
            - stirling_delta(b)
    } else {
        let lbeta = ln_beta(a, b)?;
        a * x.ln() + b * (-x).ln_1p() - lbeta
    };
    let bt = if log_bt < -745.0 { 0.0 } else { log_bt.exp() };

    if x < (a + 1.0) / (a + b + 2.0) {
        Ok((bt * betacf(x, a, b) / a).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * betacf(1.0 - x, b, a) / b).clamp(0.0, 1.0))
    }
}

/// Chi-squared cumulative distribution function $F_{\chi^2}(x; \nu)$ for $\nu > 0$.
pub fn chi2_cdf(x: f64, df: f64) -> Result<f64> {
    if !x.is_finite() || !df.is_finite() || df <= 0.0 {
        return Err(BankdeaError::InvalidInput(format!(
            "chi2_cdf requires finite x and df > 0, got x={x}, df={df}"
        )));
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    regularized_lower_gamma(0.5 * df, 0.5 * x)
}

/// Chi-squared upper-tail survival function ($p$-value) $1 - F_{\chi^2}(x; \nu)$ without `1 - CDF` cancellation.
pub fn chi2_sf(x: f64, df: f64) -> Result<f64> {
    if !x.is_finite() || !df.is_finite() || df <= 0.0 {
        return Err(BankdeaError::InvalidInput(format!(
            "chi2_sf requires finite x and df > 0, got x={x}, df={df}"
        )));
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    regularized_upper_gamma(0.5 * df, 0.5 * x)
}

/// Chi-squared quantile function $F_{\chi^2}^{-1}(p; \nu)$ for $p \in (0, 1), \nu > 0$,
/// accurate to $< 10^{-12}$ via Wilson–Hilferty initialization and bracketed Newton–Halley refinement.
pub fn chi2_inv_cdf(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || !df.is_finite() || p <= 0.0 || p >= 1.0 || df <= 0.0 {
        return Err(BankdeaError::InvalidInput(format!(
            "chi2_inv_cdf requires p in (0, 1) and df > 0, got p={p}, df={df}"
        )));
    }
    let z = std_normal_inv_cdf(p)?;
    let a = 0.5 * df;
    let lg_a = ln_gamma(a)?;

    // Wilson-Hilferty cube-root approximation for df >= 1, overflow-free log-space fallback otherwise.
    let mut x = if df > 0.5 {
        let w = 1.0 - 2.0 / (9.0 * df) + z * (2.0 / (9.0 * df)).sqrt();
        if w > 0.05 {
            df * w * w * w
        } else {
            let log_x = (lg_a + (p * a).ln()) / a + (2.0_f64).ln();
            log_x.clamp(-700.0, 20.0).exp()
        }
    } else {
        let log_x = (lg_a + (p * a).ln()) / a + (2.0_f64).ln();
        log_x.clamp(-700.0, 20.0).exp()
    };
    if !x.is_finite() || x <= 0.0 {
        x = df.max(1e-6);
    }

    let mut lo = 0.0_f64;
    let mut hi = (df + 40.0 * (2.0 * df).sqrt().max(1.0)).max(x * 4.0);
    while hi < 1e100 && chi2_cdf(hi, df)? < p {
        lo = hi;
        hi *= 2.0;
    }

    let p_tol = (1e-13 * p.min(1.0 - p)).max(f64::MIN_POSITIVE);
    for _ in 0..80 {
        let cdf = chi2_cdf(x, df)?;
        let err = cdf - p;
        if err.abs() <= p_tol {
            break;
        }
        if err < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let log_pdf = (a - 1.0) * (0.5 * x).ln() - 0.5 * x - (2.0_f64).ln() - lg_a;
        let pdf = if log_pdf > -740.0 { log_pdf.exp() } else { 0.0 };
        if pdf > 0.0 {
            let step = err / pdf;
            let cand = x - step;
            if cand > lo && cand < hi {
                let rel = (cand - x).abs();
                x = cand;
                if rel <= 1e-13 * (1.0 + x) {
                    break;
                }
                continue;
            }
        }
        let mid = 0.5 * (lo + hi);
        if (hi - lo) <= 1e-13 * (1.0 + mid) {
            x = mid;
            break;
        }
        x = mid;
    }
    Ok(x)
}

/// Student-$t$ cumulative distribution function $F_t(t; \nu)$ for $\nu > 0$.
pub fn student_t_cdf(t: f64, df: f64) -> Result<f64> {
    if !t.is_finite() || !df.is_finite() || df <= 0.0 {
        return Err(BankdeaError::InvalidInput(format!(
            "student_t_cdf requires finite t and df > 0, got t={t}, df={df}"
        )));
    }
    if t == 0.0 {
        return Ok(0.5);
    }
    let u = df / (df + t * t);
    let ib = regularized_incomplete_beta(u, 0.5 * df, 0.5)?;
    if t > 0.0 {
        Ok(1.0 - 0.5 * ib)
    } else {
        Ok(0.5 * ib)
    }
}

/// Cancellation-free two-sided Student-$t$ $p$-value $\Pr(|T_\nu| \ge |t|)$.
pub fn student_t_two_sided_pvalue(t: f64, df: f64) -> Result<f64> {
    if !t.is_finite() || !df.is_finite() || df <= 0.0 {
        return Err(BankdeaError::InvalidInput(format!(
            "student_t_two_sided_pvalue requires finite t and df > 0, got t={t}, df={df}"
        )));
    }
    let u = df / (df + t * t);
    regularized_incomplete_beta(u, 0.5 * df, 0.5)
}

/// Student-$t$ quantile function $F_t^{-1}(p; \nu)$ for $p \in (0, 1), \nu > 0$.
pub fn student_t_inv_cdf(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || !df.is_finite() || p <= 0.0 || p >= 1.0 || df <= 0.0 {
        return Err(BankdeaError::InvalidInput(format!(
            "student_t_inv_cdf requires p in (0, 1) and df > 0, got p={p}, df={df}"
        )));
    }
    if (p - 0.5).abs() <= 1e-16 {
        return Ok(0.0);
    }
    let sign = if p > 0.5 { 1.0 } else { -1.0 };
    let two_tail = 2.0 * p.min(1.0 - p);

    // Solve I_u(df/2, 1/2) = two_tail on t > 0 using normal Cornish-Fisher seed + bracketed Newton.
    // Evaluate normal quantile on the lower tail (0.5 * two_tail) to avoid 1 - p precision loss.
    let z = std_normal_inv_cdf(0.5 * two_tail)?.abs();
    let mut t = z + (z * z * z + z) / (4.0 * df);
    if !t.is_finite() || t <= 0.0 {
        t = 1.0;
    }

    let lbeta = ln_beta(0.5 * df, 0.5)?;
    let mut lo = 0.0_f64;
    let mut hi = (t * 4.0).max(10.0);
    while hi < 1e100 && student_t_two_sided_pvalue(hi, df)? > two_tail {
        lo = hi;
        hi *= 2.0;
    }

    let p_tol = (1e-13 * two_tail).max(f64::MIN_POSITIVE);
    for _ in 0..80 {
        let pv = student_t_two_sided_pvalue(t, df)?;
        let err = pv - two_tail; // decreasing in t
        if err.abs() <= p_tol {
            break;
        }
        if err > 0.0 {
            lo = t;
        } else {
            hi = t;
        }
        // d/dt (2 * (1 - F_t(t))) = -2 * pdf_t(t)
        let log_pdf = -0.5 * df.ln() - lbeta - 0.5 * (df + 1.0) * (t * t / df).ln_1p();
        let deriv = -2.0 * log_pdf.exp();
        if deriv < 0.0 && deriv.is_finite() {
            let cand = t - err / deriv;
            if cand > lo && cand < hi {
                let diff = (cand - t).abs();
                t = cand;
                if diff <= 1e-13 * (1.0 + t) {
                    break;
                }
                continue;
            }
        }
        let mid = 0.5 * (lo + hi);
        if (hi - lo) <= 1e-13 * (1.0 + mid) {
            t = mid;
            break;
        }
        t = mid;
    }

    Ok(sign * t)
}

/// Fisher–Snedecor $F$ cumulative distribution function $F(f; d_1, d_2)$ for $d_1, d_2 > 0$.
pub fn f_dist_cdf(f: f64, d1: f64, d2: f64) -> Result<f64> {
    if !f.is_finite() || !d1.is_finite() || !d2.is_finite() || d1 <= 0.0 || d2 <= 0.0 {
        return Err(BankdeaError::InvalidInput(format!(
            "f_dist_cdf requires finite f and d1, d2 > 0, got f={f}, d1={d1}, d2={d2}"
        )));
    }
    if f <= 0.0 {
        return Ok(0.0);
    }
    let u = (d1 * f) / (d1 * f + d2);
    regularized_incomplete_beta(u, 0.5 * d1, 0.5 * d2)
}

/// Fisher–Snedecor $F$ upper-tail survival function ($p$-value) $1 - F(f; d_1, d_2)$ without `1 - CDF` cancellation.
pub fn f_dist_sf(f: f64, d1: f64, d2: f64) -> Result<f64> {
    if !f.is_finite() || !d1.is_finite() || !d2.is_finite() || d1 <= 0.0 || d2 <= 0.0 {
        return Err(BankdeaError::InvalidInput(format!(
            "f_dist_sf requires finite f and d1, d2 > 0, got f={f}, d1={d1}, d2={d2}"
        )));
    }
    if f <= 0.0 {
        return Ok(1.0);
    }
    let v = d2 / (d1 * f + d2);
    regularized_incomplete_beta(v, 0.5 * d2, 0.5 * d1)
}

/// Fisher–Snedecor $F$ quantile function $F^{-1}(p; d_1, d_2)$ for $p \in (0, 1), d_1, d_2 > 0$.
pub fn f_dist_inv_cdf(p: f64, d1: f64, d2: f64) -> Result<f64> {
    if !p.is_finite()
        || !d1.is_finite()
        || !d2.is_finite()
        || p <= 0.0
        || p >= 1.0
        || d1 <= 0.0
        || d2 <= 0.0
    {
        return Err(BankdeaError::InvalidInput(format!(
            "f_dist_inv_cdf requires p in (0, 1) and d1, d2 > 0, got p={p}, d1={d1}, d2={d2}"
        )));
    }
    // Solve in u = d1*f / (d1*f + d2) in (0, 1): I_u(d1/2, d2/2) = p.
    let a = 0.5 * d1;
    let b = 0.5 * d2;
    let lbeta = ln_beta(a, b)?;
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut u = a / (a + b);

    let p_tol = (1e-13 * p.min(1.0 - p)).max(f64::MIN_POSITIVE);
    for _ in 0..80 {
        let cdf = regularized_incomplete_beta(u, a, b)?;
        let err = cdf - p;
        if err.abs() <= p_tol {
            break;
        }
        if err < 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        let log_pdf = (a - 1.0) * u.ln() + (b - 1.0) * (-u).ln_1p() - lbeta;
        let pdf = if log_pdf > -740.0 { log_pdf.exp() } else { 0.0 };
        if pdf > 0.0 && pdf.is_finite() {
            let cand = u - err / pdf;
            if cand > lo && cand < hi {
                let diff = (cand - u).abs();
                u = cand;
                if diff <= 1e-14 {
                    break;
                }
                continue;
            }
        }
        let mid = 0.5 * (lo + hi);
        if (hi - lo) <= 1e-14 {
            u = mid;
            break;
        }
        u = mid;
    }

    let u_clamped = u.clamp(f64::MIN_POSITIVE, 1.0 - 1e-16);
    Ok((d2 * u_clamped) / (d1 * (1.0 - u_clamped)))
}
