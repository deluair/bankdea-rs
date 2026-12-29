//! Deterministic zero-dependency pseudorandom number generators (`SplitMix64`,
//! `Xoshiro256**`, and `Xoshiro256++`) and exact Box–Muller / Marsaglia polar Normal,
//! Gamma, Beta, Dirichlet, Student-t, Chi-squared, Fisher-F, and left-truncated normal
//! samplers (Robert 1995; Marsaglia & Tsang 2000).

use crate::error::{BankdeaError, Result};

/// 64-bit SplitMix64 generator used to initialize independent per-replication RNG streams.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new [`SplitMix64`] generator from `seed`.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next 64-bit pseudorandom word.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Xoshiro256++ pseudorandom number generator with deterministic thread-independent
/// replication seeding.
#[derive(Debug, Clone)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256PlusPlus {
    /// Seeds a [`Xoshiro256PlusPlus`] instance via [`SplitMix64`].
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        Self {
            s: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()],
            spare_normal: None,
        }
    }

    /// Derives a deterministic, thread-count-invariant RNG stream for a specific
    /// `(master_seed, stream_id, replication)` triple.
    pub fn for_replication(master_seed: u64, stream_id: u64, replication: usize) -> Self {
        let mixed = master_seed
            ^ stream_id.wrapping_mul(0xD1B5_4A32_D192_ED03)
            ^ (replication as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Self::from_seed(mixed)
    }

    /// Generates the next uniform 64-bit integer.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Generates a uniform `f64` in $[0, 1)$ with 53 bits of significand precision.
    pub fn next_f64_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Generates a uniform `f64` strictly in $(0, 1)$.
    pub fn next_f64_open01(&mut self) -> f64 {
        (((self.next_u64() >> 11) as f64) + 0.5) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Generates a uniform integer in `0..bound` using rejection sampling (no modulo bias).
    pub fn next_usize_below(&mut self, bound: usize) -> Result<usize> {
        if bound == 0 {
            return Err(BankdeaError::InvalidInput(
                "upper bound for uniform index sampling must be positive".to_string(),
            ));
        }
        let b = bound as u64;
        let threshold = b.wrapping_neg() % b;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return Ok((r % b) as usize);
            }
        }
    }

    /// Draws an i.i.d. standard normal $\mathcal{N}(0, 1)$ variate via Marsaglia polar method.
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        loop {
            let u = 2.0 * self.next_f64_unit() - 1.0;
            let v = 2.0 * self.next_f64_unit() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let mul = (-2.0 * s.ln() / s).sqrt();
                self.spare_normal = Some(v * mul);
                return u * mul;
            }
        }
    }

    /// Draws $Z \sim \mathcal{N}(0, 1)$ left-truncated at `lower_bound` ($Z \ge t$)
    /// using standard normal rejection for $t \le 0$ and Robert (1995) optimal
    /// exponential translate accept-reject for $t > 0$.
    pub fn next_left_truncated_std_normal(&mut self, lower_bound: f64) -> Result<f64> {
        if !lower_bound.is_finite() {
            return Err(BankdeaError::NonFiniteValue {
                context: "next_left_truncated_std_normal lower_bound",
            });
        }
        if lower_bound <= 0.0 {
            loop {
                let z = self.next_standard_normal();
                if z >= lower_bound {
                    return Ok(z);
                }
            }
        } else {
            // Robert (1995), Statistics & Computing 5:121-125:
            // optimal exponential translate rate alpha* = (t + sqrt(t^2 + 4)) / 2 (hypot avoids t^2 overflow).
            let alpha = 0.5 * (lower_bound + lower_bound.hypot(2.0));
            loop {
                let u1 = self.next_f64_open01();
                let z = lower_bound - (1.0 - u1).ln() / alpha;
                let u2 = self.next_f64_open01();
                let diff = z - alpha;
                let rho = (-0.5 * diff * diff).exp();
                if u2 <= rho {
                    return Ok(z);
                }
            }
        }
    }

    /// Draws $X \sim \mathcal{N}(\mu, \sigma^2)$ left-truncated at `lower_bound` ($X \ge c$).
    pub fn next_left_truncated_normal(
        &mut self,
        mean: f64,
        std_dev: f64,
        lower_bound: f64,
    ) -> Result<f64> {
        if !mean.is_finite() || !std_dev.is_finite() || !lower_bound.is_finite() {
            return Err(BankdeaError::NonFiniteValue {
                context: "next_left_truncated_normal",
            });
        }
        if std_dev <= 0.0 {
            return Err(BankdeaError::InvalidInput(format!(
                "standard deviation must be strictly positive, got {std_dev}"
            )));
        }
        let t = (lower_bound - mean) / std_dev;
        let z = self.next_left_truncated_std_normal(t)?;
        Ok((mean + std_dev * z).max(lower_bound))
    }

    /// Draws a Gamma variate $\operatorname{Gamma}(\text{shape}, \text{scale})$ via
    /// Marsaglia & Tsang (2000) transformation-rejection.
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || !scale.is_finite() || shape <= 0.0 || scale <= 0.0 {
            return Err(BankdeaError::InvalidInput(format!(
                "gamma parameters must be finite and positive, got shape={shape}, scale={scale}"
            )));
        }
        if shape < 1.0 {
            let g = self.next_gamma(shape + 1.0, scale)?;
            let u = self.next_f64_open01();
            return Ok(g * u.powf(1.0 / shape));
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_standard_normal();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_f64_open01();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(d * v * scale);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(d * v * scale);
            }
        }
    }

    /// Draws a Beta variate $\operatorname{Beta}(\alpha, \beta)$.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let g1 = self.next_gamma(alpha, 1.0)?;
        let g2 = self.next_gamma(beta, 1.0)?;
        let sum = g1 + g2;
        if sum <= 0.0 || !sum.is_finite() {
            return Err(BankdeaError::NumericalFailure(
                "beta sampler encountered zero denominator".to_string(),
            ));
        }
        Ok(g1 / sum)
    }

    /// Draws a Student-$t$ variate with `df > 0` degrees of freedom.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(BankdeaError::InvalidInput(format!(
                "Student-t degrees of freedom must be finite and positive, got {df}"
            )));
        }
        let z = self.next_standard_normal();
        let chi2 = self.next_gamma(0.5 * df, 2.0)?;
        Ok(z / (chi2 / df).sqrt())
    }

    /// Draws a Dirichlet vector $\operatorname{Dirichlet}(\alpha_1, \dots, \alpha_K)$.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(BankdeaError::EmptyDataset);
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut total = 0.0_f64;
        for &a in alphas {
            let g = self.next_gamma(a, 1.0)?;
            total += g;
            draws.push(g);
        }
        if total <= 0.0 || !total.is_finite() {
            return Err(BankdeaError::NumericalFailure(
                "dirichlet sampler encountered zero total".to_string(),
            ));
        }
        for v in &mut draws {
            *v /= total;
        }
        Ok(draws)
    }
}

/// Xoshiro256** (`Xoshiro256StarStar`) all-purpose deterministic 64-bit PRNG
/// (Blackman & Vigna 2021) with Box–Muller normal, Marsaglia–Tsang Gamma/Beta/Dirichlet/Student-t,
/// and Robert (1995) exact left-truncated normal samplers.
#[derive(Debug, Clone)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256StarStar {
    /// Seeds a [`Xoshiro256StarStar`] instance via [`SplitMix64`].
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        Self {
            s: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()],
            spare_normal: None,
        }
    }

    /// Derives a deterministic, thread-count-invariant RNG stream for a specific
    /// `(master_seed, stream_id, replication)` triple.
    pub fn for_replication(master_seed: u64, stream_id: u64, replication: usize) -> Self {
        let mixed = master_seed
            ^ stream_id.wrapping_mul(0xD1B5_4A32_D192_ED03)
            ^ (replication as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Self::from_seed(mixed)
    }

    /// Generates the next uniform 64-bit integer via `rotl(s[1] * 5, 7) * 9`.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);

        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Generates a uniform `f64` in $[0, 1)$ with 53 bits of significand precision.
    pub fn next_f64_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Generates a uniform `f64` strictly in $(0, 1)$.
    pub fn next_f64_open01(&mut self) -> f64 {
        (((self.next_u64() >> 11) as f64) + 0.5) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Generates a uniform integer in `0..bound` using rejection sampling (zero modulo bias).
    pub fn next_usize_below(&mut self, bound: usize) -> Result<usize> {
        if bound == 0 {
            return Err(BankdeaError::InvalidInput(
                "upper bound for uniform index sampling must be positive".to_string(),
            ));
        }
        let b = bound as u64;
        let threshold = b.wrapping_neg() % b;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return Ok((r % b) as usize);
            }
        }
    }

    /// Draws an i.i.d. standard normal $\mathcal{N}(0, 1)$ variate via exact Box–Muller transform.
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_unit();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Draws $Z \sim \mathcal{N}(0, 1)$ left-truncated at `lower_bound` ($Z \ge t$) via Robert (1995).
    pub fn next_left_truncated_std_normal(&mut self, lower_bound: f64) -> Result<f64> {
        if !lower_bound.is_finite() {
            return Err(BankdeaError::NonFiniteValue {
                context: "Xoshiro256StarStar::next_left_truncated_std_normal",
            });
        }
        if lower_bound <= 0.0 {
            loop {
                let z = self.next_standard_normal();
                if z >= lower_bound {
                    return Ok(z);
                }
            }
        } else {
            let alpha = 0.5 * (lower_bound + lower_bound.hypot(2.0));
            loop {
                let u1 = self.next_f64_open01();
                let z = lower_bound - (1.0 - u1).ln() / alpha;
                let u2 = self.next_f64_open01();
                let diff = z - alpha;
                if u2 <= (-0.5 * diff * diff).exp() {
                    return Ok(z);
                }
            }
        }
    }

    /// Draws $X \sim \mathcal{N}(\mu, \sigma^2)$ left-truncated at `lower_bound` ($X \ge c$).
    pub fn next_left_truncated_normal(
        &mut self,
        mean: f64,
        std_dev: f64,
        lower_bound: f64,
    ) -> Result<f64> {
        if !mean.is_finite() || !std_dev.is_finite() || !lower_bound.is_finite() {
            return Err(BankdeaError::NonFiniteValue {
                context: "Xoshiro256StarStar::next_left_truncated_normal",
            });
        }
        if std_dev <= 0.0 {
            return Err(BankdeaError::InvalidInput(format!(
                "standard deviation must be strictly positive, got {std_dev}"
            )));
        }
        let t = (lower_bound - mean) / std_dev;
        let z = self.next_left_truncated_std_normal(t)?;
        Ok((mean + std_dev * z).max(lower_bound))
    }

    /// Draws a Gamma variate $\operatorname{Gamma}(\text{shape}, \text{scale})$ via Marsaglia & Tsang (2000).
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || !scale.is_finite() || shape <= 0.0 || scale <= 0.0 {
            return Err(BankdeaError::InvalidInput(format!(
                "gamma parameters must be finite and positive, got shape={shape}, scale={scale}"
            )));
        }
        if shape < 1.0 {
            let g = self.next_gamma(shape + 1.0, scale)?;
            let u = self.next_f64_open01();
            return Ok(g * u.powf(1.0 / shape));
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_standard_normal();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_f64_open01();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(d * v * scale);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(d * v * scale);
            }
        }
    }

    /// Draws a Beta variate $\operatorname{Beta}(\alpha, \beta)$.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let g1 = self.next_gamma(alpha, 1.0)?;
        let g2 = self.next_gamma(beta, 1.0)?;
        let sum = g1 + g2;
        if sum <= 0.0 || !sum.is_finite() {
            return Err(BankdeaError::NumericalFailure(
                "beta sampler encountered zero denominator".to_string(),
            ));
        }
        Ok(g1 / sum)
    }

    /// Draws a Student-$t$ variate with `df > 0` degrees of freedom.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(BankdeaError::InvalidInput(format!(
                "Student-t degrees of freedom must be finite and positive, got {df}"
            )));
        }
        let z = self.next_standard_normal();
        let chi2 = self.next_gamma(0.5 * df, 2.0)?;
        Ok(z / (chi2 / df).sqrt())
    }

    /// Draws a Chi-squared variate $\chi^2_\nu$ with `df > 0` degrees of freedom.
    pub fn next_chi_squared(&mut self, df: f64) -> Result<f64> {
        self.next_gamma(0.5 * df, 2.0)
    }

    /// Draws a Dirichlet vector $\operatorname{Dirichlet}(\alpha_1, \dots, \alpha_K)$.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(BankdeaError::EmptyDataset);
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut total = 0.0_f64;
        for &a in alphas {
            let g = self.next_gamma(a, 1.0)?;
            total += g;
            draws.push(g);
        }
        if total <= 0.0 || !total.is_finite() {
            return Err(BankdeaError::NumericalFailure(
                "dirichlet sampler encountered zero total".to_string(),
            ));
        }
        for v in &mut draws {
            *v /= total;
        }
        Ok(draws)
    }

    /// Performs an in-place Fisher–Yates uniform permutation of `slice`.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) -> Result<()> {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize_below(i + 1)?;
            slice.swap(i, j);
        }
        Ok(())
    }
}
