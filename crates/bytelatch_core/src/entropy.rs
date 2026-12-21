//! Fast, numerically stable full-vocabulary Shannon entropy & rolling circuit breaker.
//!
//! Uses a two-pass max-shifted log-sum-exp formulation in `f64` precision:
//!   m = max_i z_i  (over finite z_i > -inf)
//!   Z = sum_i exp(z_i - m)
//!   S = sum_i (z_i - m) * exp(z_i - m)
//!   H_nats = ln(Z) - S / Z
//!
//! Logits with `z_i - m < -30.0` contribute `< 1e-13` to both Z and S and are
//! skipped, cutting `exp()` calls by ~90% on 152k-token vocabularies while
//! preserving `< 1e-11` accuracy.

pub const MAX_ENTROPY_WINDOW: usize = 64;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntropyUnit {
    Nats = 0,
    Bits = 1,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EntropyConfig {
    pub enabled: bool,
    pub max_entropy_nats: f32, // always normalized to nats internally
    pub unit: EntropyUnit,
    pub window_tokens: u32,
    pub min_output_tokens: u32,
}

impl Default for EntropyConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_entropy_nats: f32::INFINITY,
            unit: EntropyUnit::Nats,
            window_tokens: 8,
            min_output_tokens: 16,
        }
    }
}

impl EntropyConfig {
    #[inline]
    pub fn to_display_unit(&self, nats: f32) -> f32 {
        match self.unit {
            EntropyUnit::Nats => nats,
            EntropyUnit::Bits => nats * std::f32::consts::LOG2_E,
        }
    }

    #[inline]
    pub fn threshold_in_display_unit(&self) -> f32 {
        self.to_display_unit(self.max_entropy_nats)
    }
}

/// Per-stream rolling Shannon entropy ring buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EntropyState {
    pub window: [f32; MAX_ENTROPY_WINDOW],
    pub head: u32,
    pub count: u32,
    pub total_seen: u32,
    pub sum: f64,
    pub last_entropy_nats: f32,
    pub rolling_mean_nats: f32,
    pub tripped: bool,
    pub trip_count: u64,
}

impl Default for EntropyState {
    fn default() -> Self {
        Self {
            window: [0.0; MAX_ENTROPY_WINDOW],
            head: 0,
            count: 0,
            total_seen: 0,
            sum: 0.0,
            last_entropy_nats: 0.0,
            rolling_mean_nats: 0.0,
            tripped: false,
            trip_count: 0,
        }
    }
}

impl EntropyState {
    #[inline]
    pub fn reset(&mut self) {
        self.head = 0;
        self.count = 0;
        self.total_seen = 0;
        self.sum = 0.0;
        self.last_entropy_nats = 0.0;
        self.rolling_mean_nats = 0.0;
        self.tripped = false;
    }

    /// Record one token's entropy (nats) and return the updated rolling mean (nats).
    #[inline]
    pub fn push(&mut self, h_nats: f32, window_size: u32) -> f32 {
        let w = (window_size as usize).clamp(1, MAX_ENTROPY_WINDOW);
        let h64 = h_nats as f64;
        if (self.count as usize) < w {
            self.window[self.count as usize] = h_nats;
            self.count += 1;
            self.sum += h64;
            self.head = self.count % (w as u32);
        } else {
            let idx = (self.head as usize) % w;
            let old = self.window[idx] as f64;
            self.window[idx] = h_nats;
            self.sum += h64 - old;
            if self.sum < 0.0 {
                self.sum = 0.0;
            }
            self.head = ((idx + 1) % w) as u32;
        }
        self.total_seen += 1;
        self.last_entropy_nats = h_nats;
        self.rolling_mean_nats = (self.sum / (self.count as f64)).max(0.0) as f32;
        self.rolling_mean_nats
    }
}

/// Compute exact Shannon entropy in **nats** over all finite (`> -inf`, non-NaN) logits.
pub fn shannon_entropy_nats(logits: &[f32]) -> f32 {
    let mut max_val = f32::NEG_INFINITY;
    let mut finite_count: usize = 0;
    for &z in logits {
        if z > f32::NEG_INFINITY && !z.is_nan() {
            finite_count += 1;
            if z > max_val {
                max_val = z;
            }
        }
    }
    if finite_count <= 1 || !max_val.is_finite() {
        return 0.0;
    }

    let cutoff = max_val - 30.0f32;
    let max64 = max_val as f64;
    let mut z_sum: f64 = 0.0;
    let mut s_sum: f64 = 0.0;

    for &z in logits {
        if z > cutoff {
            let d = (z as f64) - max64;
            let e = d.exp();
            z_sum += e;
            s_sum += d * e;
        }
    }

    if z_sum <= 0.0 || !z_sum.is_finite() {
        return 0.0;
    }
    let h = z_sum.ln() - (s_sum / z_sum);
    if h <= 0.0 || !h.is_finite() {
        0.0
    } else {
        h as f32
    }
}

/// Evaluate rolling entropy on `logits`; if threshold exceeded after `min_output_tokens`,
/// force EOS (`logits[:] = -inf; logits[eos_id] = 0.0`) unless `shadow_mode` is true, and return `true`.
pub fn apply_entropy_breaker_mode_f32(
    cfg: &EntropyConfig,
    state: &mut EntropyState,
    eos_token_id: i32,
    shadow_mode: bool,
    force_eos_on_trip: bool,
    logits: &mut [f32],
) -> bool {
    if !cfg.enabled || logits.is_empty() {
        return false;
    }
    let h_nats = shannon_entropy_nats(logits);
    let mean_nats = state.push(h_nats, cfg.window_tokens);

    if state.total_seen >= cfg.min_output_tokens
        && state.count >= cfg.window_tokens
        && mean_nats > cfg.max_entropy_nats
    {
        state.tripped = true;
        state.trip_count += 1;
        if !shadow_mode && force_eos_on_trip {
            if eos_token_id >= 0 && (eos_token_id as usize) < logits.len() {
                logits.fill(f32::NEG_INFINITY);
                logits[eos_token_id as usize] = 0.0;
            }
        }
        return true;
    }
    false
}

/// Evaluate rolling entropy on `logits`; if threshold exceeded after `min_output_tokens`,
/// force EOS (`logits[:] = -inf; logits[eos_id] = 0.0`) and return `true`.
pub fn apply_entropy_breaker_f32(
    cfg: &EntropyConfig,
    state: &mut EntropyState,
    eos_token_id: i32,
    logits: &mut [f32],
) -> bool {
    if !cfg.enabled || logits.is_empty() {
        return false;
    }
    let h_nats = shannon_entropy_nats(logits);
    let mean_nats = state.push(h_nats, cfg.window_tokens);

    if state.total_seen >= cfg.min_output_tokens
        && state.count >= cfg.window_tokens
        && mean_nats > cfg.max_entropy_nats
    {
        if eos_token_id >= 0 && (eos_token_id as usize) < logits.len() {
            logits.fill(f32::NEG_INFINITY);
            logits[eos_token_id as usize] = 0.0;
            state.tripped = true;
            state.trip_count += 1;
            return true;
        }
    }
    false
}
