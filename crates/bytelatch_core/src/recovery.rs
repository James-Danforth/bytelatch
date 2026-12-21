//! v0.6 Log-Only Mode & Recovery Actions (`mask`, `force_eos`, `log_only`).

/// Policy-wide enforcement mode.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardMode {
    /// Enforce rules by mutating logits according to each rule's recovery action.
    Enforce = 0,
    /// Log what the guard would do via telemetry without mutating logits.
    LogOnly = 1,
}

/// Per-rule recovery action when a guard rule triggers.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryAction {
    /// Mask completing token logits to `-inf` (default).
    Mask = 0,
    /// Force immediate EOS (`logits[:] = -inf; logits[eos] = 0.0`) when top-1 violates.
    ForceEos = 1,
    /// Audit/log only for this rule without mutating logits.
    LogOnly = 2,
}

impl RecoveryAction {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Mask),
            1 => Some(Self::ForceEos),
            2 => Some(Self::LogOnly),
            _ => None,
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "mask" => Some(Self::Mask),
            "force_eos" => Some(Self::ForceEos),
            "log_only" => Some(Self::LogOnly),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mask => "mask",
            Self::ForceEos => "force_eos",
            Self::LogOnly => "log_only",
        }
    }
}

/// Find the argmax token ID and logit value among finite logits.
#[inline]
pub fn argmax_finite(logits: &[f32]) -> (i32, f32) {
    let mut best_id = -1i32;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_id = i as i32;
        }
    }
    (best_id, best_val)
}

/// Force EOS on `logits` in-place. Returns `true` if EOS was valid and forced.
#[inline]
pub fn force_eos_logits(logits: &mut [f32], eos_token_id: i32) -> bool {
    if eos_token_id >= 0 && (eos_token_id as usize) < logits.len() {
        logits.fill(f32::NEG_INFINITY);
        logits[eos_token_id as usize] = 0.0;
        true
    } else {
        false
    }
}
