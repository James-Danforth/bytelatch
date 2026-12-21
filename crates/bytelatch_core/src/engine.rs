//! Sub-microsecond in-place logit masking and DFA stream advancement.

use crate::choreography::{apply_choreo_dense_f32, ChoreoState};
use crate::conditionals::{apply_conditionals_dense_f32, ConditionalState};
use crate::lgb::{DeadEndMode, OwnedGuard};
use crate::recovery::{argmax_finite, force_eos_logits, GuardMode, RecoveryAction};
use crate::telemetry::{LgEventKind, TelemetryRing};

/// Outcome of a full v0.6 `apply_full_f32` evaluation.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LgApplyOutcome {
    pub masked_count: usize,
    pub forced_eos: bool,
    pub log_only_triggered: bool,
}

/// Per-stream runtime state for incremental byte-DFA execution.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LgStream {
    pub state: i32,
    pub dead_end_count: u64,
}

impl LgStream {
    #[inline]
    pub fn new(guard: &OwnedGuard) -> Self {
        Self {
            state: guard.start_text,
            dead_end_count: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self, guard: &OwnedGuard) {
        self.state = guard.start_text;
        self.dead_end_count = 0;
    }
}

/// Advance `stream.state` across a single committed token's raw bytes (~3 ns).
#[inline]
pub fn accept_token(guard: &OwnedGuard, stream: &mut LgStream, token_id: i32) {
    if token_id < 0 || token_id >= guard.vocab_size {
        return;
    }
    let mut q = stream.state;
    if q < 0 || q >= guard.num_states {
        q = guard.start_text;
    }
    let tid = token_id as usize;
    let b_start = guard.tok_offsets[tid] as usize;
    let b_end = guard.tok_offsets[tid + 1] as usize;
    if b_start < b_end && b_end <= guard.tok_bytes.len() {
        let delta = &guard.delta;
        for &byte in &guard.tok_bytes[b_start..b_end] {
            q = delta[(q as usize) * 256 + (byte as usize)];
        }
    }
    stream.state = q;
}

/// Advance `stream.state` across a slice of committed token IDs.
#[inline]
pub fn accept_tokens(guard: &OwnedGuard, stream: &mut LgStream, token_ids: &[i32]) {
    for &tid in token_ids {
        accept_token(guard, stream, tid);
    }
}

/// Mask a dense `f32` logits slice `[vocab_size]` in-place using hardware `trailing_zeros()`.
/// Returns the number of tokens set to `-inf`.
pub fn apply_dense_f32(guard: &OwnedGuard, stream: &mut LgStream, logits: &mut [f32]) -> usize {
    apply_dense_with_choreo_f32(guard, stream, None, logits)
}

/// Mask a dense `f32` logits slice `[vocab_size]` in-place with base `block:` rules
/// AND optional v0.3 `require_prior` conditional choreography rules.
pub fn apply_dense_with_choreo_f32(
    guard: &OwnedGuard,
    stream: &mut LgStream,
    choreo: Option<&ChoreoState>,
    logits: &mut [f32],
) -> usize {
    apply_dense_with_telemetry_f32(guard, stream, choreo, None, 0, logits)
}

/// Mask a dense `f32` logits slice `[vocab_size]` in-place with optional v0.3 choreography
/// AND optional v0.4 lock-free telemetry ring recording (zero extra cost when disabled).
pub fn apply_dense_with_telemetry_f32(
    guard: &OwnedGuard,
    stream: &mut LgStream,
    choreo: Option<&ChoreoState>,
    telemetry: Option<&TelemetryRing>,
    stream_idx: u32,
    logits: &mut [f32],
) -> usize {
    let q = stream.state;
    if q < 0 || q >= guard.num_states {
        return 0;
    }
    let v = (guard.vocab_size as usize).min(logits.len());
    let w_count = (v + 31) / 32;
    let row_start = (q as usize) * (guard.num_words as usize);
    let row_bits = &guard.ban_bits[row_start..row_start + w_count];

    let tel_active = telemetry.map(|t| t.is_enabled()).unwrap_or(false);
    let need_unmask_backup =
        guard.on_dead_end == DeadEndMode::Unmask || guard.eos_token_id < 0;
    let record_saved = need_unmask_backup || tel_active;
    let mut saved: Vec<(usize, f32)> = Vec::new();
    let mut masked: usize = 0;

    for (w, &raw_word) in row_bits.iter().enumerate() {
        let mut word = raw_word;
        if word == 0 {
            continue;
        }
        let base = w << 5;
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            let tid = base + bit;
            if tid < v {
                let old_val = logits[tid];
                if record_saved && old_val > f32::NEG_INFINITY {
                    saved.push((tid, old_val));
                }
                logits[tid] = f32::NEG_INFINITY;
                masked += 1;
            }
            word &= word - 1;
        }
    }

    if let Some(cst) = choreo {
        masked += apply_choreo_dense_f32(
            &guard.choreo_rules,
            guard.num_words as usize,
            v,
            cst,
            logits,
            record_saved,
            &mut saved,
        );
    }

    // v0.5 anti-garbling prefix-depth soft logit penalties (sparse: only touches prefix stems)
    if guard.soft_penalty > 0.0 {
        let alpha = guard.soft_penalty;
        if let Some(row_pen) = guard.prefix_penalties.get(q as usize) {
            for &(tid, ratio) in row_pen {
                let idx = tid as usize;
                if idx < v && logits[idx] > f32::NEG_INFINITY {
                    logits[idx] -= alpha * ratio;
                }
            }
        }
        if let Some(cst) = choreo {
            for (r, rule) in guard.choreo_rules.iter().enumerate() {
                if ((cst.latches >> r) & 1) != 0 {
                    continue; // unlocked!
                }
                let qb = cst.block_states[r];
                if qb >= 0 {
                    if let Some(row_pen) = rule.block_prefix_penalties.get(qb as usize) {
                        for &(tid, ratio) in row_pen {
                            let idx = tid as usize;
                            if idx < v && logits[idx] > f32::NEG_INFINITY {
                                logits[idx] -= alpha * ratio;
                            }
                        }
                    }
                }
            }
        }
    }

    // Record top-1 intervention only if a masked token strictly beat all remaining finite logits.
    if tel_active && !saved.is_empty() {
        if let Some(t) = telemetry {
            let mut best_tid = -1i32;
            let mut best_val = f32::NEG_INFINITY;
            for &(tid, val) in &saved {
                if val > best_val {
                    best_val = val;
                    best_tid = tid as i32;
                }
            }
            if best_tid >= 0 && !logits[..v].iter().any(|&val| val > best_val) {
                t.record(LgEventKind::Top1Blocked, stream_idx, best_tid, q);
            }
        }
    }

    // O(1) dead-end fast path: EOS is never banned by ByteLatch (ADR-007).
    if guard.eos_token_id >= 0 {
        let eos = guard.eos_token_id as usize;
        if eos < v && logits[eos] > f32::NEG_INFINITY {
            return masked;
        }
    }

    // Slow path: only entered when EOS is -inf (e.g. upstream grammar/min_tokens) or unset.
    let has_finite = logits[..v].iter().any(|&val| val > f32::NEG_INFINITY);
    if !has_finite {
        if guard.on_dead_end == DeadEndMode::Eos && guard.eos_token_id >= 0 {
            let eos = guard.eos_token_id as usize;
            if eos < v {
                logits[eos] = 0.0;
                stream.dead_end_count += 1;
                if let Some(t) = telemetry {
                    t.record(LgEventKind::DeadEnd, stream_idx, guard.eos_token_id, q);
                }
            }
        } else if need_unmask_backup && !saved.is_empty() {
            for (tid, old_val) in saved {
                logits[tid] = old_val;
            }
            stream.dead_end_count += 1;
            if let Some(t) = telemetry {
                t.record(LgEventKind::DeadEnd, stream_idx, -1, q);
            }
        }
    }

    masked
}

/// Full v0.6 dense `f32` evaluation supporting log-only mode, per-rule recovery actions
/// (`mask`, `force_eos`, `log_only`), `require_prior`, and `conditionals`.
#[allow(clippy::too_many_arguments)]
pub fn apply_full_f32(
    guard: &OwnedGuard,
    stream: &mut LgStream,
    choreo: Option<&ChoreoState>,
    conditionals: Option<&mut ConditionalState>,
    telemetry: Option<&TelemetryRing>,
    stream_idx: u32,
    log_only_override: Option<bool>,
    logits: &mut [f32],
) -> LgApplyOutcome {
    let mut outcome = LgApplyOutcome::default();
    let q = stream.state;
    if q < 0 || q >= guard.num_states || logits.is_empty() {
        return outcome;
    }

    let v = (guard.vocab_size as usize).min(logits.len());
    let w_count = (v + 31) / 32;
    let effective_log_only = log_only_override.unwrap_or(guard.mode == GuardMode::LogOnly);
    let tel_active = telemetry.map(|t| t.is_enabled()).unwrap_or(false);
    let need_unmask_backup = guard.on_dead_end == DeadEndMode::Unmask || guard.eos_token_id < 0;
    let record_saved = !effective_log_only && (need_unmask_backup || tel_active);
    let mut saved: Vec<(usize, f32)> = Vec::new();
    let mut cached_top1: Option<i32> = None;

    // 1. Base `block:` rules
    let row_start = (q as usize) * (guard.num_words as usize);
    let row_bits = &guard.ban_bits[row_start..row_start + w_count];
    let base_log_only = effective_log_only || guard.block_action == RecoveryAction::LogOnly;
    let base_need_top1 = base_log_only || guard.block_action == RecoveryAction::ForceEos;

    if base_log_only {
        let top1_id = *cached_top1.get_or_insert_with(|| argmax_finite(&logits[..v]).0);
        let base_top1_banned = if top1_id >= 0 && (top1_id as usize) < v {
            let uid = top1_id as usize;
            ((row_bits[uid >> 5] >> (uid & 31)) & 1) != 0
        } else {
            false
        };
        if base_top1_banned {
            outcome.log_only_triggered = true;
            if let Some(t) = telemetry {
                t.record(LgEventKind::LogOnlyBlocked, stream_idx, top1_id, q);
            }
        }
    } else {
        match guard.block_action {
            RecoveryAction::LogOnly => {}
            RecoveryAction::ForceEos => {
                let top1_id = if base_need_top1 {
                    *cached_top1.get_or_insert_with(|| argmax_finite(&logits[..v]).0)
                } else {
                    -1
                };
                let base_top1_banned = if top1_id >= 0 && (top1_id as usize) < v {
                    let uid = top1_id as usize;
                    ((row_bits[uid >> 5] >> (uid & 31)) & 1) != 0
                } else {
                    false
                };
                if base_top1_banned {
                    if let Some(t) = telemetry {
                        t.record(LgEventKind::Top1Blocked, stream_idx, top1_id, q);
                    }
                    if force_eos_logits(&mut logits[..v], guard.eos_token_id) {
                        outcome.forced_eos = true;
                        return outcome;
                    }
                }
            }
            RecoveryAction::Mask => {
                for (w, &raw_word) in row_bits.iter().enumerate() {
                    let mut word = raw_word;
                    if word == 0 {
                        continue;
                    }
                    let base = w << 5;
                    while word != 0 {
                        let bit = word.trailing_zeros() as usize;
                        let tid = base + bit;
                        if tid < v {
                            let old_val = logits[tid];
                            if record_saved && old_val > f32::NEG_INFINITY {
                                saved.push((tid, old_val));
                            }
                            logits[tid] = f32::NEG_INFINITY;
                            outcome.masked_count += 1;
                        }
                        word &= word - 1;
                    }
                }
                if guard.soft_penalty > 0.0 {
                    if let Some(row_pen) = guard.prefix_penalties.get(q as usize) {
                        for &(tid, ratio) in row_pen {
                            let idx = tid as usize;
                            if idx < v && logits[idx] > f32::NEG_INFINITY {
                                logits[idx] -= guard.soft_penalty * ratio;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. `require_prior` choreography rules
    if let Some(cst) = choreo {
        let n = guard.choreo_rules.len().min(32);
        for r in 0..n {
            if ((cst.latches >> r) & 1) != 0 {
                continue;
            }
            let rule = &guard.choreo_rules[r];
            let qb = cst.block_states[r];
            if qb < 0 || qb >= rule.block_num_states {
                continue;
            }
            let r_start = (qb as usize) * (guard.num_words as usize);
            let r_bits = &rule.block_ban_bits[r_start..r_start + w_count];
            let r_log_only = effective_log_only || rule.action == RecoveryAction::LogOnly;
            if r_log_only {
                let top1_id = *cached_top1.get_or_insert_with(|| argmax_finite(&logits[..v]).0);
                let r_top1_banned = if top1_id >= 0 && (top1_id as usize) < v {
                    let uid = top1_id as usize;
                    ((r_bits[uid >> 5] >> (uid & 31)) & 1) != 0
                } else {
                    false
                };
                if r_top1_banned {
                    outcome.log_only_triggered = true;
                    if let Some(t) = telemetry {
                        t.record(LgEventKind::LogOnlyBlocked, stream_idx, top1_id, r as i32);
                    }
                }
                continue;
            }

            match rule.action {
                RecoveryAction::LogOnly => {}
                RecoveryAction::ForceEos => {
                    let top1_id = *cached_top1.get_or_insert_with(|| argmax_finite(&logits[..v]).0);
                    let r_top1_banned = if top1_id >= 0 && (top1_id as usize) < v {
                        let uid = top1_id as usize;
                        ((r_bits[uid >> 5] >> (uid & 31)) & 1) != 0
                    } else {
                        false
                    };
                    if r_top1_banned {
                        if let Some(t) = telemetry {
                            t.record(LgEventKind::Top1Blocked, stream_idx, top1_id, r as i32);
                        }
                        if force_eos_logits(&mut logits[..v], guard.eos_token_id) {
                            outcome.forced_eos = true;
                            return outcome;
                        }
                    }
                }
                RecoveryAction::Mask => {
                    for (w, &raw_word) in r_bits.iter().enumerate() {
                        let mut word = raw_word;
                        if word == 0 {
                            continue;
                        }
                        let base = w << 5;
                        while word != 0 {
                            let bit = word.trailing_zeros() as usize;
                            let tid = base + bit;
                            if tid < v {
                                let old_val = logits[tid];
                                if old_val > f32::NEG_INFINITY {
                                    if record_saved {
                                        saved.push((tid, old_val));
                                    }
                                    logits[tid] = f32::NEG_INFINITY;
                                    outcome.masked_count += 1;
                                }
                            }
                            word &= word - 1;
                        }
                    }
                    if guard.soft_penalty > 0.0 {
                        if let Some(row_pen) = rule.block_prefix_penalties.get(qb as usize) {
                            for &(tid, ratio) in row_pen {
                                let idx = tid as usize;
                                if idx < v && logits[idx] > f32::NEG_INFINITY {
                                    logits[idx] -= guard.soft_penalty * ratio;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. `conditionals` rules
    if let Some(cond_st) = conditionals {
        let before_triggers = cond_st.trigger_count;
        let cres = apply_conditionals_dense_f32(
            &guard.conditional_rules,
            guard.num_words as usize,
            v,
            guard.eos_token_id,
            guard.soft_penalty,
            effective_log_only,
            cond_st,
            telemetry,
            stream_idx,
            logits,
            record_saved,
            &mut saved,
            &mut cached_top1,
        );
        outcome.masked_count += cres.masked;
        if effective_log_only && cond_st.trigger_count > before_triggers {
            outcome.log_only_triggered = true;
        }
        if cres.forced_eos {
            outcome.forced_eos = true;
            return outcome;
        }
    }

    if effective_log_only {
        return outcome;
    }

    // Top-1 intervention check for masked base/choreo tokens
    if tel_active && !saved.is_empty() {
        if let Some(t) = telemetry {
            let mut best_tid = -1i32;
            let mut best_val = f32::NEG_INFINITY;
            for &(tid, val) in &saved {
                if val > best_val {
                    best_val = val;
                    best_tid = tid as i32;
                }
            }
            if best_tid >= 0 && !logits[..v].iter().any(|&val| val > best_val) {
                t.record(LgEventKind::Top1Blocked, stream_idx, best_tid, q);
            }
        }
    }

    // Dead-end safety net
    if guard.eos_token_id >= 0 {
        let eos = guard.eos_token_id as usize;
        if eos < v && logits[eos] > f32::NEG_INFINITY {
            return outcome;
        }
    }
    let has_finite = logits[..v].iter().any(|&val| val > f32::NEG_INFINITY);
    if !has_finite {
        if guard.on_dead_end == DeadEndMode::Eos && guard.eos_token_id >= 0 {
            let eos = guard.eos_token_id as usize;
            if eos < v {
                logits[eos] = 0.0;
                stream.dead_end_count += 1;
                if let Some(t) = telemetry {
                    t.record(LgEventKind::DeadEnd, stream_idx, guard.eos_token_id, q);
                }
            }
        } else if need_unmask_backup && !saved.is_empty() {
            for (tid, old_val) in saved {
                logits[tid] = old_val;
            }
            stream.dead_end_count += 1;
            if let Some(t) = telemetry {
                t.record(LgEventKind::DeadEnd, stream_idx, -1, q);
            }
        }
    }

    outcome
}

/// Mask a batch of dense `f32` rows (`[num_rows, row_stride]`) using per-row states.
/// Rows with `row_states[r] < 0` are skipped.
pub fn apply_dense_batch_f32(
    guard: &OwnedGuard,
    row_states: &[i32],
    logits: &mut [f32],
    vocab_size: usize,
    row_stride: usize,
) -> u64 {
    let mut total_dead: u64 = 0;
    for (r, &q) in row_states.iter().enumerate() {
        if q < 0 || q >= guard.num_states {
            continue;
        }
        let start = r * row_stride;
        let end = start + vocab_size;
        if end > logits.len() {
            break;
        }
        let mut tmp = LgStream {
            state: q,
            dead_end_count: 0,
        };
        let _ = apply_dense_f32(guard, &mut tmp, &mut logits[start..end]);
        total_dead += tmp.dead_end_count;
    }
    total_dead
}

/// Mask a sparse/reordered candidate array `(ids[i], logits[i])` (e.g. `llama.cpp` candidates).
/// Returns `true` if any logit was modified (caller must mark `sorted = false`).
pub fn apply_sparse_f32(
    guard: &OwnedGuard,
    stream: &mut LgStream,
    ids: &mut [i32],
    logits: &mut [f32],
) -> bool {
    let n = ids.len().min(logits.len());
    if n == 0 {
        return false;
    }
    let q = stream.state;
    if q < 0 || q >= guard.num_states {
        return false;
    }
    let row_start = (q as usize) * (guard.num_words as usize);
    let row_bits = &guard.ban_bits[row_start..row_start + (guard.num_words as usize)];

    let need_unmask_backup =
        guard.on_dead_end == DeadEndMode::Unmask || guard.eos_token_id < 0;
    let mut saved: Vec<(usize, f32)> = Vec::new();
    let mut modified = false;
    let mut has_finite = false;
    let mut eos_idx: Option<usize> = None;

    for i in 0..n {
        let id = ids[i];
        let val = logits[i];
        if id == guard.eos_token_id {
            eos_idx = Some(i);
        }
        let is_banned = if id >= 0 && id < guard.vocab_size {
            let uid = id as usize;
            ((row_bits[uid >> 5] >> (uid & 31)) & 1) != 0
        } else {
            false
        };

        if is_banned {
            if val > f32::NEG_INFINITY {
                if need_unmask_backup {
                    saved.push((i, val));
                }
                modified = true;
            }
            logits[i] = f32::NEG_INFINITY;
        } else if val > f32::NEG_INFINITY {
            has_finite = true;
        }
    }

    if !has_finite {
        if guard.on_dead_end == DeadEndMode::Eos && guard.eos_token_id >= 0 {
            if let Some(idx) = eos_idx {
                logits[idx] = 0.0;
            } else {
                ids[0] = guard.eos_token_id;
                logits[0] = 0.0;
            }
            stream.dead_end_count += 1;
            modified = true;
        } else if !saved.is_empty() {
            for (idx, old_val) in saved {
                logits[idx] = old_val;
            }
            stream.dead_end_count += 1;
        }
    }

    modified
}
