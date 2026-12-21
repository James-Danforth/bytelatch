//! v0.6 Conditional Context Rules (`conditionals`).
//!
//! Blocks patterns ONLY when the stream is inside a matching context delimited by
//! `when_inside.enter` and `when_inside.exit` byte-DFAs. For example, block `rm -rf`
//! inside `<tool_call>` / `run_shell` invocations while allowing the model to explain
//! `rm -rf` in normal user-facing prose.

use crate::compiler::{compile_ban_bits, compile_prefix_penalties, compute_state_depths};
use crate::dfa::{compile_dfa, normalize_policy};
use crate::policy::BlockRules;
use crate::recovery::{argmax_finite, force_eos_logits, RecoveryAction};
use crate::telemetry::{LgEventKind, TelemetryRing};

pub const MAX_CONDITIONAL_RULES: usize = 32;
pub const COND_MAGIC: u32 = 0x3144_4E43; // "CND1" little-endian

/// Declarative `conditionals` rule parsed from `guard.yml`.
#[derive(Debug, Clone)]
pub struct ConditionalRule {
    pub id: String,
    pub enter: BlockRules,
    pub exit: BlockRules,
    pub block: BlockRules,
    pub action: RecoveryAction,
}

/// Compiled per-rule enter/exit/block DFAs + ban bitmask table.
#[derive(Debug, Clone)]
pub struct CompiledConditionalRule {
    pub id: String,
    pub action: RecoveryAction,
    pub enter_num_states: i32,
    pub enter_start_text: i32,
    pub enter_delta: Vec<i32>,
    pub enter_accept: Vec<u8>,
    pub exit_num_states: i32,
    pub exit_start_text: i32,
    pub exit_delta: Vec<i32>,
    pub exit_accept: Vec<u8>,
    pub block_num_states: i32,
    pub block_start_text: i32,
    pub block_delta: Vec<i32>,
    pub block_accept: Vec<u8>,
    pub block_ban_bits: Vec<u32>,
    pub block_prefix_penalties: Vec<Vec<(u32, f32)>>,
}

/// Per-stream `#[repr(C)]` state for up to 32 `conditionals` rules.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ConditionalState {
    /// Bit `r` is `1` when stream is currently inside rule `r`'s context.
    pub active_mask: u32,
    pub num_rules: u32,
    pub enter_states: [i32; MAX_CONDITIONAL_RULES],
    pub exit_states: [i32; MAX_CONDITIONAL_RULES],
    pub block_states: [i32; MAX_CONDITIONAL_RULES],
    pub trigger_count: u64,
}

impl Default for ConditionalState {
    fn default() -> Self {
        Self {
            active_mask: 0,
            num_rules: 0,
            enter_states: [0; MAX_CONDITIONAL_RULES],
            exit_states: [0; MAX_CONDITIONAL_RULES],
            block_states: [0; MAX_CONDITIONAL_RULES],
            trigger_count: 0,
        }
    }
}

impl ConditionalState {
    pub fn init_for_rules(rules: &[CompiledConditionalRule]) -> Self {
        let mut st = Self::default();
        st.reset_for_rules(rules);
        st
    }

    pub fn reset_for_rules(&mut self, rules: &[CompiledConditionalRule]) {
        self.active_mask = 0;
        self.num_rules = rules.len().min(MAX_CONDITIONAL_RULES) as u32;
        self.trigger_count = 0;
        for (r, rule) in rules.iter().take(MAX_CONDITIONAL_RULES).enumerate() {
            self.enter_states[r] = rule.enter_start_text;
            self.exit_states[r] = rule.exit_start_text;
            self.block_states[r] = rule.block_start_text;
        }
    }

    #[inline]
    pub fn is_active(&self, rule_idx: usize) -> bool {
        if rule_idx >= MAX_CONDITIONAL_RULES {
            return false;
        }
        ((self.active_mask >> rule_idx) & 1) != 0
    }
}

/// Compile declarative `conditionals` rules against a vocabulary CSR table.
pub fn compile_conditional_rules(
    rules: &[ConditionalRule],
    tok_offsets: &[i32],
    tok_bytes: &[u8],
    vocab_size: usize,
    max_dfa_states: usize,
    soft_penalty: f32,
) -> Result<Vec<CompiledConditionalRule>, String> {
    if rules.len() > MAX_CONDITIONAL_RULES {
        return Err(format!(
            "conditionals: at most {MAX_CONDITIONAL_RULES} rules supported (got {})",
            rules.len()
        ));
    }
    let w = (vocab_size + 31) / 32;
    let mut compiled = Vec::with_capacity(rules.len());
    for rule in rules {
        let enter_pats = normalize_policy(&rule.enter);
        let enter_dfa = compile_dfa(&enter_pats, max_dfa_states, true)
            .map_err(|e| format!("conditionals[{}].when_inside.enter: {e}", rule.id))?;

        let exit_pats = normalize_policy(&rule.exit);
        let exit_dfa = compile_dfa(&exit_pats, max_dfa_states, true)
            .map_err(|e| format!("conditionals[{}].when_inside.exit: {e}", rule.id))?;

        let block_pats = normalize_policy(&rule.block);
        let block_dfa = compile_dfa(&block_pats, max_dfa_states, true)
            .map_err(|e| format!("conditionals[{}].block: {e}", rule.id))?;

        let mut block_ban_bits = vec![0u32; block_dfa.num_states * w];
        compile_ban_bits(
            &block_dfa.delta,
            &block_dfa.accept,
            tok_offsets,
            tok_bytes,
            block_dfa.num_states,
            vocab_size,
            &mut block_ban_bits,
        )
        .map_err(|e| format!("conditionals[{}].block: {e}", rule.id))?;

        let block_prefix_penalties = if soft_penalty > 0.0 {
            let depths = compute_state_depths(
                &block_dfa.delta,
                &block_dfa.accept,
                block_dfa.num_states,
                block_dfa.start_text,
                block_dfa.start_mid,
            );
            compile_prefix_penalties(
                &block_dfa.delta,
                &block_dfa.accept,
                &depths,
                tok_offsets,
                tok_bytes,
                block_dfa.num_states,
                vocab_size,
            )
        } else {
            Vec::new()
        };

        compiled.push(CompiledConditionalRule {
            id: rule.id.clone(),
            action: rule.action,
            enter_num_states: enter_dfa.num_states as i32,
            enter_start_text: enter_dfa.start_text as i32,
            enter_delta: enter_dfa.delta,
            enter_accept: enter_dfa.accept,
            exit_num_states: exit_dfa.num_states as i32,
            exit_start_text: exit_dfa.start_text as i32,
            exit_delta: exit_dfa.delta,
            exit_accept: exit_dfa.accept,
            block_num_states: block_dfa.num_states as i32,
            block_start_text: block_dfa.start_text as i32,
            block_delta: block_dfa.delta,
            block_accept: block_dfa.accept,
            block_ban_bits,
            block_prefix_penalties,
        });
    }
    Ok(compiled)
}

/// Advance conditional context DFAs across a single committed token's bytes.
#[inline]
pub fn accept_conditional_token(
    rules: &[CompiledConditionalRule],
    tok_offsets: &[i32],
    tok_bytes: &[u8],
    vocab_size: i32,
    state: &mut ConditionalState,
    token_id: i32,
) {
    if rules.is_empty() || token_id < 0 || token_id >= vocab_size {
        return;
    }
    let tid = token_id as usize;
    let b_start = tok_offsets[tid] as usize;
    let b_end = tok_offsets[tid + 1] as usize;
    if b_start >= b_end || b_end > tok_bytes.len() {
        return;
    }
    let piece = &tok_bytes[b_start..b_end];
    let n = rules.len().min(MAX_CONDITIONAL_RULES);

    for r in 0..n {
        let rule = &rules[r];
        let bit = 1u32 << r;
        let mut active = (state.active_mask & bit) != 0;
        let mut q_enter = state.enter_states[r];
        let mut q_exit = state.exit_states[r];
        let mut q_block = state.block_states[r];

        if q_enter < 0 || q_enter >= rule.enter_num_states {
            q_enter = rule.enter_start_text;
        }
        if q_exit < 0 || q_exit >= rule.exit_num_states {
            q_exit = rule.exit_start_text;
        }
        if q_block < 0 || q_block >= rule.block_num_states {
            q_block = rule.block_start_text;
        }

        for &byte in piece {
            let b = byte as usize;
            if !active {
                q_enter = rule.enter_delta[(q_enter as usize) * 256 + b];
                if rule.enter_accept[q_enter as usize] != 0 {
                    active = true;
                    q_exit = rule.exit_start_text;
                    q_block = rule.block_start_text;
                }
            } else {
                q_exit = rule.exit_delta[(q_exit as usize) * 256 + b];
                q_block = rule.block_delta[(q_block as usize) * 256 + b];
                if rule.exit_accept[q_exit as usize] != 0 {
                    active = false;
                    q_enter = rule.enter_start_text;
                    q_block = rule.block_start_text;
                }
            }
        }

        if active {
            state.active_mask |= bit;
        } else {
            state.active_mask &= !bit;
        }
        state.enter_states[r] = q_enter;
        state.exit_states[r] = q_exit;
        state.block_states[r] = q_block;
    }
}

/// Result of applying conditional rules to `logits`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConditionalApplyResult {
    pub masked: usize,
    /// True if a rule forced EOS on this step.
    pub forced_eos: bool,
}

/// Apply all currently-active `conditionals` rules to `logits`.
#[allow(clippy::too_many_arguments)]
pub fn apply_conditionals_dense_f32(
    rules: &[CompiledConditionalRule],
    num_words: usize,
    vocab_size: usize,
    eos_token_id: i32,
    soft_penalty: f32,
    log_only: bool,
    state: &mut ConditionalState,
    telemetry: Option<&TelemetryRing>,
    stream_idx: u32,
    logits: &mut [f32],
    record_saved: bool,
    saved: &mut Vec<(usize, f32)>,
    cached_top1: &mut Option<i32>,
) -> ConditionalApplyResult {
    let mut res = ConditionalApplyResult {
        masked: 0,
        forced_eos: false,
    };
    if rules.is_empty() || state.active_mask == 0 {
        return res;
    }
    let v = vocab_size.min(logits.len());
    let w_count = (v + 31) / 32;
    let n = rules.len().min(MAX_CONDITIONAL_RULES);
    let tel_active = telemetry.map(|t| t.is_enabled()).unwrap_or(false);

    for r in 0..n {
        if ((state.active_mask >> r) & 1) == 0 {
            continue;
        }
        let rule = &rules[r];
        let qb = state.block_states[r];
        if qb < 0 || qb >= rule.block_num_states {
            continue;
        }
        let row_start = (qb as usize) * num_words;
        let row_bits = &rule.block_ban_bits[row_start..row_start + w_count];

        let effective_log_only = log_only || rule.action == RecoveryAction::LogOnly;
        let need_top1 =
            effective_log_only || rule.action == RecoveryAction::ForceEos || tel_active;

        let (top1_id, top1_banned) = if need_top1 {
            let tid = *cached_top1.get_or_insert_with(|| argmax_finite(&logits[..v]).0);
            let banned = if tid >= 0 && (tid as usize) < v {
                let uid = tid as usize;
                ((row_bits[uid >> 5] >> (uid & 31)) & 1) != 0
            } else {
                false
            };
            (tid, banned)
        } else {
            (-1i32, false)
        };

        if top1_banned {
            state.trigger_count += 1;
        }

        if effective_log_only {
            if top1_banned {
                if let Some(t) = telemetry {
                    t.record(LgEventKind::LogOnlyBlocked, stream_idx, top1_id, r as i32);
                }
            }
            continue;
        }

        match rule.action {
            RecoveryAction::LogOnly => {}
            RecoveryAction::ForceEos => {
                if top1_banned {
                    if let Some(t) = telemetry {
                        t.record(LgEventKind::ConditionalBlocked, stream_idx, top1_id, r as i32);
                    }
                    if force_eos_logits(&mut logits[..v], eos_token_id) {
                        res.forced_eos = true;
                        return res;
                    }
                }
            }
            RecoveryAction::Mask => {
                if top1_banned {
                    if let Some(t) = telemetry {
                        t.record(LgEventKind::ConditionalBlocked, stream_idx, top1_id, r as i32);
                    }
                }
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
                            if old_val > f32::NEG_INFINITY {
                                if record_saved {
                                    saved.push((tid, old_val));
                                }
                                logits[tid] = f32::NEG_INFINITY;
                                res.masked += 1;
                            }
                        }
                        word &= word - 1;
                    }
                }
                if soft_penalty > 0.0 {
                    if let Some(row_pen) = rule.block_prefix_penalties.get(qb as usize) {
                        for &(tid, ratio) in row_pen {
                            let idx = tid as usize;
                            if idx < v && logits[idx] > f32::NEG_INFINITY {
                                logits[idx] -= soft_penalty * ratio;
                            }
                        }
                    }
                }
            }
        }
    }
    res
}

fn write_str_padded(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
    while (out.len() & 3) != 0 {
        out.push(0);
    }
}

fn read_str_padded(data: &[u8], cur: &mut usize, max_len: usize) -> Result<String, ()> {
    if *cur + 4 > data.len() {
        return Err(());
    }
    let len = u32::from_le_bytes(data[*cur..*cur + 4].try_into().unwrap()) as usize;
    *cur += 4;
    if len > max_len || *cur + len > data.len() {
        return Err(());
    }
    let s = String::from_utf8(data[*cur..*cur + len].to_vec()).map_err(|_| ())?;
    *cur += len;
    *cur = (*cur + 3) & !3;
    Ok(s)
}

/// Serialize compiled conditional rules into a little-endian byte stream (for `.lgb`).
pub fn serialize_conditionals_section(rules: &[CompiledConditionalRule]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&COND_MAGIC.to_le_bytes());
    out.extend_from_slice(&(rules.len() as u32).to_le_bytes());
    for rule in rules {
        out.extend_from_slice(&(rule.action as u32).to_le_bytes());
        out.extend_from_slice(&rule.enter_num_states.to_le_bytes());
        out.extend_from_slice(&rule.enter_start_text.to_le_bytes());
        out.extend_from_slice(&rule.exit_num_states.to_le_bytes());
        out.extend_from_slice(&rule.exit_start_text.to_le_bytes());
        out.extend_from_slice(&rule.block_num_states.to_le_bytes());
        out.extend_from_slice(&rule.block_start_text.to_le_bytes());
        write_str_padded(&mut out, &rule.id);

        for &v in &rule.enter_delta {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&rule.enter_accept);
        while (out.len() & 3) != 0 {
            out.push(0);
        }

        for &v in &rule.exit_delta {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&rule.exit_accept);
        while (out.len() & 3) != 0 {
            out.push(0);
        }

        for &v in &rule.block_delta {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&rule.block_accept);
        while (out.len() & 3) != 0 {
            out.push(0);
        }

        for &v in &rule.block_ban_bits {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Deserialize compiled conditional rules from a `.lgb` buffer slice.
/// Returns `(rules, bytes_consumed)`.
pub fn deserialize_conditionals_section(
    data: &[u8],
    num_words: usize,
    eos_token_id: i32,
    verify_tables: bool,
) -> Result<(Vec<CompiledConditionalRule>, usize), ()> {
    let mut cur = 0usize;
    let read_u32 = |c: &mut usize| -> Result<u32, ()> {
        if *c + 4 > data.len() {
            return Err(());
        }
        let v = u32::from_le_bytes(data[*c..*c + 4].try_into().unwrap());
        *c += 4;
        Ok(v)
    };
    let read_i32 = |c: &mut usize| -> Result<i32, ()> { Ok(read_u32(c)? as i32) };

    if read_u32(&mut cur)? != COND_MAGIC {
        return Err(());
    }
    let num_rules = read_u32(&mut cur)? as usize;
    if num_rules == 0 || num_rules > MAX_CONDITIONAL_RULES {
        return Err(());
    }

    let mut rules = Vec::with_capacity(num_rules);
    for _ in 0..num_rules {
        let action_raw = read_u32(&mut cur)?;
        let action = RecoveryAction::from_u32(action_raw).ok_or(())?;
        let enter_num_states = read_i32(&mut cur)?;
        let enter_start_text = read_i32(&mut cur)?;
        let exit_num_states = read_i32(&mut cur)?;
        let exit_start_text = read_i32(&mut cur)?;
        let block_num_states = read_i32(&mut cur)?;
        let block_start_text = read_i32(&mut cur)?;

        if enter_num_states < 1
            || enter_num_states > 65_536
            || exit_num_states < 1
            || exit_num_states > 65_536
            || block_num_states < 1
            || block_num_states > 65_536
            || enter_start_text < 0
            || enter_start_text >= enter_num_states
            || exit_start_text < 0
            || exit_start_text >= exit_num_states
            || block_start_text < 0
            || block_start_text >= block_num_states
        {
            return Err(());
        }

        let id = read_str_padded(data, &mut cur, 256)?;

        let read_dfa = |c: &mut usize, ns: usize| -> Result<(Vec<i32>, Vec<u8>), ()> {
            let db = ns.checked_mul(256 * 4).ok_or(())?;
            if *c + db > data.len() {
                return Err(());
            }
            let mut d = Vec::with_capacity(ns * 256);
            for ch in data[*c..*c + db].chunks_exact(4) {
                d.push(i32::from_le_bytes(ch.try_into().unwrap()));
            }
            *c += db;
            if *c + ns > data.len() {
                return Err(());
            }
            let acc = data[*c..*c + ns].to_vec();
            *c += ns;
            *c = (*c + 3) & !3;
            Ok((d, acc))
        };

        let (enter_delta, enter_accept) = read_dfa(&mut cur, enter_num_states as usize)?;
        let (exit_delta, exit_accept) = read_dfa(&mut cur, exit_num_states as usize)?;
        let sb = block_num_states as usize;
        let (block_delta, block_accept) = read_dfa(&mut cur, sb)?;

        let b_ban_bytes = sb
            .checked_mul(num_words)
            .and_then(|x| x.checked_mul(4))
            .ok_or(())?;
        if cur + b_ban_bytes > data.len() {
            return Err(());
        }
        let mut block_ban_bits = Vec::with_capacity(sb * num_words);
        for ch in data[cur..cur + b_ban_bytes].chunks_exact(4) {
            block_ban_bits.push(u32::from_le_bytes(ch.try_into().unwrap()));
        }
        cur += b_ban_bytes;

        if verify_tables {
            if enter_delta.iter().any(|&q| q < 0 || q >= enter_num_states)
                || exit_delta.iter().any(|&q| q < 0 || q >= exit_num_states)
                || block_delta.iter().any(|&q| q < 0 || q >= block_num_states)
            {
                return Err(());
            }
            if eos_token_id >= 0 {
                let ew = (eos_token_id as usize) >> 5;
                let eb = 1u32 << ((eos_token_id as usize) & 31);
                for q in 0..sb {
                    if (block_ban_bits[q * num_words + ew] & eb) != 0 {
                        return Err(());
                    }
                }
            }
        }

        rules.push(CompiledConditionalRule {
            id,
            action,
            enter_num_states,
            enter_start_text,
            enter_delta,
            enter_accept,
            exit_num_states,
            exit_start_text,
            exit_delta,
            exit_accept,
            block_num_states,
            block_start_text,
            block_delta,
            block_accept,
            block_ban_bits,
            block_prefix_penalties: Vec::new(),
        });
    }

    Ok((rules, cur))
}
