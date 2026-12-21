//! v0.3 Stateful Action Choreography (`require_prior`) deterministic bit-latch engine.
//!
//! Enforces ordering constraints of the form:
//!   "Block pattern `B` (e.g. `delete_user`, `transfer_funds`) UNTIL prerequisite
//!    pattern `A` (e.g. `CONFIRM_DELETE`, `verify_2fa_ok`) has appeared earlier
//!    in the stream (output-only or prompt+output)."
//!
//! Up to 32 rules per policy are tracked in a single `u32` bitmask (`latches`),
//! with independent minimal byte-DFAs per rule so there is zero Cartesian state
//! blowup. Once bit `r` latches to `1`, rule `r` is skipped in O(1).

use crate::compiler::{compile_ban_bits, compile_prefix_penalties, compute_state_depths};
use crate::dfa::{compile_dfa, normalize_policy};
use crate::policy::BlockRules;
use crate::recovery::RecoveryAction;

pub const MAX_CHOREO_RULES: usize = 32;
pub const CHOREO_MAGIC: u32 = 0x3152_4843; // "CHR1" little-endian
pub const CHOREO_MAGIC_V2: u32 = 0x3252_4843; // "CHR2" little-endian (includes recovery action/msg)

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChoreoScope {
    /// Prerequisite must be emitted in the model's generated output.
    Output = 0,
    /// Prerequisite may appear in either the prompt or the generated output.
    PromptAndOutput = 1,
    /// Unspoofable: neither prompt nor output text can unlock; only host code via `set_latch`.
    External = 2,
}

/// Declarative `require_prior` rule parsed from `guard.yml`.
#[derive(Debug, Clone)]
pub struct RequirePriorRule {
    pub id: String,
    pub prior: BlockRules,
    pub block: BlockRules,
    pub scope: ChoreoScope,
    pub action: RecoveryAction,
}

/// Compiled per-rule prerequisite detector + conditional ban-bitmask table.
#[derive(Debug, Clone)]
pub struct CompiledChoreoRule {
    pub id: String,
    pub scope: ChoreoScope,
    pub action: RecoveryAction,
    pub prior_num_states: i32,
    pub prior_start_text: i32,
    pub prior_delta: Vec<i32>,  // [prior_num_states * 256]
    pub prior_accept: Vec<u8>,  // [prior_num_states]
    pub block_num_states: i32,
    pub block_start_text: i32,
    pub block_delta: Vec<i32>,  // [block_num_states * 256]
    pub block_accept: Vec<u8>,  // [block_num_states]
    pub block_ban_bits: Vec<u32>, // [block_num_states * num_words]
    pub block_prefix_penalties: Vec<Vec<(u32, f32)>>,
}

/// Per-stream `#[repr(C)]` state for up to 32 `require_prior` rules.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ChoreoState {
    /// Bit `r` is `1` once rule `r`'s prerequisite has matched (rule unlocked).
    pub latches: u32,
    pub num_rules: u32,
    pub prior_states: [i32; MAX_CHOREO_RULES],
    pub block_states: [i32; MAX_CHOREO_RULES],
    pub unlock_count: u64,
}

impl Default for ChoreoState {
    fn default() -> Self {
        Self {
            latches: 0,
            num_rules: 0,
            prior_states: [0; MAX_CHOREO_RULES],
            block_states: [0; MAX_CHOREO_RULES],
            unlock_count: 0,
        }
    }
}

impl ChoreoState {
    pub fn init_for_rules(rules: &[CompiledChoreoRule]) -> Self {
        let mut st = Self::default();
        st.reset_for_rules(rules);
        st
    }

    pub fn reset_for_rules(&mut self, rules: &[CompiledChoreoRule]) {
        self.latches = 0;
        self.num_rules = rules.len().min(MAX_CHOREO_RULES) as u32;
        self.unlock_count = 0;
        for (r, rule) in rules.iter().take(MAX_CHOREO_RULES).enumerate() {
            self.prior_states[r] = rule.prior_start_text;
            self.block_states[r] = rule.block_start_text;
        }
    }

    /// Reset per-turn DFA cursors while preserving unlocked `latches` across turns.
    pub fn reset_turn(&mut self, rules: &[CompiledChoreoRule]) {
        self.num_rules = rules.len().min(MAX_CHOREO_RULES) as u32;
        for (r, rule) in rules.iter().take(MAX_CHOREO_RULES).enumerate() {
            self.prior_states[r] = rule.prior_start_text;
            self.block_states[r] = rule.block_start_text;
        }
    }

    #[inline]
    pub fn is_unlocked(&self, rule_idx: usize) -> bool {
        if rule_idx >= MAX_CHOREO_RULES {
            return true;
        }
        ((self.latches >> rule_idx) & 1) != 0
    }

    /// Programmatically unlock (`unlocked=true`) or re-lock (`unlocked=false`) a rule.
    pub fn set_latch(
        &mut self,
        rules: &[CompiledChoreoRule],
        rule_idx: usize,
        unlocked: bool,
    ) -> bool {
        if rule_idx >= rules.len() || rule_idx >= MAX_CHOREO_RULES {
            return false;
        }
        let bit = 1u32 << rule_idx;
        if unlocked {
            if (self.latches & bit) == 0 {
                self.latches |= bit;
                self.unlock_count += 1;
            }
        } else {
            self.latches &= !bit;
            self.prior_states[rule_idx] = rules[rule_idx].prior_start_text;
            self.block_states[rule_idx] = rules[rule_idx].block_start_text;
        }
        true
    }
}

/// Compile declarative `require_prior` rules against a vocabulary CSR table.
pub fn compile_choreo_rules(
    rules: &[RequirePriorRule],
    tok_offsets: &[i32],
    tok_bytes: &[u8],
    vocab_size: usize,
    max_dfa_states: usize,
    soft_penalty: f32,
) -> Result<Vec<CompiledChoreoRule>, String> {
    if rules.len() > MAX_CHOREO_RULES {
        return Err(format!(
            "require_prior: at most {MAX_CHOREO_RULES} rules supported (got {})",
            rules.len()
        ));
    }
    let w = (vocab_size + 31) / 32;
    let mut compiled = Vec::with_capacity(rules.len());
    for rule in rules {
        let prior_pats = normalize_policy(&rule.prior);
        let prior_dfa = compile_dfa(&prior_pats, max_dfa_states, true)
            .map_err(|e| format!("require_prior[{}].prior: {e}", rule.id))?;

        let block_pats = normalize_policy(&rule.block);
        let block_dfa = compile_dfa(&block_pats, max_dfa_states, true)
            .map_err(|e| format!("require_prior[{}].block: {e}", rule.id))?;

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
        .map_err(|e| format!("require_prior[{}].block: {e}", rule.id))?;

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

        compiled.push(CompiledChoreoRule {
            id: rule.id.clone(),
            scope: rule.scope,
            action: rule.action,
            prior_num_states: prior_dfa.num_states as i32,
            prior_start_text: prior_dfa.start_text as i32,
            prior_delta: prior_dfa.delta,
            prior_accept: prior_dfa.accept,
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

/// Advance choreography state across a single committed token's bytes.
/// When `is_prompt` is `true`, only rules with `scope == ChoreoScope::PromptAndOutput`
/// update their prerequisite detectors (and `block_states` are not advanced on prompt).
#[inline]
pub fn accept_choreo_token(
    rules: &[CompiledChoreoRule],
    tok_offsets: &[i32],
    tok_bytes: &[u8],
    vocab_size: i32,
    state: &mut ChoreoState,
    token_id: i32,
    is_prompt: bool,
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

    let n = rules.len().min(MAX_CHOREO_RULES);
    for r in 0..n {
        if ((state.latches >> r) & 1) != 0 {
            continue; // Already unlocked!
        }
        let rule = &rules[r];
        if rule.scope != ChoreoScope::External {
            if is_prompt && rule.scope != ChoreoScope::PromptAndOutput {
                continue;
            }

            // Advance prerequisite DFA; if it hits an accept state, latch bit r -> 1!
            let mut qp = state.prior_states[r];
            if qp < 0 || qp >= rule.prior_num_states {
                qp = rule.prior_start_text;
            }
            let mut unlocked = false;
            for &byte in piece {
                qp = rule.prior_delta[(qp as usize) * 256 + (byte as usize)];
                if rule.prior_accept[qp as usize] != 0 {
                    unlocked = true;
                    break;
                }
            }
            state.prior_states[r] = qp;
            if unlocked {
                state.latches |= 1u32 << r;
                state.unlock_count += 1;
                continue;
            }
        } else if is_prompt {
            continue;
        }

        // Still locked: advance guarded-action DFA on generated output tokens.
        if !is_prompt {
            let mut qb = state.block_states[r];
            if qb < 0 || qb >= rule.block_num_states {
                qb = rule.block_start_text;
            }
            for &byte in piece {
                qb = rule.block_delta[(qb as usize) * 256 + (byte as usize)];
            }
            state.block_states[r] = qb;
        }
    }
}

/// Apply all currently-locked `require_prior` ban masks in-place to `logits`.
/// Returns the number of tokens masked.
pub fn apply_choreo_dense_f32(
    rules: &[CompiledChoreoRule],
    num_words: usize,
    vocab_size: usize,
    state: &ChoreoState,
    logits: &mut [f32],
    need_unmask_backup: bool,
    saved: &mut Vec<(usize, f32)>,
) -> usize {
    if rules.is_empty() {
        return 0;
    }
    let v = vocab_size.min(logits.len());
    let w_count = (v + 31) / 32;
    let n = rules.len().min(MAX_CHOREO_RULES);
    let mut masked = 0usize;

    for r in 0..n {
        if ((state.latches >> r) & 1) != 0 {
            continue; // Prerequisite satisfied -> rule unlocked!
        }
        let rule = &rules[r];
        let qb = state.block_states[r];
        if qb < 0 || qb >= rule.block_num_states {
            continue;
        }
        let row_start = (qb as usize) * num_words;
        let row_bits = &rule.block_ban_bits[row_start..row_start + w_count];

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
                        if need_unmask_backup {
                            saved.push((tid, old_val));
                        }
                        logits[tid] = f32::NEG_INFINITY;
                        masked += 1;
                    }
                }
                word &= word - 1;
            }
        }
    }
    masked
}

/// Check if a token is banned by any currently-locked `require_prior` rule.
#[inline]
pub fn is_choreo_banned(
    rules: &[CompiledChoreoRule],
    num_words: usize,
    vocab_size: i32,
    state: &ChoreoState,
    token_id: i32,
) -> bool {
    if rules.is_empty() || token_id < 0 || token_id >= vocab_size {
        return false;
    }
    let uid = token_id as usize;
    let w_idx = uid >> 5;
    let bit = 1u32 << (uid & 31);
    let n = rules.len().min(MAX_CHOREO_RULES);
    for r in 0..n {
        if ((state.latches >> r) & 1) != 0 {
            continue;
        }
        let rule = &rules[r];
        let qb = state.block_states[r];
        if qb < 0 || qb >= rule.block_num_states {
            continue;
        }
        if (rule.block_ban_bits[(qb as usize) * num_words + w_idx] & bit) != 0 {
            return true;
        }
    }
    false
}

/// Serialize compiled choreography rules into a little-endian byte stream (for `.lgb`).
/// Emits `CHR1` when all rules use default `Mask` recovery (100% v0.3-v0.5 compatible),
/// or `CHR2` when any rule specifies a non-default recovery action/message.
pub fn serialize_choreo_section(rules: &[CompiledChoreoRule]) -> Vec<u8> {
    let has_recovery = rules.iter().any(|r| r.action != RecoveryAction::Mask);
    let mut out = Vec::new();
    let magic = if has_recovery {
        CHOREO_MAGIC_V2
    } else {
        CHOREO_MAGIC
    };
    out.extend_from_slice(&magic.to_le_bytes());
    out.extend_from_slice(&(rules.len() as u32).to_le_bytes());
    for rule in rules {
        out.extend_from_slice(&(rule.scope as u32).to_le_bytes());
        out.extend_from_slice(&rule.prior_num_states.to_le_bytes());
        out.extend_from_slice(&rule.prior_start_text.to_le_bytes());
        out.extend_from_slice(&rule.block_num_states.to_le_bytes());
        out.extend_from_slice(&rule.block_start_text.to_le_bytes());

        let id_bytes = rule.id.as_bytes();
        out.extend_from_slice(&(id_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(id_bytes);
        while (out.len() & 3) != 0 {
            out.push(0);
        }

        if has_recovery {
            out.extend_from_slice(&(rule.action as u32).to_le_bytes());
        }

        for &v in &rule.prior_delta {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&rule.prior_accept);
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

/// Deserialize compiled choreography rules from a `.lgb` buffer slice.
/// Returns `(rules, bytes_consumed)`.
pub fn deserialize_choreo_section_with_len(
    data: &[u8],
    num_words: usize,
    eos_token_id: i32,
    verify_tables: bool,
) -> Result<(Vec<CompiledChoreoRule>, usize), ()> {
    let mut cur = 0usize;
    let read_u32 = |c: &mut usize| -> Result<u32, ()> {
        if *c + 4 > data.len() {
            return Err(());
        }
        let v = u32::from_le_bytes(data[*c..*c + 4].try_into().unwrap());
        *c += 4;
        Ok(v)
    };
    let read_i32 = |c: &mut usize| -> Result<i32, ()> {
        Ok(read_u32(c)? as i32)
    };

    let magic = read_u32(&mut cur)?;
    let has_recovery = if magic == CHOREO_MAGIC {
        false
    } else if magic == CHOREO_MAGIC_V2 {
        true
    } else {
        return Err(());
    };
    let num_rules = read_u32(&mut cur)? as usize;
    if num_rules == 0 || num_rules > MAX_CHOREO_RULES {
        return Err(());
    }

    let mut rules = Vec::with_capacity(num_rules);
    for _ in 0..num_rules {
        let scope_raw = read_u32(&mut cur)?;
        let scope = match scope_raw {
            0 => ChoreoScope::Output,
            1 => ChoreoScope::PromptAndOutput,
            2 => ChoreoScope::External,
            _ => return Err(()),
        };
        let prior_num_states = read_i32(&mut cur)?;
        let prior_start_text = read_i32(&mut cur)?;
        let block_num_states = read_i32(&mut cur)?;
        let block_start_text = read_i32(&mut cur)?;
        if prior_num_states < 1
            || prior_num_states > 65_536
            || block_num_states < 1
            || block_num_states > 65_536
            || prior_start_text < 0
            || prior_start_text >= prior_num_states
            || block_start_text < 0
            || block_start_text >= block_num_states
        {
            return Err(());
        }

        let id_len = read_u32(&mut cur)? as usize;
        if id_len > 256 || cur + id_len > data.len() {
            return Err(());
        }
        let id = String::from_utf8(data[cur..cur + id_len].to_vec()).map_err(|_| ())?;
        cur += id_len;
        cur = (cur + 3) & !3;

        let action = if has_recovery {
            let act_raw = read_u32(&mut cur)?;
            RecoveryAction::from_u32(act_raw).ok_or(())?
        } else {
            RecoveryAction::Mask
        };

        let sp = prior_num_states as usize;
        let sb = block_num_states as usize;

        let p_delta_bytes = sp.checked_mul(256 * 4).ok_or(())?;
        if cur + p_delta_bytes > data.len() {
            return Err(());
        }
        let mut prior_delta = Vec::with_capacity(sp * 256);
        for ch in data[cur..cur + p_delta_bytes].chunks_exact(4) {
            prior_delta.push(i32::from_le_bytes(ch.try_into().unwrap()));
        }
        cur += p_delta_bytes;

        if cur + sp > data.len() {
            return Err(());
        }
        let prior_accept = data[cur..cur + sp].to_vec();
        cur += sp;
        cur = (cur + 3) & !3;

        let b_delta_bytes = sb.checked_mul(256 * 4).ok_or(())?;
        if cur + b_delta_bytes > data.len() {
            return Err(());
        }
        let mut block_delta = Vec::with_capacity(sb * 256);
        for ch in data[cur..cur + b_delta_bytes].chunks_exact(4) {
            block_delta.push(i32::from_le_bytes(ch.try_into().unwrap()));
        }
        cur += b_delta_bytes;

        if cur + sb > data.len() {
            return Err(());
        }
        let block_accept = data[cur..cur + sb].to_vec();
        cur += sb;
        cur = (cur + 3) & !3;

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
            if prior_delta.iter().any(|&q| q < 0 || q >= prior_num_states)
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

        rules.push(CompiledChoreoRule {
            id,
            scope,
            action,
            prior_num_states,
            prior_start_text,
            prior_delta,
            prior_accept,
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

/// Deserialize compiled choreography rules from a `.lgb` buffer slice.
pub fn deserialize_choreo_section(
    data: &[u8],
    num_words: usize,
    eos_token_id: i32,
    verify_tables: bool,
) -> Result<Vec<CompiledChoreoRule>, ()> {
    deserialize_choreo_section_with_len(data, num_words, eos_token_id, verify_tables)
        .map(|(rules, _)| rules)
}
