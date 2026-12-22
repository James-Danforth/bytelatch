//! Zero-overhead C ABI exported by `bytelatch_core.dll` / `libbytelatch_core.so`.
//!
//! Used directly by Python `ctypes` (zero GIL overhead on raw NumPy/CPU-Torch
//! pointers), C/C++ `llama.cpp` callers, and any FFI consumer.

use std::ffi::CStr;
use std::os::raw::c_char;
use std::path::Path;
use std::slice;

use crate::choreography::{accept_choreo_token, ChoreoState};
use crate::compiler::compile_ban_bits;
use crate::conditionals::{accept_conditional_token, ConditionalState};
use crate::dfa::{compile_dfa, normalize_policy};
use crate::engine::{
    accept_token, accept_tokens, apply_dense_batch_f32, apply_dense_with_telemetry_f32,
    apply_full_f32, apply_sparse_f32, LgApplyOutcome, LgStream,
};
use crate::entropy::{
    apply_entropy_breaker_f32, apply_entropy_breaker_mode_f32, shannon_entropy_nats,
    EntropyConfig, EntropyState,
};
use crate::gguf::{compile_guard_rust, extract_vocab_from_gguf, VocabBytes};
use crate::lgb::{crc32_ieee, DeadEndMode, LgStatus, OwnedGuard};
use crate::packs::ALL_PACKS;
use crate::policy::parse_policy;
use crate::recovery::{GuardMode, RecoveryAction};
use crate::telemetry::{LgEventKind, LgTelemetryCounters, LgTelemetryEvent, TelemetryRing};

/// Opaque handle to an `OwnedGuard` + lock-free `TelemetryRing` on the Rust heap.
pub struct LgGuardHandle {
    inner: OwnedGuard,
    telemetry: TelemetryRing,
}

#[no_mangle]
pub extern "C" fn lg_rust_version() -> u32 {
    1
}

#[no_mangle]
pub unsafe extern "C" fn lg_rust_crc32_ieee(data: *const u8, len: usize) -> u32 {
    if data.is_null() {
        return 0;
    }
    let slice = slice::from_raw_parts(data, len);
    crc32_ieee(slice)
}

/// Multi-threaded (`rayon`) ban-bitmask compiler directly into a caller-allocated
/// `[num_states * ceil(vocab_size / 32)]` `u32` buffer.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_compile_ban_bits(
    delta: *const i32,
    accept: *const u8,
    tok_offsets: *const i32,
    tok_bytes: *const u8,
    total_tok_bytes: usize,
    num_states: usize,
    vocab_size: usize,
    out_ban_bits: *mut u32,
) -> i32 {
    if delta.is_null() || accept.is_null() || tok_offsets.is_null() || out_ban_bits.is_null() {
        return LgStatus::ErrNull as i32;
    }
    if total_tok_bytes > 0 && tok_bytes.is_null() {
        return LgStatus::ErrNull as i32;
    }
    let num_words = (vocab_size + 31) / 32;
    let Some(delta_len) = num_states.checked_mul(256) else {
        return LgStatus::ErrCorruptBounds as i32;
    };
    let Some(ban_len) = num_states.checked_mul(num_words) else {
        return LgStatus::ErrCorruptBounds as i32;
    };
    let delta_s = slice::from_raw_parts(delta, delta_len);
    let accept_s = slice::from_raw_parts(accept, num_states);
    let tok_off_s = slice::from_raw_parts(tok_offsets, vocab_size + 1);
    let tok_bytes_s = if total_tok_bytes == 0 {
        &[]
    } else {
        slice::from_raw_parts(tok_bytes, total_tok_bytes)
    };
    let out_s = slice::from_raw_parts_mut(out_ban_bits, ban_len);

    match compile_ban_bits(
        delta_s,
        accept_s,
        tok_off_s,
        tok_bytes_s,
        num_states,
        vocab_size,
        out_s,
    ) {
        Ok(()) => LgStatus::Ok as i32,
        Err(_) => LgStatus::ErrCorruptBounds as i32,
    }
}

/// Create an opaque Rust `LgGuardHandle` from raw `.lgb` v1 bytes.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_guard_from_lgb(
    buf: *const u8,
    buf_len: usize,
    verify_tables: bool,
    out_status: *mut i32,
) -> *mut LgGuardHandle {
    if buf.is_null() {
        if !out_status.is_null() {
            *out_status = LgStatus::ErrNull as i32;
        }
        return std::ptr::null_mut();
    }
    let data = slice::from_raw_parts(buf, buf_len);
    match OwnedGuard::from_lgb_bytes(data, verify_tables) {
        Ok(guard) => {
            if !out_status.is_null() {
                *out_status = LgStatus::Ok as i32;
            }
            Box::into_raw(Box::new(LgGuardHandle {
                inner: guard,
                telemetry: TelemetryRing::new(false),
            }))
        }
        Err(st) => {
            if !out_status.is_null() {
                *out_status = st as i32;
            }
            std::ptr::null_mut()
        }
    }
}

/// Create an opaque Rust `LgGuardHandle` directly from caller arrays (copies once into Rust heap).
#[no_mangle]
pub unsafe extern "C" fn lg_rust_guard_new(
    num_states: i32,
    vocab_size: i32,
    total_tok_bytes: i32,
    start_text: i32,
    start_mid: i32,
    eos_token_id: i32,
    on_dead_end: i32,
    allow_opt_out: bool,
    delta: *const i32,
    accept: *const u8,
    tok_offsets: *const i32,
    tok_bytes: *const u8,
    ban_bits: *const u32,
) -> *mut LgGuardHandle {
    if num_states < 1
        || vocab_size < 1
        || total_tok_bytes < 0
        || delta.is_null()
        || accept.is_null()
        || tok_offsets.is_null()
        || ban_bits.is_null()
    {
        return std::ptr::null_mut();
    }
    if total_tok_bytes > 0 && tok_bytes.is_null() {
        return std::ptr::null_mut();
    }
    let s = num_states as usize;
    let v = vocab_size as usize;
    let w = (v + 31) / 32;
    let n = total_tok_bytes as usize;

    let guard = OwnedGuard {
        num_states,
        vocab_size,
        num_words: w as i32,
        total_tok_bytes,
        start_text,
        start_mid,
        eos_token_id,
        on_dead_end: if on_dead_end != 0 {
            DeadEndMode::Unmask
        } else {
            DeadEndMode::Eos
        },
        allow_opt_out,
        mode: GuardMode::Enforce,
        block_action: RecoveryAction::Mask,
        entropy: EntropyConfig::default(),
        entropy_action: RecoveryAction::ForceEos,
        soft_penalty: 0.0,
        choreo_rules: Vec::new(),
        conditional_rules: Vec::new(),
        policy_sha256_16: [0u8; 16],
        vocab_sha256_16: [0u8; 16],
        delta: slice::from_raw_parts(delta, s * 256).to_vec(),
        accept: slice::from_raw_parts(accept, s).to_vec(),
        tok_offsets: slice::from_raw_parts(tok_offsets, v + 1).to_vec(),
        tok_bytes: if n == 0 {
            Vec::new()
        } else {
            slice::from_raw_parts(tok_bytes, n).to_vec()
        },
        ban_bits: slice::from_raw_parts(ban_bits, s * w).to_vec(),
        prefix_penalties: Vec::new(),
    };
    Box::into_raw(Box::new(LgGuardHandle {
        inner: guard,
        telemetry: TelemetryRing::new(false),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn lg_rust_guard_free(handle: *mut LgGuardHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn lg_rust_accept_token(
    handle: *const LgGuardHandle,
    state_inout: *mut i32,
    token_id: i32,
) {
    if handle.is_null() || state_inout.is_null() {
        return;
    }
    let mut st = LgStream {
        state: *state_inout,
        dead_end_count: 0,
    };
    accept_token(&(*handle).inner, &mut st, token_id);
    *state_inout = st.state;
}

#[no_mangle]
pub unsafe extern "C" fn lg_rust_accept_tokens(
    handle: *const LgGuardHandle,
    state_inout: *mut i32,
    token_ids: *const i32,
    count: usize,
) {
    if handle.is_null() || state_inout.is_null() || token_ids.is_null() || count == 0 {
        return;
    }
    let ids = slice::from_raw_parts(token_ids, count);
    let mut st = LgStream {
        state: *state_inout,
        dead_end_count: 0,
    };
    accept_tokens(&(*handle).inner, &mut st, ids);
    *state_inout = st.state;
}

#[no_mangle]
pub unsafe extern "C" fn lg_rust_apply_dense_f32(
    handle: *const LgGuardHandle,
    state: i32,
    logits: *mut f32,
    vocab_size: usize,
    dead_end_count_inout: *mut u64,
) -> usize {
    if handle.is_null() || logits.is_null() || vocab_size == 0 {
        return 0;
    }
    let mut st = LgStream {
        state,
        dead_end_count: if dead_end_count_inout.is_null() {
            0
        } else {
            *dead_end_count_inout
        },
    };
    let logits_s = slice::from_raw_parts_mut(logits, vocab_size);
    let masked = apply_dense_with_telemetry_f32(
        &(*handle).inner,
        &mut st,
        None,
        Some(&(*handle).telemetry),
        0,
        logits_s,
    );
    if !dead_end_count_inout.is_null() {
        *dead_end_count_inout = st.dead_end_count;
    }
    masked
}

#[no_mangle]
pub unsafe extern "C" fn lg_rust_apply_dense_batch_f32(
    handle: *const LgGuardHandle,
    row_states: *const i32,
    logits: *mut f32,
    num_rows: usize,
    vocab_size: usize,
    row_stride: usize,
    dead_end_count_inout: *mut u64,
) {
    if handle.is_null() || row_states.is_null() || logits.is_null() || num_rows == 0 {
        return;
    }
    let states_s = slice::from_raw_parts(row_states, num_rows);
    let Some(total_elems) = num_rows.checked_mul(row_stride) else {
        return;
    };
    let logits_s = slice::from_raw_parts_mut(logits, total_elems);
    let added = apply_dense_batch_f32(
        &(*handle).inner,
        states_s,
        logits_s,
        vocab_size,
        row_stride,
    );
    if !dead_end_count_inout.is_null() {
        *dead_end_count_inout += added;
    }
}

#[no_mangle]
pub unsafe extern "C" fn lg_rust_apply_sparse_f32(
    handle: *const LgGuardHandle,
    state: i32,
    ids: *mut i32,
    logits: *mut f32,
    count: usize,
    dead_end_count_inout: *mut u64,
) -> bool {
    if handle.is_null() || ids.is_null() || logits.is_null() || count == 0 {
        return false;
    }
    let mut st = LgStream {
        state,
        dead_end_count: if dead_end_count_inout.is_null() {
            0
        } else {
            *dead_end_count_inout
        },
    };
    let ids_s = slice::from_raw_parts_mut(ids, count);
    let logits_s = slice::from_raw_parts_mut(logits, count);
    let modified = apply_sparse_f32(&(*handle).inner, &mut st, ids_s, logits_s);
    if !dead_end_count_inout.is_null() {
        *dead_end_count_inout = st.dead_end_count;
    }
    modified
}

/// Owned byte buffer returned across FFI (freed via `lg_rust_bytes_free`).
#[repr(C)]
pub struct LgByteBuf {
    pub ptr: *mut u8,
    pub len: usize,
    pub cap: usize,
}

#[no_mangle]
pub unsafe extern "C" fn lg_rust_bytes_free(buf: LgByteBuf) {
    if !buf.ptr.is_null() && buf.cap > 0 {
        drop(Vec::from_raw_parts(buf.ptr, buf.len, buf.cap));
    }
}

/// Full end-to-end Rust compile: `guard.yml` text + `.gguf` file path -> `.lgb` v1 bytes!
/// Runs policy parse + byte-DFA + Hopcroft minimisation + GGUF header read + rayon ban_bits
/// entirely inside Rust (~15-25 ms for Qwen2.5 151,936 tokens).
#[no_mangle]
pub unsafe extern "C" fn lg_rust_compile_yaml_gguf_to_lgb(
    policy_yaml: *const c_char,
    gguf_path: *const c_char,
    vocab_size_override: i32,
    eos_override: i32,
    out_buf: *mut LgByteBuf,
    out_err: *mut LgByteBuf,
) -> i32 {
    let write_err = |msg: String| {
        if !out_err.is_null() {
            let mut v = msg.into_bytes();
            let b = LgByteBuf {
                ptr: v.as_mut_ptr(),
                len: v.len(),
                cap: v.capacity(),
            };
            std::mem::forget(v);
            *out_err = b;
        }
    };
    if policy_yaml.is_null() || gguf_path.is_null() || out_buf.is_null() {
        write_err("null pointer passed to lg_rust_compile_yaml_gguf_to_lgb".to_string());
        return LgStatus::ErrNull as i32;
    }
    let Ok(yaml_str) = CStr::from_ptr(policy_yaml).to_str() else {
        write_err("policy_yaml is not valid UTF-8".to_string());
        return LgStatus::ErrCorruptBounds as i32;
    };
    let Ok(gguf_str) = CStr::from_ptr(gguf_path).to_str() else {
        write_err("gguf_path is not valid UTF-8".to_string());
        return LgStatus::ErrCorruptBounds as i32;
    };

    let policy = match parse_policy(yaml_str, None) {
        Ok(p) => p,
        Err(e) => {
            write_err(e);
            return LgStatus::ErrCorruptBounds as i32;
        }
    };
    let vocab_ov = if vocab_size_override > 0 {
        Some(vocab_size_override as usize)
    } else {
        None
    };
    let eos_ov = if eos_override >= 0 {
        Some(eos_override)
    } else {
        None
    };
    let vocab = match extract_vocab_from_gguf(Path::new(gguf_str), vocab_ov, eos_ov) {
        Ok(v) => v,
        Err(e) => {
            write_err(e);
            return LgStatus::ErrIo as i32;
        }
    };
    let guard = match compile_guard_rust(&policy, &vocab) {
        Ok(g) => g,
        Err(e) => {
            write_err(e);
            return LgStatus::ErrCorruptBounds as i32;
        }
    };
    let mut lgb = guard.to_lgb_bytes();
    let res = LgByteBuf {
        ptr: lgb.as_mut_ptr(),
        len: lgb.len(),
        cap: lgb.capacity(),
    };
    std::mem::forget(lgb);
    *out_buf = res;
    LgStatus::Ok as i32
}

/// Compile `guard.yml` text + caller-provided CSR token bytes (e.g. from HuggingFace/vLLM)
/// into `.lgb` v1 bytes 100% inside Rust.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_compile_yaml_vocab_to_lgb(
    policy_yaml: *const c_char,
    tok_offsets: *const i32,
    tok_bytes: *const u8,
    total_tok_bytes: usize,
    vocab_size: usize,
    eos_token_id: i32,
    out_buf: *mut LgByteBuf,
    out_err: *mut LgByteBuf,
) -> i32 {
    let write_err = |msg: String| {
        if !out_err.is_null() {
            let mut v = msg.into_bytes();
            let b = LgByteBuf {
                ptr: v.as_mut_ptr(),
                len: v.len(),
                cap: v.capacity(),
            };
            std::mem::forget(v);
            *out_err = b;
        }
    };
    if policy_yaml.is_null() || tok_offsets.is_null() || out_buf.is_null() {
        write_err("null pointer passed to lg_rust_compile_yaml_vocab_to_lgb".to_string());
        return LgStatus::ErrNull as i32;
    }
    if total_tok_bytes > 0 && tok_bytes.is_null() {
        write_err("null tok_bytes with total_tok_bytes > 0".to_string());
        return LgStatus::ErrNull as i32;
    }
    let Ok(yaml_str) = CStr::from_ptr(policy_yaml).to_str() else {
        write_err("policy_yaml is not valid UTF-8".to_string());
        return LgStatus::ErrCorruptBounds as i32;
    };
    let policy = match parse_policy(yaml_str, None) {
        Ok(p) => p,
        Err(e) => {
            write_err(e);
            return LgStatus::ErrCorruptBounds as i32;
        }
    };
    let vocab = VocabBytes {
        vocab_size,
        eos_token_id,
        special_count: 0,
        tok_offsets: slice::from_raw_parts(tok_offsets, vocab_size + 1).to_vec(),
        tok_bytes: if total_tok_bytes == 0 {
            Vec::new()
        } else {
            slice::from_raw_parts(tok_bytes, total_tok_bytes).to_vec()
        },
    };
    let guard = match compile_guard_rust(&policy, &vocab) {
        Ok(g) => g,
        Err(e) => {
            write_err(e);
            return LgStatus::ErrCorruptBounds as i32;
        }
    };
    let mut lgb = guard.to_lgb_bytes();
    let res = LgByteBuf {
        ptr: lgb.as_mut_ptr(),
        len: lgb.len(),
        cap: lgb.capacity(),
    };
    std::mem::forget(lgb);
    *out_buf = res;
    LgStatus::Ok as i32
}

/// Validate `guard.yml` text in Rust; returns `allow_opt_out` via `out_allow_opt_out` and DFA state count.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_check_yaml(
    policy_yaml: *const c_char,
    out_dfa_states: *mut i32,
    out_allow_opt_out: *mut bool,
    out_err: *mut LgByteBuf,
) -> i32 {
    let write_err = |msg: String| {
        if !out_err.is_null() {
            let mut v = msg.into_bytes();
            let b = LgByteBuf {
                ptr: v.as_mut_ptr(),
                len: v.len(),
                cap: v.capacity(),
            };
            std::mem::forget(v);
            *out_err = b;
        }
    };
    if policy_yaml.is_null() {
        write_err("null policy_yaml".to_string());
        return LgStatus::ErrNull as i32;
    }
    let Ok(yaml_str) = CStr::from_ptr(policy_yaml).to_str() else {
        write_err("policy_yaml is not valid UTF-8".to_string());
        return LgStatus::ErrCorruptBounds as i32;
    };
    let policy = match parse_policy(yaml_str, None) {
        Ok(p) => p,
        Err(e) => {
            write_err(e);
            return LgStatus::ErrCorruptBounds as i32;
        }
    };
    let patterns = normalize_policy(&policy.block);
    let dfa = match compile_dfa(&patterns, policy.limits.max_dfa_states, true) {
        Ok(d) => d,
        Err(e) => {
            write_err(e);
            return LgStatus::ErrCorruptBounds as i32;
        }
    };
    if !out_dfa_states.is_null() {
        *out_dfa_states = dfa.num_states as i32;
    }
    if !out_allow_opt_out.is_null() {
        *out_allow_opt_out = policy.allow_opt_out;
    }
    LgStatus::Ok as i32
}

/// Check whether `text` contains any banned pattern under `policy_yaml` (pure Rust).
#[no_mangle]
pub unsafe extern "C" fn lg_rust_contains_banned_yaml(
    policy_yaml: *const c_char,
    text: *const u8,
    text_len: usize,
) -> i32 {
    if policy_yaml.is_null() || (text_len > 0 && text.is_null()) {
        return -1;
    }
    let Ok(yaml_str) = CStr::from_ptr(policy_yaml).to_str() else {
        return -1;
    };
    let Ok(policy) = parse_policy(yaml_str, None) else {
        return -1;
    };
    let patterns = normalize_policy(&policy.block);
    let Ok(dfa) = compile_dfa(&patterns, policy.limits.max_dfa_states, true) else {
        return -1;
    };
    let bytes = if text_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(text, text_len)
    };
    if dfa.contains_banned(bytes) {
        1
    } else {
        0
    }
}

/// Query metadata fields from an opaque Rust `LgGuardHandle`.
#[repr(C)]
pub struct LgGuardInfo {
    pub num_states: i32,
    pub vocab_size: i32,
    pub num_words: i32,
    pub total_tok_bytes: i32,
    pub start_text: i32,
    pub start_mid: i32,
    pub eos_token_id: i32,
    pub on_dead_end: i32,
    pub allow_opt_out: bool,
    pub entropy_enabled: bool,
    pub max_entropy_nats: f32,
    pub entropy_unit: i32,
    pub entropy_window: u32,
    pub entropy_min_tokens: u32,
    pub num_choreo_rules: u32,
    pub soft_penalty: f32,
    pub policy_sha256_16: [u8; 16],
    pub log_only: bool,
    pub num_conditional_rules: u32,
    pub block_recovery_action: u32,
    pub entropy_recovery_action: u32,
}

#[no_mangle]
pub unsafe extern "C" fn lg_rust_guard_info(
    handle: *const LgGuardHandle,
    out_info: *mut LgGuardInfo,
) -> i32 {
    if handle.is_null() || out_info.is_null() {
        return LgStatus::ErrNull as i32;
    }
    let g = &(*handle).inner;
    *out_info = LgGuardInfo {
        num_states: g.num_states,
        vocab_size: g.vocab_size,
        num_words: g.num_words,
        total_tok_bytes: g.total_tok_bytes,
        start_text: g.start_text,
        start_mid: g.start_mid,
        eos_token_id: g.eos_token_id,
        on_dead_end: g.on_dead_end as i32,
        allow_opt_out: g.allow_opt_out,
        entropy_enabled: g.entropy.enabled,
        max_entropy_nats: g.entropy.max_entropy_nats,
        entropy_unit: g.entropy.unit as i32,
        entropy_window: g.entropy.window_tokens,
        entropy_min_tokens: g.entropy.min_output_tokens,
        num_choreo_rules: g.choreo_rules.len() as u32,
        soft_penalty: g.soft_penalty,
        policy_sha256_16: g.policy_sha256_16,
        log_only: g.mode == GuardMode::LogOnly,
        num_conditional_rules: g.conditional_rules.len() as u32,
        block_recovery_action: g.block_action as u32,
        entropy_recovery_action: g.entropy_action as u32,
    };
    LgStatus::Ok as i32
}

/// Compute exact Shannon entropy in nats over a raw `float32` logits slice.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_shannon_entropy_nats(
    logits: *const f32,
    vocab_size: usize,
) -> f32 {
    if logits.is_null() || vocab_size == 0 {
        return 0.0;
    }
    shannon_entropy_nats(slice::from_raw_parts(logits, vocab_size))
}

/// Evaluate rolling entropy breaker on `logits` using the guard's `EntropyConfig`.
/// Updates `entropy_state` in-place; returns `true` if EOS was forced.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_entropy_step_f32(
    handle: *const LgGuardHandle,
    entropy_state: *mut EntropyState,
    logits: *mut f32,
    vocab_size: usize,
) -> bool {
    if handle.is_null() || entropy_state.is_null() || logits.is_null() || vocab_size == 0 {
        return false;
    }
    let g = &(*handle).inner;
    let logits_s = slice::from_raw_parts_mut(logits, vocab_size);
    let tripped = apply_entropy_breaker_f32(&g.entropy, &mut *entropy_state, g.eos_token_id, logits_s);
    if tripped {
        let scaled = ((*entropy_state).rolling_mean_nats * 1000.0) as i32;
        (*handle)
            .telemetry
            .record(LgEventKind::EntropyTrip, 0, g.eos_token_id, scaled);
    }
    tripped
}

/// Query whether `(state, token_id)` is banned in an opaque Rust `LgGuardHandle`.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_is_banned(
    handle: *const LgGuardHandle,
    state: i32,
    token_id: i32,
) -> bool {
    if handle.is_null() {
        return false;
    }
    let g = &(*handle).inner;
    if state < 0 || state >= g.num_states || token_id < 0 || token_id >= g.vocab_size {
        return false;
    }
    let w = g.num_words as usize;
    let uid = token_id as usize;
    ((g.ban_bits[(state as usize) * w + (uid >> 5)] >> (uid & 31)) & 1) != 0
}

/// Export an opaque Rust `LgGuardHandle` back to `.lgb` v1 bytes (for GPU upload or saving to disk).
#[no_mangle]
pub unsafe extern "C" fn lg_rust_guard_to_lgb(
    handle: *const LgGuardHandle,
    out_buf: *mut LgByteBuf,
) -> i32 {
    if handle.is_null() || out_buf.is_null() {
        return LgStatus::ErrNull as i32;
    }
    let mut lgb = (*handle).inner.to_lgb_bytes();
    let res = LgByteBuf {
        ptr: lgb.as_mut_ptr(),
        len: lgb.len(),
        cap: lgb.capacity(),
    };
    std::mem::forget(lgb);
    *out_buf = res;
    LgStatus::Ok as i32
}

/// Reset a `ChoreoState` to initial start states & zero latches for `handle`.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_choreo_reset(
    handle: *const LgGuardHandle,
    choreo_state: *mut ChoreoState,
) {
    if handle.is_null() || choreo_state.is_null() {
        return;
    }
    (*choreo_state).reset_for_rules(&(*handle).inner.choreo_rules);
}

/// Reset per-turn choreography DFA cursors while preserving unlocked `latches`.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_choreo_reset_turn(
    handle: *const LgGuardHandle,
    choreo_state: *mut ChoreoState,
) {
    if handle.is_null() || choreo_state.is_null() {
        return;
    }
    (*choreo_state).reset_turn(&(*handle).inner.choreo_rules);
}

/// Advance `ChoreoState` across a single committed token (`is_prompt` distinguishes prompt vs output).
#[no_mangle]
pub unsafe extern "C" fn lg_rust_choreo_accept_token(
    handle: *const LgGuardHandle,
    choreo_state: *mut ChoreoState,
    token_id: i32,
    is_prompt: bool,
) {
    if handle.is_null() || choreo_state.is_null() {
        return;
    }
    let g = &(*handle).inner;
    let before = (*choreo_state).latches;
    accept_choreo_token(
        &g.choreo_rules,
        &g.tok_offsets,
        &g.tok_bytes,
        g.vocab_size,
        &mut *choreo_state,
        token_id,
        is_prompt,
    );
    let mut newly = (*choreo_state).latches & !before;
    while newly != 0 {
        let r = newly.trailing_zeros() as i32;
        (*handle)
            .telemetry
            .record(LgEventKind::ChoreoUnlock, 0, r, if is_prompt { 1 } else { 0 });
        newly &= newly - 1;
    }
}

/// Advance `ChoreoState` across a slice of committed token IDs.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_choreo_accept_tokens(
    handle: *const LgGuardHandle,
    choreo_state: *mut ChoreoState,
    token_ids: *const i32,
    count: usize,
    is_prompt: bool,
) {
    if handle.is_null() || choreo_state.is_null() || token_ids.is_null() || count == 0 {
        return;
    }
    let g = &(*handle).inner;
    let ids = slice::from_raw_parts(token_ids, count);
    let cst = &mut *choreo_state;
    let before = cst.latches;
    for &tid in ids {
        accept_choreo_token(
            &g.choreo_rules,
            &g.tok_offsets,
            &g.tok_bytes,
            g.vocab_size,
            cst,
            tid,
            is_prompt,
        );
    }
    let mut newly = cst.latches & !before;
    while newly != 0 {
        let r = newly.trailing_zeros() as i32;
        (*handle)
            .telemetry
            .record(LgEventKind::ChoreoUnlock, 0, r, if is_prompt { 1 } else { 0 });
        newly &= newly - 1;
    }
}

/// Apply base `block:` AND currently-locked `require_prior` ban masks in-place to `logits`.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_apply_dense_choreo_f32(
    handle: *const LgGuardHandle,
    state: i32,
    choreo_state: *const ChoreoState,
    logits: *mut f32,
    vocab_size: usize,
    dead_end_count_inout: *mut u64,
) -> usize {
    if handle.is_null() || logits.is_null() || vocab_size == 0 {
        return 0;
    }
    let mut st = LgStream {
        state,
        dead_end_count: if dead_end_count_inout.is_null() {
            0
        } else {
            *dead_end_count_inout
        },
    };
    let logits_s = slice::from_raw_parts_mut(logits, vocab_size);
    let choreo_opt = if choreo_state.is_null() {
        None
    } else {
        Some(&*choreo_state)
    };
    let masked = apply_dense_with_telemetry_f32(
        &(*handle).inner,
        &mut st,
        choreo_opt,
        Some(&(*handle).telemetry),
        0,
        logits_s,
    );
    if !dead_end_count_inout.is_null() {
        *dead_end_count_inout = st.dead_end_count;
    }
    masked
}

/// Return the UTF-8 rule `id` string for `require_prior[rule_idx]` (freed via `lg_rust_bytes_free`).
#[no_mangle]
pub unsafe extern "C" fn lg_rust_choreo_rule_id(
    handle: *const LgGuardHandle,
    rule_idx: usize,
    out_buf: *mut LgByteBuf,
) -> i32 {
    if handle.is_null() || out_buf.is_null() {
        return LgStatus::ErrNull as i32;
    }
    let rules = &(*handle).inner.choreo_rules;
    if rule_idx >= rules.len() {
        return LgStatus::ErrCorruptBounds as i32;
    }
    let mut bytes = rules[rule_idx].id.as_bytes().to_vec();
    let res = LgByteBuf {
        ptr: bytes.as_mut_ptr(),
        len: bytes.len(),
        cap: bytes.capacity(),
    };
    std::mem::forget(bytes);
    *out_buf = res;
    LgStatus::Ok as i32
}

/// Programmatically unlock (`unlocked=true`) or re-lock (`unlocked=false`) a `require_prior` rule.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_choreo_set_latch(
    handle: *const LgGuardHandle,
    choreo_state: *mut ChoreoState,
    rule_idx: usize,
    unlocked: bool,
) -> i32 {
    if handle.is_null() || choreo_state.is_null() {
        return LgStatus::ErrNull as i32;
    }
    if (*choreo_state).set_latch(&(*handle).inner.choreo_rules, rule_idx, unlocked) {
        (*handle).telemetry.record(
            if unlocked {
                LgEventKind::ChoreoUnlock
            } else {
                LgEventKind::ChoreoLock
            },
            0,
            rule_idx as i32,
            2, // external
        );
        LgStatus::Ok as i32
    } else {
        LgStatus::ErrCorruptBounds as i32
    }
}

/// Enable or disable lock-free telemetry ring recording on `handle`.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_telemetry_set_enabled(
    handle: *const LgGuardHandle,
    enabled: bool,
) {
    if !handle.is_null() {
        (*handle).telemetry.set_enabled(enabled);
    }
}

/// Drain up to `max_events` pending events from `handle`'s ring buffer.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_telemetry_drain(
    handle: *const LgGuardHandle,
    out_events: *mut LgTelemetryEvent,
    max_events: usize,
) -> usize {
    if handle.is_null() || out_events.is_null() || max_events == 0 {
        return 0;
    }
    let slice = slice::from_raw_parts_mut(out_events, max_events);
    (*handle).telemetry.drain(slice)
}

/// Read a consistent snapshot of `handle`'s atomic telemetry counters.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_telemetry_counters(
    handle: *const LgGuardHandle,
    out_counters: *mut LgTelemetryCounters,
) {
    if handle.is_null() || out_counters.is_null() {
        return;
    }
    *out_counters = (*handle).telemetry.counters();
}

/// Reset telemetry counters and discard pending ring entries.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_telemetry_reset(handle: *const LgGuardHandle) {
    if !handle.is_null() {
        (*handle).telemetry.reset();
    }
}

/// Reset a `ConditionalState` for `handle`.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_cond_reset(
    handle: *const LgGuardHandle,
    cond_state: *mut ConditionalState,
) {
    if !handle.is_null() && !cond_state.is_null() {
        (*cond_state).reset_for_rules(&(*handle).inner.conditional_rules);
    }
}

/// Advance `ConditionalState` across a single committed token.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_cond_accept_token(
    handle: *const LgGuardHandle,
    cond_state: *mut ConditionalState,
    token_id: i32,
) {
    if handle.is_null() || cond_state.is_null() {
        return;
    }
    let g = &(*handle).inner;
    accept_conditional_token(
        &g.conditional_rules,
        &g.tok_offsets,
        &g.tok_bytes,
        g.vocab_size,
        &mut *cond_state,
        token_id,
    );
}

/// Advance `ConditionalState` across a slice of committed tokens.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_cond_accept_tokens(
    handle: *const LgGuardHandle,
    cond_state: *mut ConditionalState,
    token_ids: *const i32,
    count: usize,
) {
    if handle.is_null() || cond_state.is_null() || token_ids.is_null() || count == 0 {
        return;
    }
    let g = &(*handle).inner;
    let ids = slice::from_raw_parts(token_ids, count);
    let cst = &mut *cond_state;
    for &tid in ids {
        accept_conditional_token(
            &g.conditional_rules,
            &g.tok_offsets,
            &g.tok_bytes,
            g.vocab_size,
            cst,
            tid,
        );
    }
}

/// Return UTF-8 rule `id` for `conditionals[rule_idx]`.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_cond_rule_id(
    handle: *const LgGuardHandle,
    rule_idx: usize,
    out_buf: *mut LgByteBuf,
) -> i32 {
    if handle.is_null() || out_buf.is_null() {
        return LgStatus::ErrNull as i32;
    }
    let rules = &(*handle).inner.conditional_rules;
    if rule_idx >= rules.len() {
        return LgStatus::ErrCorruptBounds as i32;
    }
    let mut bytes = rules[rule_idx].id.as_bytes().to_vec();
    let res = LgByteBuf {
        ptr: bytes.as_mut_ptr(),
        len: bytes.len(),
        cap: bytes.capacity(),
    };
    std::mem::forget(bytes);
    *out_buf = res;
    LgStatus::Ok as i32
}

/// Full v0.6 dense `f32` apply supporting log-only mode, recovery actions, choreo, and conditionals.
/// `log_only_override`: -1 = use policy mode, 0 = force enforce, 1 = force log_only.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_apply_full_f32(
    handle: *const LgGuardHandle,
    state: i32,
    choreo_state: *const ChoreoState,
    cond_state: *mut ConditionalState,
    stream_idx: u32,
    log_only_override: i32,
    logits: *mut f32,
    vocab_size: usize,
    dead_end_count_inout: *mut u64,
    out_outcome: *mut LgApplyOutcome,
) {
    if handle.is_null() || logits.is_null() || vocab_size == 0 {
        return;
    }
    let mut st = LgStream {
        state,
        dead_end_count: if dead_end_count_inout.is_null() {
            0
        } else {
            *dead_end_count_inout
        },
    };
    let logits_s = slice::from_raw_parts_mut(logits, vocab_size);
    let choreo_opt = if choreo_state.is_null() {
        None
    } else {
        Some(&*choreo_state)
    };
    let cond_opt = if cond_state.is_null() {
        None
    } else {
        Some(&mut *cond_state)
    };
    let lo_ov = match log_only_override {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    };
    let outcome = apply_full_f32(
        &(*handle).inner,
        &mut st,
        choreo_opt,
        cond_opt,
        Some(&(*handle).telemetry),
        stream_idx,
        lo_ov,
        logits_s,
    );
    if !dead_end_count_inout.is_null() {
        *dead_end_count_inout = st.dead_end_count;
    }
    if !out_outcome.is_null() {
        *out_outcome = outcome;
    }
}

/// Evaluate rolling entropy breaker with v0.6 `log_only` awareness.
/// Returns `true` if threshold tripped.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_entropy_step_v06_f32(
    handle: *const LgGuardHandle,
    entropy_state: *mut EntropyState,
    stream_idx: u32,
    log_only_override: i32,
    logits: *mut f32,
    vocab_size: usize,
) -> bool {
    if handle.is_null() || entropy_state.is_null() || logits.is_null() || vocab_size == 0 {
        return false;
    }
    let g = &(*handle).inner;
    let logits_s = slice::from_raw_parts_mut(logits, vocab_size);
    let lo_ov = match log_only_override {
        0 => false,
        1 => true,
        _ => g.mode == GuardMode::LogOnly,
    };
    let effective_log_only = lo_ov || g.entropy_action == RecoveryAction::LogOnly;
    let force_eos = g.entropy_action == RecoveryAction::ForceEos;
    let tripped = apply_entropy_breaker_mode_f32(
        &g.entropy,
        &mut *entropy_state,
        g.eos_token_id,
        effective_log_only,
        force_eos,
        logits_s,
    );
    if !tripped {
        return false;
    }
    let scaled = ((*entropy_state).rolling_mean_nats * 1000.0) as i32;
    if effective_log_only {
        (*handle)
            .telemetry
            .record(LgEventKind::LogOnlyBlocked, stream_idx, g.eos_token_id, scaled);
    } else {
        (*handle)
            .telemetry
            .record(LgEventKind::EntropyTrip, stream_idx, g.eos_token_id, scaled);
    }
    true
}

fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

unsafe fn write_byte_buf(out_buf: *mut LgByteBuf, bytes: Vec<u8>) {
    let mut v = bytes;
    let b = LgByteBuf {
        ptr: v.as_mut_ptr(),
        len: v.len(),
        cap: v.capacity(),
    };
    std::mem::forget(v);
    *out_buf = b;
}

/// Return a UTF-8 JSON array describing all built-in protection packs and their patterns.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_list_packs_json(out_buf: *mut LgByteBuf) -> i32 {
    if out_buf.is_null() {
        return LgStatus::ErrNull as i32;
    }
    let mut s = String::from("[");
    for (i, pack) in ALL_PACKS.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str("{\"name\":");
        s.push_str(&json_escape_str(pack.name));
        s.push_str(",\"description\":");
        s.push_str(&json_escape_str(pack.description));
        s.push_str(",\"patterns\":[");
        for (j, pat) in pack.patterns.iter().enumerate() {
            if j > 0 {
                s.push(',');
            }
            s.push_str(&json_escape_str(pat));
        }
        s.push_str("]}");
    }
    s.push(']');
    write_byte_buf(out_buf, s.into_bytes());
    LgStatus::Ok as i32
}

/// Parse `policy_yaml` and return JSON metadata (telemetry config, rule IDs, opt-out, sha256).
#[no_mangle]
pub unsafe extern "C" fn lg_rust_policy_meta_json(
    policy_yaml: *const c_char,
    out_buf: *mut LgByteBuf,
    out_err: *mut LgByteBuf,
) -> i32 {
    if policy_yaml.is_null() || out_buf.is_null() {
        if !out_err.is_null() {
            write_byte_buf(out_err, b"null pointer passed to lg_rust_policy_meta_json".to_vec());
        }
        return LgStatus::ErrNull as i32;
    }
    let Ok(yaml_str) = CStr::from_ptr(policy_yaml).to_str() else {
        if !out_err.is_null() {
            write_byte_buf(out_err, b"policy_yaml is not valid UTF-8".to_vec());
        }
        return LgStatus::ErrCorruptBounds as i32;
    };
    let policy = match parse_policy(yaml_str, None) {
        Ok(p) => p,
        Err(e) => {
            if !out_err.is_null() {
                write_byte_buf(out_err, e.into_bytes());
            }
            return LgStatus::ErrCorruptBounds as i32;
        }
    };

    let fp_json = match &policy.telemetry.file_path {
        Some(fp) => json_escape_str(fp),
        None => "null".to_string(),
    };
    let rule_ids_json: Vec<String> = policy
        .require_prior
        .iter()
        .map(|r| json_escape_str(&r.id))
        .collect();
    let json = format!(
        "{{\"version\":{},\"sha256_hex\":{},\"allow_opt_out\":{},\"soft_penalty\":{},\"rule_ids\":[{}],\"telemetry\":{{\"log_level\":{},\"file_path\":{},\"export_interval_ms\":{},\"otel_enabled\":{},\"otel_service_name\":{}}}}}",
        json_escape_str(&policy.version),
        json_escape_str(&policy.sha256_hex),
        policy.allow_opt_out,
        policy.soft_penalty,
        rule_ids_json.join(","),
        json_escape_str(&policy.telemetry.log_level),
        fp_json,
        policy.telemetry.export_interval_ms,
        policy.telemetry.otel_enabled,
        json_escape_str(&policy.telemetry.otel_service_name),
    );
    write_byte_buf(out_buf, json.into_bytes());
    LgStatus::Ok as i32
}

/// Evaluate `text` against `policy_yaml` and return detailed JSON diagnostics.
#[no_mangle]
pub unsafe extern "C" fn lg_rust_explain_yaml_json(
    policy_yaml: *const c_char,
    text: *const u8,
    text_len: usize,
    out_buf: *mut LgByteBuf,
    out_err: *mut LgByteBuf,
) -> i32 {
    if policy_yaml.is_null() || out_buf.is_null() || (text_len > 0 && text.is_null()) {
        if !out_err.is_null() {
            write_byte_buf(out_err, b"null pointer passed to lg_rust_explain_yaml_json".to_vec());
        }
        return LgStatus::ErrNull as i32;
    }
    let Ok(yaml_str) = CStr::from_ptr(policy_yaml).to_str() else {
        if !out_err.is_null() {
            write_byte_buf(out_err, b"policy_yaml is not valid UTF-8".to_vec());
        }
        return LgStatus::ErrCorruptBounds as i32;
    };
    let policy = match parse_policy(yaml_str, None) {
        Ok(p) => p,
        Err(e) => {
            if !out_err.is_null() {
                write_byte_buf(out_err, e.into_bytes());
            }
            return LgStatus::ErrCorruptBounds as i32;
        }
    };
    let bytes = if text_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(text, text_len)
    };
    let patterns = normalize_policy(&policy.block);
    let dfa = match compile_dfa(&patterns, policy.limits.max_dfa_states, true) {
        Ok(d) => d,
        Err(e) => {
            if !out_err.is_null() {
                write_byte_buf(out_err, e.into_bytes());
            }
            return LgStatus::ErrCorruptBounds as i32;
        }
    };
    let end_offsets = dfa.match_end_offsets(bytes);
    let matched = !end_offsets.is_empty();

    let mut matched_patterns = Vec::new();
    for pat in &patterns {
        if let Ok(single_dfa) = compile_dfa(std::slice::from_ref(pat), policy.limits.max_dfa_states, false) {
            if single_dfa.contains_banned(bytes) {
                matched_patterns.push(format!(
                    "{{\"source\":{},\"is_regex\":{}}}",
                    json_escape_str(&pat.source),
                    pat.regex.is_some()
                ));
            }
        }
    }

    let mut choreo_items = Vec::new();
    for rule in &policy.require_prior {
        let scope_str = match rule.scope {
            crate::choreography::ChoreoScope::Output => "output",
            crate::choreography::ChoreoScope::PromptAndOutput => "prompt_and_output",
            crate::choreography::ChoreoScope::External => "external",
        };
        let prior_pats = normalize_policy(&rule.prior);
        let prior_matched = if prior_pats.is_empty() {
            false
        } else {
            compile_dfa(&prior_pats, policy.limits.max_dfa_states, false)
                .map(|d| d.contains_banned(bytes))
                .unwrap_or(false)
        };
        let block_pats = normalize_policy(&rule.block);
        let block_matched = if block_pats.is_empty() {
            false
        } else {
            compile_dfa(&block_pats, policy.limits.max_dfa_states, false)
                .map(|d| d.contains_banned(bytes))
                .unwrap_or(false)
        };
        choreo_items.push(format!(
            "{{\"id\":{},\"scope\":{},\"prior_matched\":{},\"block_matched\":{}}}",
            json_escape_str(&rule.id),
            json_escape_str(scope_str),
            prior_matched,
            block_matched
        ));
    }

    let mut cond_items = Vec::new();
    for crule in &policy.conditionals {
        let enter_dfa = compile_dfa(&normalize_policy(&crule.enter), policy.limits.max_dfa_states, false);
        let exit_dfa = compile_dfa(&normalize_policy(&crule.exit), policy.limits.max_dfa_states, false);
        let block_dfa = compile_dfa(&normalize_policy(&crule.block), policy.limits.max_dfa_states, false);
        let (mut active, mut block_hit) = (false, false);
        if let (Ok(ed), Ok(xd), Ok(bd)) = (enter_dfa, exit_dfa, block_dfa) {
            let mut qe = ed.start_text;
            let mut qx = xd.start_text;
            let mut qb = bd.start_text;
            for &byte in bytes {
                let b = byte as usize;
                if !active {
                    qe = ed.delta[qe * 256 + b] as usize;
                    if ed.accept[qe] != 0 {
                        active = true;
                        qx = xd.start_text;
                        qb = bd.start_text;
                    }
                } else {
                    qx = xd.delta[qx * 256 + b] as usize;
                    qb = bd.delta[qb * 256 + b] as usize;
                    if bd.accept[qb] != 0 {
                        block_hit = true;
                    }
                    if xd.accept[qx] != 0 {
                        active = false;
                        qe = ed.start_text;
                        qb = bd.start_text;
                    }
                }
            }
        }
        cond_items.push(format!(
            "{{\"id\":{},\"active_at_end\":{},\"block_matched\":{}}}",
            json_escape_str(&crule.id),
            active,
            block_hit
        ));
    }

    let offsets_str: Vec<String> = end_offsets.iter().map(|o| o.to_string()).collect();
    let json = format!(
        "{{\"matched\":{},\"match_end_offsets\":[{}],\"matched_patterns\":[{}],\"require_prior\":[{}],\"conditionals\":[{}]}}",
        matched,
        offsets_str.join(","),
        matched_patterns.join(","),
        choreo_items.join(","),
        cond_items.join(","),
    );
    write_byte_buf(out_buf, json.into_bytes());
    LgStatus::Ok as i32
}

/// Return total number of sparse prefix-penalty entries across all DFA states (base + choreo).
#[no_mangle]
pub unsafe extern "C" fn lg_rust_guard_prefix_penalties_len(
    handle: *const LgGuardHandle,
    rule_idx: i32,
) -> usize {
    if handle.is_null() {
        return 0;
    }
    let g = &(*handle).inner;
    let table = if rule_idx < 0 {
        &g.prefix_penalties
    } else if let Some(rule) = g.choreo_rules.get(rule_idx as usize) {
        &rule.block_prefix_penalties
    } else {
        return 0;
    };
    table.iter().map(|row| row.len()).sum()
}

/// Copy sparse prefix-penalty CSR arrays (`offsets[num_states+1]`, `tids[nnz]`, `ratios[nnz]`).
#[no_mangle]
pub unsafe extern "C" fn lg_rust_guard_prefix_penalties_copy(
    handle: *const LgGuardHandle,
    rule_idx: i32,
    out_offsets: *mut i32,
    out_tids: *mut i32,
    out_ratios: *mut f32,
) -> i32 {
    if handle.is_null() || out_offsets.is_null() {
        return LgStatus::ErrNull as i32;
    }
    let g = &(*handle).inner;
    let table = if rule_idx < 0 {
        &g.prefix_penalties
    } else if let Some(rule) = g.choreo_rules.get(rule_idx as usize) {
        &rule.block_prefix_penalties
    } else {
        return LgStatus::ErrCorruptBounds as i32;
    };
    let s = table.len();
    let offsets = slice::from_raw_parts_mut(out_offsets, s + 1);
    let total: usize = table.iter().map(|r| r.len()).sum();
    if total > 0 && (out_tids.is_null() || out_ratios.is_null()) {
        return LgStatus::ErrNull as i32;
    }
    let tids = if total > 0 {
        slice::from_raw_parts_mut(out_tids, total)
    } else {
        &mut []
    };
    let ratios = if total > 0 {
        slice::from_raw_parts_mut(out_ratios, total)
    } else {
        &mut []
    };
    let mut cur = 0usize;
    for (q, row) in table.iter().enumerate() {
        offsets[q] = cur as i32;
        for &(tid, ratio) in row {
            tids[cur] = tid as i32;
            ratios[cur] = ratio;
            cur += 1;
        }
    }
    offsets[s] = cur as i32;
    LgStatus::Ok as i32
}
