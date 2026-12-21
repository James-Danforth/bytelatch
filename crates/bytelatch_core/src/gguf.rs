//! Streaming pure-Rust GGUF v2/v3 vocabulary-to-bytes extractor.
//!
//! Reads only the metadata header at byte 0 of a `.gguf` file (never touching
//! multi-GB model weights) and decodes all token IDs into raw byte pieces in
//! ~5-15 ms for 152k-token models like Qwen2.5 / Llama-3.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use crate::choreography::compile_choreo_rules;
use crate::compiler::{compile_ban_bits, compile_prefix_penalties, compute_state_depths};
use crate::conditionals::compile_conditional_rules;
use crate::dfa::{compile_dfa, normalize_policy};
use crate::lgb::OwnedGuard;
use crate::policy::{sha256, Policy};

#[derive(Debug, Clone)]
pub struct VocabBytes {
    pub vocab_size: usize,
    pub eos_token_id: i32, // -1 if none
    pub special_count: usize,
    pub tok_offsets: Vec<i32>, // [vocab_size + 1]
    pub tok_bytes: Vec<u8>,
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| format!("GGUF EOF: {e}"))?;
    Ok(b[0])
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("GGUF EOF: {e}"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32<R: Read>(r: &mut R) -> Result<i32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("GGUF EOF: {e}"))?;
    Ok(i32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| format!("GGUF EOF: {e}"))?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(r: &mut R) -> Result<Vec<u8>, String> {
    let len = read_u64(r)? as usize;
    if len > 64 * 1024 * 1024 {
        return Err(format!("GGUF string length unreasonably large: {len}"));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| format!("GGUF string EOF: {e}"))?;
    Ok(buf)
}

fn scalar_size(vtype: u32) -> Option<usize> {
    match vtype {
        0 | 1 | 7 => Some(1),  // UINT8, INT8, BOOL
        2 | 3 => Some(2),      // UINT16, INT16
        4 | 5 | 6 => Some(4),  // UINT32, INT32, FLOAT32
        10 | 11 | 12 => Some(8), // UINT64, INT64, FLOAT64
        _ => None,
    }
}

const MAX_GGUF_KV_COUNT: u64 = 1_000_000;
const MAX_GGUF_VOCAB_SIZE: usize = 2_097_152;
const MAX_GGUF_ARRAY_SKIP: u64 = 10_000_000;
const MAX_GGUF_SKIP_DEPTH: usize = 16;

fn skip_gguf_value(r: &mut BufReader<File>, vtype: u32, depth: usize) -> Result<(), String> {
    if depth > MAX_GGUF_SKIP_DEPTH {
        return Err("GGUF metadata nesting depth exceeded limit".to_string());
    }
    if let Some(sz) = scalar_size(vtype) {
        r.seek_relative(sz as i64)
            .map_err(|e| format!("GGUF seek error: {e}"))?;
        return Ok(());
    }
    match vtype {
        8 => {
            // STRING: seek_relative stays inside BufReader's 256 KB buffer with zero OS syscalls!
            let len = read_u64(r)?;
            if len > i64::MAX as u64 {
                return Err(format!("GGUF string skip overflow: {len}"));
            }
            r.seek_relative(len as i64)
                .map_err(|e| format!("GGUF string skip error: {e}"))?;
            Ok(())
        }
        9 => {
            // ARRAY
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if count > MAX_GGUF_ARRAY_SKIP {
                return Err(format!("GGUF array count exceeds limit: {count}"));
            }
            if let Some(sz) = scalar_size(elem_type) {
                let total = count.checked_mul(sz as u64).ok_or("GGUF array overflow")?;
                if total > i64::MAX as u64 {
                    return Err(format!("GGUF array skip overflow: {total}"));
                }
                r.seek_relative(total as i64)
                    .map_err(|e| format!("GGUF array skip error: {e}"))?;
            } else {
                for _ in 0..count {
                    skip_gguf_value(r, elem_type, depth + 1)?;
                }
            }
            Ok(())
        }
        _ => Err(format!("Unsupported GGUF metadata value type: {vtype}")),
    }
}

/// Build the inverse GPT-2 byte-level Unicode table (`char -> u8`).
fn gpt2_unicode_to_byte() -> HashMap<char, u8> {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n: u32 = 0;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut inv = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        if let Some(ch) = char::from_u32(c) {
            inv.insert(ch, b);
        }
    }
    inv
}

fn parse_byte_fallback_token(tok: &[u8]) -> Option<u8> {
    if tok.len() == 6 && tok.starts_with(b"<0x") && tok[5] == b'>' {
        let hi = (tok[3] as char).to_digit(16)?;
        let lo = (tok[4] as char).to_digit(16)?;
        return Some(((hi << 4) | lo) as u8);
    }
    None
}

fn decode_gpt2_token(raw_utf8: &[u8], inv: &HashMap<char, u8>, out: &mut Vec<u8>) {
    if let Ok(s) = std::str::from_utf8(raw_utf8) {
        let start_len = out.len();
        let mut all_mapped = true;
        for ch in s.chars() {
            if let Some(&b) = inv.get(&ch) {
                out.push(b);
            } else {
                all_mapped = false;
                break;
            }
        }
        if !all_mapped {
            out.truncate(start_len);
            out.extend_from_slice(raw_utf8);
        }
    } else {
        out.extend_from_slice(raw_utf8);
    }
}

fn decode_spm_token(raw_utf8: &[u8], ttype: i32, out: &mut Vec<u8>) {
    if ttype == 6 {
        if let Some(b) = parse_byte_fallback_token(raw_utf8) {
            out.push(b);
            return;
        }
    }
    if let Some(b) = parse_byte_fallback_token(raw_utf8) {
        out.push(b);
        return;
    }
    // Replace U+2581 ('▁' = 0xE2 0x96 0x81) with ASCII space 0x20.
    let mut i = 0;
    while i < raw_utf8.len() {
        if i + 2 < raw_utf8.len()
            && raw_utf8[i] == 0xE2
            && raw_utf8[i + 1] == 0x96
            && raw_utf8[i + 2] == 0x81
        {
            out.push(b' ');
            i += 3;
        } else {
            out.push(raw_utf8[i]);
            i += 1;
        }
    }
}

/// Extract raw per-token byte pieces directly from a `.gguf` file header.
pub fn extract_vocab_from_gguf(
    path: &Path,
    vocab_size_override: Option<usize>,
    eos_override: Option<i32>,
) -> Result<VocabBytes, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut r = BufReader::with_capacity(256 * 1024, file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)
        .map_err(|e| format!("{}: failed reading GGUF magic: {e}", path.display()))?;
    if &magic != b"GGUF" {
        return Err(format!("{}: invalid GGUF magic {:?}", path.display(), magic));
    }
    let version = read_u32(&mut r)?;
    if version != 2 && version != 3 {
        return Err(format!(
            "{}: unsupported GGUF version {version} (expected 2 or 3)",
            path.display()
        ));
    }
    let _tensor_count = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?;
    if kv_count > MAX_GGUF_KV_COUNT {
        return Err(format!(
            "{}: GGUF kv_count {kv_count} exceeds safety limit {MAX_GGUF_KV_COUNT}",
            path.display()
        ));
    }

    let mut tok_model = String::from("llama");
    let mut raw_tokens: Option<Vec<Vec<u8>>> = None;
    let mut token_types: Option<Vec<i32>> = None;
    let mut eos_id: i32 = -1;

    for _ in 0..kv_count {
        let key_bytes = read_gguf_string(&mut r)?;
        let key = String::from_utf8_lossy(&key_bytes);
        let vtype = read_u32(&mut r)?;

        match key.as_ref() {
            "tokenizer.ggml.model" if vtype == 8 => {
                let val = read_gguf_string(&mut r)?;
                tok_model = String::from_utf8_lossy(&val).into_owned();
            }
            "tokenizer.ggml.eos_token_id" => match vtype {
                4 => eos_id = read_u32(&mut r)? as i32,
                5 => eos_id = read_i32(&mut r)?,
                10 => eos_id = read_u64(&mut r)? as i32,
                _ => skip_gguf_value(&mut r, vtype, 0)?,
            },
            "tokenizer.ggml.tokens" if vtype == 9 => {
                let elem_type = read_u32(&mut r)?;
                let count_u64 = read_u64(&mut r)?;
                if count_u64 > MAX_GGUF_VOCAB_SIZE as u64 {
                    return Err(format!(
                        "GGUF tokenizer.ggml.tokens count {count_u64} exceeds limit {MAX_GGUF_VOCAB_SIZE}"
                    ));
                }
                let count = count_u64 as usize;
                if elem_type != 8 {
                    return Err("GGUF tokenizer.ggml.tokens is not a string array".to_string());
                }
                let mut toks = Vec::with_capacity(count);
                for _ in 0..count {
                    toks.push(read_gguf_string(&mut r)?);
                }
                raw_tokens = Some(toks);
            }
            "tokenizer.ggml.token_type" if vtype == 9 => {
                let elem_type = read_u32(&mut r)?;
                let count_u64 = read_u64(&mut r)?;
                if count_u64 > MAX_GGUF_VOCAB_SIZE as u64 {
                    return Err(format!(
                        "GGUF tokenizer.ggml.token_type count {count_u64} exceeds limit {MAX_GGUF_VOCAB_SIZE}"
                    ));
                }
                let count = count_u64 as usize;
                let mut types = Vec::with_capacity(count);
                match elem_type {
                    5 => {
                        for _ in 0..count {
                            types.push(read_i32(&mut r)?);
                        }
                    }
                    4 => {
                        for _ in 0..count {
                            types.push(read_u32(&mut r)? as i32);
                        }
                    }
                    0 => {
                        for _ in 0..count {
                            types.push(read_u8(&mut r)? as i32);
                        }
                    }
                    _ => {
                        for _ in 0..count {
                            skip_gguf_value(&mut r, elem_type, 0)?;
                        }
                    }
                }
                if !types.is_empty() {
                    token_types = Some(types);
                }
            }
            _ => skip_gguf_value(&mut r, vtype, 0)?,
        }
    }

    let raw_toks = raw_tokens
        .ok_or_else(|| format!("{}: missing tokenizer.ggml.tokens", path.display()))?;
    let v_raw = raw_toks.len();
    let vocab_size = vocab_size_override.unwrap_or(v_raw).max(v_raw);
    let final_eos = eos_override.unwrap_or(eos_id);
    if final_eos >= vocab_size as i32 {
        return Err(format!(
            "eos_token_id={final_eos} out of range for vocab_size={vocab_size}"
        ));
    }

    let is_gpt2 = tok_model == "gpt2";
    let gpt2_inv = if is_gpt2 {
        Some(gpt2_unicode_to_byte())
    } else {
        None
    };

    let mut tok_offsets = Vec::with_capacity(vocab_size + 1);
    let mut tok_bytes = Vec::with_capacity(v_raw * 6);
    let mut special_count = 0usize;
    tok_offsets.push(0i32);

    for tid in 0..vocab_size {
        if tid >= v_raw {
            special_count += 1;
            tok_offsets.push(tok_bytes.len() as i32);
            continue;
        }
        let ttype = token_types
            .as_ref()
            .and_then(|v| v.get(tid).copied())
            .unwrap_or(1);
        // UNKNOWN=2, CONTROL=3, UNUSED=5, or EOS -> special (empty bytes, ADR-007)
        if matches!(ttype, 2 | 3 | 5) || (tid as i32) == final_eos {
            special_count += 1;
            tok_offsets.push(tok_bytes.len() as i32);
            continue;
        }
        let raw = &raw_toks[tid];
        if let Some(ref inv) = gpt2_inv {
            // USER_DEFINED=4 tokens in GPT2 GGUFs are literal UTF-8 strings.
            if ttype == 4 {
                tok_bytes.extend_from_slice(raw);
            } else {
                decode_gpt2_token(raw, inv, &mut tok_bytes);
            }
        } else {
            decode_spm_token(raw, ttype, &mut tok_bytes);
        }
        tok_offsets.push(tok_bytes.len() as i32);
    }

    Ok(VocabBytes {
        vocab_size,
        eos_token_id: final_eos,
        special_count,
        tok_offsets,
        tok_bytes,
    })
}

/// End-to-end pure-Rust pipeline: `Policy` + `VocabBytes` -> `OwnedGuard`.
pub fn compile_guard_rust(policy: &Policy, vocab: &VocabBytes) -> Result<OwnedGuard, String> {
    let patterns = normalize_policy(&policy.block);
    let dfa = compile_dfa(&patterns, policy.limits.max_dfa_states, true)?;

    let v = vocab.vocab_size;
    let w = (v + 31) / 32;
    let ban_bytes = dfa.num_states * w * 4;
    let limit_bytes = policy.limits.max_ban_table_mb * 1024 * 1024;
    if ban_bytes > limit_bytes {
        return Err(format!(
            "Ban table requires {:.1} MiB (states={}, vocab={v}), exceeding limits.max_ban_table_mb={}",
            ban_bytes as f64 / 1048576.0,
            dfa.num_states,
            policy.limits.max_ban_table_mb
        ));
    }

    let mut ban_bits = vec![0u32; dfa.num_states * w];
    compile_ban_bits(
        &dfa.delta,
        &dfa.accept,
        &vocab.tok_offsets,
        &vocab.tok_bytes,
        dfa.num_states,
        v,
        &mut ban_bits,
    )
    .map_err(|e| e.to_string())?;

    let choreo_rules = compile_choreo_rules(
        &policy.require_prior,
        &vocab.tok_offsets,
        &vocab.tok_bytes,
        v,
        policy.limits.max_dfa_states,
        policy.soft_penalty,
    )?;

    let conditional_rules = compile_conditional_rules(
        &policy.conditionals,
        &vocab.tok_offsets,
        &vocab.tok_bytes,
        v,
        policy.limits.max_dfa_states,
        policy.soft_penalty,
    )?;

    let prefix_penalties = if policy.soft_penalty > 0.0 {
        let depths = compute_state_depths(
            &dfa.delta,
            &dfa.accept,
            dfa.num_states,
            dfa.start_text,
            dfa.start_mid,
        );
        compile_prefix_penalties(
            &dfa.delta,
            &dfa.accept,
            &depths,
            &vocab.tok_offsets,
            &vocab.tok_bytes,
            dfa.num_states,
            v,
        )
    } else {
        Vec::new()
    };

    let mut vocab_hash_in = Vec::with_capacity(vocab.tok_offsets.len() * 4 + vocab.tok_bytes.len());
    for &o in &vocab.tok_offsets {
        vocab_hash_in.extend_from_slice(&o.to_le_bytes());
    }
    vocab_hash_in.extend_from_slice(&vocab.tok_bytes);
    let vsha = sha256(&vocab_hash_in);

    let mut pol16 = [0u8; 16];
    pol16.copy_from_slice(&policy.sha256_bytes[..16]);
    let mut voc16 = [0u8; 16];
    voc16.copy_from_slice(&vsha[..16]);

    Ok(OwnedGuard {
        num_states: dfa.num_states as i32,
        vocab_size: v as i32,
        num_words: w as i32,
        total_tok_bytes: vocab.tok_bytes.len() as i32,
        start_text: dfa.start_text as i32,
        start_mid: dfa.start_mid as i32,
        eos_token_id: vocab.eos_token_id,
        on_dead_end: policy.on_dead_end,
        allow_opt_out: policy.allow_opt_out,
        mode: policy.mode,
        block_action: policy.block_action,
        entropy: policy.entropy,
        entropy_action: policy.entropy_action,
        soft_penalty: policy.soft_penalty,
        choreo_rules,
        conditional_rules,
        policy_sha256_16: pol16,
        vocab_sha256_16: voc16,
        delta: dfa.delta,
        accept: dfa.accept,
        tok_offsets: vocab.tok_offsets.clone(),
        tok_bytes: vocab.tok_bytes.clone(),
        ban_bits,
        prefix_penalties,
    })
}
