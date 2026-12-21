//! Portable 64-byte-aligned `.lgb` v1 binary format (100% compatible with
//! `csrc/include/bytelatch.h` and `src/bytelatch/format_lgb.py`).

use crate::choreography::{
    deserialize_choreo_section_with_len, serialize_choreo_section, CompiledChoreoRule,
};
use crate::compiler::{compile_prefix_penalties, compute_state_depths};
use crate::conditionals::{
    deserialize_conditionals_section, serialize_conditionals_section, CompiledConditionalRule,
};
use crate::entropy::{EntropyConfig, EntropyUnit, MAX_ENTROPY_WINDOW};
use crate::recovery::{GuardMode, RecoveryAction};

pub const LG_HEADER_BYTES: usize = 128;
pub const LG_FORMAT_VERSION: u32 = 1;
pub const LG_FLAG_DEAD_END_UNMASK: u32 = 0x1;
pub const LG_FLAG_ALLOW_OPT_OUT: u32 = 0x2;
pub const LG_FLAG_HAS_ENTROPY: u32 = 0x4;
pub const LG_FLAG_HAS_CHOREO: u32 = 0x8;
pub const LG_FLAG_HAS_SOFT_PENALTY: u32 = 0x10;
pub const LG_FLAG_LOG_ONLY: u32 = 0x20;
pub const LG_FLAG_HAS_CONDITIONALS: u32 = 0x40;
pub const LG_FLAG_HAS_RECOVERY: u32 = 0x80;
const RECOVERY_MAGIC: u32 = 0x3143_4552; // "REC1" little-endian

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LgStatus {
    Ok = 0,
    ErrNull = 1,
    ErrMagic = 2,
    ErrVersion = 3,
    ErrCrc = 4,
    ErrCorruptBounds = 5,
    ErrVocabMismatch = 6,
    ErrIo = 7,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeadEndMode {
    Eos = 0,
    Unmask = 1,
}

/// IEEE 802.3 CRC-32 matching Python `zlib.crc32` and C99 `lg_crc32_ieee`.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    crc ^ 0xFFFF_FFFF
}

#[inline]
pub fn align64(n: usize) -> usize {
    (n + 63) & !63
}

/// Owned, validated in-memory compiled guard (safe Rust representation).
#[derive(Debug, Clone)]
pub struct OwnedGuard {
    pub num_states: i32,
    pub vocab_size: i32,
    pub num_words: i32,
    pub total_tok_bytes: i32,
    pub start_text: i32,
    pub start_mid: i32,
    pub eos_token_id: i32,
    pub on_dead_end: DeadEndMode,
    pub allow_opt_out: bool,
    pub mode: GuardMode,
    pub block_action: RecoveryAction,
    pub entropy: EntropyConfig,
    pub entropy_action: RecoveryAction,
    pub soft_penalty: f32,
    pub choreo_rules: Vec<CompiledChoreoRule>,
    pub conditional_rules: Vec<CompiledConditionalRule>,
    pub policy_sha256_16: [u8; 16],
    pub vocab_sha256_16: [u8; 16],
    pub delta: Vec<i32>,
    pub accept: Vec<u8>,
    pub tok_offsets: Vec<i32>,
    pub tok_bytes: Vec<u8>,
    pub ban_bits: Vec<u32>,
    pub prefix_penalties: Vec<Vec<(u32, f32)>>,
}

impl OwnedGuard {
    /// Serialize into a 64-byte-aligned `.lgb` v1 binary buffer.
    pub fn to_lgb_bytes(&self) -> Vec<u8> {
        let s = self.num_states as usize;
        let v = self.vocab_size as usize;
        let w = self.num_words as usize;
        let n = self.total_tok_bytes as usize;

        let has_ext_hdr = self.entropy.enabled || self.soft_penalty > 0.0;
        let off_delta = if has_ext_hdr {
            align64(LG_HEADER_BYTES + 20) // 192
        } else {
            LG_HEADER_BYTES // 128
        };
        let off_accept = align64(off_delta + s * 256 * 4);
        let off_tok_offsets = align64(off_accept + s);
        let off_tok_bytes = align64(off_tok_offsets + (v + 1) * 4);
        let off_ban_bits = align64(off_tok_bytes + n);
        let mut cursor = align64(off_ban_bits + s * w * 4);
        let choreo_bytes = if !self.choreo_rules.is_empty() {
            serialize_choreo_section(&self.choreo_rules)
        } else {
            Vec::new()
        };
        let off_choreo = cursor;
        if !choreo_bytes.is_empty() {
            cursor = align64(cursor + choreo_bytes.len());
        }

        let cond_bytes = if !self.conditional_rules.is_empty() {
            serialize_conditionals_section(&self.conditional_rules)
        } else {
            Vec::new()
        };
        let off_cond = cursor;
        if !cond_bytes.is_empty() {
            cursor = align64(cursor + cond_bytes.len());
        }

        let has_recovery = self.block_action != RecoveryAction::Mask
            || self.entropy_action != RecoveryAction::ForceEos;
        let recovery_bytes = if has_recovery {
            let mut rb = Vec::with_capacity(12);
            rb.extend_from_slice(&RECOVERY_MAGIC.to_le_bytes());
            rb.extend_from_slice(&(self.block_action as u32).to_le_bytes());
            rb.extend_from_slice(&(self.entropy_action as u32).to_le_bytes());
            rb
        } else {
            Vec::new()
        };
        let off_recovery = cursor;
        if !recovery_bytes.is_empty() {
            cursor = align64(cursor + recovery_bytes.len());
        }

        let total_file_bytes = cursor;

        let mut buf = vec![0u8; total_file_bytes];
        buf[0..8].copy_from_slice(b"LGB1\0\0\0\0");
        buf[8..12].copy_from_slice(&LG_FORMAT_VERSION.to_le_bytes());
        let mut flags: u32 = 0;
        if self.on_dead_end == DeadEndMode::Unmask {
            flags |= LG_FLAG_DEAD_END_UNMASK;
        }
        if self.allow_opt_out {
            flags |= LG_FLAG_ALLOW_OPT_OUT;
        }
        if self.entropy.enabled {
            flags |= LG_FLAG_HAS_ENTROPY;
            buf[128..132].copy_from_slice(&self.entropy.max_entropy_nats.to_le_bytes());
            buf[132..136].copy_from_slice(&(self.entropy.unit as u32).to_le_bytes());
            buf[136..140].copy_from_slice(&self.entropy.window_tokens.to_le_bytes());
            buf[140..144].copy_from_slice(&self.entropy.min_output_tokens.to_le_bytes());
        }
        if self.soft_penalty > 0.0 {
            flags |= LG_FLAG_HAS_SOFT_PENALTY;
            buf[144..148].copy_from_slice(&self.soft_penalty.to_le_bytes());
        }
        if !choreo_bytes.is_empty() {
            flags |= LG_FLAG_HAS_CHOREO;
        }
        if self.mode == GuardMode::LogOnly {
            flags |= LG_FLAG_LOG_ONLY;
        }
        if !cond_bytes.is_empty() {
            flags |= LG_FLAG_HAS_CONDITIONALS;
        }
        if !recovery_bytes.is_empty() {
            flags |= LG_FLAG_HAS_RECOVERY;
        }
        buf[12..16].copy_from_slice(&flags.to_le_bytes());
        buf[16..20].copy_from_slice(&self.num_states.to_le_bytes());
        buf[20..24].copy_from_slice(&self.vocab_size.to_le_bytes());
        buf[24..28].copy_from_slice(&self.num_words.to_le_bytes());
        buf[28..32].copy_from_slice(&self.total_tok_bytes.to_le_bytes());
        buf[32..36].copy_from_slice(&self.start_text.to_le_bytes());
        buf[36..40].copy_from_slice(&self.start_mid.to_le_bytes());
        buf[40..44].copy_from_slice(&self.eos_token_id.to_le_bytes());
        // bytes 44..48 are zero during CRC calculation
        buf[48..56].copy_from_slice(&(off_delta as u64).to_le_bytes());
        buf[56..64].copy_from_slice(&(off_accept as u64).to_le_bytes());
        buf[64..72].copy_from_slice(&(off_tok_offsets as u64).to_le_bytes());
        buf[72..80].copy_from_slice(&(off_tok_bytes as u64).to_le_bytes());
        buf[80..88].copy_from_slice(&(off_ban_bits as u64).to_le_bytes());
        buf[88..96].copy_from_slice(&(total_file_bytes as u64).to_le_bytes());
        buf[96..112].copy_from_slice(&self.policy_sha256_16);
        buf[112..128].copy_from_slice(&self.vocab_sha256_16);

        let crc = crc32_ieee(&buf[0..LG_HEADER_BYTES]);
        buf[44..48].copy_from_slice(&crc.to_le_bytes());

        // Write payload sections in little-endian order.
        for (i, &val) in self.delta.iter().enumerate() {
            let o = off_delta + i * 4;
            buf[o..o + 4].copy_from_slice(&val.to_le_bytes());
        }
        buf[off_accept..off_accept + s].copy_from_slice(&self.accept[..s]);
        for (i, &val) in self.tok_offsets.iter().enumerate() {
            let o = off_tok_offsets + i * 4;
            buf[o..o + 4].copy_from_slice(&val.to_le_bytes());
        }
        buf[off_tok_bytes..off_tok_bytes + n].copy_from_slice(&self.tok_bytes[..n]);
        for (i, &val) in self.ban_bits.iter().enumerate() {
            let o = off_ban_bits + i * 4;
            buf[o..o + 4].copy_from_slice(&val.to_le_bytes());
        }
        if !choreo_bytes.is_empty() {
            buf[off_choreo..off_choreo + choreo_bytes.len()].copy_from_slice(&choreo_bytes);
        }
        if !cond_bytes.is_empty() {
            buf[off_cond..off_cond + cond_bytes.len()].copy_from_slice(&cond_bytes);
        }
        if !recovery_bytes.is_empty() {
            buf[off_recovery..off_recovery + recovery_bytes.len()].copy_from_slice(&recovery_bytes);
        }

        buf
    }

    /// Parse and validate an `.lgb` v1 binary buffer.
    pub fn from_lgb_bytes(buf: &[u8], verify_tables: bool) -> Result<Self, LgStatus> {
        if buf.len() < LG_HEADER_BYTES {
            return Err(LgStatus::ErrCorruptBounds);
        }
        if &buf[0..8] != b"LGB1\0\0\0\0" {
            return Err(LgStatus::ErrMagic);
        }
        let fmt_ver = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        if fmt_ver != LG_FORMAT_VERSION {
            return Err(LgStatus::ErrVersion);
        }
        let expected_crc = u32::from_le_bytes(buf[44..48].try_into().unwrap());
        let mut hdr = [0u8; LG_HEADER_BYTES];
        hdr.copy_from_slice(&buf[0..LG_HEADER_BYTES]);
        hdr[44..48].fill(0);
        if crc32_ieee(&hdr) != expected_crc {
            return Err(LgStatus::ErrCrc);
        }

        let flags = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        if (flags
            & !(LG_FLAG_DEAD_END_UNMASK
                | LG_FLAG_ALLOW_OPT_OUT
                | LG_FLAG_HAS_ENTROPY
                | LG_FLAG_HAS_CHOREO
                | LG_FLAG_HAS_SOFT_PENALTY
                | LG_FLAG_LOG_ONLY
                | LG_FLAG_HAS_CONDITIONALS
                | LG_FLAG_HAS_RECOVERY))
            != 0
        {
            return Err(LgStatus::ErrCorruptBounds);
        }

        let num_states = i32::from_le_bytes(buf[16..20].try_into().unwrap());
        let vocab_size = i32::from_le_bytes(buf[20..24].try_into().unwrap());
        let num_words = i32::from_le_bytes(buf[24..28].try_into().unwrap());
        let total_tok_bytes = i32::from_le_bytes(buf[28..32].try_into().unwrap());
        let start_text = i32::from_le_bytes(buf[32..36].try_into().unwrap());
        let start_mid = i32::from_le_bytes(buf[36..40].try_into().unwrap());
        let eos_token_id = i32::from_le_bytes(buf[40..44].try_into().unwrap());

        if num_states < 1
            || num_states > 65_536
            || vocab_size < 1
            || vocab_size > 2_097_152
            || total_tok_bytes < 0
        {
            return Err(LgStatus::ErrCorruptBounds);
        }
        let expected_words = (vocab_size + 31) / 32;
        if num_words != expected_words {
            return Err(LgStatus::ErrCorruptBounds);
        }
        if start_text < 0 || start_text >= num_states || start_mid < 0 || start_mid >= num_states {
            return Err(LgStatus::ErrCorruptBounds);
        }
        if eos_token_id < -1 || eos_token_id >= vocab_size {
            return Err(LgStatus::ErrCorruptBounds);
        }

        let off_delta = u64::from_le_bytes(buf[48..56].try_into().unwrap()) as usize;
        let off_accept = u64::from_le_bytes(buf[56..64].try_into().unwrap()) as usize;
        let off_tok_offsets = u64::from_le_bytes(buf[64..72].try_into().unwrap()) as usize;
        let off_tok_bytes = u64::from_le_bytes(buf[72..80].try_into().unwrap()) as usize;
        let off_ban_bits = u64::from_le_bytes(buf[80..88].try_into().unwrap()) as usize;
        let total_file_bytes = u64::from_le_bytes(buf[88..96].try_into().unwrap()) as usize;

        let has_entropy = (flags & LG_FLAG_HAS_ENTROPY) != 0;
        let has_soft_penalty = (flags & LG_FLAG_HAS_SOFT_PENALTY) != 0;
        let expected_off_delta = if has_entropy || has_soft_penalty {
            align64(LG_HEADER_BYTES + 20)
        } else {
            LG_HEADER_BYTES
        };
        if total_file_bytes > buf.len() || total_file_bytes < expected_off_delta {
            return Err(LgStatus::ErrCorruptBounds);
        }
        if off_delta != expected_off_delta
            || (off_accept & 63) != 0
            || (off_tok_offsets & 63) != 0
            || (off_tok_bytes & 63) != 0
            || (off_ban_bits & 63) != 0
        {
            return Err(LgStatus::ErrCorruptBounds);
        }
        let entropy = if has_entropy {
            let max_nats = f32::from_le_bytes(buf[128..132].try_into().unwrap());
            let unit_raw = u32::from_le_bytes(buf[132..136].try_into().unwrap());
            let win = u32::from_le_bytes(buf[136..140].try_into().unwrap());
            let min_tok = u32::from_le_bytes(buf[140..144].try_into().unwrap());
            if !(max_nats > 0.0 && max_nats.is_finite()) || win < 1 || (win as usize) > MAX_ENTROPY_WINDOW {
                return Err(LgStatus::ErrCorruptBounds);
            }
            EntropyConfig {
                enabled: true,
                max_entropy_nats: max_nats,
                unit: if unit_raw == 1 {
                    EntropyUnit::Bits
                } else {
                    EntropyUnit::Nats
                },
                window_tokens: win,
                min_output_tokens: min_tok,
            }
        } else {
            EntropyConfig::default()
        };
        let soft_penalty = if has_soft_penalty {
            let sp = f32::from_le_bytes(buf[144..148].try_into().unwrap());
            if !(sp >= 0.0 && sp.is_finite()) {
                return Err(LgStatus::ErrCorruptBounds);
            }
            sp
        } else {
            0.0f32
        };

        let s = num_states as usize;
        let v = vocab_size as usize;
        let w = num_words as usize;
        let n = total_tok_bytes as usize;

        let sz_delta = s.checked_mul(256 * 4).ok_or(LgStatus::ErrCorruptBounds)?;
        let sz_tok_off = (v + 1).checked_mul(4).ok_or(LgStatus::ErrCorruptBounds)?;
        let sz_ban = s
            .checked_mul(w)
            .and_then(|x| x.checked_mul(4))
            .ok_or(LgStatus::ErrCorruptBounds)?;

        if off_delta + sz_delta > off_accept
            || off_accept + s > off_tok_offsets
            || off_tok_offsets + sz_tok_off > off_tok_bytes
            || off_tok_bytes + n > off_ban_bits
            || off_ban_bits + sz_ban > total_file_bytes
        {
            return Err(LgStatus::ErrCorruptBounds);
        }

        let mut delta = Vec::with_capacity(s * 256);
        for chunk in buf[off_delta..off_delta + sz_delta].chunks_exact(4) {
            delta.push(i32::from_le_bytes(chunk.try_into().unwrap()));
        }
        let accept = buf[off_accept..off_accept + s].to_vec();
        let mut tok_offsets = Vec::with_capacity(v + 1);
        for chunk in buf[off_tok_offsets..off_tok_offsets + sz_tok_off].chunks_exact(4) {
            tok_offsets.push(i32::from_le_bytes(chunk.try_into().unwrap()));
        }
        let tok_bytes = buf[off_tok_bytes..off_tok_bytes + n].to_vec();
        let mut ban_bits = Vec::with_capacity(s * w);
        for chunk in buf[off_ban_bits..off_ban_bits + sz_ban].chunks_exact(4) {
            ban_bits.push(u32::from_le_bytes(chunk.try_into().unwrap()));
        }

        let mut ext_cur = align64(off_ban_bits + sz_ban);
        let mut choreo_rules = if (flags & LG_FLAG_HAS_CHOREO) != 0 {
            if ext_cur >= total_file_bytes {
                return Err(LgStatus::ErrCorruptBounds);
            }
            let (rules, used) = deserialize_choreo_section_with_len(
                &buf[ext_cur..total_file_bytes],
                w,
                eos_token_id,
                verify_tables,
            )
            .map_err(|_| LgStatus::ErrCorruptBounds)?;
            ext_cur = align64(ext_cur + used);
            rules
        } else {
            Vec::new()
        };

        let mut conditional_rules = if (flags & LG_FLAG_HAS_CONDITIONALS) != 0 {
            if ext_cur >= total_file_bytes {
                return Err(LgStatus::ErrCorruptBounds);
            }
            let (rules, used) = deserialize_conditionals_section(
                &buf[ext_cur..total_file_bytes],
                w,
                eos_token_id,
                verify_tables,
            )
            .map_err(|_| LgStatus::ErrCorruptBounds)?;
            ext_cur = align64(ext_cur + used);
            rules
        } else {
            Vec::new()
        };

        let (block_action, entropy_action) = if (flags & LG_FLAG_HAS_RECOVERY) != 0 {
            if ext_cur + 12 > total_file_bytes {
                return Err(LgStatus::ErrCorruptBounds);
            }
            let rdata = &buf[ext_cur..ext_cur + 12];
            let magic = u32::from_le_bytes(rdata[0..4].try_into().unwrap());
            if magic != RECOVERY_MAGIC {
                return Err(LgStatus::ErrCorruptBounds);
            }
            let ba = RecoveryAction::from_u32(u32::from_le_bytes(rdata[4..8].try_into().unwrap()))
                .ok_or(LgStatus::ErrCorruptBounds)?;
            let ea = RecoveryAction::from_u32(u32::from_le_bytes(rdata[8..12].try_into().unwrap()))
                .ok_or(LgStatus::ErrCorruptBounds)?;
            (ba, ea)
        } else {
            (RecoveryAction::Mask, RecoveryAction::ForceEos)
        };

        let prefix_penalties = if soft_penalty > 0.0 {
            let depths = compute_state_depths(
                &delta,
                &accept,
                s,
                start_text as usize,
                start_mid as usize,
            );
            for rule in &mut choreo_rules {
                let r_depths = compute_state_depths(
                    &rule.block_delta,
                    &rule.block_accept,
                    rule.block_num_states as usize,
                    rule.block_start_text as usize,
                    rule.block_start_text as usize,
                );
                rule.block_prefix_penalties = compile_prefix_penalties(
                    &rule.block_delta,
                    &rule.block_accept,
                    &r_depths,
                    &tok_offsets,
                    &tok_bytes,
                    rule.block_num_states as usize,
                    v,
                );
            }
            for rule in &mut conditional_rules {
                let r_depths = compute_state_depths(
                    &rule.block_delta,
                    &rule.block_accept,
                    rule.block_num_states as usize,
                    rule.block_start_text as usize,
                    rule.block_start_text as usize,
                );
                rule.block_prefix_penalties = compile_prefix_penalties(
                    &rule.block_delta,
                    &rule.block_accept,
                    &r_depths,
                    &tok_offsets,
                    &tok_bytes,
                    rule.block_num_states as usize,
                    v,
                );
            }
            compile_prefix_penalties(&delta, &accept, &depths, &tok_offsets, &tok_bytes, s, v)
        } else {
            Vec::new()
        };

        if verify_tables {
            if tok_offsets[0] != 0 || tok_offsets[v] != total_tok_bytes {
                return Err(LgStatus::ErrCorruptBounds);
            }
            for pair in tok_offsets.windows(2) {
                if pair[0] > pair[1] {
                    return Err(LgStatus::ErrCorruptBounds);
                }
            }
            if delta.iter().any(|&nxt| nxt < 0 || nxt >= num_states) {
                return Err(LgStatus::ErrCorruptBounds);
            }
            if accept[start_text as usize] != 0 || accept[start_mid as usize] != 0 {
                return Err(LgStatus::ErrCorruptBounds);
            }
            if eos_token_id >= 0 {
                let ew = (eos_token_id as usize) >> 5;
                let eb = 1u32 << ((eos_token_id as usize) & 31);
                for q in 0..s {
                    if (ban_bits[q * w + ew] & eb) != 0 {
                        return Err(LgStatus::ErrCorruptBounds);
                    }
                }
            }
        }

        let mut policy_sha256_16 = [0u8; 16];
        let mut vocab_sha256_16 = [0u8; 16];
        policy_sha256_16.copy_from_slice(&buf[96..112]);
        vocab_sha256_16.copy_from_slice(&buf[112..128]);

        Ok(Self {
            num_states,
            vocab_size,
            num_words,
            total_tok_bytes,
            start_text,
            start_mid,
            eos_token_id,
            on_dead_end: if (flags & LG_FLAG_DEAD_END_UNMASK) != 0 {
                DeadEndMode::Unmask
            } else {
                DeadEndMode::Eos
            },
            allow_opt_out: (flags & LG_FLAG_ALLOW_OPT_OUT) != 0,
            mode: if (flags & LG_FLAG_LOG_ONLY) != 0 {
                GuardMode::LogOnly
            } else {
                GuardMode::Enforce
            },
            block_action,
            entropy,
            entropy_action,
            soft_penalty,
            choreo_rules,
            conditional_rules,
            policy_sha256_16,
            vocab_sha256_16,
            delta,
            accept,
            tok_offsets,
            tok_bytes,
            ban_bits,
            prefix_penalties,
        })
    }
}
