//! Declarative `guard.yml` v0.1 parser, strict validator, and pure-Rust SHA-256.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use yaml_rust2::yaml::Hash as YamlHash;
use yaml_rust2::{Yaml, YamlLoader};

use crate::choreography::{ChoreoScope, RequirePriorRule, MAX_CHOREO_RULES};
use crate::conditionals::{ConditionalRule, MAX_CONDITIONAL_RULES};
use crate::entropy::{EntropyConfig, EntropyUnit, MAX_ENTROPY_WINDOW};
use crate::lgb::DeadEndMode;
use crate::packs::{get_pack, valid_pack_names};
use crate::recovery::{GuardMode, RecoveryAction};
use crate::regex::parse_regex;

pub const MAX_POLICY_FILE_BYTES: usize = 1024 * 1024; // 1 MiB
pub const MAX_WORDS: usize = 10_000;
pub const MAX_WORD_BYTES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WordBoundary {
    None,
    Left,
    Right,
    Both,
}

#[derive(Debug, Clone)]
pub struct BlockRules {
    pub words: Vec<String>,
    pub patterns: Vec<String>,
    pub case_sensitive: bool,
    pub normalize_whitespace: bool,
    pub word_boundary: WordBoundary,
}

#[derive(Debug, Clone)]
pub struct TelemetryConfig {
    pub log_level: String,
    pub file_path: Option<String>,
    pub export_interval_ms: u32,
    pub otel_enabled: bool,
    pub otel_service_name: String,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            log_level: "info".to_string(),
            file_path: None,
            export_interval_ms: 50,
            otel_enabled: true,
            otel_service_name: "bytelatch".to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_dfa_states: usize,
    pub max_ban_table_mb: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_dfa_states: 4096,
            max_ban_table_mb: 256,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Policy {
    pub version: String,
    pub mode: GuardMode,
    pub block: BlockRules,
    pub block_action: RecoveryAction,
    pub entropy: EntropyConfig,
    pub entropy_action: RecoveryAction,
    pub require_prior: Vec<RequirePriorRule>,
    pub conditionals: Vec<ConditionalRule>,
    pub soft_penalty: f32,
    pub allow_opt_out: bool,
    pub on_dead_end: DeadEndMode,
    pub limits: Limits,
    pub telemetry: TelemetryConfig,
    pub source_path: Option<String>,
    pub sha256_bytes: [u8; 32],
    pub sha256_hex: String,
}

/// Pure-Rust SHA-256 (FIPS 180-4) with zero external crate dependencies.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

#[inline]
fn map_get<'a>(map: &'a YamlHash, key: &str) -> Option<&'a Yaml> {
    map.get(&Yaml::String(key.to_string()))
}

#[inline]
fn yaml_as_f64(v: &Yaml) -> Option<f64> {
    match v {
        Yaml::Real(s) => s.parse::<f64>().ok(),
        Yaml::Integer(i) => Some(*i as f64),
        _ => None,
    }
}

fn check_unknown_keys(map: &YamlHash, allowed: &[&str], prefix: &str) -> Result<(), String> {
    for (k, _) in map {
        let Some(ks) = k.as_str() else {
            return Err(format!("{prefix}: mapping keys must be strings"));
        };
        if ks == "policy_path_env" && prefix.is_empty() {
            return Err(
                "policy_path_env is not supported; set the BYTELATCH_POLICY environment variable instead"
                    .to_string(),
            );
        }
        if prefix.is_empty() && ks == "semantic" {
            return Err(
                "'semantic' hooks are configured at runtime via GuardSession(semantic_hook=...)"
                    .to_string(),
            );
        }
        if !allowed.contains(&ks) {
            let full = if prefix.is_empty() {
                ks.to_string()
            } else {
                format!("{prefix}.{ks}")
            };
            return Err(format!(
                "Unknown policy key '{full}' (valid keys: {})",
                allowed.join(", ")
            ));
        }
    }
    Ok(())
}

fn req_bool(map: &YamlHash, key: &str, default: bool, path: &str) -> Result<bool, String> {
    match map_get(map, key) {
        None => Ok(default),
        Some(Yaml::Boolean(b)) => Ok(*b),
        Some(_) => Err(format!("{path}: expected boolean")),
    }
}

fn req_usize(
    map: &YamlHash,
    key: &str,
    default: usize,
    min: usize,
    max: usize,
    path: &str,
) -> Result<usize, String> {
    match map_get(map, key) {
        None => Ok(default),
        Some(Yaml::Integer(n)) => {
            if *n < 0 {
                return Err(format!("{path}: expected integer in [{min}, {max}]"));
            }
            let v = *n as usize;
            if v < min || v > max {
                return Err(format!("{path}: value {v} out of range [{min}, {max}]"));
            }
            Ok(v)
        }
        Some(_) => Err(format!("{path}: expected integer in [{min}, {max}]")),
    }
}

fn parse_action(
    map: &YamlHash,
    default_action: RecoveryAction,
    allow_mask: bool,
    prefix: &str,
) -> Result<RecoveryAction, String> {
    match map_get(map, "action") {
        None => Ok(default_action),
        Some(Yaml::String(s)) => match RecoveryAction::from_str(s) {
            Some(RecoveryAction::Mask) if !allow_mask => Err(format!(
                "{prefix}.action: 'mask' is not supported here (use 'force_eos' or 'log_only')"
            )),
            Some(a) => Ok(a),
            None => Err(format!(
                "{prefix}.action: must be 'mask', 'force_eos', or 'log_only'"
            )),
        },
        Some(_) => Err(format!(
            "{prefix}.action: must be 'mask', 'force_eos', or 'log_only'"
        )),
    }
}

fn parse_str_or_list(val: &Yaml, normalize_ws: bool, path: &str) -> Result<Vec<String>, String> {
    let raw_items: Vec<&Yaml> = match val {
        Yaml::String(_) => vec![val],
        Yaml::Array(seq) => seq.iter().collect(),
        _ => return Err(format!("{path}: expected string or list of strings")),
    };
    if raw_items.is_empty() {
        return Err(format!("{path}: must not be empty"));
    }
    let mut out = Vec::with_capacity(raw_items.len());
    let mut seen = HashSet::new();
    for (j, item) in raw_items.iter().enumerate() {
        let Some(s) = item.as_str() else {
            return Err(format!("{path}[{j}]: must be a string"));
        };
        if s.contains('\0') {
            return Err(format!("{path}[{j}]: must not contain NUL byte"));
        }
        if s.len() > MAX_WORD_BYTES {
            return Err(format!("{path}[{j}]: exceeds {MAX_WORD_BYTES} UTF-8 bytes"));
        }
        if s.trim().is_empty() {
            return Err(format!("{path}[{j}]: must not be empty or whitespace-only"));
        }
        let cleaned = if normalize_ws {
            s.trim().to_string()
        } else {
            s.to_string()
        };
        if seen.insert(cleaned.clone()) {
            out.push(cleaned);
        }
    }
    Ok(out)
}

fn expand_packs_and_exclude(
    map: &YamlHash,
    words_key: &str,
    normalize_ws: bool,
    case_sensitive: bool,
    prefix: &str,
) -> Result<Vec<String>, String> {
    let packs_val = map_get(map, "packs");
    let words_val = map_get(map, words_key);
    if packs_val.is_none() && words_val.is_none() {
        return Err(format!(
            "{prefix}.{words_key}: required field is missing (or specify {prefix}.packs)"
        ));
    }

    let mut combined: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    if let Some(pv) = packs_val {
        let pack_names = parse_str_or_list(pv, true, &format!("{prefix}.packs"))?;
        for pname in pack_names {
            let Some(pack) = get_pack(&pname) else {
                return Err(format!(
                    "{prefix}.packs: unknown pack '{pname}' (valid packs: {})",
                    valid_pack_names()
                ));
            };
            for &pat in pack.patterns {
                let cleaned = if normalize_ws {
                    pat.trim().to_string()
                } else {
                    pat.to_string()
                };
                if seen.insert(cleaned.clone()) {
                    combined.push(cleaned);
                }
            }
        }
    }

    if let Some(wv) = words_val {
        let extra = parse_str_or_list(wv, normalize_ws, &format!("{prefix}.{words_key}"))?;
        for w in extra {
            if seen.insert(w.clone()) {
                combined.push(w);
            }
        }
    }

    if let Some(ex_val) = map_get(map, "exclude") {
        let excludes = parse_str_or_list(ex_val, normalize_ws, &format!("{prefix}.exclude"))?;
        let ex_set: HashSet<String> = excludes
            .into_iter()
            .map(|s| if case_sensitive { s } else { s.to_ascii_lowercase() })
            .collect();
        combined.retain(|w| {
            let key = if case_sensitive {
                w.clone()
            } else {
                w.to_ascii_lowercase()
            };
            !ex_set.contains(&key)
        });
    }

    if combined.is_empty() || combined.len() > MAX_WORDS {
        return Err(format!(
            "{prefix}: expanded pattern list must contain between 1 and {MAX_WORDS} entries (got {})",
            combined.len()
        ));
    }
    Ok(combined)
}

/// Parse and strictly validate a `guard.yml` v0.1-v0.6 YAML string using safe pure-Rust `yaml-rust2`.
pub fn parse_policy(text: &str, source_path: Option<&str>) -> Result<Policy, String> {
    let raw_bytes = text.as_bytes();
    if raw_bytes.len() > MAX_POLICY_FILE_BYTES {
        return Err(format!(
            "Policy exceeds maximum size of {} bytes",
            MAX_POLICY_FILE_BYTES
        ));
    }
    let clean_text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let docs = YamlLoader::load_from_str(clean_text).map_err(|e| format!("Invalid YAML: {e}"))?;
    if docs.len() != 1 {
        return Err("Policy must contain exactly one YAML document".to_string());
    }
    let Some(root_map) = docs[0].as_hash() else {
        return Err("Policy root must be a YAML mapping".to_string());
    };

    check_unknown_keys(
        root_map,
        &[
            "version",
            "mode",
            "block",
            "entropy",
            "require_prior",
            "conditionals",
            "soft_penalty",
            "request_overrides",
            "on_dead_end",
            "limits",
            "telemetry",
        ],
        "",
    )?;

    // version: accept "0.1" through "0.6"
    let version = match map_get(root_map, "version") {
        None => return Err("version: required field is missing".to_string()),
        Some(Yaml::Real(_)) | Some(Yaml::Integer(_)) => {
            return Err("version: must be a string; quote the version: \"0.6\"".to_string());
        }
        Some(Yaml::String(s))
            if matches!(s.as_str(), "0.1" | "0.2" | "0.3" | "0.4" | "0.5" | "0.6") =>
        {
            s.clone()
        }
        Some(Yaml::String(s)) => {
            return Err(format!(
                "version: unsupported schema version '{s}' (supported: \"0.1\"..\"0.6\")"
            ));
        }
        Some(_) => {
            return Err("version: must be a quoted string (e.g. \"0.6\")".to_string())
        }
    };

    // mode (optional v0.6: enforce | log_only)
    let mode = match map_get(root_map, "mode") {
        None => GuardMode::Enforce,
        Some(Yaml::String(s)) if s == "enforce" => GuardMode::Enforce,
        Some(Yaml::String(s)) if s == "log_only" => GuardMode::LogOnly,
        Some(_) => return Err("mode: must be 'enforce' or 'log_only'".to_string()),
    };

    // soft_penalty (optional v0.5 anti-garbling prefix-depth penalty >= 0.0)
    let soft_penalty = match map_get(root_map, "soft_penalty") {
        None => 0.0f32,
        Some(v) => {
            let Some(f) = yaml_as_f64(v) else {
                return Err("soft_penalty: expected non-negative number".to_string());
            };
            if !(f >= 0.0 && f.is_finite()) {
                return Err("soft_penalty: must be finite and >= 0.0".to_string());
            }
            f as f32
        }
    };

    // entropy (optional; supported in v0.2+)
    let mut entropy = EntropyConfig::default();
    let mut entropy_action = RecoveryAction::ForceEos;
    if let Some(ent_val) = map_get(root_map, "entropy") {
        let Some(ent_map) = ent_val.as_hash() else {
            return Err("entropy: must be a mapping".to_string());
        };
        check_unknown_keys(
            ent_map,
            &[
                "enabled",
                "max_token_entropy",
                "unit",
                "window_tokens",
                "min_output_tokens",
                "action",
            ],
            "entropy",
        )?;
        let enabled = req_bool(ent_map, "enabled", true, "entropy.enabled")?;
        let unit = match map_get(ent_map, "unit") {
            None => EntropyUnit::Nats,
            Some(Yaml::String(s)) if s == "nats" => EntropyUnit::Nats,
            Some(Yaml::String(s)) if s == "bits" => EntropyUnit::Bits,
            Some(_) => return Err("entropy.unit: must be 'nats' or 'bits'".to_string()),
        };
        let max_val = match map_get(ent_map, "max_token_entropy") {
            None if !enabled => f32::INFINITY,
            None => return Err("entropy.max_token_entropy: required float > 0".to_string()),
            Some(v) => {
                let Some(f) = yaml_as_f64(v) else {
                    return Err("entropy.max_token_entropy: expected positive number".to_string());
                };
                if !(f > 0.0 && f.is_finite()) {
                    return Err("entropy.max_token_entropy: must be finite and > 0".to_string());
                }
                f as f32
            }
        };
        let window_tokens = req_usize(
            ent_map,
            "window_tokens",
            8,
            1,
            MAX_ENTROPY_WINDOW,
            "entropy.window_tokens",
        )? as u32;
        let min_output_tokens = req_usize(
            ent_map,
            "min_output_tokens",
            16,
            0,
            4096,
            "entropy.min_output_tokens",
        )? as u32;
        entropy_action = parse_action(ent_map, RecoveryAction::ForceEos, false, "entropy")?;
        let max_nats = match unit {
            EntropyUnit::Nats => max_val,
            EntropyUnit::Bits => max_val * std::f32::consts::LN_2,
        };
        entropy = EntropyConfig {
            enabled,
            max_entropy_nats: max_nats,
            unit,
            window_tokens,
            min_output_tokens,
        };
    }

    // require_prior (optional; supported in v0.3+)
    let mut require_prior: Vec<RequirePriorRule> = Vec::new();
    if let Some(rp_val) = map_get(root_map, "require_prior") {
        let Some(rp_seq) = rp_val.as_vec() else {
            return Err("require_prior: must be a list of rule mappings".to_string());
        };
        if rp_seq.len() > MAX_CHOREO_RULES {
            return Err(format!(
                "require_prior: at most {MAX_CHOREO_RULES} rules supported (got {})",
                rp_seq.len()
            ));
        }

        for (idx, item) in rp_seq.iter().enumerate() {
            let prefix = format!("require_prior[{idx}]");
            let Some(rmap) = item.as_hash() else {
                return Err(format!("{prefix}: must be a mapping"));
            };
            check_unknown_keys(
                rmap,
                &[
                    "id",
                    "prior",
                    "prior_patterns",
                    "block",
                    "block_patterns",
                    "case_sensitive",
                    "normalize_whitespace",
                    "word_boundary",
                    "scope",
                    "action",
                ],
                &prefix,
            )?;
            let id = match map_get(rmap, "id") {
                None => format!("rule_{idx}"),
                Some(Yaml::String(s)) if !s.trim().is_empty() && s.len() <= 256 => s.clone(),
                Some(_) => return Err(format!("{prefix}.id: must be a non-empty string (<= 256 bytes)")),
            };
            let case_sensitive = req_bool(rmap, "case_sensitive", false, &format!("{prefix}.case_sensitive"))?;
            let normalize_whitespace = req_bool(
                rmap,
                "normalize_whitespace",
                true,
                &format!("{prefix}.normalize_whitespace"),
            )?;
            let word_boundary = match map_get(rmap, "word_boundary") {
                None => WordBoundary::None,
                Some(Yaml::String(s)) if s == "none" => WordBoundary::None,
                Some(Yaml::String(s)) if s == "left" => WordBoundary::Left,
                Some(Yaml::String(s)) if s == "right" => WordBoundary::Right,
                Some(Yaml::String(s)) if s == "both" => WordBoundary::Both,
                Some(_) => {
                    return Err(format!(
                        "{prefix}.word_boundary: must be 'none', 'left', 'right', or 'both'"
                    ))
                }
            };
            let scope = match map_get(rmap, "scope") {
                None => ChoreoScope::Output,
                Some(Yaml::String(s)) if s == "output" => ChoreoScope::Output,
                Some(Yaml::String(s)) if s == "prompt_and_output" => ChoreoScope::PromptAndOutput,
                Some(Yaml::String(s)) if s == "external" => ChoreoScope::External,
                Some(_) => {
                    return Err(format!(
                        "{prefix}.scope: must be 'output', 'prompt_and_output', or 'external'"
                    ))
                }
            };
            let prior_words = match map_get(rmap, "prior") {
                Some(prior_val) => {
                    parse_str_or_list(prior_val, normalize_whitespace, &format!("{prefix}.prior"))?
                }
                None => Vec::new(),
            };
            let prior_patterns = match map_get(rmap, "prior_patterns") {
                Some(pp_val) => {
                    let list = parse_str_or_list(pp_val, false, &format!("{prefix}.prior_patterns"))?;
                    for (p_idx, p) in list.iter().enumerate() {
                        parse_regex(p, case_sensitive)
                            .map_err(|e| format!("{prefix}.prior_patterns[{p_idx}]: {e}"))?;
                    }
                    list
                }
                None => Vec::new(),
            };
            if scope != ChoreoScope::External && prior_words.is_empty() && prior_patterns.is_empty() {
                return Err(format!(
                    "{prefix}.prior: required field is missing (provide 'prior' or 'prior_patterns')"
                ));
            }

            let block_words = match map_get(rmap, "block") {
                Some(block_val) => {
                    parse_str_or_list(block_val, normalize_whitespace, &format!("{prefix}.block"))?
                }
                None => Vec::new(),
            };
            let block_patterns = match map_get(rmap, "block_patterns") {
                Some(bp_val) => {
                    let list = parse_str_or_list(bp_val, false, &format!("{prefix}.block_patterns"))?;
                    for (p_idx, p) in list.iter().enumerate() {
                        parse_regex(p, case_sensitive)
                            .map_err(|e| format!("{prefix}.block_patterns[{p_idx}]: {e}"))?;
                    }
                    list
                }
                None => Vec::new(),
            };
            if block_words.is_empty() && block_patterns.is_empty() {
                return Err(format!(
                    "{prefix}.block: required field is missing (provide 'block' or 'block_patterns')"
                ));
            }
            let action = parse_action(rmap, RecoveryAction::Mask, true, &prefix)?;

            require_prior.push(RequirePriorRule {
                id,
                prior: BlockRules {
                    words: prior_words,
                    patterns: prior_patterns,
                    case_sensitive,
                    normalize_whitespace,
                    word_boundary,
                },
                block: BlockRules {
                    words: block_words,
                    patterns: block_patterns,
                    case_sensitive,
                    normalize_whitespace,
                    word_boundary,
                },
                scope,
                action,
            });
        }
    }

    // conditionals (optional; supported in v0.6+)
    let mut conditionals: Vec<ConditionalRule> = Vec::new();
    if let Some(c_val) = map_get(root_map, "conditionals") {
        let Some(c_seq) = c_val.as_vec() else {
            return Err("conditionals: must be a list of rule mappings".to_string());
        };
        if c_seq.len() > MAX_CONDITIONAL_RULES {
            return Err(format!(
                "conditionals: at most {MAX_CONDITIONAL_RULES} rules supported (got {})",
                c_seq.len()
            ));
        }
        for (idx, item) in c_seq.iter().enumerate() {
            let prefix = format!("conditionals[{idx}]");
            let Some(cmap) = item.as_hash() else {
                return Err(format!("{prefix}: must be a mapping"));
            };
            check_unknown_keys(
                cmap,
                &[
                    "id",
                    "when_inside",
                    "block",
                    "packs",
                    "exclude",
                    "case_sensitive",
                    "normalize_whitespace",
                    "word_boundary",
                    "action",
                ],
                &prefix,
            )?;
            let id = match map_get(cmap, "id") {
                None => format!("cond_{idx}"),
                Some(Yaml::String(s)) if !s.trim().is_empty() && s.len() <= 256 => s.clone(),
                Some(_) => return Err(format!("{prefix}.id: must be a non-empty string (<= 256 bytes)")),
            };
            let case_sensitive = req_bool(cmap, "case_sensitive", false, &format!("{prefix}.case_sensitive"))?;
            let normalize_whitespace = req_bool(
                cmap,
                "normalize_whitespace",
                true,
                &format!("{prefix}.normalize_whitespace"),
            )?;
            let word_boundary = match map_get(cmap, "word_boundary") {
                None => WordBoundary::None,
                Some(Yaml::String(s)) if s == "none" => WordBoundary::None,
                Some(Yaml::String(s)) if s == "left" => WordBoundary::Left,
                Some(Yaml::String(s)) if s == "right" => WordBoundary::Right,
                Some(Yaml::String(s)) if s == "both" => WordBoundary::Both,
                Some(_) => {
                    return Err(format!(
                        "{prefix}.word_boundary: must be 'none', 'left', 'right', or 'both'"
                    ))
                }
            };
            let Some(wi_val) = map_get(cmap, "when_inside") else {
                return Err(format!("{prefix}.when_inside: required mapping is missing"));
            };
            let Some(wi_map) = wi_val.as_hash() else {
                return Err(format!("{prefix}.when_inside: must be a mapping"));
            };
            check_unknown_keys(wi_map, &["enter", "exit"], &format!("{prefix}.when_inside"))?;
            let Some(enter_val) = map_get(wi_map, "enter") else {
                return Err(format!("{prefix}.when_inside.enter: required field is missing"));
            };
            let Some(exit_val) = map_get(wi_map, "exit") else {
                return Err(format!("{prefix}.when_inside.exit: required field is missing"));
            };
            let enter_words = parse_str_or_list(enter_val, normalize_whitespace, &format!("{prefix}.when_inside.enter"))?;
            let exit_words = parse_str_or_list(exit_val, normalize_whitespace, &format!("{prefix}.when_inside.exit"))?;
            let block_words = expand_packs_and_exclude(
                cmap,
                "block",
                normalize_whitespace,
                case_sensitive,
                &prefix,
            )?;
            let action = parse_action(cmap, RecoveryAction::Mask, true, &prefix)?;

            conditionals.push(ConditionalRule {
                id,
                enter: BlockRules {
                    words: enter_words,
                    patterns: Vec::new(),
                    case_sensitive,
                    normalize_whitespace,
                    word_boundary: WordBoundary::None,
                },
                exit: BlockRules {
                    words: exit_words,
                    patterns: Vec::new(),
                    case_sensitive,
                    normalize_whitespace,
                    word_boundary: WordBoundary::None,
                },
                block: BlockRules {
                    words: block_words,
                    patterns: Vec::new(),
                    case_sensitive,
                    normalize_whitespace,
                    word_boundary,
                },
                action,
            });
        }
    }

    // block (required unless entropy.enabled, require_prior, or conditionals is configured)
    let mut block_action = RecoveryAction::Mask;
    let block = if let Some(block_val) = map_get(root_map, "block") {
        let Some(block_map) = block_val.as_hash() else {
            return Err("block: must be a mapping".to_string());
        };
        check_unknown_keys(
            block_map,
            &[
                "words",
                "patterns",
                "packs",
                "exclude",
                "case_sensitive",
                "normalize_whitespace",
                "word_boundary",
                "match_leading_space",
                "action",
            ],
            "block",
        )?;
        block_action = parse_action(block_map, RecoveryAction::Mask, true, "block")?;

        let case_sensitive = req_bool(block_map, "case_sensitive", false, "block.case_sensitive")?;
        let normalize_whitespace = req_bool(
            block_map,
            "normalize_whitespace",
            true,
            "block.normalize_whitespace",
        )?;
        let _match_leading_space = req_bool(
            block_map,
            "match_leading_space",
            true,
            "block.match_leading_space",
        )?;

        let word_boundary = match map_get(block_map, "word_boundary") {
            None => WordBoundary::None,
            Some(Yaml::String(s)) if s == "none" => WordBoundary::None,
            Some(Yaml::String(s)) if s == "left" => WordBoundary::Left,
            Some(Yaml::String(s)) if s == "right" => WordBoundary::Right,
            Some(Yaml::String(s)) if s == "both" => WordBoundary::Both,
            Some(_) => {
                return Err("block.word_boundary: must be 'none', 'left', 'right', or 'both'".to_string())
            }
        };

        let words = if map_get(block_map, "words").is_some() || map_get(block_map, "packs").is_some() {
            expand_packs_and_exclude(
                block_map,
                "words",
                normalize_whitespace,
                case_sensitive,
                "block",
            )?
        } else {
            Vec::new()
        };

        let mut patterns = Vec::new();
        if let Some(pats_val) = map_get(block_map, "patterns") {
            let Some(pats_seq) = pats_val.as_vec() else {
                return Err("block.patterns: must be a list of regex strings".to_string());
            };
            if pats_seq.len() > MAX_WORDS {
                return Err(format!("block.patterns: exceeds {MAX_WORDS} entries"));
            }
            let mut seen_p = HashSet::new();
            for (idx, item) in pats_seq.iter().enumerate() {
                let Some(s) = item.as_str() else {
                    return Err(format!("block.patterns[{idx}]: must be a string"));
                };
                if s.contains('\0') {
                    return Err(format!("block.patterns[{idx}]: must not contain NUL byte"));
                }
                parse_regex(s, case_sensitive)
                    .map_err(|e| format!("block.patterns[{idx}]: {e}"))?;
                if seen_p.insert(s.to_string()) {
                    patterns.push(s.to_string());
                }
            }
        }

        if words.is_empty() && patterns.is_empty() {
            return Err(
                "block: must define at least one entry in 'words', 'packs', or 'patterns'"
                    .to_string(),
            );
        }
        BlockRules {
            words,
            patterns,
            case_sensitive,
            normalize_whitespace,
            word_boundary,
        }
    } else if entropy.enabled || !require_prior.is_empty() || !conditionals.is_empty() {
        BlockRules {
            words: Vec::new(),
            patterns: Vec::new(),
            case_sensitive: false,
            normalize_whitespace: true,
            word_boundary: WordBoundary::None,
        }
    } else {
        return Err(
            "block: required mapping is missing (or configure entropy / require_prior / conditionals)"
                .to_string(),
        );
    };

    // request_overrides
    let mut allow_opt_out = false;
    if let Some(ov_val) = map_get(root_map, "request_overrides") {
        let Some(ov_map) = ov_val.as_hash() else {
            return Err("request_overrides: must be a mapping".to_string());
        };
        check_unknown_keys(ov_map, &["allow_opt_out"], "request_overrides")?;
        allow_opt_out = req_bool(
            ov_map,
            "allow_opt_out",
            false,
            "request_overrides.allow_opt_out",
        )?;
    }

    // on_dead_end
    let on_dead_end = match map_get(root_map, "on_dead_end") {
        None => DeadEndMode::Eos,
        Some(Yaml::String(s)) if s == "eos" => DeadEndMode::Eos,
        Some(Yaml::String(s)) if s == "unmask" => DeadEndMode::Unmask,
        Some(_) => return Err("on_dead_end: must be 'eos' or 'unmask'".to_string()),
    };

    // limits
    let mut limits = Limits::default();
    if let Some(lim_val) = map_get(root_map, "limits") {
        let Some(lim_map) = lim_val.as_hash() else {
            return Err("limits: must be a mapping".to_string());
        };
        check_unknown_keys(lim_map, &["max_dfa_states", "max_ban_table_mb"], "limits")?;
        limits.max_dfa_states =
            req_usize(lim_map, "max_dfa_states", 4096, 16, 65536, "limits.max_dfa_states")?;
        limits.max_ban_table_mb = req_usize(
            lim_map,
            "max_ban_table_mb",
            256,
            1,
            4096,
            "limits.max_ban_table_mb",
        )?;
    }

    // telemetry (v0.4: log_level, optional file_path, export_interval_ms, otel)
    let mut telemetry = TelemetryConfig::default();
    if let Some(tel_val) = map_get(root_map, "telemetry") {
        let Some(tel_map) = tel_val.as_hash() else {
            return Err("telemetry: must be a mapping".to_string());
        };
        check_unknown_keys(
            tel_map,
            &["log_level", "file_path", "export_interval_ms", "otel"],
            "telemetry",
        )?;
        if let Some(lv) = map_get(tel_map, "log_level") {
            let Some(s) = lv.as_str() else {
                return Err("telemetry.log_level: must be 'debug', 'info', or 'warning'".to_string());
            };
            if !matches!(s, "debug" | "info" | "warning") {
                return Err("telemetry.log_level: must be 'debug', 'info', or 'warning'".to_string());
            }
            telemetry.log_level = s.to_string();
        }
        if let Some(fp) = map_get(tel_map, "file_path") {
            let Some(s) = fp.as_str() else {
                return Err("telemetry.file_path: must be a non-empty string path".to_string());
            };
            if s.trim().is_empty() || s.contains('\0') {
                return Err("telemetry.file_path: must be a non-empty string path".to_string());
            }
            telemetry.file_path = Some(s.to_string());
        }
        telemetry.export_interval_ms = req_usize(
            tel_map,
            "export_interval_ms",
            50,
            5,
            60_000,
            "telemetry.export_interval_ms",
        )? as u32;
        if let Some(otel_val) = map_get(tel_map, "otel") {
            let Some(otel_map) = otel_val.as_hash() else {
                return Err("telemetry.otel: must be a mapping".to_string());
            };
            check_unknown_keys(otel_map, &["enabled", "service_name"], "telemetry.otel")?;
            telemetry.otel_enabled =
                req_bool(otel_map, "enabled", true, "telemetry.otel.enabled")?;
            if let Some(sn) = map_get(otel_map, "service_name") {
                let Some(s) = sn.as_str() else {
                    return Err("telemetry.otel.service_name: must be a non-empty string".to_string());
                };
                if s.trim().is_empty() {
                    return Err("telemetry.otel.service_name: must be a non-empty string".to_string());
                }
                telemetry.otel_service_name = s.to_string();
            }
        }
    }

    let digest = sha256(raw_bytes);
    Ok(Policy {
        version,
        mode,
        block,
        block_action,
        entropy,
        entropy_action,
        require_prior,
        conditionals,
        soft_penalty,
        allow_opt_out,
        on_dead_end,
        limits,
        telemetry,
        source_path: source_path.map(|s| s.to_string()),
        sha256_bytes: digest,
        sha256_hex: hex_encode(&digest),
    })
}

/// Load and validate a `guard.yml` file from disk.
pub fn load_policy(path: &Path) -> Result<Policy, String> {
    let meta = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if meta.len() as usize > MAX_POLICY_FILE_BYTES {
        return Err(format!(
            "{}: exceeds maximum size of {} bytes",
            path.display(),
            MAX_POLICY_FILE_BYTES
        ));
    }
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_policy(&text, Some(&path.display().to_string()))
}
