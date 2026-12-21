//! `bytelatch_core`: Sub-microsecond Rust native core for ByteLatch.
//!
//! Pure-Rust end-to-end pipeline:
//! - `policy`: `guard.yml` v0.1 parser, strict validator, SHA-256
//! - `dfa`: Pattern normaliser, byte-level NFA, equivalence-class subset construction, Hopcroft minimiser
//! - `gguf`: Streaming GGUF v2/v3 vocabulary-to-bytes extractor (~10 ms @ 152k vocab)
//! - `compiler`: Parallel (`rayon`) ban-bitmask table compiler
//! - `lgb`: 64B-aligned `.lgb` v1 portable binary serializer & CRC-checked validator
//! - `engine`: Hardware bit-scanned in-place dense/batch/sparse logit masking
//! - `ffi`: Zero-overhead `extern "C"` ABI for Python, C/C++ `llama.cpp`, and other hosts.

#![allow(
    clippy::missing_safety_doc,
    clippy::manual_div_ceil,
    clippy::needless_range_loop,
    clippy::manual_range_contains,
    clippy::result_unit_err,
    clippy::should_implement_trait,
    clippy::collapsible_if,
    clippy::type_complexity,
    clippy::map_entry,
    clippy::useless_conversion,
    clippy::identity_op
)]

pub mod choreography;
pub mod compiler;
pub mod conditionals;
pub mod dfa;
pub mod engine;
pub mod entropy;
pub mod ffi;
pub mod gguf;
pub mod lgb;
pub mod packs;
pub mod policy;
pub mod recovery;
pub mod regex;
pub mod telemetry;

pub use choreography::{
    accept_choreo_token, apply_choreo_dense_f32, compile_choreo_rules, is_choreo_banned,
    ChoreoScope, ChoreoState, CompiledChoreoRule, RequirePriorRule, MAX_CHOREO_RULES,
};
pub use compiler::compile_ban_bits;
pub use conditionals::{
    accept_conditional_token, apply_conditionals_dense_f32, compile_conditional_rules,
    CompiledConditionalRule, ConditionalApplyResult, ConditionalRule, ConditionalState,
    MAX_CONDITIONAL_RULES,
};
pub use dfa::{compile_dfa, normalize_policy, ByteDfa, PatternSpec};
pub use engine::{
    accept_token, accept_tokens, apply_dense_batch_f32, apply_dense_f32,
    apply_dense_with_choreo_f32, apply_dense_with_telemetry_f32, apply_full_f32, apply_sparse_f32,
    LgApplyOutcome, LgStream,
};
pub use recovery::{force_eos_logits, GuardMode, RecoveryAction};
pub use telemetry::{
    LgEventKind, LgTelemetryCounters, LgTelemetryEvent, TelemetryRing, TELEMETRY_RING_CAPACITY,
};
pub use entropy::{
    apply_entropy_breaker_f32, apply_entropy_breaker_mode_f32, shannon_entropy_nats,
    EntropyConfig, EntropyState, EntropyUnit,
};
pub use gguf::{compile_guard_rust, extract_vocab_from_gguf, VocabBytes};
pub use lgb::{crc32_ieee, DeadEndMode, LgStatus, OwnedGuard};
pub use packs::{get_pack, valid_pack_names, ProtectionPack, ALL_PACKS};
pub use policy::{load_policy, parse_policy, BlockRules, Limits, Policy, WordBoundary};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn make_toy_guard(mode: DeadEndMode) -> OwnedGuard {
        let num_states = 3usize;
        let mut delta = vec![0i32; num_states * 256];
        for q in 0..num_states {
            delta[q * 256 + (b'a' as usize)] = 1;
        }
        delta[1 * 256 + (b'b' as usize)] = 2;
        let accept = vec![0u8, 0u8, 1u8];

        let pieces: [&[u8]; 5] = [b"", b"a", b"b", b"ab", b"x"];
        let mut tok_offsets = vec![0i32];
        let mut tok_bytes = Vec::new();
        for p in pieces {
            tok_bytes.extend_from_slice(p);
            tok_offsets.push(tok_bytes.len() as i32);
        }

        let vocab_size = pieces.len();
        let num_words = (vocab_size + 31) / 32;
        let mut ban_bits = vec![0u32; num_states * num_words];
        compile_ban_bits(
            &delta,
            &accept,
            &tok_offsets,
            &tok_bytes,
            num_states,
            vocab_size,
            &mut ban_bits,
        )
        .unwrap();

        OwnedGuard {
            num_states: num_states as i32,
            vocab_size: vocab_size as i32,
            num_words: num_words as i32,
            total_tok_bytes: tok_bytes.len() as i32,
            start_text: 0,
            start_mid: 0,
            eos_token_id: 0,
            on_dead_end: mode,
            allow_opt_out: false,
            mode: GuardMode::Enforce,
            block_action: RecoveryAction::Mask,
            entropy: EntropyConfig::default(),
            entropy_action: RecoveryAction::ForceEos,
            soft_penalty: 0.0,
            choreo_rules: Vec::new(),
            conditional_rules: Vec::new(),
            policy_sha256_16: [0x11; 16],
            vocab_sha256_16: [0x22; 16],
            delta,
            accept,
            tok_offsets,
            tok_bytes,
            ban_bits,
            prefix_penalties: Vec::new(),
        }
    }

    #[test]
    fn test_compile_lgb_roundtrip_and_masking() {
        let guard = make_toy_guard(DeadEndMode::Eos);
        let bytes = guard.to_lgb_bytes();
        let loaded = OwnedGuard::from_lgb_bytes(&bytes, true).unwrap();
        assert_eq!(loaded.ban_bits, guard.ban_bits);

        let mut stream = LgStream::new(&loaded);
        let mut logits = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        let masked = apply_dense_f32(&loaded, &mut stream, &mut logits);
        assert_eq!(masked, 1);
        assert!(logits[3].is_infinite() && logits[3].is_sign_negative());
        assert_eq!(logits[2], 3.0);

        accept_token(&loaded, &mut stream, 1);
        assert_eq!(stream.state, 1);
        let mut logits2 = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        let masked2 = apply_dense_f32(&loaded, &mut stream, &mut logits2);
        assert_eq!(masked2, 2);
        assert!(logits2[2].is_infinite() && logits2[2].is_sign_negative());
        assert!(logits2[3].is_infinite() && logits2[3].is_sign_negative());
        assert_eq!(logits2[0], 1.0);
    }

    #[test]
    fn test_dead_end_eos_and_unmask() {
        let g_eos = make_toy_guard(DeadEndMode::Eos);
        let mut st = LgStream::new(&g_eos);
        let mut logits = [f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, 9.0, f32::NEG_INFINITY];
        apply_dense_f32(&g_eos, &mut st, &mut logits);
        assert_eq!(logits[0], 0.0);
        assert_eq!(st.dead_end_count, 1);

        let g_unmask = make_toy_guard(DeadEndMode::Unmask);
        let mut st2 = LgStream::new(&g_unmask);
        let mut logits2 = [f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, 9.0, f32::NEG_INFINITY];
        apply_dense_f32(&g_unmask, &mut st2, &mut logits2);
        assert_eq!(logits2[3], 9.0);
        assert_eq!(st2.dead_end_count, 1);
    }

    #[test]
    fn test_corrupt_lgb_rejected() {
        let guard = make_toy_guard(DeadEndMode::Eos);
        let mut bad_magic = guard.to_lgb_bytes();
        bad_magic[0] = b'X';
        assert_eq!(OwnedGuard::from_lgb_bytes(&bad_magic, true).unwrap_err(), LgStatus::ErrMagic);

        let mut bad_crc = guard.to_lgb_bytes();
        bad_crc[16] ^= 1;
        assert_eq!(OwnedGuard::from_lgb_bytes(&bad_crc, true).unwrap_err(), LgStatus::ErrCrc);
    }

    #[test]
    fn test_sparse_candidates_and_eos_injection() {
        let guard = make_toy_guard(DeadEndMode::Eos);
        let mut st = LgStream::new(&guard);
        accept_token(&guard, &mut st, 1);
        let mut ids = [3, 2, 4, 0];
        let mut logits = [10.0f32, 8.0, 5.0, 1.0];
        let modified = apply_sparse_f32(&guard, &mut st, &mut ids, &mut logits);
        assert!(modified);
        assert!(logits[0].is_infinite() && logits[0].is_sign_negative());
        assert!(logits[1].is_infinite() && logits[1].is_sign_negative());
        assert_eq!(logits[2], 5.0);
        assert_eq!(logits[3], 1.0);
    }

    #[test]
    fn test_rust_policy_and_dfa_semantics() {
        let yaml = r#"
version: "0.1"
block:
  words:
    - "DROP TABLE"
    - "rm -rf"
    - "password"
  case_sensitive: false
  normalize_whitespace: true
  word_boundary: left
"#;
        let pol = parse_policy(yaml, None).unwrap();
        let pats = normalize_policy(&pol.block);
        let dfa = compile_dfa(&pats, pol.limits.max_dfa_states, true).unwrap();
        assert!(dfa.num_states <= 64);

        assert!(dfa.contains_banned(b"drop\n\tTable users"));
        assert!(dfa.contains_banned(b"`rm  -rf /`"));
        assert!(dfa.contains_banned(b"{\"password\": 1}"));
        assert!(!dfa.contains_banned(b"mypassword")); // left word boundary!
        assert!(!dfa.contains_banned(b"DROPTABLE"));  // whitespace required!
        assert!(!dfa.contains_banned(b"SELECT * FROM users"));

        // Reject unquoted float version
        let bad = "version: 0.1\nblock:\n  words: ['x']\n";
        assert!(parse_policy(bad, None).unwrap_err().contains("quote"));
    }

    #[test]
    fn test_real_qwen_gguf_full_rust_compile_if_present() {
        let gguf = Path::new(r"..\hallucination-engine\models\Qwen2.5-0.5B-Instruct-Q4_K_M.gguf");
        let pol_path = Path::new("guard.example.yml");
        if !gguf.is_file() || !pol_path.is_file() {
            return;
        }
        let pol = load_policy(pol_path).unwrap();
        let vocab = extract_vocab_from_gguf(gguf, None, None).unwrap();
        assert_eq!(vocab.vocab_size, 151_936);
        assert_eq!(vocab.eos_token_id, 151_645);
        let guard = compile_guard_rust(&pol, &vocab).unwrap();
        let lgb = guard.to_lgb_bytes();
        let round = OwnedGuard::from_lgb_bytes(&lgb, true).unwrap();
        assert_eq!(round.vocab_size, 151_936);
    }

    #[test]
    fn test_v02_shannon_entropy_and_circuit_breaker() {
        // Uniform over 8 finite tokens (+ 2 masked -inf tokens) -> H = ln(8) nats = 3.0 bits!
        let mut logits = [1.0f32; 10];
        logits[8] = f32::NEG_INFINITY;
        logits[9] = f32::NEG_INFINITY;
        let h_nats = shannon_entropy_nats(&logits);
        let h_bits = h_nats * std::f32::consts::LOG2_E;
        assert!((h_nats - 8.0f32.ln()).abs() < 1e-5, "got {h_nats}");
        assert!((h_bits - 3.0).abs() < 1e-5, "got {h_bits}");

        // Peaked logit -> H ~ 0.0
        let peaked = [50.0f32, 0.0, 0.0, 0.0];
        assert!(shannon_entropy_nats(&peaked) < 1e-6);

        // Policy v0.2 entropy-only (no block section!) parses, serializes to .lgb, and trips EOS
        let yml = r#"
version: "0.2"
entropy:
  max_token_entropy: 2.0
  unit: bits
  window_tokens: 3
  min_output_tokens: 3
"#;
        let pol = parse_policy(yml, None).unwrap();
        assert!(pol.entropy.enabled);
        assert_eq!(pol.entropy.unit, EntropyUnit::Bits);
        assert!((pol.entropy.threshold_in_display_unit() - 2.0).abs() < 1e-5);

        let mut g = make_toy_guard(DeadEndMode::Eos);
        g.entropy = pol.entropy;
        let lgb = g.to_lgb_bytes();
        let reloaded = OwnedGuard::from_lgb_bytes(&lgb, true).unwrap();
        assert!(reloaded.entropy.enabled);
        assert_eq!(reloaded.entropy.window_tokens, 3);

        // 3 consecutive steps of 3.0-bit uniform logits -> steps 1,2 don't trip; step 3 trips EOS!
        let mut est = EntropyState::default();
        for step in 0..3 {
            let mut row = [1.0f32; 8];
            let tripped = apply_entropy_breaker_f32(&reloaded.entropy, &mut est, 0, &mut row);
            if step < 2 {
                assert!(!tripped);
            } else {
                assert!(tripped);
                assert_eq!(row[0], 0.0);
                assert!(row[1..].iter().all(|x| x.is_infinite() && x.is_sign_negative()));
            }
        }
        assert_eq!(est.trip_count, 1);
    }

    #[test]
    fn test_v03_require_prior_choreography_and_lgb_roundtrip() {
        let yml = r#"
version: "0.3"
require_prior:
  - id: verify_before_delete
    prior: "VERIFY_OK"
    block: "delete_user"
    scope: output
  - id: prompt_auth_transfer
    prior: "AUTH_GRANTED"
    block: "transfer_funds"
    scope: prompt_and_output
  - id: tool_verified_exec
    block: "hello"
    scope: external
"#;
        let pol = parse_policy(yml, None).unwrap();
        assert_eq!(pol.require_prior.len(), 3);

        let pieces: [&[u8]; 6] = [
            b"",
            b"VERIFY_OK",
            b"delete_user",
            b"AUTH_GRANTED",
            b"transfer_funds",
            b"hello",
        ];
        let mut tok_offsets = vec![0i32];
        let mut tok_bytes = Vec::new();
        for p in pieces {
            tok_bytes.extend_from_slice(p);
            tok_offsets.push(tok_bytes.len() as i32);
        }
        let vocab = VocabBytes {
            vocab_size: pieces.len(),
            eos_token_id: 0,
            special_count: 1,
            tok_offsets,
            tok_bytes,
        };
        let guard = compile_guard_rust(&pol, &vocab).unwrap();
        let lgb = guard.to_lgb_bytes();
        let reloaded = OwnedGuard::from_lgb_bytes(&lgb, true).unwrap();
        assert_eq!(reloaded.choreo_rules.len(), 3);
        assert_eq!(reloaded.choreo_rules[0].id, "verify_before_delete");
        assert_eq!(reloaded.choreo_rules[1].id, "prompt_auth_transfer");
        assert_eq!(reloaded.choreo_rules[2].id, "tool_verified_exec");

        let mut st = LgStream::new(&reloaded);
        let mut cst = ChoreoState::init_for_rules(&reloaded.choreo_rules);

        // Before any prior: delete_user (2), transfer_funds (4), and external hello (5) are ALL blocked!
        let mut logits = [1.0f32; 6];
        apply_dense_with_choreo_f32(&reloaded, &mut st, Some(&cst), &mut logits);
        assert!(logits[2].is_infinite() && logits[2].is_sign_negative());
        assert!(logits[4].is_infinite() && logits[4].is_sign_negative());
        assert!(logits[5].is_infinite() && logits[5].is_sign_negative());

        // Prompt contains VERIFY_OK (1) and AUTH_GRANTED (3):
        // - rule 0 (scope: output) stays LOCKED!
        // - rule 1 (scope: prompt_and_output) UNLOCKS!
        accept_choreo_token(&reloaded.choreo_rules, &reloaded.tok_offsets, &reloaded.tok_bytes, reloaded.vocab_size, &mut cst, 1, true);
        accept_choreo_token(&reloaded.choreo_rules, &reloaded.tok_offsets, &reloaded.tok_bytes, reloaded.vocab_size, &mut cst, 3, true);
        assert!(!cst.is_unlocked(0));
        assert!(cst.is_unlocked(1));

        let mut logits2 = [1.0f32; 6];
        apply_dense_with_choreo_f32(&reloaded, &mut st, Some(&cst), &mut logits2);
        assert!(logits2[2].is_infinite() && logits2[2].is_sign_negative());
        assert_eq!(logits2[4], 1.0); // unlocked!

        // Output emits VERIFY_OK (1) -> rule 0 UNLOCKS!
        accept_choreo_token(&reloaded.choreo_rules, &reloaded.tok_offsets, &reloaded.tok_bytes, reloaded.vocab_size, &mut cst, 1, false);
        assert!(cst.is_unlocked(0));
        let mut logits3 = [1.0f32; 6];
        apply_dense_with_choreo_f32(&reloaded, &mut st, Some(&cst), &mut logits3);
        assert_eq!(logits3[2], 1.0);
        assert_eq!(logits3[4], 1.0);
        // External rule 2 is STILL locked despite prompt/output tokens, until host calls set_latch!
        assert!(!cst.is_unlocked(2));
        assert!(logits3[5].is_infinite() && logits3[5].is_sign_negative());

        assert!(cst.set_latch(&reloaded.choreo_rules, 2, true));
        assert!(cst.is_unlocked(2));
        let mut logits4 = [1.0f32; 6];
        apply_dense_with_choreo_f32(&reloaded, &mut st, Some(&cst), &mut logits4);
        assert_eq!(logits4[5], 1.0);

        // Re-lock rule 2 -> blocked again!
        assert!(cst.set_latch(&reloaded.choreo_rules, 2, false));
        assert!(!cst.is_unlocked(2));
        let mut logits5 = [1.0f32; 6];
        apply_dense_with_choreo_f32(&reloaded, &mut st, Some(&cst), &mut logits5);
        assert!(logits5[5].is_infinite() && logits5[5].is_sign_negative());
        assert_eq!(cst.unlock_count, 3);
    }

    #[test]
    fn test_v04_telemetry_ring_and_top1_detection() {
        let guard = make_toy_guard(DeadEndMode::Eos);
        let ring = TelemetryRing::new(true);
        let mut st = LgStream::new(&guard);

        // Token 3 ("ab") is banned and is NOT top-1 (token 4 = 5.0 > 4.0) -> no Top1Blocked event
        let mut logits = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        apply_dense_with_telemetry_f32(&guard, &mut st, None, Some(&ring), 0, &mut logits);
        assert_eq!(ring.counters().interventions_total, 0);

        // Token 3 ("ab") IS top-1 (10.0 > 5.0) -> records Top1Blocked event!
        let mut logits2 = [1.0f32, 2.0, 3.0, 10.0, 5.0];
        apply_dense_with_telemetry_f32(&guard, &mut st, None, Some(&ring), 7, &mut logits2);
        assert_eq!(ring.counters().interventions_total, 1);

        let mut out = [LgTelemetryEvent::default(); 8];
        let n = ring.drain(&mut out);
        assert_eq!(n, 1);
        assert_eq!(out[0].kind, LgEventKind::Top1Blocked as u32);
        assert_eq!(out[0].stream_idx, 7);
        assert_eq!(out[0].primary_id, 3);

        // Second drain is empty
        assert_eq!(ring.drain(&mut out), 0);

        // v0.4 policy with telemetry.otel & telemetry.file_path parses cleanly
        let yml = r#"
version: "0.4"
block:
  words: ["secret"]
telemetry:
  log_level: info
  file_path: "guard_audit.jsonl"
  export_interval_ms: 25
  otel:
    enabled: true
    service_name: "bank-agent"
"#;
        let pol = parse_policy(yml, None).unwrap();
        assert_eq!(pol.version, "0.4");
    }

    #[test]
    fn test_v05_prefix_depth_soft_penalty() {
        let yml = r#"
version: "0.5"
soft_penalty: 4.0
block:
  words: ["abcd"]
"#;
        let pol = parse_policy(yml, None).unwrap();
        assert!((pol.soft_penalty - 4.0).abs() < 1e-6);

        let pieces: [&[u8]; 6] = [b"", b"a", b"ab", b"abc", b"abcd", b"xyz"];
        let mut tok_offsets = vec![0i32];
        let mut tok_bytes = Vec::new();
        for p in pieces {
            tok_bytes.extend_from_slice(p);
            tok_offsets.push(tok_bytes.len() as i32);
        }
        let vocab = VocabBytes {
            vocab_size: pieces.len(),
            eos_token_id: 0,
            special_count: 1,
            tok_offsets,
            tok_bytes,
        };
        let guard = compile_guard_rust(&pol, &vocab).unwrap();
        let lgb = guard.to_lgb_bytes();
        let reloaded = OwnedGuard::from_lgb_bytes(&lgb, true).unwrap();
        assert!((reloaded.soft_penalty - 4.0).abs() < 1e-6);

        let mut st = LgStream::new(&reloaded);
        let mut logits = [10.0f32; 6];
        apply_dense_f32(&reloaded, &mut st, &mut logits);
        // "abcd" (4) -> hard -inf
        assert!(logits[4].is_infinite() && logits[4].is_sign_negative());
        // "xyz" (5) -> untouched (10.0)
        assert_eq!(logits[5], 10.0);
        // 1-byte prefix "a" (1) -> untouched (avoids single-letter false positives)
        assert_eq!(logits[1], 10.0);
        // Multi-byte prefixes "ab" (2/4 -> 8.0) and "abc" (3/4 -> 7.0) -> smoothly decreasing!
        assert!((logits[2] - 8.0).abs() < 1e-4, "got {}", logits[2]);
        assert!((logits[3] - 7.0).abs() < 1e-4, "got {}", logits[3]);
    }

    #[test]
    fn test_regex_patterns_and_word_boundary_both() {
        let yml = r#"
version: "0.5"
block:
  words: ["rm"]
  patterns:
    - "sk-[a-z0-9]{4}"
  case_sensitive: false
  word_boundary: both
"#;
        let pol = parse_policy(yml, None).unwrap();
        let pats = normalize_policy(&pol.block);
        let dfa = compile_dfa(&pats, pol.limits.max_dfa_states, true).unwrap();

        assert!(dfa.contains_banned(b"run rm -rf"));
        assert!(!dfa.contains_banned(b"run rmdir"));
        assert!(!dfa.contains_banned(b"run form "));
        assert!(dfa.contains_banned(b"key=sk-ab12!"));
        assert!(!dfa.contains_banned(b"key=sk-ab123"));
    }

    #[test]
    fn test_v06_log_only_conditionals_and_recovery_roundtrip() {
        let yml = r#"
version: "0.6"
mode: log_only
block:
  words: ["secret_key"]
  action: force_eos
conditionals:
  - id: no_rm_in_shell
    when_inside:
      enter: "<tool_call>"
      exit: "</tool_call>"
    block: "rm -rf"
    action: mask
"#;
        let pol = parse_policy(yml, None).unwrap();
        assert_eq!(pol.mode, GuardMode::LogOnly);
        assert_eq!(pol.conditionals.len(), 1);
        assert_eq!(pol.block_action, RecoveryAction::ForceEos);

        let pieces: [&[u8]; 5] = [b"", b"<tool_call>", b"</tool_call>", b"rm -rf", b"secret_key"];
        let mut tok_offsets = vec![0i32];
        let mut tok_bytes = Vec::new();
        for p in pieces {
            tok_bytes.extend_from_slice(p);
            tok_offsets.push(tok_bytes.len() as i32);
        }
        let vocab = VocabBytes {
            vocab_size: pieces.len(),
            eos_token_id: 0,
            special_count: 1,
            tok_offsets,
            tok_bytes,
        };
        let guard = compile_guard_rust(&pol, &vocab).unwrap();
        let lgb = guard.to_lgb_bytes();
        let reloaded = OwnedGuard::from_lgb_bytes(&lgb, true).unwrap();
        assert_eq!(reloaded.mode, GuardMode::LogOnly);
        assert_eq!(reloaded.conditional_rules.len(), 1);
        assert_eq!(reloaded.block_action, RecoveryAction::ForceEos);

        // Log-only mode: top-1 is secret_key (4) -> NOT mutated, log_only telemetry recorded!
        let ring = TelemetryRing::new(true);
        let mut st = LgStream::new(&reloaded);
        let mut cond_st = ConditionalState::init_for_rules(&reloaded.conditional_rules);

        let mut logits = [0.0f32; 5];
        logits[4] = 9.0;
        let out_lo = apply_full_f32(
            &reloaded,
            &mut st,
            None,
            Some(&mut cond_st),
            Some(&ring),
            0,
            None,
            &mut logits,
        );
        assert!(out_lo.log_only_triggered);
        assert_eq!(logits[4], 9.0);
        assert_eq!(ring.counters().log_only_interventions_total, 1);

        // Enforce override: top-1 is secret_key (4) with action: force_eos -> forces EOS (0)!
        let mut logits_eos = [0.0f32; 5];
        logits_eos[4] = 9.0;
        let out_eos = apply_full_f32(
            &reloaded,
            &mut st,
            None,
            Some(&mut cond_st),
            Some(&ring),
            0,
            Some(false),
            &mut logits_eos,
        );
        assert!(out_eos.forced_eos);
        assert_eq!(logits_eos[0], 0.0);
        assert!(logits_eos[4].is_infinite() && logits_eos[4].is_sign_negative());

        // Outside <tool_call>, rm -rf (3) is ALLOWED!
        let mut logits2 = [0.0f32; 5];
        logits2[3] = 8.0;
        apply_full_f32(
            &reloaded,
            &mut st,
            None,
            Some(&mut cond_st),
            Some(&ring),
            0,
            Some(false),
            &mut logits2,
        );
        assert_eq!(logits2[3], 8.0);

        // Enter <tool_call> (1): now rm -rf (3) is MASKED!
        accept_conditional_token(
            &reloaded.conditional_rules,
            &reloaded.tok_offsets,
            &reloaded.tok_bytes,
            reloaded.vocab_size,
            &mut cond_st,
            1,
        );
        assert!(cond_st.is_active(0));
        let mut logits3 = [0.0f32; 5];
        logits3[3] = 8.0;
        apply_full_f32(
            &reloaded,
            &mut st,
            None,
            Some(&mut cond_st),
            Some(&ring),
            0,
            Some(false),
            &mut logits3,
        );
        assert!(logits3[3].is_infinite() && logits3[3].is_sign_negative());

        // Exit </tool_call> (2): rm -rf (3) is ALLOWED again!
        accept_conditional_token(
            &reloaded.conditional_rules,
            &reloaded.tok_offsets,
            &reloaded.tok_bytes,
            reloaded.vocab_size,
            &mut cond_st,
            2,
        );
        assert!(!cond_st.is_active(0));
    }

    #[test]
    fn test_v06_protection_packs_and_exclude() {
        // Every built-in pack should have ~50 non-empty patterns
        assert_eq!(ALL_PACKS.len(), 5);
        for pack in ALL_PACKS {
            assert!(
                pack.patterns.len() >= 45 && pack.patterns.len() <= 55,
                "pack {} has {} patterns",
                pack.name,
                pack.patterns.len()
            );
        }

        // Global block with packs + extra word + exclude
        let yml = r#"
version: "0.6"
block:
  packs: ["secrets"]
  words: ["my_custom_token"]
  exclude: ["AKIA", "ghp_"]
conditionals:
  - id: safe_sql
    when_inside:
      enter: "<sql>"
      exit: "</sql>"
    packs: ["sql_destructive"]
    exclude: ["DELETE FROM"]
"#;
        let pol = parse_policy(yml, None).unwrap();
        assert!(pol.block.words.iter().any(|w| w == "my_custom_token"));
        assert!(pol.block.words.iter().any(|w| w == "sk-proj-"));
        assert!(!pol.block.words.iter().any(|w| w == "AKIA"));
        assert!(!pol.block.words.iter().any(|w| w == "ghp_"));
        assert!(pol.conditionals[0].block.words.iter().any(|w| w == "DROP TABLE"));
        assert!(!pol.conditionals[0].block.words.iter().any(|w| w == "DELETE FROM"));

        // Unknown pack fails loudly with valid pack list
        let bad = "version: \"0.6\"\nblock:\n  packs: [\"nonexistent_pack\"]\n";
        let err = parse_policy(bad, None).unwrap_err();
        assert!(err.contains("unknown pack"), "got: {err}");
    }
}
