//! Standalone native Rust CLI binary (`bytelatch` / `bytelatch.exe`).
//!
//! Zero Python required! Subcommands:
//!   bytelatch check <guard.yml>
//!   bytelatch compile <guard.yml> --gguf <model.gguf> [-o <guard.lgb>]
//!   bytelatch explain <guard.yml> --text "<sample>"

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use bytelatch_core::{
    compile_dfa, compile_guard_rust, extract_vocab_from_gguf, load_policy, normalize_policy,
    ChoreoScope,
};

fn usage() -> ! {
    eprintln!(
        "bytelatch {} (native Rust CLI)\n\n\
         USAGE:\n\
           bytelatch check <guard.yml>\n\
           bytelatch compile <guard.yml> --gguf <model.gguf> [-o <guard.lgb>]\n\
           bytelatch explain <guard.yml> --text <string> [--json]",
        env!("CARGO_PKG_VERSION")
    );
    process::exit(2);
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    match args[0].as_str() {
        "check" => {
            if args.len() < 2 {
                usage();
            }
            let path = PathBuf::from(&args[1]);
            let t0 = Instant::now();
            let policy = load_policy(&path).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                process::exit(1);
            });
            let patterns = normalize_policy(&policy.block);
            let dfa = compile_dfa(&patterns, policy.limits.max_dfa_states, true).unwrap_or_else(
                |e| {
                    eprintln!("error: {e}");
                    process::exit(1);
                },
            );
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let est_mib = (dfa.num_states * 152_064_usize.div_ceil(32) * 4) as f64 / (1024.0 * 1024.0);
            println!(
                "OK  {} (v{}, sha256={}, {:.2} ms)",
                path.display(),
                policy.version,
                &policy.sha256_hex[..12],
                ms
            );
            println!(
                "    patterns: {} | dfa_states: {} / {} | est_ban_table @ 152k: {:.2} MiB",
                patterns.len(),
                dfa.num_states,
                policy.limits.max_dfa_states,
                est_mib
            );
        }
        "compile" => {
            if args.len() < 2 {
                usage();
            }
            let pol_path = PathBuf::from(&args[1]);
            let mut gguf_path: Option<PathBuf> = None;
            let mut out_path: Option<PathBuf> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--gguf" if i + 1 < args.len() => {
                        gguf_path = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    "-o" | "--output" if i + 1 < args.len() => {
                        out_path = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            let Some(gguf) = gguf_path else {
                eprintln!("error: --gguf <model.gguf> is required");
                process::exit(2);
            };
            let t0 = Instant::now();
            let policy = load_policy(&pol_path).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                process::exit(1);
            });
            let vocab = extract_vocab_from_gguf(&gguf, None, None).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                process::exit(1);
            });
            let guard = compile_guard_rust(&policy, &vocab).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                process::exit(1);
            });
            let lgb = guard.to_lgb_bytes();
            if let Some(ref out) = out_path {
                if let Err(e) = fs::write(out, &lgb) {
                    eprintln!("error writing {}: {e}", out.display());
                    process::exit(1);
                }
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "COMPILED {} + {} -> {} states x {} vocab in {:.2} ms (100% Rust)",
                pol_path.display(),
                gguf.file_name().unwrap_or_default().to_string_lossy(),
                guard.num_states,
                guard.vocab_size,
                ms
            );
            println!(
                "    ban_table: {:.2} MiB | eos={} | .lgb size: {:.2} MiB{}",
                (guard.num_states as f64 * guard.num_words as f64 * 4.0) / 1_048_576.0,
                guard.eos_token_id,
                lgb.len() as f64 / 1_048_576.0,
                out_path
                    .map(|p| format!(" -> {}", p.display()))
                    .unwrap_or_default()
            );
        }
        "explain" => {
            if args.len() < 4 {
                usage();
            }
            let pol_path = PathBuf::from(&args[1]);
            let mut text: Option<String> = None;
            let mut as_json = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--text" if i + 1 < args.len() => {
                        text = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    _ => usage(),
                }
            }
            let Some(text) = text else {
                usage();
            };
            let policy = load_policy(&pol_path).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                process::exit(1);
            });
            let patterns = normalize_policy(&policy.block);
            let dfa = compile_dfa(&patterns, policy.limits.max_dfa_states, true).unwrap_or_else(
                |e| {
                    eprintln!("error: {e}");
                    process::exit(1);
                },
            );
            let bytes = text.as_bytes();
            let hits = dfa.match_end_offsets(bytes);
            let matched = !hits.is_empty();

            let mut matched_pats: Vec<(&str, bool)> = Vec::new();
            for pat in &patterns {
                if let Ok(single) =
                    compile_dfa(std::slice::from_ref(pat), policy.limits.max_dfa_states, false)
                {
                    if single.contains_banned(bytes) {
                        matched_pats.push((pat.source.as_str(), pat.regex.is_some()));
                    }
                }
            }

            let mut choreo_results: Vec<(&str, &str, bool, bool)> = Vec::new();
            for rule in &policy.require_prior {
                let scope_str = match rule.scope {
                    ChoreoScope::Output => "output",
                    ChoreoScope::PromptAndOutput => "prompt_and_output",
                    ChoreoScope::External => "external",
                };
                let prior_pats = normalize_policy(&rule.prior);
                let prior_m = if prior_pats.is_empty() {
                    false
                } else {
                    compile_dfa(&prior_pats, policy.limits.max_dfa_states, false)
                        .map(|d| d.contains_banned(bytes))
                        .unwrap_or(false)
                };
                let block_pats = normalize_policy(&rule.block);
                let block_m = if block_pats.is_empty() {
                    false
                } else {
                    compile_dfa(&block_pats, policy.limits.max_dfa_states, false)
                        .map(|d| d.contains_banned(bytes))
                        .unwrap_or(false)
                };
                choreo_results.push((rule.id.as_str(), scope_str, prior_m, block_m));
            }

            let mut cond_results: Vec<(&str, bool, bool)> = Vec::new();
            for crule in &policy.conditionals {
                let enter_dfa =
                    compile_dfa(&normalize_policy(&crule.enter), policy.limits.max_dfa_states, false);
                let exit_dfa =
                    compile_dfa(&normalize_policy(&crule.exit), policy.limits.max_dfa_states, false);
                let block_dfa =
                    compile_dfa(&normalize_policy(&crule.block), policy.limits.max_dfa_states, false);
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
                cond_results.push((crule.id.as_str(), active, block_hit));
            }

            if as_json {
                let offs: Vec<String> = hits.iter().map(|o| o.to_string()).collect();
                let mp: Vec<String> = matched_pats
                    .iter()
                    .map(|(src, is_re)| {
                        format!("{{\"source\":{},\"is_regex\":{is_re}}}", json_escape(src))
                    })
                    .collect();
                let cr: Vec<String> = choreo_results
                    .iter()
                    .map(|(id, sc, pm, bm)| {
                        format!(
                            "{{\"id\":{},\"scope\":{},\"prior_matched\":{pm},\"block_matched\":{bm}}}",
                            json_escape(id),
                            json_escape(sc)
                        )
                    })
                    .collect();
                let cnd: Vec<String> = cond_results
                    .iter()
                    .map(|(id, act, bm)| {
                        format!(
                            "{{\"id\":{},\"active_at_end\":{act},\"block_matched\":{bm}}}",
                            json_escape(id)
                        )
                    })
                    .collect();
                println!(
                    "{{\"matched\":{matched},\"match_end_offsets\":[{}],\"matched_patterns\":[{}],\"require_prior\":[{}],\"conditionals\":[{}]}}",
                    offs.join(","),
                    mp.join(","),
                    cr.join(","),
                    cnd.join(",")
                );
            } else {
                println!("matched={matched} text={text:?}");
                if !hits.is_empty() {
                    println!("  match_end_offsets: {hits:?}");
                }
                for (src, is_re) in &matched_pats {
                    let kind = if *is_re { "regex" } else { "word" };
                    println!("  matched_pattern ({kind}): {src:?}");
                }
                for (id, sc, pm, bm) in &choreo_results {
                    println!(
                        "  require_prior[{id}] (scope={sc}): prior_matched={pm} block_matched={bm}"
                    );
                }
                for (id, act, bm) in &cond_results {
                    println!(
                        "  conditional[{id}]: active_at_end={act} block_matched={bm}"
                    );
                }
            }
            if matched {
                process::exit(1);
            }
        }
        _ => usage(),
    }
}
