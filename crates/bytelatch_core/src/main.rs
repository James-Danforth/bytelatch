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
};

fn usage() -> ! {
    eprintln!(
        "bytelatch 0.1.0 (native Rust CLI)\n\n\
         USAGE:\n\
           bytelatch check <guard.yml>\n\
           bytelatch compile <guard.yml> --gguf <model.gguf> [-o <guard.lgb>]\n\
           bytelatch explain <guard.yml> --text <string>"
    );
    process::exit(2);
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
            if args.len() < 4 || args[2] != "--text" {
                usage();
            }
            let pol_path = PathBuf::from(&args[1]);
            let text = &args[3];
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
            let hits = dfa.match_end_offsets(text.as_bytes());
            if hits.is_empty() {
                println!("NO MATCH");
            } else {
                for off in hits {
                    println!("MATCH at byte {off}");
                }
            }
        }
        _ => usage(),
    }
}
