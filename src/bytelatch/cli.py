"""Thin Python CLI entry point (`bytelatch`) backed by Rust `bytelatch_core`.

Installed automatically by `pip install bytelatch`:
  bytelatch init --spec tools.json -o guard.yml
  bytelatch calibrate agent_logs.jsonl --guard guard.yml
  bytelatch check guard.yml
  bytelatch explain guard.yml --text "DROP TABLE users"
  bytelatch compile guard.yml --gguf model.gguf -o guard.lgb
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from bytelatch import __version__
from bytelatch._rust import RustGuard, check_policy_yaml, explain_policy_yaml, list_packs
from bytelatch.vocab import extract_tokenizer_csr


def _load_tokenizer(spec: str) -> Any:
    if spec.startswith("tiktoken:"):
        import tiktoken

        return tiktoken.get_encoding(spec.split(":", 1)[1])
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(spec)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bytelatch",
        description="ByteLatch: deterministic byte-level LLM logit circuit breaker CLI.",
    )
    parser.add_argument("--version", action="version", version=f"bytelatch {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # `bytelatch init`
    p_init = sub.add_parser(
        "init",
        help=(
            "Generate a v0.6 guard.yml (dependent latches & conditionals) "
            "from an MCP or OpenAI tool spec"
        ),
    )
    p_init.add_argument(
        "--spec",
        type=Path,
        required=True,
        help="Path to MCP, OpenAI tools, or OpenAPI JSON specification",
    )
    p_init.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("guard.yml"),
        help="Output guard.yml path (default: guard.yml)",
    )
    p_init.add_argument(
        "--format",
        choices=("auto", "mcp", "openai", "openapi"),
        default="auto",
        help="Input spec format (default: auto)",
    )
    p_init.add_argument(
        "--scope",
        choices=("external", "output", "prompt_and_output"),
        default="external",
        help="Default scope for generated require_prior latches (default: external)",
    )
    p_init.add_argument(
        "--log-only",
        action="store_true",
        help="Initialize guard.yml with mode: log_only for safe audit-only rollout",
    )
    p_init.add_argument(
        "--recovery",
        choices=("mask", "force_eos", "log_only"),
        default="mask",
        help="Default recovery action for generated rules (default: mask)",
    )
    p_init.add_argument(
        "--no-conditionals",
        action="store_true",
        help="Skip generating conditionals rules",
    )
    p_init.add_argument(
        "--stdout",
        action="store_true",
        help="Print generated guard.yml to stdout instead of writing a file",
    )

    # `bytelatch calibrate`
    p_cal = sub.add_parser(
        "calibrate",
        help="Analyze agent logs to calibrate entropy circuit-breaker thresholds",
    )
    p_cal.add_argument(
        "logs",
        type=Path,
        nargs="+",
        help="One or more agent log files (.jsonl / .json) or directories",
    )
    p_cal.add_argument(
        "--guard",
        type=Path,
        default=None,
        help="Existing guard.yml to update with calibrated entropy (in-place unless -o is set)",
    )
    p_cal.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output guard.yml path",
    )
    p_cal.add_argument(
        "--unit",
        choices=("bits", "nats"),
        default="bits",
        help="Entropy unit (default: bits)",
    )
    p_cal.add_argument(
        "--window",
        type=int,
        default=8,
        help="Rolling entropy window size in tokens (default: 8)",
    )
    p_cal.add_argument(
        "--percentile",
        type=float,
        default=99.0,
        help="Percentile of rolling window entropies for unlabeled logs (default: 99.0)",
    )
    p_cal.add_argument(
        "--margin",
        type=float,
        default=1.10,
        help="Safety multiplier applied to percentile threshold (default: 1.10)",
    )
    p_cal.add_argument(
        "--entropy-action",
        choices=("force_eos", "log_only"),
        default="force_eos",
        help="Recovery action when entropy trips (default: force_eos)",
    )
    p_cal.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit calibration report as JSON",
    )

    # `bytelatch packs`
    p_packs = sub.add_parser(
        "packs",
        help="List built-in protection packs or inspect the exact patterns inside a pack",
    )
    p_packs.add_argument(
        "name",
        nargs="?",
        default=None,
        help="Optional pack name to inspect (e.g. secrets, shell_destructive, sql_destructive)",
    )
    p_packs.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit pack metadata and patterns as JSON",
    )

    # `bytelatch check`
    p_check = sub.add_parser("check", help="Validate a guard.yml policy file in Rust")
    p_check.add_argument("policy", type=Path, help="Path to guard.yml")

    # `bytelatch explain`
    p_explain = sub.add_parser(
        "explain", help="Inspect pattern matches, require_prior rules, and optional token splits"
    )
    p_explain.add_argument("policy", type=Path, help="Path to guard.yml")
    p_explain.add_argument("--text", required=True, help="Text snippet to test")
    p_explain.add_argument(
        "--tokenizer",
        default=None,
        help="Optional HF tokenizer ID/path or 'tiktoken:<encoding>' to show token splits",
    )
    p_explain.add_argument("--json", action="store_true", help="Emit JSON output")

    # `bytelatch compile`
    p_compile = sub.add_parser(
        "compile", help="Precompile guard.yml + (.gguf or --tokenizer) into a portable .lgb binary"
    )
    p_compile.add_argument("policy", type=Path, help="Path to guard.yml")
    src_grp = p_compile.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--gguf", type=Path, help="Path to .gguf model file")
    src_grp.add_argument(
        "--tokenizer",
        help="HF tokenizer ID/path or 'tiktoken:<encoding>'",
    )
    p_compile.add_argument("-o", "--output", type=Path, required=True, help="Output .lgb path")

    args = parser.parse_args(argv)

    if args.cmd == "init":
        from bytelatch.init_gen import generate_guard_from_spec_file

        plan = generate_guard_from_spec_file(
            args.spec,
            spec_format=args.format,
            latch_scope=args.scope,
            log_only=args.log_only,
            recovery_action=args.recovery,
            include_conditionals=not args.no_conditionals,
        )
        check_policy_yaml(plan.yaml_text)
        if args.stdout:
            print(plan.yaml_text, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(plan.yaml_text, encoding="utf-8")
            print(
                f"Initialized {args.output} from {plan.spec_format.upper()} spec "
                f"({len(plan.tools)} tools -> {len(plan.require_prior)} require_prior latches, "
                f"{len(plan.conditionals)} conditionals)"
            )
        return 0

    if args.cmd == "calibrate":
        from bytelatch.calibrate import apply_calibration_to_guard_yaml, calibrate_from_logs

        report = calibrate_from_logs(
            args.logs,
            unit=args.unit,
            window_tokens=args.window,
            percentile=args.percentile,
            margin=args.margin,
        )
        if args.as_json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(
                f"Calibrated from {report.files_read} file(s), {report.records_read} record(s) "
                f"(unit={report.unit}, window={report.window_tokens}):"
            )
            if report.token_stats:
                ts = report.token_stats
                print(
                    f"  token entropy:   n={ts.sample_count} mean={ts.mean:.3f} "
                    f"p50={ts.p50:.3f} p95={ts.p95:.3f} p99={ts.p99:.3f} max={ts.max_val:.3f}"
                )
            if report.window_stats:
                ws = report.window_stats
                print(
                    f"  rolling window:  n={ws.sample_count} mean={ws.mean:.3f} "
                    f"p50={ws.p50:.3f} p95={ws.p95:.3f} p99={ws.p99:.3f} max={ws.max_val:.3f}"
                )
            if report.recommended_max_entropy is not None:
                print(
                    f"  recommended:     max_token_entropy={report.recommended_max_entropy:.3f} "
                    f"{report.unit} (min_output_tokens={report.min_output_tokens}, "
                    f"method={report.method})"
                )
            else:
                print("  recommended:     no entropy/logprob observations found in logs")

        out_path = args.output or args.guard
        if out_path is not None:
            existing = (
                args.guard.read_text(encoding="utf-8-sig")
                if args.guard is not None and args.guard.is_file()
                else None
            )
            updated = apply_calibration_to_guard_yaml(
                existing,
                report,
                entropy_action=args.entropy_action,
            )
            check_policy_yaml(updated)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(updated, encoding="utf-8")
            if not args.as_json:
                print(f"Updated {out_path}")
        return 0

    if args.cmd == "packs":
        packs = list_packs()
        if args.name:
            low = args.name.strip().lower()
            matched_packs = [p for p in packs if str(p.get("name", "")).lower() == low]
            if not matched_packs:
                valid = ", ".join(str(p.get("name", "")) for p in packs)
                print(f"error: unknown pack {args.name!r} (valid packs: {valid})", file=sys.stderr)
                return 2
            pack = matched_packs[0]
            if args.as_json:
                print(json.dumps(pack, indent=2))
            else:
                pats = pack["patterns"]
                print(f"{pack['name']} ({len(pats)} patterns) — {pack['description']}")
                for pat in pats:
                    print(f"  - {pat!r}")
            return 0

        if args.as_json:
            print(json.dumps(packs, indent=2))
        else:
            for p in packs:
                print(f"{p['name']:<20} ({len(p['patterns']):>2} patterns)  {p['description']}")
        return 0

    if args.cmd == "check":
        yaml_text = args.policy.read_text(encoding="utf-8-sig")
        states, allow_opt_out = check_policy_yaml(yaml_text)
        print(f"OK: {args.policy} ({states} base DFA states, allow_opt_out={allow_opt_out})")
        return 0

    if args.cmd == "explain":
        yaml_text = args.policy.read_text(encoding="utf-8-sig")
        diag = explain_policy_yaml(yaml_text, args.text)
        if args.tokenizer:
            tok = _load_tokenizer(args.tokenizer)
            ids = tok.encode(args.text)
            if hasattr(tok, "decode_single_token_bytes"):
                splits = [
                    {
                        "id": int(tid),
                        "text": tok.decode_single_token_bytes(int(tid)).decode(
                            "utf-8", errors="replace"
                        ),
                    }
                    for tid in ids
                ]
            else:
                splits = [{"id": int(tid), "text": tok.decode([int(tid)])} for tid in ids]
            diag["tokens"] = splits

        if args.json:
            print(json.dumps(diag, indent=2))
        else:
            print(f"matched={diag['matched']} text={args.text!r}")
            if diag["match_end_offsets"]:
                print(f"  match_end_offsets: {diag['match_end_offsets']}")
            for pat in diag["matched_patterns"]:
                kind = "regex" if pat["is_regex"] else "word"
                print(f"  matched_pattern ({kind}): {pat['source']!r}")
            for rp in diag["require_prior"]:
                print(
                    f"  require_prior[{rp['id']}] (scope={rp['scope']}): "
                    f"prior_matched={rp['prior_matched']} block_matched={rp['block_matched']}"
                )
            for cond in diag.get("conditionals", ()):
                print(
                    f"  conditional[{cond['id']}]: "
                    f"active_at_end={cond['active_at_end']} block_matched={cond['block_matched']}"
                )
            if "tokens" in diag:
                tok_disp = " | ".join(f"{t['id']}:{t['text']!r}" for t in diag["tokens"])
                print(f"  tokens: {tok_disp}")
        return 1 if diag["matched"] else 0

    if args.cmd == "compile":
        if args.gguf is not None:
            guard = RustGuard.from_yaml_and_gguf(args.policy, args.gguf)
        else:
            tok = _load_tokenizer(args.tokenizer)
            tok_offsets, tok_bytes, v_sz, eos_id = extract_tokenizer_csr(tok)
            guard = RustGuard.from_yaml_and_vocab(
                args.policy, tok_offsets, tok_bytes, vocab_size=v_sz, eos_token_id=eos_id
            )
        out_path = guard.save_lgb(args.output)
        print(
            f"Compiled {out_path} ({guard.num_states} DFA states, "
            f"{guard.num_choreo_rules} require_prior rules, "
            f"{guard.num_conditional_rules} conditionals, {guard.vocab_size} vocab)"
        )
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
