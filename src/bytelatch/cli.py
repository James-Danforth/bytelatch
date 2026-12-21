"""Thin Python CLI entry point (`bytelatch`) backed 100% by Rust `bytelatch_core`.

Installed automatically by `pip install bytelatch`:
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
from bytelatch._rust import RustGuard, check_policy_yaml, explain_policy_yaml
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

    p_check = sub.add_parser("check", help="Validate a guard.yml policy file in Rust")
    p_check.add_argument("policy", type=Path, help="Path to guard.yml")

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
                        "text": tok.decode_single_token_bytes(int(tid)).decode("utf-8", errors="replace"),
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
            f"{guard.num_choreo_rules} require_prior rules, {guard.vocab_size} vocab)"
        )
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
