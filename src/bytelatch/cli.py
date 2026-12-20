"""Thin Python CLI entry point (`bytelatch`) backed 100% by Rust `bytelatch_core`.

Installed automatically by `pip install bytelatch`:
  bytelatch check guard.yml
  bytelatch explain guard.yml --text "DROP TABLE users"
  bytelatch compile guard.yml --gguf model.gguf -o guard.lgb
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bytelatch import __version__
from bytelatch._rust import RustGuard, check_policy_yaml, contains_banned_text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bytelatch",
        description="ByteLatch: deterministic byte-level LLM logit circuit breaker CLI.",
    )
    parser.add_argument("--version", action="version", version=f"bytelatch {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_check = sub.add_parser("check", help="Validate a guard.yml policy file in Rust")
    p_check.add_argument("policy", type=Path, help="Path to guard.yml")

    p_explain = sub.add_parser("explain", help="Check whether text matches a policy's block rules")
    p_explain.add_argument("policy", type=Path, help="Path to guard.yml")
    p_explain.add_argument("--text", required=True, help="Text snippet to test")

    p_compile = sub.add_parser("compile", help="Precompile guard.yml + .gguf into a portable .lgb binary")
    p_compile.add_argument("policy", type=Path, help="Path to guard.yml")
    p_compile.add_argument("--gguf", type=Path, required=True, help="Path to .gguf model file")
    p_compile.add_argument("-o", "--output", type=Path, required=True, help="Output .lgb path")

    args = parser.parse_args(argv)

    if args.cmd == "check":
        yaml_text = args.policy.read_text(encoding="utf-8-sig")
        states, allow_opt_out = check_policy_yaml(yaml_text)
        print(f"OK: {args.policy} ({states} base DFA states, allow_opt_out={allow_opt_out})")
        return 0

    if args.cmd == "explain":
        yaml_text = args.policy.read_text(encoding="utf-8-sig")
        matched = contains_banned_text(yaml_text, args.text)
        print(f"matched={matched} text={args.text!r}")
        return 1 if matched else 0

    if args.cmd == "compile":
        guard = RustGuard.from_yaml_and_gguf(args.policy, args.gguf)
        out_path = guard.save_lgb(args.output)
        print(
            f"Compiled {out_path} ({guard.num_states} DFA states, "
            f"{guard.num_choreo_rules} require_prior rules, {guard.vocab_size} vocab)"
        )
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
