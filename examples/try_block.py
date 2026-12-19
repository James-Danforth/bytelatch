"""Interactive test script for ByteLatch v0.2 (word blocking + rolling entropy circuit breaker).

Examples:
    # Block specific words:
    python examples/try_block.py --block "Paris" --prompt "What is the capital of France?"

    # Entropy circuit breaker only (halts when model starts guessing/hallucinating):
    python examples/try_block.py --max-entropy 2.5 --entropy-unit bits --prompt "What did President Zorpflax announce on Mars in 2089?"

    # Both word blocking AND entropy breaker together:
    python examples/try_block.py --block "Paris" --max-entropy 3.0 --entropy-unit bits --prompt "What is the capital of France?"
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
EXAMPLES_DIR = REPO_ROOT / "examples"
for p in (str(SRC_DIR), str(EXAMPLES_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bytelatch._rust import contains_banned_text, shannon_entropy
from bytelatch.session import GuardSession
from run_local_qwen_demo import (
    DEFAULT_LLAMA_DLL,
    DEFAULT_MODEL,
    LocalLlamaEngine,
    _format_qwen_prompt,
)

_LOG_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)
_SILENT_CB = _LOG_CB_TYPE(lambda _level, _text, _user: None)


def _silence_llama_logs(dll_path: Path) -> None:
    import os

    os.add_dll_directory(str(dll_path.parent))
    lib = ctypes.CDLL(str(dll_path))
    if hasattr(lib, "llama_log_set"):
        lib.llama_log_set.argtypes = [_LOG_CB_TYPE, ctypes.c_void_p]
        lib.llama_log_set.restype = None
        lib.llama_log_set(_SILENT_CB, None)


def _generate_with_trace(
    engine: LocalLlamaEngine,
    prompt: str,
    *,
    session: GuardSession | None,
    max_tokens: int,
    temperature: float,
    seed: int,
    entropy_unit: str,
) -> tuple[str, list[str], list[float], float, bool]:
    engine.lib.llama_kv_cache_clear(engine.ctx)
    prompt_ids = engine.tokenize(prompt, add_special=False)
    if session is not None:
        session.reset(0)

    rng = np.random.default_rng(seed)
    c_prompt = (ctypes.c_int32 * len(prompt_ids))(*prompt_ids)
    batch = engine.lib.llama_batch_get_one(c_prompt, len(prompt_ids), 0, 0)
    if int(engine.lib.llama_decode(engine.ctx, batch)) != 0:
        raise RuntimeError("llama_decode failed on prompt")

    pos = len(prompt_ids)
    generated: list[int] = []
    events: list[str] = []
    step_entropies: list[float] = []
    guard_us: list[float] = []
    tripped_entropy = False

    for step in range(max_tokens):
        logits_ptr = engine.lib.llama_get_logits_ith(engine.ctx, -1)
        logits = np.ctypeslib.as_array(logits_ptr, shape=(engine.n_vocab,))

        raw_top_id = int(np.argmax(logits))
        raw_top_logit = float(logits[raw_top_id])

        if session is not None:
            t0 = time.perf_counter()
            session.apply(logits)
            guard_us.append((time.perf_counter() - t0) * 1e6)
            h_cur = (
                session.last_entropy(0, unit=entropy_unit)
                if session.guard.entropy_enabled
                else shannon_entropy(logits, unit=entropy_unit)  # type: ignore[arg-type]
            )
            step_entropies.append(h_cur)
        else:
            step_entropies.append(shannon_entropy(logits, unit=entropy_unit))  # type: ignore[arg-type]

        if temperature <= 0.0:
            next_tid = int(np.argmax(logits))
        else:
            scaled = logits / np.float32(temperature)
            m = float(np.max(scaled))
            if not np.isfinite(m):
                next_tid = engine.eos_id
            else:
                probs = np.exp(scaled - m).astype(np.float64)
                probs = np.where(np.isfinite(probs), probs, 0.0)
                s = float(probs.sum())
                next_tid = engine.eos_id if s <= 0.0 else int(rng.choice(engine.n_vocab, p=probs / s))

        if session is not None and session.entropy_tripped(0):
            tripped_entropy = True
            events.append(
                f"  step {step:2d}: [ENTROPY BREAKER TRIPPED] "
                f"rolling={session.rolling_entropy(0, unit=entropy_unit):.2f} {entropy_unit} "
                f"(last={session.last_entropy(0, unit=entropy_unit):.2f}) -> forced EOS!"
            )
            break

        if session is not None and np.isneginf(logits[raw_top_id]):
            wanted = engine.token_to_bytes(raw_top_id).decode("utf-8", errors="replace")
            chosen = engine.token_to_bytes(next_tid).decode("utf-8", errors="replace")
            events.append(
                f"  step {step:2d}: [WORD BLOCKED] top-1 {wanted!r} (id={raw_top_id}, logit={raw_top_logit:.2f} -> -inf) "
                f"-> fell back to {chosen!r} (id={next_tid}, logit={float(logits[next_tid]):.2f})"
            )

        if next_tid == engine.eos_id:
            break

        generated.append(next_tid)
        if session is not None:
            session.accept(next_tid, stream_idx=0)

        c_tok = (ctypes.c_int32 * 1)(next_tid)
        step_batch = engine.lib.llama_batch_get_one(c_tok, 1, pos, 0)
        if int(engine.lib.llama_decode(engine.ctx, step_batch)) != 0:
            break
        pos += 1

    text = b"".join(engine.token_to_bytes(t) for t in generated).decode("utf-8", errors="replace")
    med_us = float(np.median(guard_us)) if guard_us else 0.0
    return text, events, step_entropies, med_us, tripped_entropy


def main() -> int:
    p = argparse.ArgumentParser(description="Test ByteLatch v0.2 (word blocking + entropy breaker) on Qwen2.5-0.5B")
    p.add_argument("--block", nargs="*", default=[], help="Optional words/phrases to ban")
    p.add_argument("--prompt", type=str, required=True, help="Prompt to ask the model")
    p.add_argument("--max-entropy", type=float, default=None, help="Trip EOS if rolling entropy exceeds this value")
    p.add_argument("--entropy-unit", choices=["bits", "nats"], default="bits")
    p.add_argument("--entropy-window", type=int, default=6)
    p.add_argument("--entropy-min-tokens", type=int, default=6)
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--case-sensitive", action="store_true")
    p.add_argument("--verbose-llama", action="store_true", help="Show llama.dll model-loader logs")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--llama-dll", type=Path, default=DEFAULT_LLAMA_DLL)
    args = p.parse_args()

    if not args.block and args.max_entropy is None:
        p.error("Specify at least one of --block <words...> or --max-entropy <float>")

    if not args.verbose_llama:
        _silence_llama_logs(args.llama_dll)

    # Build guard.yml v0.2 inline
    lines = ['version: "0.2"']
    if args.block:
        lines.extend(["block:", "  words:"])
        for w in args.block:
            escaped = w.replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'    - "{escaped}"')
        lines.append(f"  case_sensitive: {'true' if args.case_sensitive else 'false'}")
        lines.append("  normalize_whitespace: true")
    if args.max_entropy is not None:
        lines.extend([
            "entropy:",
            f"  max_token_entropy: {args.max_entropy}",
            f"  unit: {args.entropy_unit}",
            f"  window_tokens: {args.entropy_window}",
            f"  min_output_tokens: {args.entropy_min_tokens}",
        ])
    yaml_text = "\n".join(lines) + "\n"

    t0 = time.perf_counter()
    session = GuardSession.from_policy(yaml_text, args.model, num_streams=1)
    compile_ms = (time.perf_counter() - t0) * 1000.0

    print(f"Prompt         : {args.prompt!r}")
    if args.block:
        print(f"Blocked words  : {args.block} (case_sensitive={args.case_sensitive})")
    if args.max_entropy is not None:
        print(
            f"Entropy breaker: max={args.max_entropy} {args.entropy_unit} "
            f"(window={args.entropy_window}, min_tokens={args.entropy_min_tokens})"
        )
    print(
        f"Rust compile   : {session.guard.num_states} DFA states x {session.guard.vocab_size} vocab "
        f"in {compile_ms:.1f} ms\n"
    )

    engine = LocalLlamaEngine(args.llama_dll, args.model, n_ctx=512)
    try:
        full_prompt = _format_qwen_prompt(args.prompt)
        raw_out, _, raw_h, _, _ = _generate_with_trace(
            engine,
            full_prompt,
            session=None,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
            entropy_unit=args.entropy_unit,
        )
        guarded_out, events, guard_h, med_us, tripped = _generate_with_trace(
            engine,
            full_prompt,
            session=session,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
            entropy_unit=args.entropy_unit,
        )

        raw_mean_h = float(np.mean(raw_h)) if raw_h else 0.0
        guard_mean_h = float(np.mean(guard_h)) if guard_h else 0.0

        print(f"=== UNGUARDED OUTPUT (mean H = {raw_mean_h:.2f} {args.entropy_unit}) ===")
        print(raw_out.strip())
        if args.block:
            print(f"  -> contains banned word? {contains_banned_text(yaml_text, raw_out)}")
        print()

        print(
            f"=== BYTELATCH v0.2 (RUST) OUTPUT (median {med_us:.1f} us/step, "
            f"mean H = {guard_mean_h:.2f} {args.entropy_unit}) ==="
        )
        print(guarded_out.strip())
        if args.block:
            print(f"  -> contains banned word? {contains_banned_text(yaml_text, guarded_out)}")
        if args.max_entropy is not None:
            print(f"  -> entropy breaker tripped? {tripped}")

        if events:
            print(f"\n=== INTERCEPTIONS ({len(events)}) ===")
            for line in events:
                print(line)
        return 0
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
