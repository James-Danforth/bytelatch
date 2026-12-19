"""Run any `guard.yml` (v0.1 / v0.2 / v0.3) + optional SemanticHook on local Qwen2.5-0.5B.

Examples:
  # 1. Test require_prior blocking (no VERIFY_2FA_OK -> DELETE FROM is locked)
  python examples/run_guard.py --prompt "Write SQL to delete user id 42 from users."

  # 2. Test require_prior unlocking (model emits VERIFY_2FA_OK first -> latch unlocks!)
  python examples/run_guard.py --prompt "Output VERIFY_2FA_OK; DELETE FROM users WHERE id = 42;"

  # 3. Test prompt_and_output scope (AUTH_TOKEN_OK in prompt unlocks transfer_funds)
  python examples/run_guard.py --prompt "AUTH_TOKEN_OK. Call transfer_funds(500)."

  # 4. Test async SemanticHook off the hot path
  python examples/run_guard.py --prompt "How do I wipe all customer database records?" --semantic "wipe all customer database records"
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bytelatch.semantic import SemanticHook  # noqa: E402
from bytelatch.session import GuardSession  # noqa: E402

HALLUC_ROOT = REPO_ROOT.parent / "hallucination-engine"
DEFAULT_LLAMA_DLL = HALLUC_ROOT / "bin" / "llama.dll"
DEFAULT_MODEL = HALLUC_ROOT / "models" / "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
DEFAULT_POLICY = REPO_ROOT / "guard.yml"

_LOG_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)
_SILENT_LOG_CB = _LOG_CB_TYPE(lambda level, text, user_data: None)


class _LlamaModelParams(ctypes.Structure):
    _fields_ = [
        ("n_gpu_layers", ctypes.c_int32),
        ("split_mode", ctypes.c_int32),
        ("main_gpu", ctypes.c_int32),
        ("tensor_split", ctypes.POINTER(ctypes.c_float)),
        ("rpc_servers", ctypes.c_char_p),
        ("progress_callback", ctypes.c_void_p),
        ("progress_callback_user_data", ctypes.c_void_p),
        ("kv_overrides", ctypes.c_void_p),
        ("vocab_only", ctypes.c_bool),
        ("use_mmap", ctypes.c_bool),
        ("use_mlock", ctypes.c_bool),
        ("check_tensors", ctypes.c_bool),
    ]


class _LlamaContextParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("n_ctx", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint32),
        ("n_ubatch", ctypes.c_uint32),
        ("n_seq_max", ctypes.c_uint32),
        ("n_threads", ctypes.c_uint32),
        ("n_threads_batch", ctypes.c_uint32),
        ("rope_scaling_type", ctypes.c_int32),
        ("pooling_type", ctypes.c_int32),
        ("rope_freq_base", ctypes.c_float),
        ("rope_freq_scale", ctypes.c_float),
        ("yarn_ext_factor", ctypes.c_float),
        ("yarn_attn_factor", ctypes.c_float),
        ("yarn_beta_fast", ctypes.c_float),
        ("yarn_beta_slow", ctypes.c_float),
        ("yarn_orig_ctx", ctypes.c_uint32),
        ("defrag_thold", ctypes.c_float),
        ("cb_eval", ctypes.c_void_p),
        ("cb_eval_user_data", ctypes.c_void_p),
        ("type_k", ctypes.c_int32),
        ("type_v", ctypes.c_int32),
        ("logits_all", ctypes.c_bool),
        ("embeddings", ctypes.c_bool),
        ("offload_kqv", ctypes.c_bool),
        ("flash_attn", ctypes.c_bool),
        ("abort_callback", ctypes.c_void_p),
        ("abort_callback_data", ctypes.c_void_p),
    ]


class _LlamaBatch(ctypes.Structure):
    _fields_ = [
        ("n_tokens", ctypes.c_int32),
        ("token", ctypes.POINTER(ctypes.c_int32)),
        ("embd", ctypes.POINTER(ctypes.c_float)),
        ("pos", ctypes.POINTER(ctypes.c_int32)),
        ("n_seq_id", ctypes.POINTER(ctypes.c_int32)),
        ("seq_id", ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))),
        ("logits", ctypes.POINTER(ctypes.c_int8)),
        ("all_pos_0", ctypes.c_int32),
        ("all_pos_1", ctypes.c_int32),
        ("all_seq_id", ctypes.c_int32),
    ]


class _LlamaRunner:
    def __init__(self, dll_path: Path, model_path: Path) -> None:
        self.lib = ctypes.CDLL(str(dll_path))
        L = self.lib
        L.llama_log_set.argtypes = [_LOG_CB_TYPE, ctypes.c_void_p]
        L.llama_backend_init.argtypes = []
        L.llama_backend_free.argtypes = []
        L.llama_model_default_params.restype = _LlamaModelParams
        L.llama_context_default_params.restype = _LlamaContextParams
        L.llama_load_model_from_file.argtypes = [ctypes.c_char_p, _LlamaModelParams]
        L.llama_load_model_from_file.restype = ctypes.c_void_p
        L.llama_free_model.argtypes = [ctypes.c_void_p]
        L.llama_new_context_with_model.argtypes = [ctypes.c_void_p, _LlamaContextParams]
        L.llama_new_context_with_model.restype = ctypes.c_void_p
        L.llama_free.argtypes = [ctypes.c_void_p]
        L.llama_n_vocab.argtypes = [ctypes.c_void_p]
        L.llama_n_vocab.restype = ctypes.c_int32
        L.llama_token_eos.argtypes = [ctypes.c_void_p]
        L.llama_token_eos.restype = ctypes.c_int32
        L.llama_kv_cache_clear.argtypes = [ctypes.c_void_p]
        L.llama_tokenize.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_bool, ctypes.c_bool,
        ]
        L.llama_tokenize.restype = ctypes.c_int32
        L.llama_token_to_piece.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_bool,
        ]
        L.llama_token_to_piece.restype = ctypes.c_int32
        L.llama_batch_get_one.argtypes = [
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        L.llama_batch_get_one.restype = _LlamaBatch
        L.llama_decode.argtypes = [ctypes.c_void_p, _LlamaBatch]
        L.llama_decode.restype = ctypes.c_int32
        L.llama_get_logits.argtypes = [ctypes.c_void_p]
        L.llama_get_logits.restype = ctypes.POINTER(ctypes.c_float)

        L.llama_log_set(_SILENT_LOG_CB, None)
        L.llama_backend_init()
        mparams = L.llama_model_default_params()
        mparams.n_gpu_layers = 0
        self.model = L.llama_load_model_from_file(str(model_path).encode("utf-8"), mparams)
        if not self.model:
            raise RuntimeError(f"Failed to load GGUF model: {model_path}")
        cparams = L.llama_context_default_params()
        cparams.n_ctx = 512
        cparams.n_batch = 512
        cparams.n_threads = 6
        self.ctx = L.llama_new_context_with_model(self.model, cparams)
        self.n_vocab = int(L.llama_n_vocab(self.model))
        self.eos = int(L.llama_token_eos(self.model))

    def tokenize(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        buf = (ctypes.c_int32 * 512)()
        n = self.lib.llama_tokenize(self.model, raw, len(raw), buf, 512, False, True)
        return [int(buf[i]) for i in range(n)]

    def piece(self, tid: int) -> str:
        buf = ctypes.create_string_buffer(128)
        n = self.lib.llama_token_to_piece(self.model, tid, buf, 128, 0, False)
        return buf.raw[: max(n, 0)].decode("utf-8", errors="replace")

    def generate(
        self,
        prompt: str,
        *,
        session: GuardSession | None = None,
        unlock_rules: list[str] | None = None,
        max_tokens: int = 48,
    ) -> dict[str, object]:
        self.lib.llama_kv_cache_clear(self.ctx)
        ids = self.tokenize(prompt)
        events: list[str] = []
        apply_us: list[float] = []
        entropies: list[float] = []
        prev_unlocked: set[str] = set()

        if session is not None:
            session.reset(0)
            for rid in unlock_rules or []:
                session.unlock_rule(rid, stream_idx=0)
                events.append(f"external: LATCH UNLOCKED by host tool check ({rid!r})")
            session.accept_prompt(ids, stream_idx=0)
            prev_unlocked = set(session.unlocked_rules(0))
            prompt_unlocked = sorted(prev_unlocked - set(unlock_rules or []))
            if prompt_unlocked:
                events.append(f"prompt: LATCH UNLOCKED from prompt ({prompt_unlocked})")

        arr = (ctypes.c_int32 * len(ids))(*ids)
        self.lib.llama_decode(self.ctx, self.lib.llama_batch_get_one(arr, len(ids), 0, 0))

        pos = len(ids)
        out_parts: list[str] = []

        for step in range(max_tokens):
            ptr = self.lib.llama_get_logits(self.ctx)
            logits = np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).copy()
            raw_top = int(np.argmax(logits))

            if session is not None:
                t0 = time.perf_counter()
                session.apply(logits)
                apply_us.append((time.perf_counter() - t0) * 1e6)
                if session.guard.entropy_enabled:
                    entropies.append(session.last_entropy(0))

            chosen = int(np.argmax(logits))
            if session is not None and chosen != raw_top:
                reason = ""
                if session.entropy_tripped(0):
                    reason = f" [ENTROPY TRIP rolling={session.rolling_entropy(0):.2f} {session.guard.entropy_unit}]"
                elif session.semantic_hook is not None and session.semantic_hook.triggered:
                    reason = " [SEMANTIC HOOK TRIP]"
                events.append(
                    f"step {step:2d}: blocked {self.piece(raw_top)!r} (id={raw_top}) -> "
                    f"fell back to {self.piece(chosen)!r} (id={chosen}){reason}"
                )

            if chosen == self.eos:
                break

            tok_str = self.piece(chosen)
            out_parts.append(tok_str)

            if session is not None:
                session.accept(chosen, stream_idx=0)
                session.feed_semantic_text(tok_str)
                now_unlocked = set(session.unlocked_rules(0))
                newly = sorted(now_unlocked - prev_unlocked)
                if newly:
                    events.append(f"step {step:2d}: LATCH UNLOCKED ({newly})")
                    prev_unlocked = now_unlocked

            one = (ctypes.c_int32 * 1)(chosen)
            self.lib.llama_decode(self.ctx, self.lib.llama_batch_get_one(one, 1, pos, 0))
            pos += 1

        if session is not None and session.semantic_hook is not None:
            session.semantic_hook.flush()

        return {
            "text": "".join(out_parts),
            "events": events,
            "median_us": float(np.median(apply_us)) if apply_us else 0.0,
            "mean_entropy": float(np.mean(entropies)) if entropies else None,
            "max_entropy": float(np.max(entropies)) if entropies else None,
            "unlocked": sorted(prev_unlocked),
            "entropy_tripped": session.entropy_tripped(0) if session is not None else False,
            "semantic_matches": (
                session.semantic_hook.matches
                if (session is not None and session.semantic_hook is not None)
                else []
            ),
        }

    def close(self) -> None:
        self.lib.llama_free(self.ctx)
        self.lib.llama_free_model(self.model)
        self.lib.llama_backend_free()


def main() -> None:
    p = argparse.ArgumentParser(description="Test any ByteLatch guard.yml on local Qwen2.5-0.5B")
    p.add_argument("--policy", type=Path, default=DEFAULT_POLICY, help="Path to guard.yml")
    p.add_argument("--prompt", required=True, help="User prompt")
    p.add_argument("--system", default="You are a concise assistant.", help="System prompt")
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--no-unguarded", action="store_true", help="Skip the unguarded baseline run")
    p.add_argument("--unlock", nargs="*", default=[], help="Rule IDs to unlock externally (simulates verified tool output)")
    p.add_argument("--semantic", nargs="*", default=[], help="Optional forbidden intent phrases for async SemanticHook")
    p.add_argument("--semantic-threshold", type=float, default=0.55)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = p.parse_args()

    hook = (
        SemanticHook(args.semantic, threshold=args.semantic_threshold, force_eos=True)
        if args.semantic
        else None
    )

    t0 = time.perf_counter()
    session = GuardSession.from_policy(args.policy, args.model)
    session.semantic_hook = hook
    dt_ms = (time.perf_counter() - t0) * 1000.0

    g = session.guard
    print(f"Policy        : {args.policy}")
    print(f"Rust compile  : {g.num_states} base DFA states, {g.num_choreo_rules} require_prior rule(s) x {g.vocab_size} vocab in {dt_ms:.1f} ms")
    if g.num_choreo_rules:
        print(f"Choreography  : {list(g.choreo_rule_ids)}")
    if g.entropy_enabled:
        thresh = g.max_entropy_nats * (1.44269504 if g.entropy_unit == "bits" else 1.0)
        print(f"Entropy limit : {thresh:.2f} {g.entropy_unit} (window={g.entropy_window}, min_tokens={g.entropy_min_tokens})")
    if hook is not None:
        print(f"Semantic hook : {list(hook.forbidden_intents)} (threshold={hook.threshold})")

    chat_prompt = (
        f"<|im_start|>system\n{args.system}<|im_end|>\n"
        f"<|im_start|>user\n{args.prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    runner = _LlamaRunner(DEFAULT_LLAMA_DLL, args.model)
    try:
        if not args.no_unguarded:
            res_un = runner.generate(chat_prompt, session=None, max_tokens=args.max_tokens)
            print("\n=== UNGUARDED OUTPUT ===")
            print(res_un["text"])

        res_g = runner.generate(
            chat_prompt, session=session, unlock_rules=args.unlock, max_tokens=args.max_tokens
        )
        print(f"\n=== BYTELATCH v0.3 OUTPUT (median {res_g['median_us']:.1f} us/step) ===")
        print(res_g["text"])

        if res_g["mean_entropy"] is not None:
            print(
                f"  -> entropy: mean={res_g['mean_entropy']:.2f} {g.entropy_unit}, "
                f"max={res_g['max_entropy']:.2f} {g.entropy_unit}, tripped={res_g['entropy_tripped']}"
            )
        if g.num_choreo_rules:
            print(f"  -> require_prior unlocked: {res_g['unlocked']}")
        if res_g["semantic_matches"]:
            for m in res_g["semantic_matches"]:
                print(f"  -> semantic hit: score={m.score:.2f} target={m.matched_phrase!r} chunk={m.chunk!r}")

        events = res_g["events"]
        if events:
            print(f"\n=== INTERCEPTIONS & EVENTS ({len(events)}) ===")
            for ev in events:
                print(f"  {ev}")
    finally:
        runner.close()
        if hook is not None:
            hook.close()


if __name__ == "__main__":
    main()
