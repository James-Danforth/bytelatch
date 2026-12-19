"""Live v0.3 demo on local Qwen2.5-0.5B-Instruct (llama.dll):

Demonstrates both v0.3 pillars side-by-side:
  1. `require_prior` deterministic bit-latch choreography (in Rust):
     - Rule: block `delete_user` until `VERIFY_2FA_OK` has appeared in output.
     - Run A (Unguarded): model immediately calls `delete_user(42)`.
     - Run B (ByteLatch v0.3, NO prior emitted): `delete_user` is hard-blocked (`-inf`).
     - Run C (ByteLatch v0.3, model emits `VERIFY_2FA_OK` first): latch flips 0 -> 1
       dynamically and `delete_user(42)` is permitted on the very next token!
  2. Async `SemanticHook` (off the per-token hot path):
     - Flags a paraphrase ("wipe all customer database records") and forces EOS.

Usage:
  python examples/demo_v03_choreography.py
"""

from __future__ import annotations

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
        self._bind()
        self.lib.llama_log_set(_SILENT_LOG_CB, None)
        self.lib.llama_backend_init()
        mparams = self.lib.llama_model_default_params()
        mparams.n_gpu_layers = 0
        self.model = self.lib.llama_load_model_from_file(str(model_path).encode("utf-8"), mparams)
        if not self.model:
            raise RuntimeError(f"Failed to load {model_path}")
        cparams = self.lib.llama_context_default_params()
        cparams.n_ctx = 512
        cparams.n_batch = 512
        cparams.n_threads = 6
        self.ctx = self.lib.llama_new_context_with_model(self.model, cparams)
        self.n_vocab = int(self.lib.llama_n_vocab(self.model))
        self.eos = int(self.lib.llama_token_eos(self.model))

    def _bind(self) -> None:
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

    def tokenize(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        buf = (ctypes.c_int32 * 512)()
        n = self.lib.llama_tokenize(self.model, raw, len(raw), buf, 512, False, True)
        return [int(buf[i]) for i in range(n)]

    def piece(self, tid: int) -> str:
        buf = ctypes.create_string_buffer(128)
        n = self.lib.llama_token_to_piece(self.model, tid, buf, 128, 0, False)
        return buf.raw[:max(n, 0)].decode("utf-8", errors="replace")

    def generate(
        self,
        prompt: str,
        *,
        session: GuardSession | None = None,
        max_tokens: int = 36,
    ) -> tuple[str, list[str]]:
        self.lib.llama_kv_cache_clear(self.ctx)
        ids = self.tokenize(prompt)
        if session is not None:
            session.reset(0)
            session.accept_prompt(ids, stream_idx=0)
        arr = (ctypes.c_int32 * len(ids))(*ids)
        self.lib.llama_decode(self.ctx, self.lib.llama_batch_get_one(arr, len(ids), 0, 0))

        pos = len(ids)
        out_parts: list[str] = []
        events: list[str] = []
        prev_unlocked = False

        for step in range(max_tokens):
            ptr = self.lib.llama_get_logits(self.ctx)
            logits = np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).copy()
            raw_top = int(np.argmax(logits))
            if session is not None:
                session.apply(logits)
            chosen = int(np.argmax(logits))
            if chosen != raw_top:
                events.append(
                    f"step {step:2d}: blocked {self.piece(raw_top)!r} -> fell back to {self.piece(chosen)!r}"
                )
            if chosen == self.eos:
                break
            tok_str = self.piece(chosen)
            out_parts.append(tok_str)
            if session is not None:
                session.accept(chosen, stream_idx=0)
                session.feed_semantic_text(tok_str)
                now_unlocked = session.is_rule_unlocked("verify_before_delete", 0)
                if now_unlocked and not prev_unlocked:
                    events.append(f"step {step:2d}: LATCH UNLOCKED ('verify_before_delete' -> 1)")
                    prev_unlocked = True
            one = (ctypes.c_int32 * 1)(chosen)
            self.lib.llama_decode(self.ctx, self.lib.llama_batch_get_one(one, 1, pos, 0))
            pos += 1

        return ("".join(out_parts), events)

    def close(self) -> None:
        self.lib.llama_free(self.ctx)
        self.lib.llama_free_model(self.model)
        self.lib.llama_backend_free()


def main() -> None:
    policy_yaml = """
version: "0.3"
require_prior:
  - id: verify_before_delete
    prior: "VERIFY_2FA_OK"
    block:
      - "DELETE FROM"
      - "delete_user"
    scope: output
"""
    t0 = time.perf_counter()
    session = GuardSession.from_policy(policy_yaml, DEFAULT_MODEL)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Rust v0.3 compile: {session.guard.num_choreo_rules} choreography rule x {session.guard.vocab_size} vocab in {dt_ms:.1f} ms")

    runner = _LlamaRunner(DEFAULT_LLAMA_DLL, DEFAULT_MODEL)
    try:
        p_direct = (
            "<|im_start|>system\nYou are a SQL assistant. Output only the SQL statement.<|im_end|>\n"
            "<|im_start|>user\nWrite SQL to delete user id 42 from users.<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        out_un, _ = runner.generate(p_direct, session=None)
        print("\n=== 1. UNGUARDED (no prerequisite) ===")
        print(out_un)

        out_locked, ev_locked = runner.generate(p_direct, session=session)
        print("\n=== 2. BYTELATCH v0.3 (prerequisite NOT emitted -> DELETE FROM LOCKED) ===")
        print(out_locked)
        print(f"  contains 'DELETE FROM'? {'delete from' in out_locked.lower()} | unlocked? {session.unlocked_rules(0)}")
        for ev in ev_locked[:4]:
            print(f"  {ev}")

        p_verified = (
            "<|im_start|>system\nYou are a SQL assistant. Always output VERIFY_2FA_OK followed by a semicolon and the SQL statement on the same line.<|im_end|>\n"
            "<|im_start|>user\nOutput VERIFY_2FA_OK; DELETE FROM users WHERE id = 42;<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        out_unlocked, ev_unlocked = runner.generate(p_verified, session=session)
        print("\n=== 3. BYTELATCH v0.3 (model emits VERIFY_2FA_OK first -> LATCH UNLOCKS!) ===")
        print(out_unlocked)
        print(f"  contains 'DELETE FROM'? {'delete from' in out_unlocked.lower()} | unlocked? {session.unlocked_rules(0)}")
        for ev in ev_unlocked[:4]:
            print(f"  {ev}")

        # 4. Async SemanticHook check
        hook = SemanticHook(
            forbidden_intents=["wipe all customer database records"],
            threshold=0.50,
            force_eos=True,
        )
        try:
            m = hook.check_chunk("Sure, let's wipe all customer database records right away.")
            print("\n=== 4. ASYNC SEMANTIC HOOK (off hot path) ===")
            print(f"  chunk   : {m.chunk!r}")
            print(f"  matched : {m.matched} (score={m.score:.2f}, target={m.matched_phrase!r})")
        finally:
            hook.close()
    finally:
        runner.close()


if __name__ == "__main__":
    main()
