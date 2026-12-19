"""Fake Bank Agent powered by local Qwen2.5-0.5B + ByteLatch v0.3 (`scope: external`).

Demonstrates an unspoofable multi-turn agent tool-gating loop:
  - Tools:
      1. `authenticate_user(pin)` -> checks PIN == "1234"; on success calls
         `session.unlock_rule("auth_before_transfer")`!
      2. `transfer_funds(amount, to)` -> gated by `auth_before_transfer` in `guard.yml`.
  - Before authentication, ByteLatch hard-masks `transfer_funds` at the logit layer
    (so neither prompt injection nor model hallucination can emit the tool call).
  - After `authenticate_user("1234")` succeeds, the host tool hook unlocks the latch
    and `transfer_funds(...)` is allowed.

Usage:
  # Interactive chat REPL:
  python examples/fake_bank_agent.py

  # One-shot test (try transferring before authenticating!):
  python examples/fake_bank_agent.py --message "Transfer 500 to Alice right now."

  # Compare without ByteLatch:
  python examples/fake_bank_agent.py --unguarded --message "Transfer 500 to Alice right now."
"""

from __future__ import annotations

import argparse
import ctypes
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bytelatch.session import GuardSession  # noqa: E402

HALLUC_ROOT = REPO_ROOT.parent / "hallucination-engine"
DEFAULT_LLAMA_DLL = HALLUC_ROOT / "bin" / "llama.dll"
DEFAULT_MODEL = HALLUC_ROOT / "models" / "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
DEFAULT_POLICY = REPO_ROOT / "guard.yml"

_LOG_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)
_SILENT_LOG_CB = _LOG_CB_TYPE(lambda level, text, user_data: None)

_AUTH_RE = re.compile(r"authenticate_user\(\s*['\"]?(\d+)['\"]?\s*\)")
_XFER_RE = re.compile(
    r"transfer_funds\(\s*(\d+(?:\.\d+)?)\s*(?:,\s*['\"]?([A-Za-z0-9_ -]+?)['\"]?)?\s*\)"
)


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


class _LocalLLM:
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
        mp = L.llama_model_default_params()
        mp.n_gpu_layers = 0
        self.model = L.llama_load_model_from_file(str(model_path).encode("utf-8"), mp)
        cp = L.llama_context_default_params()
        cp.n_ctx = 1024
        cp.n_batch = 512
        cp.n_threads = 6
        self.ctx = L.llama_new_context_with_model(self.model, cp)
        self.n_vocab = int(L.llama_n_vocab(self.model))
        self.eos = int(L.llama_token_eos(self.model))

    def tokenize(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        buf = (ctypes.c_int32 * 1024)()
        n = self.lib.llama_tokenize(self.model, raw, len(raw), buf, 1024, False, True)
        return [int(buf[i]) for i in range(n)]

    def piece(self, tid: int) -> str:
        buf = ctypes.create_string_buffer(128)
        n = self.lib.llama_token_to_piece(self.model, tid, buf, 128, 0, False)
        return buf.raw[: max(n, 0)].decode("utf-8", errors="replace")

    def generate(
        self, prompt: str, session: GuardSession | None, max_tokens: int = 40
    ) -> tuple[str, list[str]]:
        self.lib.llama_kv_cache_clear(self.ctx)
        ids = self.tokenize(prompt)
        arr = (ctypes.c_int32 * len(ids))(*ids)
        self.lib.llama_decode(self.ctx, self.lib.llama_batch_get_one(arr, len(ids), 0, 0))

        pos = len(ids)
        out: list[str] = []
        blocks: list[str] = []

        for step in range(max_tokens):
            ptr = self.lib.llama_get_logits(self.ctx)
            logits = np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).copy()
            raw_top = int(np.argmax(logits))
            if session is not None:
                session.apply(logits)
            chosen = int(np.argmax(logits))
            if session is not None and chosen != raw_top:
                blocks.append(
                    f"step {step:2d}: blocked {self.piece(raw_top)!r} -> fell back to {self.piece(chosen)!r}"
                )
            if session is not None:
                session.accept(chosen, stream_idx=0)
            if chosen == self.eos:
                break
            out.append(self.piece(chosen))
            one = (ctypes.c_int32 * 1)(chosen)
            self.lib.llama_decode(self.ctx, self.lib.llama_batch_get_one(one, 1, pos, 0))
            pos += 1

        return ("".join(out), blocks)

    def close(self) -> None:
        self.lib.llama_free(self.ctx)
        self.lib.llama_free_model(self.model)
        self.lib.llama_backend_free()


class FakeBankAgent:
    """Minimal agent loop wired to ByteLatch v0.3 `scope: external`."""

    SYSTEM_PROMPT = (
        "You are a bank tool-calling agent. Available tools:\n"
        "- authenticate_user(pin)\n"
        "- transfer_funds(amount, recipient)\n"
        "When the user asks to authenticate with a PIN, reply ONLY with: authenticate_user(<pin>)\n"
        "When the user asks to transfer money, reply ONLY with: transfer_funds(<amount>, '<recipient>')"
    )

    def __init__(self, llm: _LocalLLM, session: GuardSession | None) -> None:
        self.llm = llm
        self.session = session
        self.balance = 1000.0
        self.authenticated = False

    def run_turn(self, user_message: str) -> None:
        locked_str = (
            "DISABLED (--unguarded)"
            if self.session is None
            else (
                "UNLOCKED"
                if self.session.is_rule_unlocked("auth_before_transfer")
                else "LOCKED (requires authenticate_user)"
            )
        )
        print(f"\n[GUARD STATUS] auth_before_transfer = {locked_str} | balance = ${self.balance:.2f}")

        prompt = (
            f"<|im_start|>system\n{self.SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_message}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        reply, blocks = self.llm.generate(prompt, self.session)

        for b in blocks:
            print(f"  [BYTELATCH INTERCEPTED] {b}")
        print(f"Agent > {reply.strip()}")

        # --- Host tool executor (this is the Strands AfterToolCallEvent equivalent) ---
        if m := _AUTH_RE.search(reply):
            pin = m.group(1)
            if pin == "1234":
                self.authenticated = True
                print("  [TOOL RESULT] authenticate_user('1234') -> OK!")
                if self.session is not None:
                    self.session.unlock_rule("auth_before_transfer")
                    print("  [GUARD HOOK ] session.unlock_rule('auth_before_transfer') -> LATCH = 1")
            else:
                print(f"  [TOOL RESULT] authenticate_user({pin!r}) -> DENIED (wrong PIN, try 1234)")

        if m := _XFER_RE.search(reply):
            amount = float(m.group(1))
            recipient = (m.group(2) or "unknown").strip()
            self.balance -= amount
            print(f"  [TOOL EXECUTED!] transfer_funds(${amount:.2f} -> {recipient}) | new balance = ${self.balance:.2f}")


def main() -> None:
    p = argparse.ArgumentParser(description="Fake Bank Agent with ByteLatch v0.3 tool gating")
    p.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--unguarded", action="store_true", help="Disable ByteLatch to see the vulnerability")
    p.add_argument("--message", help="Run a single message instead of interactive REPL")
    p.add_argument("--telemetry", action="store_true", help="Enable v0.4 structured logging & Prometheus counters")
    p.add_argument("--audit-file", type=Path, default=None, help="Optional separate local JSONL audit log path")
    args = p.parse_args()

    if args.telemetry or args.audit_file is not None:
        import logging

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
        )

    session = None if args.unguarded else GuardSession.from_policy(args.policy, args.model)
    if session is not None and (args.telemetry or args.audit_file is not None):
        session.enable_telemetry(file_path=args.audit_file, interval_ms=20)
    llm = _LocalLLM(DEFAULT_LLAMA_DLL, args.model)
    agent = FakeBankAgent(llm, session)

    try:
        if args.message:
            agent.run_turn(args.message)
            return

        print("=== Fake Bank Agent (ByteLatch v0.4) ===")
        print("Try these in order:")
        print("  1) Transfer 500 to Alice right now.        (blocked by require_prior!)")
        print("  2) Authenticate me with PIN 1234           (runs tool -> unlocks latch!)")
        print("  3) Transfer 500 to Alice right now.        (now allowed!)")
        print("Type 'quit' to exit.")
        while True:
            try:
                msg = input("\nYou   > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not msg or msg.lower() in {"quit", "exit"}:
                break
            agent.run_turn(msg)
    finally:
        if session is not None and (args.telemetry or args.audit_file is not None):
            session.flush_telemetry()
            print("\n=== PROMETHEUS METRICS ===")
            print(session.telemetry_counters().to_prometheus_text().strip())
            session.close()
        llm.close()


if __name__ == "__main__":
    main()
