"""Thin SGLang `CustomLogitProcessor` adapter backed by Rust `bytelatch_core` + Triton."""

from __future__ import annotations

import os
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

from bytelatch._rust import RustGuard
from bytelatch.session import GuardSession
from bytelatch.vocab import extract_tokenizer_csr

if TYPE_CHECKING:
    import torch

try:
    from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor as _SGLangBase
except ImportError:

    class _SGLangBase:  # type: ignore[no-redef]
        def to_str(self) -> str:
            import json

            return json.dumps(
                {
                    "class": f"{self.__class__.__module__}.{self.__class__.__qualname__}",
                    "state": self.__dict__,
                }
            )


class _WorkerCache:
    def __init__(self, rust_guard: RustGuard, max_reqs: int = 4096) -> None:
        self.rust_guard = rust_guard
        self.max_reqs = max_reqs
        self._sessions: OrderedDict[Any, GuardSession] = OrderedDict()

    def get_session(
        self, req_key: Any, output_ids: Any, unlocked_rules: list[str] | None
    ) -> GuardSession:
        sess = self._sessions.get(req_key)
        if sess is None:
            sess = GuardSession(self.rust_guard, num_streams=1)
        else:
            self._sessions.move_to_end(req_key)
        if unlocked_rules:
            for rid in unlocked_rules:
                sess.unlock_rule(rid, stream_idx=0)
        sess.sync_output_ids(output_ids, stream_idx=0)
        self._sessions[req_key] = sess
        while len(self._sessions) > self.max_reqs:
            _, evicted = self._sessions.popitem(last=False)
            evicted.close()
        return sess


_CACHE: dict[tuple[str, str, int], _WorkerCache] = {}


def _resolve_cache(
    policy_path: str | None,
    lgb_path: str | None,
    tokenizer_id: str | None,
    device: torch.device,
    vocab_size: int,
) -> _WorkerCache | None:
    pol_key = str(lgb_path or policy_path or os.environ.get("BYTELATCH_POLICY", ""))
    key = (pol_key, str(device), vocab_size)
    if key in _CACHE:
        return _CACHE[key]
    if lgb_path:
        rg = RustGuard.from_lgb_file(lgb_path)
    else:
        pol = policy_path or os.environ.get("BYTELATCH_POLICY", "").strip()
        if not pol:
            return None
        tok_src = tokenizer_id or os.environ.get("BYTELATCH_TOKENIZER", "")
        if not tok_src:
            raise RuntimeError(
                "SGLang worker needs `lgb_path` or `tokenizer_id` (or BYTELATCH_TOKENIZER)"
            )
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tok_src)
        off, tb, v_sz, eos_id = extract_tokenizer_csr(tok, vocab_size=vocab_size)
        rg = RustGuard.from_yaml_and_vocab(pol, off, tb, vocab_size=v_sz, eos_token_id=eos_id)
    entry = _WorkerCache(rg)
    _CACHE[key] = entry
    return entry


class ByteLatchSGLangProcessor(_SGLangBase):
    def __init__(
        self,
        policy_path: str | None = None,
        *,
        lgb_path: str | None = None,
        tokenizer_id: str | None = None,
    ) -> None:
        self.policy_path = policy_path
        self.lgb_path = lgb_path
        self.tokenizer_id = tokenizer_id

    def __call__(
        self, logits: torch.Tensor, custom_param_list: list[dict[str, Any]]
    ) -> torch.Tensor:
        b = int(logits.shape[0])
        if b == 0:
            return logits
        cache = _resolve_cache(
            self.policy_path, self.lgb_path, self.tokenizer_id, logits.device, int(logits.shape[1])
        )
        if cache is None:
            return logits

        for i, params in enumerate(custom_param_list[:b]):
            if params.get("bytelatch_enabled", True) is False and cache.rust_guard.allow_opt_out:
                continue
            req = params.get("__req__")
            output_ids = getattr(req, "output_ids", ()) if req is not None else ()
            req_key = getattr(req, "rid", id(req)) if req is not None else i
            unlocked = params.get("bytelatch_unlocked_rules")
            sess = cache.get_session(req_key, output_ids, unlocked)
            sess.apply(logits[i : i + 1])

        return logits
