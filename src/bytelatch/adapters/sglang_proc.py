"""Thin SGLang `CustomLogitProcessor` adapter backed by Rust `bytelatch_core` + Triton."""

from __future__ import annotations

import os
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import numpy as np

from bytelatch._rust import DeviceGuard, RustGuard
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
    def __init__(self, rust_guard: RustGuard, device_guard: DeviceGuard, max_reqs: int = 4096) -> None:
        self.rust_guard = rust_guard
        self.device_guard = device_guard
        self.max_reqs = max_reqs
        self._reqs: OrderedDict[Any, tuple[int, int]] = OrderedDict()

    def advance_req(self, req_key: Any, output_ids: Any) -> int:
        cur_len = len(output_ids)
        entry = self._reqs.get(req_key)
        if entry is None:
            state, cursor = self.rust_guard.start_text, 0
        else:
            state, cursor = entry
            self._reqs.move_to_end(req_key)
            if cur_len < cursor:
                state, cursor = self.rust_guard.start_text, 0
        if cur_len > cursor:
            state = self.rust_guard.accept_tokens(
                state, np.asarray(output_ids[cursor:cur_len], dtype=np.int32).ravel()
            )
            cursor = cur_len
        self._reqs[req_key] = (state, cursor)
        while len(self._reqs) > self.max_reqs:
            self._reqs.popitem(last=False)
        return state


_CACHE: dict[tuple[str, str, int], _WorkerCache] = {}


def _resolve_cache(
    policy_path: str | None,
    lgb_path: str | None,
    tokenizer_id: str | None,
    device: torch.device,
    vocab_size: int,
) -> _WorkerCache | None:
    key = (lgb_path or policy_path or os.environ.get("BYTELATCH_POLICY", ""), str(device), vocab_size)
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
            raise RuntimeError("SGLang worker needs `lgb_path` or `tokenizer_id` (or BYTELATCH_TOKENIZER)")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tok_src)
        off, tb, v_sz, eos_id = extract_tokenizer_csr(tok, vocab_size=vocab_size)
        rg = RustGuard.from_yaml_and_vocab(pol, off, tb, vocab_size=v_sz, eos_token_id=eos_id)
    entry = _WorkerCache(rg, rg.to_device(device))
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

    def __call__(self, logits: torch.Tensor, custom_param_list: list[dict[str, Any]]) -> torch.Tensor:
        import torch

        b = int(logits.shape[0])
        if b == 0:
            return logits
        cache = _resolve_cache(self.policy_path, self.lgb_path, self.tokenizer_id, logits.device, int(logits.shape[1]))
        if cache is None:
            return logits

        row_states_np = np.full(b, -1, dtype=np.int32)
        any_active = False
        for i, params in enumerate(custom_param_list[:b]):
            if params.get("bytelatch_enabled", True) is False and cache.rust_guard.allow_opt_out:
                continue
            req = params.get("__req__")
            output_ids = getattr(req, "output_ids", ()) if req is not None else ()
            req_key = getattr(req, "rid", id(req)) if req is not None else i
            row_states_np[i] = cache.advance_req(req_key, output_ids)
            any_active = True

        if not any_active:
            return logits
        if logits.device.type == "cpu" and logits.dtype == torch.float32 and logits.is_contiguous():
            cache.rust_guard.apply_dense_batch(row_states_np, logits.numpy())
            return logits

        from bytelatch.runtime import triton_kernels

        row_states_t = torch.from_numpy(row_states_np).to(logits.device, non_blocking=True)
        return triton_kernels.apply_ban_mask(logits, row_states_t, cache.device_guard)
