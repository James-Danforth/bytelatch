"""Thin HuggingFace `transformers.LogitsProcessor` adapter backed by Rust `bytelatch_core`."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np

from bytelatch._rust import RustGuard
from bytelatch.session import GuardSession

if TYPE_CHECKING:
    import torch


class ByteLatchHFProcessor:
    """Drop-in `LogitsProcessor` for HuggingFace `model.generate(...)` (greedy, batch, beam)."""

    def __init__(
        self,
        policy: str | os.PathLike[str] | None = None,
        tokenizer: object | None = None,
        *,
        vocab_size: int | None = None,
        rust_guard: RustGuard | None = None,
        lgb_path: str | os.PathLike[str] | None = None,
    ) -> None:
        if rust_guard is not None:
            self.session = GuardSession(rust_guard, num_streams=1)
        elif lgb_path is not None:
            self.session = GuardSession.from_lgb(lgb_path, num_streams=1)
        elif policy is not None and tokenizer is not None:
            self.session = GuardSession.from_policy(
                policy, tokenizer, vocab_size=vocab_size, num_streams=1
            )
        else:
            raise ValueError("Provide `rust_guard`, `lgb_path`, or both `policy` and `tokenizer`.")
        self._prompt_len: int | None = None
        self._prev_last_tokens: list[int | None] = []

    def reset(self) -> None:
        self._prompt_len = None
        self._prev_last_tokens = []
        self.session.reset()

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        batch_size = int(input_ids.shape[0])
        cur_len = int(input_ids.shape[1])
        if self._prompt_len is None or cur_len <= self._prompt_len:
            self._prompt_len = cur_len
            self.session.resize(batch_size)
            self.session.reset()
            self._prev_last_tokens = [None] * batch_size
        else:
            if batch_size != self.session.num_streams:
                self.session.resize(batch_size)
                self.session.reset()
                self._prev_last_tokens = [None] * batch_size
            gen_len = cur_len - self._prompt_len
            gen_ids_np = input_ids[:, self._prompt_len :].detach().cpu().numpy().astype(np.int32)
            for b in range(batch_size):
                row_gen = gen_ids_np[b]
                prev_tok = self._prev_last_tokens[b]
                if gen_len >= 2 and prev_tok is not None and int(row_gen[gen_len - 2]) != prev_tok:
                    self.session.reset(b)
                    self.session.accept(row_gen, stream_idx=b)
                else:
                    self.session.sync_output_ids(row_gen, stream_idx=b)
                self._prev_last_tokens[b] = int(row_gen[gen_len - 1])
        return self.session.apply(scores)
