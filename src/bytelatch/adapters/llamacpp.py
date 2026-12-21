"""Thin `llama-cpp-python` LogitsProcessor adapter backed by Rust `bytelatch_core`."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from bytelatch._rust import RustGuard
from bytelatch.session import GuardSession


class ByteLatchLlamaCppProcessor:
    """Drop-in `logits_processor` callable for `llama_cpp.Llama` completions."""

    def __init__(
        self,
        policy: str | os.PathLike[str] | None = None,
        llm_or_gguf: object | str | os.PathLike[str] | None = None,
        *,
        rust_guard: RustGuard | None = None,
        lgb_path: str | os.PathLike[str] | None = None,
    ) -> None:
        if rust_guard is not None:
            self.session = GuardSession(rust_guard, num_streams=1)
        elif lgb_path is not None:
            self.session = GuardSession.from_lgb(lgb_path, num_streams=1)
        elif policy is not None and llm_or_gguf is not None:
            self.session = GuardSession.from_policy(policy, llm_or_gguf, num_streams=1)
        else:
            raise ValueError(
                "Provide `rust_guard`, `lgb_path`, or both `policy` and `llm_or_gguf`."
            )
        self._prompt_len: int | None = None
        self._prompt_sig: bytes | None = None

    def reset(self) -> None:
        self._prompt_len = None
        self._prompt_sig = None
        self.session.reset(0)

    def __call__(
        self,
        input_ids: npt.NDArray[np.integer[Any]] | Sequence[int],
        scores: npt.NDArray[np.float32],
    ) -> npt.NDArray[np.float32]:
        ids_arr = np.asarray(input_ids, dtype=np.int32).ravel()
        cur_len = int(ids_arr.size)
        if (
            self._prompt_len is None
            or cur_len <= self._prompt_len
            or (
                self._prompt_sig is not None
                and ids_arr[: self._prompt_len].tobytes() != self._prompt_sig
            )
        ):
            self._prompt_len = cur_len
            self._prompt_sig = ids_arr.tobytes()
            self.session.reset(0)
        else:
            self.session.sync_output_ids(ids_arr[self._prompt_len :], stream_idx=0)
        return self.session.apply(scores)
