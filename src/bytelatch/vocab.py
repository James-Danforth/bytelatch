"""Lean vocabulary-to-CSR-bytes extractor for Python tokenizers (HF, vLLM, Tiktoken, llamacpp).

GGUF files are parsed natively inside Rust (`crates/bytelatch_core/src/gguf.rs`)
and never go through this module.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import numpy.typing as npt

from bytelatch.errors import VocabError


def _gpt2_unicode_to_byte() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _parse_byte_fallback(tok: str) -> bytes | None:
    if len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">"):
        try:
            return bytes([int(tok[3:5], 16)])
        except ValueError:
            return None
    return None


def extract_tokenizer_csr(
    tokenizer: Any,
    *,
    vocab_size: int | None = None,
    eos_token_id: int | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.uint8], int, int | None]:
    """Extract `(tok_offsets, tok_bytes, vocab_size, eos_token_id)` from a Python tokenizer."""
    # Resolve EOS and special token IDs
    special_ids: set[int] = set(int(x) for x in (getattr(tokenizer, "all_special_ids", None) or ()))
    added_dec = getattr(tokenizer, "added_tokens_decoder", None) or {}
    for tid, tok_obj in added_dec.items():
        if getattr(tok_obj, "special", False):
            special_ids.add(int(tid))

    raw_eos = eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw_eos, (list, tuple)):
        primary_eos: int | None = int(raw_eos[0]) if raw_eos else None
        for eid in raw_eos:
            special_ids.add(int(eid))
    elif raw_eos is not None:
        primary_eos = int(raw_eos)
        special_ids.add(primary_eos)
    else:
        primary_eos = None

    # Determine vocab size
    if vocab_size is None:
        if callable(getattr(tokenizer, "n_vocab", None)):
            vocab_size = int(tokenizer.n_vocab())
        elif hasattr(tokenizer, "n_vocab") and isinstance(tokenizer.n_vocab, int):
            vocab_size = int(tokenizer.n_vocab)
        elif hasattr(tokenizer, "__len__"):
            vocab_size = len(tokenizer)
        else:
            vocab_size = int(getattr(tokenizer, "vocab_size", 0))
    if vocab_size < 1:
        raise VocabError(f"Could not determine valid vocab_size (got {vocab_size})")

    pieces: list[bytes] | None = None

    # Tier 1: xgrammar (preferred in vLLM / SGLang)
    try:
        import xgrammar as xgr  # type: ignore[import-not-found]

        info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size)
        decoded = info.decoded_vocab
        pieces = [
            b"" if tid in special_ids else (p if isinstance(p, bytes) else str(p).encode("latin-1"))
            for tid, p in enumerate(decoded[:vocab_size])
        ]
    except Exception:
        pieces = None

    # Tier 2: HuggingFace fast Rust `backend_tokenizer`
    if pieces is None:
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None and callable(getattr(backend, "id_to_token", None)):
            inv_gpt2 = _gpt2_unicode_to_byte()
            cfg = json.loads(backend.to_str()).get("decoder") or {}
            is_byte_level = "ByteLevel" in json.dumps(cfg)
            pieces = []
            for tid in range(vocab_size):
                if tid in special_ids:
                    pieces.append(b"")
                    continue
                tok_str = backend.id_to_token(tid)
                if tok_str is None:
                    pieces.append(b"")
                elif is_byte_level:
                    try:
                        pieces.append(bytes(inv_gpt2[c] for c in tok_str))
                    except KeyError:
                        pieces.append(tok_str.encode("utf-8"))
                else:
                    fb = _parse_byte_fallback(tok_str)
                    pieces.append(fb if fb is not None else tok_str.replace("\u2581", " ").encode("utf-8"))

    # Tier 3: tiktoken / llama-cpp-python `Llama`
    if pieces is None:
        if callable(getattr(tokenizer, "decode_single_token_bytes", None)):
            pieces = [
                b"" if tid in special_ids else bytes(tokenizer.decode_single_token_bytes(tid))
                for tid in range(vocab_size)
            ]
        elif callable(getattr(tokenizer, "detokenize", None)):
            pieces = [
                b"" if tid in special_ids else bytes(tokenizer.detokenize([tid], special=False))
                for tid in range(vocab_size)
            ]

    if pieces is None:
        raise VocabError(f"Unsupported tokenizer type: {type(tokenizer).__name__}")

    if len(pieces) < vocab_size:
        pieces.extend([b""] * (vocab_size - len(pieces)))

    lengths = np.fromiter((len(b) for b in pieces), dtype=np.int32, count=vocab_size)
    tok_offsets = np.empty(vocab_size + 1, dtype=np.int32)
    tok_offsets[0] = 0
    np.cumsum(lengths, out=tok_offsets[1:])
    tok_bytes = np.frombuffer(b"".join(pieces), dtype=np.uint8).copy()
    return tok_offsets, tok_bytes, vocab_size, primary_eos


def resolve_vllm_tokenizer(vllm_config: Any) -> tuple[Any, int | None]:
    """Resolve vLLM's tokenizer and primary EOS token ID lazily."""
    from vllm.tokenizers import cached_tokenizer_from_config  # type: ignore[import-not-found]

    mc = vllm_config.model_config
    tok = cached_tokenizer_from_config(mc)
    if tok is None:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]

        tok = AutoTokenizer.from_pretrained(
            mc.tokenizer,
            revision=getattr(mc, "tokenizer_revision", None),
            trust_remote_code=getattr(mc, "trust_remote_code", False),
        )
    hf_cfg = getattr(mc, "hf_config", None)
    eos = getattr(hf_cfg, "eos_token_id", None) if hf_cfg is not None else None
    if eos is None:
        eos = getattr(tok, "eos_token_id", None)
    if isinstance(eos, (list, tuple)):
        eos = int(eos[0]) if eos else None
    return tok, (int(eos) if eos is not None else None)
