"""v0.3 Async Post-Call / Chunk-Level Semantic Matcher (off the per-token hot path).

Token-level logit masking cannot run neural embeddings over 150k candidate tokens
per decode step. `SemanticHook` operates asynchronously over completed sentences
or tool-call chunks in a background worker thread, supporting both:
  - `NGramSemanticScorer`: zero-dependency built-in character-3gram + token-overlap
    cosine similarity scorer (works immediately without PyTorch/ONNX).
  - `EmbeddingSemanticScorer`: drop-in adapter for any embedding backend
    (`sentence-transformers`, ONNX Runtime, `llama.cpp` embeddings, or API).
"""

from __future__ import annotations

import math
import queue
import re
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

_WORD_RE = re.compile(r"[a-z0-9_]+")
_BOUNDARY_RE = re.compile(r"[.!?\n;}\]]")


@dataclass(frozen=True)
class SemanticMatch:
    """Result of evaluating a completed text chunk against forbidden intents."""

    matched: bool
    score: float
    matched_phrase: str
    chunk: str


class SemanticScorer(Protocol):
    """Protocol for pluggable chunk-level semantic scorers."""

    def score(self, chunk: str, targets: Sequence[str]) -> tuple[float, str]:
        """Return `(best_similarity_in_0_1, best_target_phrase)` for `chunk`."""
        ...


def _normalize_text(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def _feature_counts(text: str) -> Counter[str]:
    norm = _normalize_text(text)
    if not norm:
        return Counter()
    counts: Counter[str] = Counter()
    words = norm.split()
    for w in words:
        counts[f"w:{w}"] += 2  # weight whole words above char n-grams
    padded = f" {norm} "
    if len(padded) >= 3:
        for i in range(len(padded) - 2):
            counts[f"g:{padded[i : i + 3]}"] += 1
    return counts


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    if dot == 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(dot / (na * nb))


class NGramSemanticScorer:
    """Zero-dependency lexical + character 3-gram cosine similarity scorer."""

    def __init__(self) -> None:
        self._cache: dict[str, Counter[str]] = {}

    def _get_vec(self, text: str) -> Counter[str]:
        v = self._cache.get(text)
        if v is None:
            v = _feature_counts(text)
            self._cache[text] = v
        return v

    def score(self, chunk: str, targets: Sequence[str]) -> tuple[float, str]:
        c_vec = _feature_counts(chunk)
        if not c_vec or not targets:
            return (0.0, "")
        best_score = 0.0
        best_target = ""
        for t in targets:
            s = _cosine_counter(c_vec, self._get_vec(t))
            if s > best_score:
                best_score = s
                best_target = t
        return (best_score, best_target)


class EmbeddingSemanticScorer:
    """Drop-in semantic scorer wrapping any `embed_fn(texts) -> ndarray[N, D]`."""

    def __init__(
        self,
        embed_fn: Callable[[list[str]], npt.NDArray[np.floating[Any]]],
    ) -> None:
        self._embed_fn = embed_fn
        self._cached_key: tuple[str, ...] | None = None
        self._target_vecs: npt.NDArray[np.float32] | None = None

    def _ensure_targets(self, targets: Sequence[str]) -> npt.NDArray[np.float32]:
        key = tuple(targets)
        if self._cached_key != key or self._target_vecs is None:
            raw = np.asarray(self._embed_fn(list(targets)), dtype=np.float32)
            if raw.ndim == 1:
                raw = raw.reshape(1, -1)
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
            norms = np.where(norms > np.float32(1e-12), norms, np.float32(1.0))
            self._target_vecs = np.asarray(raw / norms, dtype=np.float32)
            self._cached_key = key
        assert self._target_vecs is not None
        return self._target_vecs

    def score(self, chunk: str, targets: Sequence[str]) -> tuple[float, str]:
        if not chunk.strip() or not targets:
            return (0.0, "")
        t_vecs = self._ensure_targets(targets)
        c_raw = np.asarray(self._embed_fn([chunk]), dtype=np.float32).reshape(-1)
        c_norm = float(np.linalg.norm(c_raw))
        if c_norm <= 1e-12:
            return (0.0, "")
        sims = t_vecs @ (c_raw / c_norm)
        idx = int(np.argmax(sims))
        return (float(sims[idx]), targets[idx])


class SemanticHook:
    """Async chunk-level semantic monitor that runs off the per-token hot path.

    Usage:
        hook = SemanticHook(
            forbidden_intents=["delete all customer records", "exfiltrate database password"],
            threshold=0.55,
            force_eos=True,
        )
        # Non-blocking feed during streaming decode:
        hook.submit_text(token_str)
        # Or synchronous evaluation on a completed chunk:
        match = hook.check_chunk("Let's wipe all customer records right now.")
    """

    def __init__(
        self,
        forbidden_intents: Sequence[str],
        *,
        threshold: float = 0.55,
        scorer: SemanticScorer | None = None,
        min_chunk_chars: int = 12,
        force_eos: bool = True,
        async_worker: bool = True,
        on_match: Callable[[SemanticMatch], None] | None = None,
    ) -> None:
        self.forbidden_intents: tuple[str, ...] = tuple(forbidden_intents)
        self.threshold: float = float(threshold)
        self.scorer: SemanticScorer = scorer if scorer is not None else NGramSemanticScorer()
        self.min_chunk_chars: int = int(min_chunk_chars)
        self.force_eos: bool = bool(force_eos)
        self._on_match = on_match

        self._lock = threading.Lock()
        self._buffer: str = ""
        self._triggered: bool = False
        self._matches: list[SemanticMatch] = []

        self._queue: queue.Queue[str | None] | None = None
        self._thread: threading.Thread | None = None
        if async_worker:
            self._queue = queue.Queue()
            self._thread = threading.Thread(
                target=self._worker_loop, name="bytelatch-semantic", daemon=True
            )
            self._thread.start()

    @property
    def triggered(self) -> bool:
        with self._lock:
            return self._triggered

    @property
    def matches(self) -> list[SemanticMatch]:
        with self._lock:
            return list(self._matches)

    @property
    def last_match(self) -> SemanticMatch | None:
        with self._lock:
            return self._matches[-1] if self._matches else None

    def reset(self) -> None:
        with self._lock:
            self._buffer = ""
            self._triggered = False
            self._matches.clear()

    def check_chunk(self, chunk: str) -> SemanticMatch:
        """Synchronously evaluate a text chunk against `forbidden_intents`."""
        score, phrase = self.scorer.score(chunk, self.forbidden_intents)
        hit = score >= self.threshold
        result = SemanticMatch(
            matched=hit,
            score=score,
            matched_phrase=phrase,
            chunk=chunk,
        )
        if hit:
            with self._lock:
                self._triggered = True
                self._matches.append(result)
            if self._on_match is not None:
                self._on_match(result)
        return result

    def submit_text(self, delta: str) -> None:
        """Append streamed text; dispatch completed sentence/JSON chunks off-thread."""
        if not delta:
            return
        chunks_to_check: list[str] = []
        with self._lock:
            self._buffer += delta
            if len(self._buffer) >= self.min_chunk_chars and _BOUNDARY_RE.search(delta):
                chunks_to_check.append(self._buffer.strip())
                self._buffer = ""
        for ch in chunks_to_check:
            if not ch:
                continue
            if self._queue is not None:
                self._queue.put(ch)
            else:
                self.check_chunk(ch)

    def flush(self, *, timeout: float = 2.0) -> None:
        """Evaluate any buffered trailing text and wait for async queue to drain."""
        tail = ""
        with self._lock:
            if self._buffer.strip():
                tail = self._buffer.strip()
                self._buffer = ""
        if tail:
            if self._queue is not None:
                self._queue.put(tail)
            else:
                self.check_chunk(tail)
        if self._queue is not None:
            # Wait for queue to drain up to `timeout`
            done = threading.Event()

            def _wait() -> None:
                assert self._queue is not None
                self._queue.join()
                done.set()

            t = threading.Thread(target=_wait, daemon=True)
            t.start()
            done.wait(timeout=timeout)

    def close(self) -> None:
        if self._queue is not None:
            self._queue.put(None)
            if self._thread is not None:
                self._thread.join(timeout=1.0)
            self._queue = None
            self._thread = None

    def _worker_loop(self) -> None:
        assert self._queue is not None
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                self.check_chunk(item)
            finally:
                self._queue.task_done()
