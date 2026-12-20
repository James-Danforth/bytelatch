"""ByteLatch: deterministic byte-level logit circuit breaker.

IMPORTANT: This package root MUST remain strictly stdlib-only at import time so
vLLM frontend processes and lightweight CLI/CPU callers never pull in torch,
triton, transformers, or CUDA initialization on import.
"""

from __future__ import annotations

import logging

from bytelatch.errors import (
    CompileError,
    FormatError,
    ByteLatchError,
    PolicyError,
    VocabError,
)

logging.getLogger("bytelatch").addHandler(logging.NullHandler())

__version__ = "0.5.0"

__all__ = [
    "__version__",
    "CompileError",
    "FormatError",
    "ByteLatchError",
    "PolicyError",
    "VocabError",
]
