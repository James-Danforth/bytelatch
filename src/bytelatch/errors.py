"""Custom exception hierarchy for ByteLatch.

Kept strictly stdlib-only so every module (including frontend validators) can
import these exceptions with zero heavy runtime overhead.
"""

from __future__ import annotations


class ByteLatchError(ValueError):
    """Base exception for all ByteLatch configuration, compilation, and format errors."""


class PolicyError(ByteLatchError):
    """Raised when guard.yml is missing, unreadable, malformed, or fails schema validation."""


class CompileError(ByteLatchError):
    """Raised when a policy exceeds configured DFA state or ban-table memory limits."""


class VocabError(ByteLatchError):
    """Raised when tokenizer/GGUF vocabulary byte extraction or self-testing fails."""


class FormatError(ByteLatchError):
    """Raised when a .lgb binary guard file is corrupt, truncated, or incompatible."""
