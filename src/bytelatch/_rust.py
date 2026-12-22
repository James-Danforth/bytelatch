"""Thin ctypes binding to the Rust `bytelatch_core` shared library.

All heavy work (YAML parsing, pattern normalisation, byte-DFA + Hopcroft
minimisation, GGUF header parsing, parallel `rayon` ban-table compilation,
`.lgb` v1 serialization/validation, and sub-microsecond CPU logit masking)
executes natively in Rust (`crates/bytelatch_core`).
"""

from __future__ import annotations

import ctypes
import json
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt

from bytelatch.errors import CompileError, FormatError, PolicyError

if TYPE_CHECKING:
    import torch

_LIB: ctypes.CDLL | None = None


class _LgByteBuf(ctypes.Structure):
    _fields_ = [
        ("ptr", ctypes.c_void_p),
        ("len", ctypes.c_size_t),
        ("cap", ctypes.c_size_t),
    ]


_LOG2_E = 1.4426950408889634


class _LgGuardInfo(ctypes.Structure):
    _fields_ = [
        ("num_states", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("num_words", ctypes.c_int32),
        ("total_tok_bytes", ctypes.c_int32),
        ("start_text", ctypes.c_int32),
        ("start_mid", ctypes.c_int32),
        ("eos_token_id", ctypes.c_int32),
        ("on_dead_end", ctypes.c_int32),
        ("allow_opt_out", ctypes.c_bool),
        ("entropy_enabled", ctypes.c_bool),
        ("max_entropy_nats", ctypes.c_float),
        ("entropy_unit", ctypes.c_int32),
        ("entropy_window", ctypes.c_uint32),
        ("entropy_min_tokens", ctypes.c_uint32),
        ("num_choreo_rules", ctypes.c_uint32),
        ("soft_penalty", ctypes.c_float),
        ("policy_sha256_16", ctypes.c_uint8 * 16),
        ("log_only", ctypes.c_bool),
        ("num_conditional_rules", ctypes.c_uint32),
        ("block_recovery_action", ctypes.c_uint32),
        ("entropy_recovery_action", ctypes.c_uint32),
    ]


class ConditionalState(ctypes.Structure):
    """Per-stream v0.6 `conditionals` context state (matches Rust `#[repr(C)] ConditionalState`)."""

    _fields_ = [
        ("active_mask", ctypes.c_uint32),
        ("num_rules", ctypes.c_uint32),
        ("enter_states", ctypes.c_int32 * 32),
        ("exit_states", ctypes.c_int32 * 32),
        ("block_states", ctypes.c_int32 * 32),
        ("trigger_count", ctypes.c_uint64),
    ]

    def is_active(self, rule_idx: int) -> bool:
        if rule_idx < 0 or rule_idx >= 32:
            return False
        return bool((int(self.active_mask) >> rule_idx) & 1)


class LgApplyOutcome(ctypes.Structure):
    """Result struct from `lg_rust_apply_full_f32`."""

    _fields_ = [
        ("masked_count", ctypes.c_size_t),
        ("forced_eos", ctypes.c_bool),
        ("log_only_triggered", ctypes.c_bool),
    ]


class ChoreoState(ctypes.Structure):
    """Per-stream v0.3 `require_prior` bit-latch state (matches Rust `#[repr(C)] ChoreoState`)."""

    _fields_ = [
        ("latches", ctypes.c_uint32),
        ("num_rules", ctypes.c_uint32),
        ("prior_states", ctypes.c_int32 * 32),
        ("block_states", ctypes.c_int32 * 32),
        ("unlock_count", ctypes.c_uint64),
    ]

    def is_unlocked(self, rule_idx: int) -> bool:
        if rule_idx < 0 or rule_idx >= 32:
            return True
        return bool((int(self.latches) >> rule_idx) & 1)


class LgTelemetryEvent(ctypes.Structure):
    """32-byte lock-free telemetry event (matches Rust `#[repr(C)] LgTelemetryEvent`)."""

    _fields_ = [
        ("seq", ctypes.c_uint64),
        ("timestamp_ns", ctypes.c_uint64),
        ("kind", ctypes.c_uint32),
        ("stream_idx", ctypes.c_uint32),
        ("primary_id", ctypes.c_int32),
        ("secondary_id", ctypes.c_int32),
    ]


class LgTelemetryCounters(ctypes.Structure):
    """Atomic Prometheus-compatible counters (matches Rust `#[repr(C)] LgTelemetryCounters`)."""

    _fields_ = [
        ("interventions_total", ctypes.c_uint64),
        ("dead_ends_total", ctypes.c_uint64),
        ("entropy_trips_total", ctypes.c_uint64),
        ("choreo_unlocks_total", ctypes.c_uint64),
        ("dropped_events_total", ctypes.c_uint64),
        ("log_only_interventions_total", ctypes.c_uint64),
        ("conditional_blocks_total", ctypes.c_uint64),
    ]


class EntropyState(ctypes.Structure):
    """Per-stream rolling Shannon entropy ring buffer (matches Rust `#[repr(C)] EntropyState`)."""

    _fields_ = [
        ("window", ctypes.c_float * 64),
        ("head", ctypes.c_uint32),
        ("count", ctypes.c_uint32),
        ("total_seen", ctypes.c_uint32),
        ("sum", ctypes.c_double),
        ("last_entropy_nats", ctypes.c_float),
        ("rolling_mean_nats", ctypes.c_float),
        ("tripped", ctypes.c_bool),
        ("trip_count", ctypes.c_uint64),
    ]

    def reset(self) -> None:
        self.head = 0
        self.count = 0
        self.total_seen = 0
        self.sum = 0.0
        self.last_entropy_nats = 0.0
        self.rolling_mean_nats = 0.0
        self.tripped = False


def _lib_name() -> str:
    if sys.platform == "win32":
        return "bytelatch_core.dll"
    if sys.platform == "darwin":
        return "libbytelatch_core.dylib"
    return "libbytelatch_core.so"


def _find_lib() -> Path:
    env_p = os.environ.get("BYTELATCH_RUST_LIB", "").strip()
    if env_p:
        p = Path(env_p)
        if p.is_file():
            return p
    name = _lib_name()
    here = Path(__file__).resolve()
    for d in (
        here.parent,
        here.parents[2] / "target" / "release",
        here.parents[2] / "target" / "debug",
        Path.cwd() / "target" / "release",
        Path.cwd() / "target" / "debug",
    ):
        cand = d / name
        if cand.is_file():
            return cand
    raise RuntimeError(
        f"Could not locate Rust native library '{name}'. Build it with: cargo build --release"
    )


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = ctypes.CDLL(str(_find_lib()))

    lib.lg_rust_version.argtypes = []
    lib.lg_rust_version.restype = ctypes.c_uint32

    lib.lg_rust_bytes_free.argtypes = [_LgByteBuf]
    lib.lg_rust_bytes_free.restype = None

    lib.lg_rust_guard_from_lgb.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_bool,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.lg_rust_guard_from_lgb.restype = ctypes.c_void_p

    lib.lg_rust_guard_free.argtypes = [ctypes.c_void_p]
    lib.lg_rust_guard_free.restype = None

    lib.lg_rust_guard_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_LgGuardInfo)]
    lib.lg_rust_guard_info.restype = ctypes.c_int32

    lib.lg_rust_is_banned.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    lib.lg_rust_is_banned.restype = ctypes.c_bool

    lib.lg_rust_guard_to_lgb.argtypes = [ctypes.c_void_p, ctypes.POINTER(_LgByteBuf)]
    lib.lg_rust_guard_to_lgb.restype = ctypes.c_int32

    lib.lg_rust_accept_token.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
    ]
    lib.lg_rust_accept_token.restype = None

    lib.lg_rust_accept_tokens.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.lg_rust_accept_tokens.restype = None

    lib.lg_rust_apply_dense_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.lg_rust_apply_dense_f32.restype = ctypes.c_size_t

    lib.lg_rust_apply_dense_batch_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.lg_rust_apply_dense_batch_f32.restype = None

    lib.lg_rust_compile_yaml_gguf_to_lgb.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(_LgByteBuf),
        ctypes.POINTER(_LgByteBuf),
    ]
    lib.lg_rust_compile_yaml_gguf_to_lgb.restype = ctypes.c_int32

    lib.lg_rust_compile_yaml_vocab_to_lgb.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.POINTER(_LgByteBuf),
        ctypes.POINTER(_LgByteBuf),
    ]
    lib.lg_rust_compile_yaml_vocab_to_lgb.restype = ctypes.c_int32

    lib.lg_rust_check_yaml.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_bool),
        ctypes.POINTER(_LgByteBuf),
    ]
    lib.lg_rust_check_yaml.restype = ctypes.c_int32

    lib.lg_rust_contains_banned_yaml.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.lg_rust_contains_banned_yaml.restype = ctypes.c_int32

    lib.lg_rust_shannon_entropy_nats.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.lg_rust_shannon_entropy_nats.restype = ctypes.c_float

    lib.lg_rust_entropy_step_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(EntropyState),
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.lg_rust_entropy_step_f32.restype = ctypes.c_bool

    lib.lg_rust_choreo_reset.argtypes = [ctypes.c_void_p, ctypes.POINTER(ChoreoState)]
    lib.lg_rust_choreo_reset.restype = None

    lib.lg_rust_choreo_reset_turn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ChoreoState)]
    lib.lg_rust_choreo_reset_turn.restype = None

    lib.lg_rust_choreo_accept_token.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ChoreoState),
        ctypes.c_int32,
        ctypes.c_bool,
    ]
    lib.lg_rust_choreo_accept_token.restype = None

    lib.lg_rust_choreo_accept_tokens.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ChoreoState),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_bool,
    ]
    lib.lg_rust_choreo_accept_tokens.restype = None

    lib.lg_rust_apply_dense_choreo_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ChoreoState),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.lg_rust_apply_dense_choreo_f32.restype = ctypes.c_size_t

    lib.lg_rust_choreo_rule_id.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_LgByteBuf),
    ]
    lib.lg_rust_choreo_rule_id.restype = ctypes.c_int32

    lib.lg_rust_choreo_set_latch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ChoreoState),
        ctypes.c_size_t,
        ctypes.c_bool,
    ]
    lib.lg_rust_choreo_set_latch.restype = ctypes.c_int32

    lib.lg_rust_telemetry_set_enabled.argtypes = [ctypes.c_void_p, ctypes.c_bool]
    lib.lg_rust_telemetry_set_enabled.restype = None

    lib.lg_rust_telemetry_drain.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(LgTelemetryEvent),
        ctypes.c_size_t,
    ]
    lib.lg_rust_telemetry_drain.restype = ctypes.c_size_t

    lib.lg_rust_telemetry_counters.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(LgTelemetryCounters),
    ]
    lib.lg_rust_telemetry_counters.restype = None

    lib.lg_rust_telemetry_reset.argtypes = [ctypes.c_void_p]
    lib.lg_rust_telemetry_reset.restype = None

    lib.lg_rust_policy_meta_json.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(_LgByteBuf),
        ctypes.POINTER(_LgByteBuf),
    ]
    lib.lg_rust_policy_meta_json.restype = ctypes.c_int32

    lib.lg_rust_explain_yaml_json.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_LgByteBuf),
        ctypes.POINTER(_LgByteBuf),
    ]
    lib.lg_rust_explain_yaml_json.restype = ctypes.c_int32

    lib.lg_rust_guard_prefix_penalties_len.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.lg_rust_guard_prefix_penalties_len.restype = ctypes.c_size_t

    lib.lg_rust_guard_prefix_penalties_copy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.lg_rust_guard_prefix_penalties_copy.restype = ctypes.c_int32

    lib.lg_rust_cond_reset.argtypes = [ctypes.c_void_p, ctypes.POINTER(ConditionalState)]
    lib.lg_rust_cond_reset.restype = None

    lib.lg_rust_cond_accept_token.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ConditionalState),
        ctypes.c_int32,
    ]
    lib.lg_rust_cond_accept_token.restype = None

    lib.lg_rust_cond_accept_tokens.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ConditionalState),
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.lg_rust_cond_accept_tokens.restype = None

    lib.lg_rust_cond_rule_id.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_LgByteBuf),
    ]
    lib.lg_rust_cond_rule_id.restype = ctypes.c_int32

    lib.lg_rust_apply_full_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ChoreoState),
        ctypes.POINTER(ConditionalState),
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(LgApplyOutcome),
    ]
    lib.lg_rust_apply_full_f32.restype = None

    lib.lg_rust_entropy_step_v06_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(EntropyState),
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.lg_rust_entropy_step_v06_f32.restype = ctypes.c_bool

    lib.lg_rust_list_packs_json.argtypes = [ctypes.POINTER(_LgByteBuf)]
    lib.lg_rust_list_packs_json.restype = ctypes.c_int32

    _LIB = lib
    return lib


def shannon_entropy(
    logits: npt.NDArray[np.float32], *, unit: Literal["nats", "bits"] = "nats"
) -> float:
    """Compute exact Shannon entropy over a 1D float32 logits array in Rust."""
    arr = (
        logits
        if (logits.dtype == np.float32 and logits.flags.c_contiguous)
        else np.ascontiguousarray(logits, dtype=np.float32)
    )
    h_nats = float(get_lib().lg_rust_shannon_entropy_nats(arr.ctypes.data, int(arr.size)))
    return h_nats * _LOG2_E if unit == "bits" else h_nats


def check_policy_yaml(yaml_text: str) -> tuple[int, bool]:
    """Validate `guard.yml` in Rust; returns `(num_dfa_states, allow_opt_out)`."""
    lib = get_lib()
    c_states = ctypes.c_int32(0)
    c_opt = ctypes.c_bool(False)
    err_buf = _LgByteBuf(0, 0, 0)
    rc = int(
        lib.lg_rust_check_yaml(
            yaml_text.encode("utf-8"),
            ctypes.byref(c_states),
            ctypes.byref(c_opt),
            ctypes.byref(err_buf),
        )
    )
    try:
        if rc != 0:
            msg = (
                ctypes.string_at(err_buf.ptr, err_buf.len).decode("utf-8", errors="replace")
                if err_buf.ptr
                else f"Invalid policy (status={rc})"
            )
            raise PolicyError(msg)
        return (int(c_states.value), bool(c_opt.value))
    finally:
        if err_buf.ptr:
            lib.lg_rust_bytes_free(err_buf)


def list_packs() -> list[dict[str, Any]]:
    """Return built-in Rust protection packs (`name`, `description`, `patterns`)."""
    lib = get_lib()
    buf = _LgByteBuf(0, 0, 0)
    rc = int(lib.lg_rust_list_packs_json(ctypes.byref(buf)))
    try:
        if rc != 0 or not buf.ptr:
            raise RuntimeError(f"Failed to query protection packs (status={rc})")
        raw = ctypes.string_at(buf.ptr, buf.len).decode("utf-8")
        data = json.loads(raw)
        return list(data) if isinstance(data, list) else []
    finally:
        if buf.ptr:
            lib.lg_rust_bytes_free(buf)


def contains_banned_text(yaml_text: str, text: str | bytes) -> bool:
    """Check whether `text` matches any banned pattern under `yaml_text` (in Rust)."""
    lib = get_lib()
    raw = text.encode("utf-8") if isinstance(text, str) else text
    arr = np.frombuffer(raw, dtype=np.uint8)
    rc = int(
        lib.lg_rust_contains_banned_yaml(
            yaml_text.encode("utf-8"),
            arr.ctypes.data if arr.size > 0 else 0,
            int(arr.size),
        )
    )
    if rc < 0:
        raise PolicyError("Invalid policy YAML passed to contains_banned_text")
    return rc == 1


def policy_meta_json(yaml_text: str) -> dict[str, Any]:
    """Parse `guard.yml` in Rust and return metadata (telemetry config, rule_ids, sha256)."""
    lib = get_lib()
    out_buf = _LgByteBuf(0, 0, 0)
    err_buf = _LgByteBuf(0, 0, 0)
    rc = int(
        lib.lg_rust_policy_meta_json(
            yaml_text.encode("utf-8"), ctypes.byref(out_buf), ctypes.byref(err_buf)
        )
    )
    try:
        if rc != 0:
            msg = (
                ctypes.string_at(err_buf.ptr, err_buf.len).decode("utf-8", errors="replace")
                if err_buf.ptr
                else f"Policy validation failed (status={rc})"
            )
            raise PolicyError(msg)
        raw = ctypes.string_at(out_buf.ptr, out_buf.len).decode("utf-8")
        res: dict[str, Any] = json.loads(raw)
        return res
    finally:
        if out_buf.ptr:
            lib.lg_rust_bytes_free(out_buf)
        if err_buf.ptr:
            lib.lg_rust_bytes_free(err_buf)


def explain_policy_yaml(yaml_text: str, text: str) -> dict[str, Any]:
    """Evaluate `text` against `guard.yml` in Rust and return diagnostic details."""
    lib = get_lib()
    arr = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    out_buf = _LgByteBuf(0, 0, 0)
    err_buf = _LgByteBuf(0, 0, 0)
    rc = int(
        lib.lg_rust_explain_yaml_json(
            yaml_text.encode("utf-8"),
            arr.ctypes.data if arr.size > 0 else 0,
            int(arr.size),
            ctypes.byref(out_buf),
            ctypes.byref(err_buf),
        )
    )
    try:
        if rc != 0:
            msg = (
                ctypes.string_at(err_buf.ptr, err_buf.len).decode("utf-8", errors="replace")
                if err_buf.ptr
                else f"Policy explain failed (status={rc})"
            )
            raise PolicyError(msg)
        raw = ctypes.string_at(out_buf.ptr, out_buf.len).decode("utf-8")
        res: dict[str, Any] = json.loads(raw)
        return res
    finally:
        if out_buf.ptr:
            lib.lg_rust_bytes_free(out_buf)
        if err_buf.ptr:
            lib.lg_rust_bytes_free(err_buf)


@dataclass
class DeviceChoreoRule:
    """GPU-resident view of a single v0.3 `require_prior` rule."""

    id: str
    scope: int  # 0=output, 1=prompt_and_output, 2=external
    prior_num_states: int
    prior_start_text: int
    prior_delta: torch.Tensor
    prior_accept: torch.Tensor
    block_num_states: int
    block_start_text: int
    block_delta: torch.Tensor
    block_ban_bits: torch.Tensor
    action: int = 0  # 0=mask, 1=force_eos, 2=log_only
    block_prefix_pen_offsets: torch.Tensor | None = None
    block_prefix_pen_tids: torch.Tensor | None = None
    block_prefix_pen_ratios: torch.Tensor | None = None


@dataclass
class DeviceConditionalRule:
    """GPU-resident view of a single v0.6 context-gated `conditionals` rule."""

    id: str
    action: int  # 0=mask, 1=force_eos, 2=log_only
    enter_num_states: int
    enter_start_text: int
    enter_delta: torch.Tensor
    enter_accept: torch.Tensor
    exit_num_states: int
    exit_start_text: int
    exit_delta: torch.Tensor
    exit_accept: torch.Tensor
    block_num_states: int
    block_start_text: int
    block_delta: torch.Tensor
    block_ban_bits: torch.Tensor


@dataclass
class DeviceGuard:
    """GPU-resident view of `.lgb` tables for Triton kernels."""

    device: torch.device
    num_states: int
    vocab_size: int
    num_words: int
    start_text: int
    eos_token_id: int
    on_dead_end: Literal["eos", "unmask"]
    delta: torch.Tensor
    tok_offsets: torch.Tensor
    tok_bytes: torch.Tensor
    ban_bits: torch.Tensor
    dead_end_count: torch.Tensor
    log_only: bool = False
    block_action: int = 0  # 0=mask, 1=force_eos, 2=log_only
    entropy_action: int = 1  # 1=force_eos, 2=log_only
    entropy_enabled: bool = False
    max_entropy_nats: float = float("inf")
    entropy_window: int = 8
    entropy_min_tokens: int = 16
    soft_penalty: float = 0.0
    prefix_pen_offsets: torch.Tensor | None = None
    prefix_pen_tids: torch.Tensor | None = None
    prefix_pen_ratios: torch.Tensor | None = None
    choreo_rules: tuple[DeviceChoreoRule, ...] = ()
    conditional_rules: tuple[DeviceConditionalRule, ...] = ()


class RustGuard:
    """Opaque handle to a Rust-owned compiled guard (`bytelatch_core::OwnedGuard`)."""

    def __init__(self, lgb_bytes: bytes, *, verify_tables: bool = True) -> None:
        lib = get_lib()
        self._lib = lib
        self._lgb_bytes = lgb_bytes
        buf = np.frombuffer(lgb_bytes, dtype=np.uint8)
        status = ctypes.c_int32(0)
        ptr = lib.lg_rust_guard_from_lgb(
            buf.ctypes.data, int(buf.size), bool(verify_tables), ctypes.byref(status)
        )
        if not ptr:
            raise FormatError(f"Rust rejected .lgb buffer (LgStatus={status.value})")
        self._handle: int = int(ptr)

        info = _LgGuardInfo()
        lib.lg_rust_guard_info(self._handle, ctypes.byref(info))
        self.num_states: int = int(info.num_states)
        self.vocab_size: int = int(info.vocab_size)
        self.num_words: int = int(info.num_words)
        self.total_tok_bytes: int = int(info.total_tok_bytes)
        self.start_text: int = int(info.start_text)
        self.start_mid: int = int(info.start_mid)
        self.eos_token_id: int = int(info.eos_token_id)
        self.on_dead_end: Literal["eos", "unmask"] = "unmask" if info.on_dead_end else "eos"
        self.allow_opt_out: bool = bool(info.allow_opt_out)
        self.entropy_enabled: bool = bool(info.entropy_enabled)
        self.max_entropy_nats: float = float(info.max_entropy_nats)
        self.entropy_unit: Literal["nats", "bits"] = "bits" if info.entropy_unit == 1 else "nats"
        self.entropy_window: int = int(info.entropy_window)
        self.entropy_min_tokens: int = int(info.entropy_min_tokens)
        self.num_choreo_rules: int = int(info.num_choreo_rules)
        self.soft_penalty: float = float(info.soft_penalty)
        self.policy_sha256_16: str = bytes(info.policy_sha256_16).hex()
        self.telemetry_config: dict[str, Any] = {
            "log_level": "info",
            "file_path": None,
            "export_interval_ms": 50,
            "otel_enabled": True,
            "otel_service_name": "bytelatch",
        }
        self.log_only: bool = bool(info.log_only)
        self.num_conditional_rules: int = int(info.num_conditional_rules)
        self.block_recovery_action: int = int(info.block_recovery_action)
        self.entropy_recovery_action: int = int(info.entropy_recovery_action)
        self.choreo_rule_ids: tuple[str, ...] = tuple(
            self._read_choreo_rule_id(i) for i in range(self.num_choreo_rules)
        )
        self.conditional_rule_ids: tuple[str, ...] = tuple(
            self._read_cond_rule_id(i) for i in range(self.num_conditional_rules)
        )
        self.dead_end_count: int = 0

    def _read_cond_rule_id(self, rule_idx: int) -> str:
        buf = _LgByteBuf(0, 0, 0)
        rc = int(self._lib.lg_rust_cond_rule_id(self._handle, int(rule_idx), ctypes.byref(buf)))
        try:
            if rc != 0 or not buf.ptr:
                return f"cond_{rule_idx}"
            return ctypes.string_at(buf.ptr, buf.len).decode("utf-8", errors="replace")
        finally:
            if buf.ptr:
                self._lib.lg_rust_bytes_free(buf)

    def _read_choreo_rule_id(self, rule_idx: int) -> str:
        buf = _LgByteBuf(0, 0, 0)
        rc = int(self._lib.lg_rust_choreo_rule_id(self._handle, int(rule_idx), ctypes.byref(buf)))
        try:
            if rc != 0 or not buf.ptr:
                return f"rule_{rule_idx}"
            return ctypes.string_at(buf.ptr, buf.len).decode("utf-8", errors="replace")
        finally:
            if buf.ptr:
                self._lib.lg_rust_bytes_free(buf)

    @classmethod
    def from_lgb_file(
        cls, path: str | os.PathLike[str], *, verify_tables: bool = True
    ) -> RustGuard:
        p = Path(path)
        if not p.is_file():
            raise FormatError(f".lgb file not found: {p}")
        return cls(p.read_bytes(), verify_tables=verify_tables)

    @classmethod
    def from_yaml_and_gguf(
        cls,
        policy_path_or_yaml: str | os.PathLike[str],
        gguf_path: str | os.PathLike[str],
        *,
        vocab_size: int | None = None,
        eos_token_id: int | None = None,
    ) -> RustGuard:
        yaml_text = (
            Path(policy_path_or_yaml).read_text(encoding="utf-8-sig")
            if isinstance(policy_path_or_yaml, Path)
            or (
                isinstance(policy_path_or_yaml, str)
                and "\n" not in policy_path_or_yaml
                and Path(policy_path_or_yaml).is_file()
            )
            else str(policy_path_or_yaml)
        )
        lib = get_lib()
        out_buf = _LgByteBuf(0, 0, 0)
        err_buf = _LgByteBuf(0, 0, 0)
        rc = int(
            lib.lg_rust_compile_yaml_gguf_to_lgb(
                yaml_text.encode("utf-8"),
                str(gguf_path).encode("utf-8"),
                -1 if vocab_size is None else int(vocab_size),
                -1 if eos_token_id is None else int(eos_token_id),
                ctypes.byref(out_buf),
                ctypes.byref(err_buf),
            )
        )
        try:
            if rc != 0:
                msg = (
                    ctypes.string_at(err_buf.ptr, err_buf.len).decode("utf-8", errors="replace")
                    if err_buf.ptr
                    else f"Rust GGUF compile failed (status={rc})"
                )
                raise CompileError(msg)
            lgb = ctypes.string_at(out_buf.ptr, out_buf.len)
        finally:
            if out_buf.ptr:
                lib.lg_rust_bytes_free(out_buf)
            if err_buf.ptr:
                lib.lg_rust_bytes_free(err_buf)
        guard = cls(lgb, verify_tables=False)
        try:
            meta = policy_meta_json(yaml_text)
            if isinstance(meta.get("telemetry"), dict):
                guard.telemetry_config.update(meta["telemetry"])
        except Exception:
            pass
        return guard

    @classmethod
    def from_yaml_and_vocab(
        cls,
        policy_path_or_yaml: str | os.PathLike[str],
        tok_offsets: npt.NDArray[np.int32],
        tok_bytes: npt.NDArray[np.uint8],
        *,
        vocab_size: int,
        eos_token_id: int | None = None,
    ) -> RustGuard:
        yaml_text = (
            Path(policy_path_or_yaml).read_text(encoding="utf-8-sig")
            if isinstance(policy_path_or_yaml, Path)
            or (
                isinstance(policy_path_or_yaml, str)
                and "\n" not in policy_path_or_yaml
                and Path(policy_path_or_yaml).is_file()
            )
            else str(policy_path_or_yaml)
        )
        lib = get_lib()
        off_c = np.ascontiguousarray(tok_offsets, dtype=np.int32)
        bytes_c = np.ascontiguousarray(tok_bytes, dtype=np.uint8)
        out_buf = _LgByteBuf(0, 0, 0)
        err_buf = _LgByteBuf(0, 0, 0)
        rc = int(
            lib.lg_rust_compile_yaml_vocab_to_lgb(
                yaml_text.encode("utf-8"),
                off_c.ctypes.data,
                bytes_c.ctypes.data if bytes_c.size > 0 else 0,
                int(bytes_c.size),
                int(vocab_size),
                -1 if eos_token_id is None else int(eos_token_id),
                ctypes.byref(out_buf),
                ctypes.byref(err_buf),
            )
        )
        try:
            if rc != 0:
                msg = (
                    ctypes.string_at(err_buf.ptr, err_buf.len).decode("utf-8", errors="replace")
                    if err_buf.ptr
                    else f"Rust vocab compile failed (status={rc})"
                )
                raise CompileError(msg)
            lgb = ctypes.string_at(out_buf.ptr, out_buf.len)
        finally:
            if out_buf.ptr:
                lib.lg_rust_bytes_free(out_buf)
            if err_buf.ptr:
                lib.lg_rust_bytes_free(err_buf)
        guard = cls(lgb, verify_tables=False)
        try:
            meta = policy_meta_json(yaml_text)
            if isinstance(meta.get("telemetry"), dict):
                guard.telemetry_config.update(meta["telemetry"])
        except Exception:
            pass
        return guard

    def close(self) -> None:
        if getattr(self, "_handle", 0):
            self._lib.lg_rust_guard_free(self._handle)
            self._handle = 0

    def __del__(self) -> None:
        self.close()

    def to_lgb_bytes(self) -> bytes:
        return self._lgb_bytes

    def save_lgb(self, path: str | os.PathLike[str]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self._lgb_bytes)
        return p

    def is_banned(self, state: int, token_id: int) -> bool:
        return bool(self._lib.lg_rust_is_banned(self._handle, int(state), int(token_id)))

    def accept_token(self, state: int, token_id: int) -> int:
        c_state = ctypes.c_int32(state)
        self._lib.lg_rust_accept_token(self._handle, ctypes.byref(c_state), int(token_id))
        return int(c_state.value)

    def accept_tokens(self, state: int, token_ids: npt.NDArray[np.int32] | list[int]) -> int:
        arr = np.ascontiguousarray(token_ids, dtype=np.int32)
        if arr.size == 0:
            return state
        c_state = ctypes.c_int32(state)
        self._lib.lg_rust_accept_tokens(
            self._handle, ctypes.byref(c_state), arr.ctypes.data, int(arr.size)
        )
        return int(c_state.value)

    def apply_dense_1d(
        self, state: int, logits: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float32]:
        arr = (
            logits
            if (logits.dtype == np.float32 and logits.flags.c_contiguous)
            else np.ascontiguousarray(logits, dtype=np.float32)
        )
        c_dead = ctypes.c_uint64(self.dead_end_count)
        self._lib.lg_rust_apply_dense_f32(
            self._handle, int(state), arr.ctypes.data, int(arr.shape[0]), ctypes.byref(c_dead)
        )
        self.dead_end_count = int(c_dead.value)
        if arr is not logits:
            logits[:] = arr
        return logits

    def apply_dense_batch(
        self, row_states: npt.NDArray[np.int32], logits: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float32]:
        states_c = np.ascontiguousarray(row_states, dtype=np.int32)
        arr = (
            logits
            if (logits.dtype == np.float32 and logits.flags.c_contiguous)
            else np.ascontiguousarray(logits, dtype=np.float32)
        )
        c_dead = ctypes.c_uint64(self.dead_end_count)
        self._lib.lg_rust_apply_dense_batch_f32(
            self._handle,
            states_c.ctypes.data,
            arr.ctypes.data,
            int(arr.shape[0]),
            int(arr.shape[1]),
            int(arr.shape[1]),
            ctypes.byref(c_dead),
        )
        self.dead_end_count = int(c_dead.value)
        if arr is not logits:
            logits[:] = arr
        return logits

    def apply_entropy_1d(
        self, entropy_state: EntropyState, logits: npt.NDArray[np.float32]
    ) -> bool:
        """Evaluate rolling Shannon entropy breaker in-place; returns True if EOS was forced."""
        if not self.entropy_enabled:
            return False
        arr = (
            logits
            if (logits.dtype == np.float32 and logits.flags.c_contiguous)
            else np.ascontiguousarray(logits, dtype=np.float32)
        )
        tripped = bool(
            self._lib.lg_rust_entropy_step_f32(
                self._handle,
                ctypes.byref(entropy_state),
                arr.ctypes.data,
                int(arr.shape[0]),
            )
        )
        if arr is not logits:
            logits[:] = arr
        return tripped

    def new_choreo_state(self) -> ChoreoState:
        st = ChoreoState()
        if self.num_choreo_rules > 0:
            self._lib.lg_rust_choreo_reset(self._handle, ctypes.byref(st))
        return st

    def reset_choreo_state(self, choreo_state: ChoreoState, *, keep_latches: bool = False) -> None:
        if self.num_choreo_rules > 0:
            if keep_latches:
                self._lib.lg_rust_choreo_reset_turn(self._handle, ctypes.byref(choreo_state))
            else:
                self._lib.lg_rust_choreo_reset(self._handle, ctypes.byref(choreo_state))

    def set_choreo_latch(self, choreo_state: ChoreoState, rule_idx: int, *, unlocked: bool) -> None:
        rc = int(
            self._lib.lg_rust_choreo_set_latch(
                self._handle, ctypes.byref(choreo_state), int(rule_idx), bool(unlocked)
            )
        )
        if rc != 0:
            raise IndexError(f"require_prior rule index out of range: {rule_idx}")

    def accept_choreo_token(
        self, choreo_state: ChoreoState, token_id: int, *, is_prompt: bool = False
    ) -> None:
        if self.num_choreo_rules > 0:
            self._lib.lg_rust_choreo_accept_token(
                self._handle, ctypes.byref(choreo_state), int(token_id), bool(is_prompt)
            )

    def accept_choreo_tokens(
        self,
        choreo_state: ChoreoState,
        token_ids: npt.NDArray[np.int32] | list[int],
        *,
        is_prompt: bool = False,
    ) -> None:
        if self.num_choreo_rules == 0:
            return
        arr = np.ascontiguousarray(token_ids, dtype=np.int32)
        if arr.size == 0:
            return
        self._lib.lg_rust_choreo_accept_tokens(
            self._handle,
            ctypes.byref(choreo_state),
            arr.ctypes.data,
            int(arr.size),
            bool(is_prompt),
        )

    def apply_dense_1d_choreo(
        self, state: int, choreo_state: ChoreoState, logits: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float32]:
        arr = (
            logits
            if (logits.dtype == np.float32 and logits.flags.c_contiguous)
            else np.ascontiguousarray(logits, dtype=np.float32)
        )
        c_dead = ctypes.c_uint64(self.dead_end_count)
        self._lib.lg_rust_apply_dense_choreo_f32(
            self._handle,
            int(state),
            ctypes.byref(choreo_state),
            arr.ctypes.data,
            int(arr.shape[0]),
            ctypes.byref(c_dead),
        )
        self.dead_end_count = int(c_dead.value)
        if arr is not logits:
            logits[:] = arr
        return logits

    def set_telemetry_enabled(self, enabled: bool) -> None:
        self._lib.lg_rust_telemetry_set_enabled(self._handle, bool(enabled))

    def drain_telemetry(self, max_events: int = 256) -> list[LgTelemetryEvent]:
        buf = (LgTelemetryEvent * max_events)()
        n = int(self._lib.lg_rust_telemetry_drain(self._handle, buf, int(max_events)))
        return [buf[i] for i in range(n)]

    def telemetry_counters(self) -> LgTelemetryCounters:
        out = LgTelemetryCounters()
        self._lib.lg_rust_telemetry_counters(self._handle, ctypes.byref(out))
        return out

    def reset_telemetry(self) -> None:
        self._lib.lg_rust_telemetry_reset(self._handle)

    def _export_prefix_penalty_csr(
        self, rule_idx: int, num_states: int, dev: torch.device
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if self.soft_penalty <= 0.0:
            return (None, None, None)
        import torch

        nnz = int(self._lib.lg_rust_guard_prefix_penalties_len(self._handle, int(rule_idx)))
        if nnz == 0:
            return (None, None, None)
        offsets_np = np.empty(num_states + 1, dtype=np.int32)
        tids_np = np.empty(nnz, dtype=np.int32)
        ratios_np = np.empty(nnz, dtype=np.float32)
        rc = int(
            self._lib.lg_rust_guard_prefix_penalties_copy(
                self._handle,
                int(rule_idx),
                offsets_np.ctypes.data,
                tids_np.ctypes.data,
                ratios_np.ctypes.data,
            )
        )
        if rc != 0:
            return (None, None, None)
        return (
            torch.from_numpy(offsets_np).to(dev),
            torch.from_numpy(tids_np).to(dev),
            torch.from_numpy(ratios_np).to(dev),
        )

    def new_conditional_state(self) -> ConditionalState:
        st = ConditionalState()
        if self.num_conditional_rules > 0:
            self._lib.lg_rust_cond_reset(self._handle, ctypes.byref(st))
        return st

    def reset_conditional_state(self, cond_state: ConditionalState) -> None:
        if self.num_conditional_rules > 0:
            self._lib.lg_rust_cond_reset(self._handle, ctypes.byref(cond_state))

    def accept_conditional_token(self, cond_state: ConditionalState, token_id: int) -> None:
        if self.num_conditional_rules > 0:
            self._lib.lg_rust_cond_accept_token(
                self._handle, ctypes.byref(cond_state), int(token_id)
            )

    def accept_conditional_tokens(
        self, cond_state: ConditionalState, token_ids: npt.NDArray[np.int32] | list[int]
    ) -> None:
        if self.num_conditional_rules == 0:
            return
        arr = np.ascontiguousarray(token_ids, dtype=np.int32)
        if arr.size == 0:
            return
        self._lib.lg_rust_cond_accept_tokens(
            self._handle, ctypes.byref(cond_state), arr.ctypes.data, int(arr.size)
        )

    def apply_full_1d(
        self,
        state: int,
        logits: npt.NDArray[np.float32],
        *,
        choreo_state: ChoreoState | None = None,
        cond_state: ConditionalState | None = None,
        stream_idx: int = 0,
        log_only_override: bool | None = None,
    ) -> LgApplyOutcome:
        arr = (
            logits
            if (logits.dtype == np.float32 and logits.flags.c_contiguous)
            else np.ascontiguousarray(logits, dtype=np.float32)
        )
        c_dead = ctypes.c_uint64(self.dead_end_count)
        outcome = LgApplyOutcome()
        lo_ov = -1 if log_only_override is None else (1 if log_only_override else 0)
        self._lib.lg_rust_apply_full_f32(
            self._handle,
            int(state),
            ctypes.byref(choreo_state) if choreo_state is not None else None,
            ctypes.byref(cond_state) if cond_state is not None else None,
            int(stream_idx),
            lo_ov,
            arr.ctypes.data,
            int(arr.shape[0]),
            ctypes.byref(c_dead),
            ctypes.byref(outcome),
        )
        self.dead_end_count = int(c_dead.value)
        if arr is not logits:
            logits[:] = arr
        return outcome

    def apply_entropy_v06_1d(
        self,
        entropy_state: EntropyState,
        logits: npt.NDArray[np.float32],
        *,
        stream_idx: int = 0,
        log_only_override: bool | None = None,
    ) -> bool:
        """Evaluate rolling entropy breaker with v0.6 log_only support."""
        if not self.entropy_enabled:
            return False
        arr = (
            logits
            if (logits.dtype == np.float32 and logits.flags.c_contiguous)
            else np.ascontiguousarray(logits, dtype=np.float32)
        )
        lo_ov = -1 if log_only_override is None else (1 if log_only_override else 0)
        tripped = bool(
            self._lib.lg_rust_entropy_step_v06_f32(
                self._handle,
                ctypes.byref(entropy_state),
                int(stream_idx),
                lo_ov,
                arr.ctypes.data,
                int(arr.shape[0]),
            )
        )
        if arr is not logits:
            logits[:] = arr
        return tripped

    def to_device(self, device: torch.device | str) -> DeviceGuard:
        """Upload the 64B-aligned `.lgb` sections directly to a PyTorch device (CUDA/XPU/CPU)."""
        import torch

        mv = memoryview(self._lgb_bytes)
        (flags,) = struct.unpack_from("<I", mv, 12)
        off_delta, _off_accept, off_tok_off, off_tok_bytes, off_ban_bits, total_file_bytes = (
            struct.unpack_from("<QQQQQQ", mv, 48)
        )
        s, v, w, n = self.num_states, self.vocab_size, self.num_words, self.total_tok_bytes
        delta_np = (
            np.frombuffer(mv, dtype="<i4", count=s * 256, offset=off_delta).reshape(s, 256).copy()
        )
        off_np = np.frombuffer(mv, dtype="<i4", count=v + 1, offset=off_tok_off).copy()
        tb_np = np.frombuffer(mv, dtype=np.uint8, count=n, offset=off_tok_bytes).copy()
        ban_np = (
            np.frombuffer(mv, dtype="<i4", count=s * w, offset=off_ban_bits).reshape(s, w).copy()
        )

        dev = torch.device(device)
        section_cur = (off_ban_bits + s * w * 4 + 63) & ~63
        choreo_list: list[DeviceChoreoRule] = []
        if (flags & 0x8) != 0 and section_cur < total_file_bytes:
            cur = section_cur
            magic, num_rules = struct.unpack_from("<II", mv, cur)
            if magic in (0x31524843, 0x32524843) and 0 < num_rules <= 32 and cur < total_file_bytes:
                has_choreo_rec = magic == 0x32524843
                cur += 8
                for r_idx in range(num_rules):
                    scope, sp, p_start, sb, b_start, id_len = struct.unpack_from("<IiiiiI", mv, cur)
                    cur += 24
                    rule_id = bytes(mv[cur : cur + id_len]).decode("utf-8", errors="replace")
                    cur = (cur + id_len + 3) & ~3
                    c_action = 0
                    if has_choreo_rec:
                        (c_action,) = struct.unpack_from("<I", mv, cur)
                        cur += 4

                    p_delta_np = (
                        np.frombuffer(mv, dtype="<i4", count=sp * 256, offset=cur)
                        .reshape(sp, 256)
                        .copy()
                    )
                    cur += sp * 256 * 4
                    p_accept_np = np.frombuffer(mv, dtype=np.uint8, count=sp, offset=cur).copy()
                    cur = (cur + sp + 3) & ~3

                    b_delta_np = (
                        np.frombuffer(mv, dtype="<i4", count=sb * 256, offset=cur)
                        .reshape(sb, 256)
                        .copy()
                    )
                    cur += sb * 256 * 4
                    cur = (cur + sb + 3) & ~3  # skip block_accept

                    b_ban_np = (
                        np.frombuffer(mv, dtype="<i4", count=sb * w, offset=cur)
                        .reshape(sb, w)
                        .copy()
                    )
                    cur += sb * w * 4

                    b_pen_off, b_pen_tids, b_pen_ratios = self._export_prefix_penalty_csr(
                        r_idx, int(sb), dev
                    )

                    choreo_list.append(
                        DeviceChoreoRule(
                            id=rule_id,
                            scope=int(scope),
                            prior_num_states=int(sp),
                            prior_start_text=int(p_start),
                            prior_delta=torch.from_numpy(p_delta_np).to(dev),
                            prior_accept=torch.from_numpy(p_accept_np).to(dev),
                            block_num_states=int(sb),
                            block_start_text=int(b_start),
                            block_delta=torch.from_numpy(b_delta_np).to(dev),
                            block_ban_bits=torch.from_numpy(b_ban_np).to(dev),
                            action=int(c_action),
                            block_prefix_pen_offsets=b_pen_off,
                            block_prefix_pen_tids=b_pen_tids,
                            block_prefix_pen_ratios=b_pen_ratios,
                        )
                    )
                section_cur = (cur + 63) & ~63

        cond_list: list[DeviceConditionalRule] = []
        if (flags & 0x40) != 0 and section_cur + 8 <= total_file_bytes:
            cur = section_cur
            c_magic, c_num = struct.unpack_from("<II", mv, cur)
            if c_magic == 0x31444E43 and 0 < c_num <= 32:
                cur += 8
                for _ in range(c_num):
                    action, se, e_st, sx, x_st, sb, b_st, id_len = struct.unpack_from(
                        "<IiiiiiiI", mv, cur
                    )
                    cur += 32
                    rule_id = bytes(mv[cur : cur + id_len]).decode("utf-8", errors="replace")
                    cur = (cur + id_len + 3) & ~3

                    e_delta_np = (
                        np.frombuffer(mv, dtype="<i4", count=se * 256, offset=cur)
                        .reshape(se, 256)
                        .copy()
                    )
                    cur += se * 256 * 4
                    e_acc_np = np.frombuffer(mv, dtype=np.uint8, count=se, offset=cur).copy()
                    cur = (cur + se + 3) & ~3

                    x_delta_np = (
                        np.frombuffer(mv, dtype="<i4", count=sx * 256, offset=cur)
                        .reshape(sx, 256)
                        .copy()
                    )
                    cur += sx * 256 * 4
                    x_acc_np = np.frombuffer(mv, dtype=np.uint8, count=sx, offset=cur).copy()
                    cur = (cur + sx + 3) & ~3

                    b_delta_np = (
                        np.frombuffer(mv, dtype="<i4", count=sb * 256, offset=cur)
                        .reshape(sb, 256)
                        .copy()
                    )
                    cur += sb * 256 * 4
                    cur = (cur + sb + 3) & ~3  # skip block_accept

                    b_ban_np = (
                        np.frombuffer(mv, dtype="<i4", count=sb * w, offset=cur)
                        .reshape(sb, w)
                        .copy()
                    )
                    cur += sb * w * 4

                    cond_list.append(
                        DeviceConditionalRule(
                            id=rule_id,
                            action=int(action),
                            enter_num_states=int(se),
                            enter_start_text=int(e_st),
                            enter_delta=torch.from_numpy(e_delta_np).to(dev),
                            enter_accept=torch.from_numpy(e_acc_np).to(dev),
                            exit_num_states=int(sx),
                            exit_start_text=int(x_st),
                            exit_delta=torch.from_numpy(x_delta_np).to(dev),
                            exit_accept=torch.from_numpy(x_acc_np).to(dev),
                            block_num_states=int(sb),
                            block_start_text=int(b_st),
                            block_delta=torch.from_numpy(b_delta_np).to(dev),
                            block_ban_bits=torch.from_numpy(b_ban_np).to(dev),
                        )
                    )
                section_cur = (cur + 63) & ~63

        block_action = 0
        entropy_action = 1
        if (flags & 0x80) != 0 and section_cur + 12 <= total_file_bytes:
            r_magic, b_act, e_act = struct.unpack_from("<III", mv, section_cur)
            if r_magic == 0x31434552:
                block_action = int(b_act)
                entropy_action = int(e_act)

        pen_off, pen_tids, pen_ratios = self._export_prefix_penalty_csr(-1, s, dev)

        return DeviceGuard(
            device=dev,
            num_states=s,
            vocab_size=v,
            num_words=w,
            start_text=self.start_text,
            eos_token_id=self.eos_token_id,
            on_dead_end=self.on_dead_end,
            delta=torch.from_numpy(delta_np).to(dev),
            tok_offsets=torch.from_numpy(off_np).to(dev),
            tok_bytes=torch.from_numpy(tb_np).to(dev),
            ban_bits=torch.from_numpy(ban_np).to(dev),
            dead_end_count=torch.zeros((1,), dtype=torch.int64, device=dev),
            log_only=(flags & 0x20) != 0,
            block_action=block_action,
            entropy_action=entropy_action,
            entropy_enabled=self.entropy_enabled,
            max_entropy_nats=self.max_entropy_nats,
            entropy_window=self.entropy_window,
            entropy_min_tokens=self.entropy_min_tokens,
            soft_penalty=self.soft_penalty,
            prefix_pen_offsets=pen_off,
            prefix_pen_tids=pen_tids,
            prefix_pen_ratios=pen_ratios,
            choreo_rules=tuple(choreo_list),
            conditional_rules=tuple(cond_list),
        )
