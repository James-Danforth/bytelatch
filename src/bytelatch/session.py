"""Framework-free Direct Native `GuardSession` backed 100% by Rust `bytelatch_core`."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

import numpy as np
import numpy.typing as npt

from bytelatch._rust import (
    _LOG2_E,
    ChoreoState,
    ConditionalState,
    DeviceGuard,
    EntropyState,
    RustGuard,
)
from bytelatch.vocab import extract_tokenizer_csr

if TYPE_CHECKING:
    import torch

    from bytelatch.semantic import SemanticHook
    from bytelatch.telemetry import TelemetryCounters, TelemetryEvent, TelemetryExporter


class GuardSession:
    """Stateful multi-stream native logit circuit breaker (NumPy & PyTorch CPU/GPU)."""

    def __init__(
        self,
        guard: RustGuard,
        *,
        num_streams: int = 1,
        semantic_hook: SemanticHook | None = None,
        telemetry: bool = False,
        telemetry_file_path: str | os.PathLike[str] | None = None,
        telemetry_interval_ms: int = 50,
        log_only: bool | None = None,
    ) -> None:
        if num_streams < 1:
            raise ValueError(f"num_streams must be >= 1, got {num_streams}")
        self.guard = guard
        self.semantic_hook = semantic_hook
        self.telemetry_exporter: TelemetryExporter | None = None
        self._log_only_override: bool | None = log_only
        self._num_streams = num_streams
        self._states: list[int] = [guard.start_text] * num_streams
        self._cursors: list[int] = [0] * num_streams
        self._entropy_states: list[EntropyState] = [EntropyState() for _ in range(num_streams)]
        self._choreo_states: list[ChoreoState] = [
            guard.new_choreo_state() for _ in range(num_streams)
        ]
        self._cond_states: list[ConditionalState] = [
            guard.new_conditional_state() for _ in range(num_streams)
        ]
        self._device_guards: dict[str, DeviceGuard] = {}
        self._gpu_entropy: dict[str, tuple[Any, ...]] = {}
        if telemetry or telemetry_file_path is not None:
            self.enable_telemetry(file_path=telemetry_file_path, interval_ms=telemetry_interval_ms)

    @property
    def log_only(self) -> bool:
        """Return True if this session is running in log_only (audit-only) mode."""
        if self._log_only_override is not None:
            return self._log_only_override
        return self.guard.log_only

    @log_only.setter
    def log_only(self, enabled: bool) -> None:
        self._log_only_override = bool(enabled)

    @classmethod
    def from_policy(
        cls,
        policy: str | os.PathLike[str],
        tokenizer_or_gguf: object | str | os.PathLike[str],
        *,
        vocab_size: int | None = None,
        eos_token_id: int | None = None,
        num_streams: int = 1,
        log_only: bool | None = None,
    ) -> GuardSession:
        if isinstance(tokenizer_or_gguf, (str, os.PathLike)) and str(
            tokenizer_or_gguf
        ).lower().endswith(".gguf"):
            guard = RustGuard.from_yaml_and_gguf(
                policy, tokenizer_or_gguf, vocab_size=vocab_size, eos_token_id=eos_token_id
            )
            return cls(guard, num_streams=num_streams, log_only=log_only)

        tok_offsets, tok_bytes, v_sz, eos_id = extract_tokenizer_csr(
            tokenizer_or_gguf, vocab_size=vocab_size, eos_token_id=eos_token_id
        )
        guard = RustGuard.from_yaml_and_vocab(
            policy, tok_offsets, tok_bytes, vocab_size=v_sz, eos_token_id=eos_id
        )
        return cls(guard, num_streams=num_streams, log_only=log_only)

    @classmethod
    def from_lgb(
        cls,
        lgb_path: str | os.PathLike[str],
        *,
        num_streams: int = 1,
        log_only: bool | None = None,
    ) -> GuardSession:
        return cls(
            RustGuard.from_lgb_file(Path(lgb_path)),
            num_streams=num_streams,
            log_only=log_only,
        )

    @property
    def num_streams(self) -> int:
        return self._num_streams

    @property
    def dead_end_count(self) -> int:
        return self.guard.dead_end_count

    def last_entropy(self, stream_idx: int = 0, *, unit: str | None = None) -> float:
        u = unit or self.guard.entropy_unit
        val = float(self._entropy_states[stream_idx].last_entropy_nats)
        return val * _LOG2_E if u == "bits" else val

    def rolling_entropy(self, stream_idx: int = 0, *, unit: str | None = None) -> float:
        u = unit or self.guard.entropy_unit
        val = float(self._entropy_states[stream_idx].rolling_mean_nats)
        return val * _LOG2_E if u == "bits" else val

    def entropy_tripped(self, stream_idx: int = 0) -> bool:
        return bool(self._entropy_states[stream_idx].tripped)

    def choreo_latches(self, stream_idx: int = 0) -> int:
        """Return the raw 32-bit `require_prior` unlock bitmask for `stream_idx`."""
        return int(self._choreo_states[stream_idx].latches)

    def _resolve_rule_idx(self, rule: int | str) -> int:
        if isinstance(rule, str):
            try:
                return self.guard.choreo_rule_ids.index(rule)
            except ValueError as exc:
                raise KeyError(f"Unknown require_prior rule id: {rule!r}") from exc
        return int(rule)

    def is_rule_unlocked(self, rule: int | str, stream_idx: int = 0) -> bool:
        """Return True if `require_prior` rule (by index or string `id`) is unlocked."""
        return self._choreo_states[stream_idx].is_unlocked(self._resolve_rule_idx(rule))

    def unlock_rule(self, rule: int | str, stream_idx: int = 0) -> None:
        """Programmatically unlock a `require_prior` rule (e.g. after a verified tool call)."""
        self.guard.set_choreo_latch(
            self._choreo_states[stream_idx], self._resolve_rule_idx(rule), unlocked=True
        )

    def lock_rule(self, rule: int | str, stream_idx: int = 0) -> None:
        """Programmatically re-lock a `require_prior` rule."""
        self.guard.set_choreo_latch(
            self._choreo_states[stream_idx], self._resolve_rule_idx(rule), unlocked=False
        )

    def unlocked_rules(self, stream_idx: int = 0) -> list[str]:
        """Return the list of unlocked `require_prior` rule IDs for `stream_idx`."""
        cst = self._choreo_states[stream_idx]
        return [rid for i, rid in enumerate(self.guard.choreo_rule_ids) if cst.is_unlocked(i)]

    def _resolve_cond_idx(self, rule: int | str) -> int:
        if isinstance(rule, str):
            try:
                return self.guard.conditional_rule_ids.index(rule)
            except ValueError as exc:
                raise KeyError(f"Unknown conditional rule id: {rule!r}") from exc
        return int(rule)

    def is_conditional_active(self, rule: int | str, stream_idx: int = 0) -> bool:
        """Return True if conditional context rule `rule` is currently active."""
        return self._cond_states[stream_idx].is_active(self._resolve_cond_idx(rule))

    def accept_prompt(
        self,
        tokens: int | Sequence[int] | npt.NDArray[np.integer[Any]],
        *,
        stream_idx: int = 0,
    ) -> None:
        """Start a new turn (resetting DFA/entropy while keeping latches) and scan prompt."""
        self.reset(stream_idx, keep_latches=True)
        if self.guard.num_choreo_rules == 0:
            return
        if isinstance(tokens, (int, np.integer)):
            self.guard.accept_choreo_token(
                self._choreo_states[stream_idx], int(tokens), is_prompt=True
            )
            return
        arr = np.asarray(tokens, dtype=np.int32).ravel()
        if arr.size > 0:
            self.guard.accept_choreo_tokens(self._choreo_states[stream_idx], arr, is_prompt=True)

    def feed_semantic_text(self, delta: str) -> None:
        """Non-blocking feed of decoded text delta into the attached `SemanticHook`."""
        if self.semantic_hook is not None:
            self.semantic_hook.submit_text(delta)

    def enable_telemetry(
        self,
        *,
        file_path: str | os.PathLike[str] | None = None,
        interval_ms: int = 50,
        otel_enabled: bool = True,
        on_event: Any | None = None,
    ) -> TelemetryExporter:
        """Start background zero-sync telemetry draining into logging, file, and OTel API."""
        from bytelatch.telemetry import TelemetryExporter

        if self.telemetry_exporter is not None:
            self.telemetry_exporter.close()
        self.telemetry_exporter = TelemetryExporter(
            self.guard,
            interval_ms=interval_ms,
            file_path=file_path,
            otel_enabled=otel_enabled,
            on_event=on_event,
        )
        return self.telemetry_exporter

    def telemetry_counters(self) -> TelemetryCounters:
        """Return a snapshot of Rust atomic telemetry counters (with `.to_prometheus_text()`)."""
        from bytelatch.telemetry import _counters_from_raw

        return _counters_from_raw(self.guard.telemetry_counters())

    def flush_telemetry(self) -> list[TelemetryEvent]:
        """Synchronously drain any queued telemetry events."""
        if self.telemetry_exporter is not None:
            return self.telemetry_exporter.flush()
        return []

    def close(self) -> None:
        if self.telemetry_exporter is not None:
            self.telemetry_exporter.close()
            self.telemetry_exporter = None
        if self.semantic_hook is not None:
            self.semantic_hook.close()

    def resize(self, num_streams: int) -> None:
        if num_streams < 1:
            raise ValueError(f"num_streams must be >= 1, got {num_streams}")
        if num_streams > self._num_streams:
            extra = num_streams - self._num_streams
            self._states.extend([self.guard.start_text] * extra)
            self._cursors.extend([0] * extra)
            self._entropy_states.extend(EntropyState() for _ in range(extra))
            self._choreo_states.extend(self.guard.new_choreo_state() for _ in range(extra))
            self._cond_states.extend(self.guard.new_conditional_state() for _ in range(extra))
        elif num_streams < self._num_streams:
            self._states = self._states[:num_streams]
            self._cursors = self._cursors[:num_streams]
            self._entropy_states = self._entropy_states[:num_streams]
            self._choreo_states = self._choreo_states[:num_streams]
            self._cond_states = self._cond_states[:num_streams]
        self._num_streams = num_streams

    def reset(self, stream_idx: int | None = None, *, keep_latches: bool = False) -> None:
        """Reset stream state; pass `keep_latches=True` to preserve unlocked rules across turns."""
        if stream_idx is None:
            for i in range(self._num_streams):
                self._states[i] = self.guard.start_text
                self._cursors[i] = 0
                self._entropy_states[i].reset()
                self.guard.reset_choreo_state(self._choreo_states[i], keep_latches=keep_latches)
                self.guard.reset_conditional_state(self._cond_states[i])
            for ent_bufs in self._gpu_entropy.values():
                ent_bufs[1].zero_()
                ent_bufs[2].zero_()
                ent_bufs[3].zero_()
            if self.semantic_hook is not None and not keep_latches:
                self.semantic_hook.reset()
        else:
            self._states[stream_idx] = self.guard.start_text
            self._cursors[stream_idx] = 0
            self._entropy_states[stream_idx].reset()
            for ent_bufs in self._gpu_entropy.values():
                if stream_idx < int(ent_bufs[1].shape[0]):
                    ent_bufs[1][stream_idx] = 0
                    ent_bufs[2][stream_idx] = 0
                    ent_bufs[3][stream_idx] = 0
            self.guard.reset_choreo_state(
                self._choreo_states[stream_idx], keep_latches=keep_latches
            )
            self.guard.reset_conditional_state(self._cond_states[stream_idx])

    def state(self, stream_idx: int = 0) -> int:
        return self._states[stream_idx]

    def accept(
        self,
        tokens: int | Sequence[int] | npt.NDArray[np.integer[Any]],
        *,
        stream_idx: int = 0,
    ) -> int:
        eos = self.guard.eos_token_id
        if isinstance(tokens, (int, np.integer)):
            tid = int(tokens)
            if eos >= 0 and tid == eos:
                self.reset(stream_idx, keep_latches=True)
                return self._states[stream_idx]
            q = self.guard.accept_token(self._states[stream_idx], tid)
            self._states[stream_idx] = q
            self._cursors[stream_idx] += 1
            if self.guard.num_choreo_rules > 0:
                self.guard.accept_choreo_token(
                    self._choreo_states[stream_idx], tid, is_prompt=False
                )
            if self.guard.num_conditional_rules > 0:
                self.guard.accept_conditional_token(self._cond_states[stream_idx], tid)
            return q
        arr = np.asarray(tokens, dtype=np.int32).ravel()
        if arr.size == 0:
            return self._states[stream_idx]
        if eos >= 0 and int(arr[-1]) == eos:
            if arr.size > 1:
                self.guard.accept_tokens(self._states[stream_idx], arr[:-1])
                if self.guard.num_choreo_rules > 0:
                    self.guard.accept_choreo_tokens(
                        self._choreo_states[stream_idx], arr[:-1], is_prompt=False
                    )
                if self.guard.num_conditional_rules > 0:
                    self.guard.accept_conditional_tokens(self._cond_states[stream_idx], arr[:-1])
            self.reset(stream_idx, keep_latches=True)
            return self._states[stream_idx]
        q = self.guard.accept_tokens(self._states[stream_idx], arr)
        self._states[stream_idx] = q
        self._cursors[stream_idx] += int(arr.size)
        if self.guard.num_choreo_rules > 0:
            self.guard.accept_choreo_tokens(self._choreo_states[stream_idx], arr, is_prompt=False)
        if self.guard.num_conditional_rules > 0:
            self.guard.accept_conditional_tokens(self._cond_states[stream_idx], arr)
        return q

    def sync_output_ids(
        self,
        output_ids: Sequence[int] | npt.NDArray[np.integer[Any]],
        *,
        stream_idx: int = 0,
    ) -> int:
        cur_len = len(output_ids)
        cursor = self._cursors[stream_idx]
        if cur_len < cursor:
            self.reset(stream_idx, keep_latches=True)
            cursor = 0
        if cur_len == cursor:
            return self._states[stream_idx]
        arr = np.asarray(output_ids[cursor:cur_len], dtype=np.int32).ravel()
        q = self.guard.accept_tokens(self._states[stream_idx], arr)
        self._states[stream_idx] = q
        self._cursors[stream_idx] = cur_len
        if self.guard.num_choreo_rules > 0:
            self.guard.accept_choreo_tokens(self._choreo_states[stream_idx], arr, is_prompt=False)
        if self.guard.num_conditional_rules > 0:
            self.guard.accept_conditional_tokens(self._cond_states[stream_idx], arr)
        return q

    def _get_gpu_entropy_buffers(self, device: torch.device) -> tuple[Any, ...]:
        import torch

        key = str(device)
        bufs = self._gpu_entropy.get(key)
        m = max(1, self._num_streams)
        if bufs is None or int(bufs[1].shape[0]) < m:
            bufs = (
                torch.zeros((m, self.guard.entropy_window), dtype=torch.float32, device=device),
                torch.zeros(m, dtype=torch.int32, device=device),
                torch.zeros(m, dtype=torch.int32, device=device),
                torch.zeros(m, dtype=torch.int32, device=device),
                torch.zeros(m, dtype=torch.float32, device=device),
                torch.zeros((1,), dtype=torch.int64, device=device),
                torch.ones(m, dtype=torch.bool, device=device),
            )
            self._gpu_entropy[key] = bufs
        return bufs

    def _apply_1d_numpy(self, idx: int, logits_1d: npt.NDArray[np.float32]) -> None:
        outcome = self.guard.apply_full_1d(
            self._states[idx],
            logits_1d,
            choreo_state=self._choreo_states[idx] if self.guard.num_choreo_rules > 0 else None,
            cond_state=self._cond_states[idx] if self.guard.num_conditional_rules > 0 else None,
            stream_idx=idx,
            log_only_override=self._log_only_override,
        )
        if outcome.forced_eos:
            return
        if self.guard.entropy_enabled:
            self.guard.apply_entropy_v06_1d(
                self._entropy_states[idx],
                logits_1d,
                stream_idx=idx,
                log_only_override=self._log_only_override,
            )

    def _get_device_guard(self, device: torch.device) -> DeviceGuard:
        key = str(device)
        dg = self._device_guards.get(key)
        if dg is None:
            dg = self.guard.to_device(device)
            self._device_guards[key] = dg
        return dg

    @overload
    def apply(
        self,
        logits: npt.NDArray[np.float32],
        *,
        stream_indices: Sequence[int] | None = None,
    ) -> npt.NDArray[np.float32]: ...

    @overload
    def apply(
        self,
        logits: torch.Tensor,
        *,
        stream_indices: Sequence[int] | None = None,
    ) -> torch.Tensor: ...

    def apply(
        self,
        logits: npt.NDArray[np.float32] | torch.Tensor,
        *,
        stream_indices: Sequence[int] | None = None,
    ) -> npt.NDArray[np.float32] | torch.Tensor:
        if isinstance(logits, np.ndarray):
            sem_force = (
                self.semantic_hook is not None
                and self.semantic_hook.force_eos
                and self.semantic_hook.triggered
                and self.guard.eos_token_id >= 0
                and not self.log_only
            )
            if logits.ndim == 1:
                idx = 0 if stream_indices is None else int(stream_indices[0])
                if sem_force and self.guard.eos_token_id < logits.shape[0]:
                    logits[:] = -np.inf
                    logits[self.guard.eos_token_id] = 0.0
                    return logits
                self._apply_1d_numpy(idx, logits)
                return logits
            if logits.ndim == 2:
                b = int(logits.shape[0])
                indices = (
                    list(range(b)) if stream_indices is None else [int(i) for i in stream_indices]
                )
                if sem_force and self.guard.eos_token_id < logits.shape[1]:
                    logits[:] = -np.inf
                    logits[:, self.guard.eos_token_id] = 0.0
                    return logits
                use_fast_batch = (
                    self.guard.num_choreo_rules == 0
                    and self.guard.num_conditional_rules == 0
                    and self.guard.block_recovery_action == 0
                    and not self.log_only
                )
                if use_fast_batch:
                    row_states = np.fromiter(
                        (self._states[i] if i >= 0 else -1 for i in indices),
                        dtype=np.int32,
                        count=b,
                    )
                    self.guard.apply_dense_batch(row_states, logits)
                    if self.guard.entropy_enabled:
                        for r, idx in enumerate(indices):
                            if idx >= 0:
                                self.guard.apply_entropy_v06_1d(
                                    self._entropy_states[idx],
                                    logits[r],
                                    stream_idx=idx,
                                    log_only_override=self._log_only_override,
                                )
                else:
                    for r, idx in enumerate(indices):
                        if idx >= 0:
                            self._apply_1d_numpy(idx, logits[r])
                return logits
            raise ValueError(f"Expected 1D or 2D logits array, got shape {logits.shape}")

        import torch

        if not isinstance(logits, torch.Tensor):
            raise TypeError(f"Unsupported logits type: {type(logits).__name__}")

        logits_2d = logits.unsqueeze(0) if logits.ndim == 1 else logits
        if logits_2d.ndim != 2:
            raise ValueError(f"Expected 1D or 2D logits tensor, got shape {tuple(logits.shape)}")

        b = int(logits_2d.shape[0])
        indices = list(range(b)) if stream_indices is None else [int(i) for i in stream_indices]
        sem_force = (
            self.semantic_hook is not None
            and self.semantic_hook.force_eos
            and self.semantic_hook.triggered
            and self.guard.eos_token_id >= 0
            and not self.log_only
        )

        # Zero-copy CPU torch.Tensor -> Rust native engine!
        if (
            logits_2d.device.type == "cpu"
            and logits_2d.dtype == torch.float32
            and logits_2d.is_contiguous()
        ):
            self.apply(logits_2d.numpy(), stream_indices=indices)
            return logits

        if sem_force and self.guard.eos_token_id < int(logits_2d.shape[1]):
            logits_2d.fill_(float("-inf"))
            logits_2d[:, self.guard.eos_token_id] = 0.0
            return logits

        # GPU VRAM tensor -> zero-sync Triton kernels!
        dg = self._get_device_guard(logits_2d.device)
        if self.log_only or dg.log_only:
            return logits
        row_states_np = np.fromiter(
            (self._states[i] if i >= 0 else -1 for i in indices),
            dtype=np.int32,
            count=b,
        )
        row_states_t = torch.from_numpy(row_states_np).to(logits_2d.device, non_blocking=True)
        from bytelatch.runtime import triton_kernels

        if dg.block_action == 1:  # force_eos
            triton_kernels.apply_force_eos_if_top1_banned(
                logits_2d,
                row_states_t,
                dg.ban_bits,
                dg.vocab_size,
                dg.num_states,
                dg.eos_token_id,
                gate_mode=0,
            )
        if dg.block_action != 2:  # not log_only
            triton_kernels.apply_ban_mask(logits_2d, row_states_t, dg)
            if dg.soft_penalty > 0.0:
                triton_kernels.apply_soft_penalty(
                    logits_2d,
                    row_states_t,
                    dg.soft_penalty,
                    dg.prefix_pen_offsets,
                    dg.prefix_pen_tids,
                    dg.prefix_pen_ratios,
                    dg.vocab_size,
                    dg.num_states,
                )

        if dg.choreo_rules:
            row_latches_np = np.fromiter(
                (int(self._choreo_states[i].latches) if i >= 0 else 0 for i in indices),
                dtype=np.int32,
                count=b,
            )
            row_latches_t = torch.from_numpy(row_latches_np).to(logits_2d.device, non_blocking=True)
            for r_idx, rule in enumerate(dg.choreo_rules):
                if rule.action == 2:  # log_only
                    continue
                row_b_np = np.fromiter(
                    (
                        int(self._choreo_states[i].block_states[r_idx]) if i >= 0 else -1
                        for i in indices
                    ),
                    dtype=np.int32,
                    count=b,
                )
                row_b_t = torch.from_numpy(row_b_np).to(logits_2d.device, non_blocking=True)
                if rule.action == 1:  # force_eos
                    triton_kernels.apply_force_eos_if_top1_banned(
                        logits_2d,
                        row_b_t,
                        rule.block_ban_bits,
                        dg.vocab_size,
                        rule.block_num_states,
                        dg.eos_token_id,
                        gate_mask=row_latches_t,
                        rule_idx=r_idx,
                        gate_mode=1,
                    )
                triton_kernels.apply_choreo_rule_mask(
                    logits_2d,
                    row_b_t,
                    row_latches_t,
                    r_idx,
                    rule.block_ban_bits,
                    dg.vocab_size,
                    rule.block_num_states,
                )
                if dg.soft_penalty > 0.0:
                    triton_kernels.apply_soft_penalty(
                        logits_2d,
                        row_b_t,
                        dg.soft_penalty,
                        rule.block_prefix_pen_offsets,
                        rule.block_prefix_pen_tids,
                        rule.block_prefix_pen_ratios,
                        dg.vocab_size,
                        rule.block_num_states,
                        row_latches=row_latches_t,
                        rule_idx=r_idx,
                    )

        if dg.conditional_rules:
            row_active_np = np.fromiter(
                (int(self._cond_states[i].active_mask) if i >= 0 else 0 for i in indices),
                dtype=np.int32,
                count=b,
            )
            row_active_t = torch.from_numpy(row_active_np).to(logits_2d.device, non_blocking=True)
            for c_idx, crule in enumerate(dg.conditional_rules):
                if crule.action == 2:  # log_only
                    continue
                row_cb_np = np.fromiter(
                    (
                        int(self._cond_states[i].block_states[c_idx]) if i >= 0 else -1
                        for i in indices
                    ),
                    dtype=np.int32,
                    count=b,
                )
                row_cb_t = torch.from_numpy(row_cb_np).to(logits_2d.device, non_blocking=True)
                if crule.action == 1:  # force_eos
                    triton_kernels.apply_force_eos_if_top1_banned(
                        logits_2d,
                        row_cb_t,
                        crule.block_ban_bits,
                        dg.vocab_size,
                        crule.block_num_states,
                        dg.eos_token_id,
                        gate_mask=row_active_t,
                        rule_idx=c_idx,
                        gate_mode=2,
                    )
                triton_kernels.apply_conditional_rule_mask(
                    logits_2d,
                    row_cb_t,
                    row_active_t,
                    c_idx,
                    crule.block_ban_bits,
                    dg.vocab_size,
                    crule.block_num_states,
                )

        if dg.entropy_enabled:
            ent_ring, ent_head, ent_cnt, ent_seen, ent_last, ent_trips, ent_en = (
                self._get_gpu_entropy_buffers(logits_2d.device)
            )
            idx_map_t = torch.tensor(
                [i if i >= 0 else 0 for i in indices], dtype=torch.int64, device=logits_2d.device
            )
            local_pos_t = torch.zeros(b, dtype=torch.int32, device=logits_2d.device)
            triton_kernels.apply_entropy_circuit_breaker(
                logits_2d,
                idx_map_t,
                local_pos_t,
                ent_en,
                ent_ring,
                ent_head,
                ent_cnt,
                ent_seen,
                ent_last,
                ent_trips,
                dg,
            )
        return logits
