"""Thin import-light vLLM Model Runner V2 LogitsProcessor adapter.

Compiles `guard.yml` + tokenizer vocabulary in Rust (`bytelatch_core`) and
executes zero-host-sync Triton kernels on GPU VRAM.
"""

from __future__ import annotations

import contextlib
import logging
import os
import weakref
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

try:
    from vllm.v1.worker.gpu.sample.logits_processor import (
        LogitsContext,
        LogitsProcessor,
        LogitsProcRequestState,
    )
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "ByteLatch requires a vLLM build supporting the Model Runner V2 "
        "custom logits processor interface ('vllm.v1.worker.gpu.sample.logits_processor')."
    ) from exc

from bytelatch.errors import PolicyError

if TYPE_CHECKING:
    import numpy as np
    import torch
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams

    from bytelatch._rust import DeviceGuard

logger = logging.getLogger(__name__)

_ATTACHED_IDS: set[int] = set()
_ATTACHED_FINALIZERS: list[Any] = []


def _mark_attached(req_states: Any) -> bool:
    anchor = getattr(req_states, "all_token_ids", req_states)
    key = id(anchor)
    if key in _ATTACHED_IDS:
        return False
    _ATTACHED_IDS.add(key)
    with contextlib.suppress(TypeError):
        _ATTACHED_FINALIZERS.append(weakref.finalize(anchor, _ATTACHED_IDS.discard, key))
    return True


@lru_cache(maxsize=4)
def _frontend_policy_meta(policy_path: str) -> tuple[bool, bool, frozenset[str]]:
    if not policy_path.strip():
        return (False, True, frozenset())
    p = Path(policy_path)
    if not p.is_file():
        return (False, True, frozenset())
    try:
        from bytelatch._rust import policy_meta_json

        meta = policy_meta_json(p.read_text(encoding="utf-8-sig"))
        allow_opt = bool(meta.get("allow_opt_out", False))
        rids = frozenset(str(r) for r in (meta.get("rule_ids") or ()))
        return (True, allow_opt, rids)
    except Exception:
        return (False, True, frozenset())


class ByteLatchProcessor(LogitsProcessor):
    """Deterministic byte-level phrase circuit breaker for vLLM Model Runner V2."""

    def __init__(self, vllm_config: VllmConfig, req_states: LogitsProcRequestState) -> None:
        self._active: bool = False
        self._allow_opt_out: bool = False
        self._opt_out_warned: bool = False
        self.req_states = req_states
        self.guard: DeviceGuard | None = None
        self._row_states_buf: torch.Tensor | None = None

        if not _mark_attached(req_states):
            logger.warning(
                "ByteLatchProcessor already attached via entry point; skipping duplicate."
            )
            return

        policy_env = os.environ.get("BYTELATCH_POLICY", "").strip()
        required = os.environ.get("BYTELATCH_REQUIRED", "").strip().lower() in ("1", "true", "yes")
        if not policy_env:
            if required:
                raise PolicyError("BYTELATCH_REQUIRED=1 but BYTELATCH_POLICY is not set")
            logger.info("ByteLatch installed; BYTELATCH_POLICY not set — running in no-op mode.")
            return

        import numpy as np
        import torch

        from bytelatch._rust import RustGuard
        from bytelatch.vocab import extract_tokenizer_csr, resolve_vllm_tokenizer

        tok, eos_id = resolve_vllm_tokenizer(vllm_config)
        tok_offsets, tok_bytes, v_sz, primary_eos = extract_tokenizer_csr(
            tok, vocab_size=int(req_states.vocab_size), eos_token_id=eos_id
        )
        rust_guard = RustGuard.from_yaml_and_vocab(
            Path(policy_env), tok_offsets, tok_bytes, vocab_size=v_sz, eos_token_id=primary_eos
        )
        self._allow_opt_out = rust_guard.allow_opt_out

        device = req_states.device
        self.rust_guard = rust_guard
        self.guard = rust_guard.to_device(device)

        m = int(req_states.max_num_reqs)
        pin = device.type == "cuda"
        self.enabled_np: np.ndarray[Any, Any] = np.zeros(m, dtype=np.bool_)
        self.dirty_np: np.ndarray[Any, Any] = np.zeros(m, dtype=np.bool_)
        self.enabled_cpu: torch.Tensor = torch.zeros(m, dtype=torch.bool, pin_memory=pin)
        self.enabled_gpu: torch.Tensor = torch.zeros(m, dtype=torch.bool, device=device)
        self.staged_slots_cpu: torch.Tensor = torch.empty(m, dtype=torch.int64, pin_memory=pin)
        self.staged_slots_gpu: torch.Tensor = torch.empty(m, dtype=torch.int64, device=device)
        self.slot_state: torch.Tensor = torch.full(
            (m,), self.guard.start_text, dtype=torch.int32, device=device
        )
        self.slot_cursor: torch.Tensor = torch.zeros(m, dtype=torch.int32, device=device)

        # v0.3 require_prior per-slot GPU state (supports remote `scope: external` via extra_args)
        self._choreo_id_to_bit: dict[str, int] = {
            r.id: (1 << idx) for idx, r in enumerate(self.guard.choreo_rules)
        }
        num_rules = len(self.guard.choreo_rules)
        self.init_latches_cpu: torch.Tensor | None = None
        self.init_latches_gpu: torch.Tensor | None = None
        self.slot_latches: torch.Tensor | None = None
        self.slot_prior_states: torch.Tensor | None = None
        self.slot_block_states: torch.Tensor | None = None
        if num_rules > 0:
            self.init_latches_cpu = torch.zeros(m, dtype=torch.int32, pin_memory=pin)
            self.init_latches_gpu = torch.zeros(m, dtype=torch.int32, device=device)
            self.slot_latches = torch.zeros(m, dtype=torch.int32, device=device)
            self.slot_prior_states = torch.zeros((num_rules, m), dtype=torch.int32, device=device)
            self.slot_block_states = torch.zeros((num_rules, m), dtype=torch.int32, device=device)
            for idx, rule in enumerate(self.guard.choreo_rules):
                self.slot_prior_states[idx].fill_(rule.prior_start_text)
                self.slot_block_states[idx].fill_(rule.block_start_text)

        # v0.6 context-gated conditionals per-slot GPU state
        num_cond = len(self.guard.conditional_rules)
        self.slot_cond_active: torch.Tensor | None = None
        self.slot_cond_enter_states: torch.Tensor | None = None
        self.slot_cond_exit_states: torch.Tensor | None = None
        self.slot_cond_block_states: torch.Tensor | None = None
        if num_cond > 0:
            self.slot_cond_active = torch.zeros(m, dtype=torch.int32, device=device)
            self.slot_cond_enter_states = torch.zeros(
                (num_cond, m), dtype=torch.int32, device=device
            )
            self.slot_cond_exit_states = torch.zeros(
                (num_cond, m), dtype=torch.int32, device=device
            )
            self.slot_cond_block_states = torch.zeros(
                (num_cond, m), dtype=torch.int32, device=device
            )
            for idx, crule in enumerate(self.guard.conditional_rules):
                self.slot_cond_enter_states[idx].fill_(crule.enter_start_text)
                self.slot_cond_exit_states[idx].fill_(crule.exit_start_text)
                self.slot_cond_block_states[idx].fill_(crule.block_start_text)

        # v0.2 rolling Shannon entropy per-slot GPU ring buffers
        self.entropy_ring: torch.Tensor | None = None
        self.entropy_head: torch.Tensor | None = None
        self.entropy_count: torch.Tensor | None = None
        self.entropy_total_seen: torch.Tensor | None = None
        self.last_entropy: torch.Tensor | None = None
        self.entropy_trip_count: torch.Tensor | None = None
        if self.guard.entropy_enabled:
            self.entropy_ring = torch.zeros(
                (m, self.guard.entropy_window), dtype=torch.float32, device=device
            )
            self.entropy_head = torch.zeros(m, dtype=torch.int32, device=device)
            self.entropy_count = torch.zeros(m, dtype=torch.int32, device=device)
            self.entropy_total_seen = torch.zeros(m, dtype=torch.int32, device=device)
            self.last_entropy = torch.zeros(m, dtype=torch.float32, device=device)
            self.entropy_trip_count = torch.zeros((1,), dtype=torch.int64, device=device)

        # v0.4 Telemetry Bridge (GPU interventions, dead-ends, entropy trips, choreo unlocks)
        from bytelatch.telemetry import TelemetryExporter

        self.ban_intervention_count: torch.Tensor = torch.zeros(
            (1,), dtype=torch.int64, device=device
        )
        self.choreo_unlock_count: torch.Tensor = torch.zeros((1,), dtype=torch.int64, device=device)
        self.telemetry_exporter = TelemetryExporter(self.rust_guard, start_thread=False)
        self._last_gpu_interventions: int = 0
        self._last_gpu_dead_ends: int = 0
        self._last_gpu_entropy_trips: int = 0
        self._last_gpu_choreo_unlocks: int = 0
        import threading

        stop_ev = threading.Event()
        self._telemetry_stop: threading.Event | None = stop_ev
        interval_s = max(
            0.05, float(self.rust_guard.telemetry_config.get("export_interval_ms", 50)) / 1000.0
        )

        def _poll_gpu_telemetry() -> None:
            while not stop_ev.wait(interval_s):
                self._flush_gpu_telemetry()

        t = threading.Thread(
            target=_poll_gpu_telemetry, name="bytelatch-vllm-telemetry", daemon=True
        )
        t.start()

        self._active = True

        logger.info(
            "ByteLatch active (Rust core): policy=%s dfa_states=%d choreo_rules=%d "
            "entropy=%s soft_penalty=%.2f vocab=%d",
            policy_env,
            self.guard.num_states,
            num_rules,
            self.guard.entropy_enabled,
            self.guard.soft_penalty,
            self.guard.vocab_size,
        )

    def _flush_gpu_telemetry(self) -> None:
        if self.guard is None:
            return
        cur_bans = int(self.ban_intervention_count.item())
        if cur_bans > self._last_gpu_interventions:
            delta = cur_bans - self._last_gpu_interventions
            self._last_gpu_interventions = cur_bans
            self.telemetry_exporter.emit_external_event(
                "top1_blocked",
                {"count": delta, "source": "gpu_triton"},
            )
        cur_dead = int(self.guard.dead_end_count.item())
        if cur_dead > self._last_gpu_dead_ends:
            delta = cur_dead - self._last_gpu_dead_ends
            self._last_gpu_dead_ends = cur_dead
            for _ in range(delta):
                self.telemetry_exporter.emit_external_event(
                    "dead_end",
                    {"eos_token_id": self.guard.eos_token_id, "source": "gpu_triton"},
                )
        if self.entropy_trip_count is not None:
            cur_trips = int(self.entropy_trip_count.item())
            if cur_trips > self._last_gpu_entropy_trips:
                delta = cur_trips - self._last_gpu_entropy_trips
                self._last_gpu_entropy_trips = cur_trips
                for _ in range(delta):
                    self.telemetry_exporter.emit_external_event(
                        "entropy_trip",
                        {"eos_token_id": self.guard.eos_token_id, "source": "gpu_triton"},
                    )
        cur_unlocks = int(self.choreo_unlock_count.item())
        if cur_unlocks > self._last_gpu_choreo_unlocks:
            delta = cur_unlocks - self._last_gpu_choreo_unlocks
            self._last_gpu_choreo_unlocks = cur_unlocks
            for _ in range(delta):
                self.telemetry_exporter.emit_external_event(
                    "choreo_unlock",
                    {"source": "gpu_triton"},
                )

    def telemetry_counters(self) -> Any:
        """Return a Prometheus-compatible `TelemetryCounters` snapshot of GPU counters."""
        from bytelatch.telemetry import TelemetryCounters

        if self.guard is None:
            return TelemetryCounters(0, 0, 0, 0, 0)
        return TelemetryCounters(
            interventions_total=int(self.ban_intervention_count.item()),
            dead_ends_total=int(self.guard.dead_end_count.item()),
            entropy_trips_total=(
                int(self.entropy_trip_count.item()) if self.entropy_trip_count is not None else 0
            ),
            choreo_unlocks_total=int(self.choreo_unlock_count.item()),
            dropped_events_total=0,
        )

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        extra = getattr(sampling_params, "extra_args", None)
        if not extra:
            return
        allowed = {
            "bytelatch_enabled",
            "bytelatch_unlocked_rules",
            "bytelatch_trace_id",
            "bytelatch_tenant_id",
        }
        for key in extra:
            if key.startswith("bytelatch_") and key not in allowed:
                raise ValueError(f"Unknown ByteLatch extra_args key: {key!r}")
        policy_env = os.environ.get("BYTELATCH_POLICY", "")
        has_pol, allow_opt, valid_rules = _frontend_policy_meta(policy_env)
        if "bytelatch_enabled" in extra:
            val = extra["bytelatch_enabled"]
            if type(val) is not bool:
                raise ValueError(
                    f"extra_args['bytelatch_enabled'] must be a bool, got {type(val).__name__}"
                )
            if val is False and has_pol and not allow_opt:
                raise ValueError(
                    "ByteLatch opt-out (bytelatch_enabled=false) is disabled by server policy"
                )
        if "bytelatch_unlocked_rules" in extra:
            rules = extra["bytelatch_unlocked_rules"]
            if (
                not isinstance(rules, list)
                or len(rules) > 32
                or not all(isinstance(r, str) and r.strip() for r in rules)
            ):
                raise ValueError(
                    "extra_args['bytelatch_unlocked_rules'] must be a list of "
                    "up to 32 non-empty rule ID strings"
                )
            if has_pol:
                unknown = [r for r in rules if r not in valid_rules]
                if unknown:
                    raise ValueError(
                        "Unknown require_prior rule ID(s) in "
                        f"extra_args['bytelatch_unlocked_rules']: {unknown}"
                    )

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        if not self._active:
            return False
        extra = getattr(sampling_params, "extra_args", None) or {}
        enabled = True
        if extra.get("bytelatch_enabled", True) is False:
            if self._allow_opt_out:
                enabled = False
            elif not self._opt_out_warned:
                logger.warning(
                    "Request attempted opt-out while allow_opt_out=false; enforcing guard."
                )
                self._opt_out_warned = True
        self.enabled_np[req_idx] = enabled
        self.enabled_cpu[req_idx] = enabled
        if self.init_latches_cpu is not None:
            latch_mask = 0
            for rid in extra.get("bytelatch_unlocked_rules", ()):
                bit = self._choreo_id_to_bit.get(rid)
                if bit is None:
                    raise ValueError(
                        f"Unknown require_prior rule ID in bytelatch_unlocked_rules: {rid!r}"
                    )
                latch_mask |= bit
            self.init_latches_cpu[req_idx] = latch_mask
        elif extra.get("bytelatch_unlocked_rules"):
            raise ValueError(
                "extra_args['bytelatch_unlocked_rules'] passed, "
                "but policy has no require_prior rules"
            )
        trace_id = extra.get("bytelatch_trace_id")
        tenant_id = extra.get("bytelatch_tenant_id")
        if trace_id is not None or tenant_id is not None:
            self.telemetry_exporter.set_audit_context(
                trace_id=str(trace_id) if trace_id is not None else None,
                tenant_id=str(tenant_id) if tenant_id is not None else None,
            )
        self.dirty_np[req_idx] = True
        return enabled

    def apply_staged_writes(self) -> None:
        if not self._active or self.guard is None or not bool(self.dirty_np.any()):
            return
        import numpy as np
        import torch

        self.enabled_gpu.copy_(self.enabled_cpu, non_blocking=True)
        slots = np.flatnonzero(self.dirty_np)
        k = int(slots.size)
        if k > 0:
            self.staged_slots_cpu[:k].copy_(torch.from_numpy(slots))
            idx_gpu = self.staged_slots_gpu[:k]
            idx_gpu.copy_(self.staged_slots_cpu[:k], non_blocking=True)
            self.slot_state.index_fill_(0, idx_gpu, self.guard.start_text)
            self.slot_cursor.index_fill_(0, idx_gpu, 0)
            if (
                self.slot_latches is not None
                and self.init_latches_cpu is not None
                and self.init_latches_gpu is not None
                and self.slot_prior_states is not None
                and self.slot_block_states is not None
            ):
                self.init_latches_gpu.copy_(self.init_latches_cpu, non_blocking=True)
                self.slot_latches.index_copy_(
                    0, idx_gpu, self.init_latches_gpu.index_select(0, idx_gpu)
                )
                for r_idx, rule in enumerate(self.guard.choreo_rules):
                    self.slot_prior_states[r_idx].index_fill_(0, idx_gpu, rule.prior_start_text)
                    self.slot_block_states[r_idx].index_fill_(0, idx_gpu, rule.block_start_text)
            if (
                self.slot_cond_active is not None
                and self.slot_cond_enter_states is not None
                and self.slot_cond_exit_states is not None
                and self.slot_cond_block_states is not None
            ):
                self.slot_cond_active.index_fill_(0, idx_gpu, 0)
                for c_idx, crule in enumerate(self.guard.conditional_rules):
                    self.slot_cond_enter_states[c_idx].index_fill_(
                        0, idx_gpu, crule.enter_start_text
                    )
                    self.slot_cond_exit_states[c_idx].index_fill_(
                        0, idx_gpu, crule.exit_start_text
                    )
                    self.slot_cond_block_states[c_idx].index_fill_(
                        0, idx_gpu, crule.block_start_text
                    )
            if (
                self.entropy_head is not None
                and self.entropy_count is not None
                and self.entropy_total_seen is not None
            ):
                self.entropy_head.index_fill_(0, idx_gpu, 0)
                self.entropy_count.index_fill_(0, idx_gpu, 0)
                self.entropy_total_seen.index_fill_(0, idx_gpu, 0)
        self.dirty_np.fill(False)

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        if not self._active or self.guard is None or int(logits.shape[0]) == 0:
            return logits
        if not bool(self.enabled_np[ctx.idx_mapping_np].any()):
            return logits
        if bool(self.dirty_np.any()):
            self.apply_staged_writes()

        from bytelatch.runtime import triton_kernels

        # 1. Advance v0.3 require_prior rules BEFORE slot_cursor is updated by advance_committed.
        if (
            self.guard.choreo_rules
            and self.slot_latches is not None
            and self.slot_prior_states is not None
            and self.slot_block_states is not None
        ):
            for r_idx in range(len(self.guard.choreo_rules)):
                triton_kernels.advance_choreo_rule(
                    self.guard,
                    r_idx,
                    self.slot_prior_states[r_idx],
                    self.slot_block_states[r_idx],
                    self.slot_latches,
                    self.slot_cursor,
                    self.enabled_gpu,
                    ctx.idx_mapping,
                    self.req_states.all_token_ids.gpu,
                    self.req_states.prompt_len.gpu,
                    self.req_states.total_len.gpu,
                    unlock_count=self.choreo_unlock_count,
                )

        # 1b. Advance v0.6 conditional context rules BEFORE slot_cursor is updated.
        if (
            self.guard.conditional_rules
            and self.slot_cond_active is not None
            and self.slot_cond_enter_states is not None
            and self.slot_cond_exit_states is not None
            and self.slot_cond_block_states is not None
        ):
            for c_idx in range(len(self.guard.conditional_rules)):
                triton_kernels.advance_conditional_rule(
                    self.guard,
                    c_idx,
                    self.slot_cond_enter_states[c_idx],
                    self.slot_cond_exit_states[c_idx],
                    self.slot_cond_block_states[c_idx],
                    self.slot_cond_active,
                    self.slot_cursor,
                    self.enabled_gpu,
                    ctx.idx_mapping,
                    self.req_states.all_token_ids.gpu,
                    self.req_states.prompt_len.gpu,
                    self.req_states.total_len.gpu,
                )

        # 2. Advance v0.1 base DFA & apply base ban bitmask (skipped in log_only mode).
        triton_kernels.advance_committed(
            self.guard,
            self.slot_state,
            self.slot_cursor,
            self.enabled_gpu,
            ctx.idx_mapping,
            self.req_states.all_token_ids.gpu,
            self.req_states.prompt_len.gpu,
            self.req_states.total_len.gpu,
        )
        if self.guard.log_only:
            return logits
        row_states = triton_kernels.compute_row_states(
            self.guard,
            self.slot_state,
            self.enabled_gpu,
            ctx.expanded_idx_mapping,
            ctx.expanded_local_pos,
            ctx.input_ids,
            out=self._row_states_buf,
        )
        if self._row_states_buf is None or self._row_states_buf.shape[0] < row_states.shape[0]:
            self._row_states_buf = row_states
        if self.guard.block_action == 1:  # force_eos
            triton_kernels.apply_force_eos_if_top1_banned(
                logits,
                row_states,
                self.guard.ban_bits,
                self.guard.vocab_size,
                self.guard.num_states,
                self.guard.eos_token_id,
                gate_mode=0,
            )
        if self.guard.block_action != 2:  # not log_only
            triton_kernels.apply_ban_mask(
                logits, row_states, self.guard, ban_count=self.ban_intervention_count
            )
            if self.guard.soft_penalty > 0.0:
                triton_kernels.apply_soft_penalty(
                    logits,
                    row_states,
                    self.guard.soft_penalty,
                    self.guard.prefix_pen_offsets,
                    self.guard.prefix_pen_tids,
                    self.guard.prefix_pen_ratios,
                    self.guard.vocab_size,
                    self.guard.num_states,
                )

        # 3. Apply v0.3 conditional require_prior masks for all currently-locked rules.
        if (
            self.guard.choreo_rules
            and self.slot_latches is not None
            and self.slot_block_states is not None
        ):
            row_latches = self.slot_latches.index_select(0, ctx.expanded_idx_mapping)
            for r_idx, rule in enumerate(self.guard.choreo_rules):
                if rule.action == 2:  # log_only
                    continue
                row_b_states = self.slot_block_states[r_idx].index_select(
                    0, ctx.expanded_idx_mapping
                )
                if rule.action == 1:  # force_eos
                    triton_kernels.apply_force_eos_if_top1_banned(
                        logits,
                        row_b_states,
                        rule.block_ban_bits,
                        self.guard.vocab_size,
                        rule.block_num_states,
                        self.guard.eos_token_id,
                        gate_mask=row_latches,
                        rule_idx=r_idx,
                        gate_mode=1,
                    )
                triton_kernels.apply_choreo_rule_mask(
                    logits,
                    row_b_states,
                    row_latches,
                    r_idx,
                    rule.block_ban_bits,
                    self.guard.vocab_size,
                    rule.block_num_states,
                )
                if self.guard.soft_penalty > 0.0:
                    triton_kernels.apply_soft_penalty(
                        logits,
                        row_b_states,
                        self.guard.soft_penalty,
                        rule.block_prefix_pen_offsets,
                        rule.block_prefix_pen_tids,
                        rule.block_prefix_pen_ratios,
                        self.guard.vocab_size,
                        rule.block_num_states,
                        row_latches=row_latches,
                        rule_idx=r_idx,
                    )

        # 4. Apply v0.6 context-gated conditional masks for active rules.
        if (
            self.guard.conditional_rules
            and self.slot_cond_active is not None
            and self.slot_cond_block_states is not None
        ):
            row_active = self.slot_cond_active.index_select(0, ctx.expanded_idx_mapping)
            for c_idx, crule in enumerate(self.guard.conditional_rules):
                if crule.action == 2:  # log_only
                    continue
                row_cb_states = self.slot_cond_block_states[c_idx].index_select(
                    0, ctx.expanded_idx_mapping
                )
                if crule.action == 1:  # force_eos
                    triton_kernels.apply_force_eos_if_top1_banned(
                        logits,
                        row_cb_states,
                        crule.block_ban_bits,
                        self.guard.vocab_size,
                        crule.block_num_states,
                        self.guard.eos_token_id,
                        gate_mask=row_active,
                        rule_idx=c_idx,
                        gate_mode=2,
                    )
                triton_kernels.apply_conditional_rule_mask(
                    logits,
                    row_cb_states,
                    row_active,
                    c_idx,
                    crule.block_ban_bits,
                    self.guard.vocab_size,
                    crule.block_num_states,
                )

        # 5. Evaluate v0.2 rolling Shannon entropy circuit breaker on GPU.
        if (
            self.guard.entropy_enabled
            and self.entropy_ring is not None
            and self.entropy_head is not None
            and self.entropy_count is not None
            and self.entropy_total_seen is not None
            and self.last_entropy is not None
            and self.entropy_trip_count is not None
        ):
            triton_kernels.apply_entropy_circuit_breaker(
                logits,
                ctx.expanded_idx_mapping,
                ctx.expanded_local_pos,
                self.enabled_gpu,
                self.entropy_ring,
                self.entropy_head,
                self.entropy_count,
                self.entropy_total_seen,
                self.last_entropy,
                self.entropy_trip_count,
                self.guard,
            )

        return logits
