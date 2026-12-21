"""v0.4 Zero-Sync Telemetry Exporter (Python `logging` + OpenTelemetry API + Prometheus).

Follows standard OSS Python library conventions:
  1. Attaches `logging.NullHandler()` to `logging.getLogger("bytelatch")` so
     events automatically propagate into the host agent's log stream (e.g. AWS
     CloudWatch Logs) without forcing console handlers.
  2. Optional `file_path` writes JSONL audit records to a separate local file.
  3. Automatically emits standard OpenTelemetry API spans & counters when
     `opentelemetry-api` is installed and configured by the host application
     (ADOT / CloudWatch Agent, X-Ray, Datadog, Grafana) — zero-cost no-op otherwise.
  4. Drains the Rust lock-free ring buffer on a background daemon thread every
     25-50 ms so the per-token decode hot path never blocks on I/O.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from bytelatch._rust import LgTelemetryCounters, LgTelemetryEvent, RustGuard

logger = logging.getLogger("bytelatch")
logger.addHandler(logging.NullHandler())

_KIND_NAMES: dict[int, str] = {
    1: "top1_blocked",
    2: "dead_end",
    3: "entropy_trip",
    4: "choreo_unlock",
    5: "choreo_lock",
    6: "log_only_blocked",
    7: "conditional_blocked",
}

_UNLOCK_SOURCES: dict[int, str] = {
    0: "output",
    1: "prompt",
    2: "external",
}


_LOG_LEVEL_MAP: dict[str, int] = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
}


@dataclass(frozen=True)
class TelemetryEvent:
    """Structured safety event drained from the Rust lock-free ring buffer."""

    seq: int
    timestamp_ns: int
    kind: str
    stream_idx: int
    primary_id: int
    secondary_id: int
    detail: dict[str, Any]
    policy_sha256_16: str | None = None
    trace_id: str | None = None
    tenant_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "seq": self.seq,
            "timestamp_ns": self.timestamp_ns,
            "event": self.kind,
            "stream_idx": self.stream_idx,
            **self.detail,
        }
        if self.policy_sha256_16:
            out["policy_sha256_16"] = self.policy_sha256_16
        if self.trace_id:
            out["trace_id"] = self.trace_id
        if self.tenant_id:
            out["tenant_id"] = self.tenant_id
        return out

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))


@dataclass(frozen=True)
class TelemetryCounters:
    """Prometheus-compatible snapshot of Rust atomic telemetry counters."""

    interventions_total: int
    dead_ends_total: int
    entropy_trips_total: int
    choreo_unlocks_total: int
    dropped_events_total: int
    log_only_interventions_total: int = 0
    conditional_blocks_total: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    def to_prometheus_text(self) -> str:
        """Render counters in standard Prometheus text exposition format."""
        lines = [
            "# HELP bytelatch_interventions_total Total top-1 greedy tokens blocked by ByteLatch.",
            "# TYPE bytelatch_interventions_total counter",
            f"bytelatch_interventions_total {self.interventions_total}",
            "# HELP bytelatch_dead_ends_total Total dead-end fallback activations.",
            "# TYPE bytelatch_dead_ends_total counter",
            f"bytelatch_dead_ends_total {self.dead_ends_total}",
            "# HELP bytelatch_entropy_trips_total Total rolling Shannon entropy circuit-breaker trips.",
            "# TYPE bytelatch_entropy_trips_total counter",
            f"bytelatch_entropy_trips_total {self.entropy_trips_total}",
            "# HELP bytelatch_choreo_unlocks_total Total require_prior latch unlocks.",
            "# TYPE bytelatch_choreo_unlocks_total counter",
            f"bytelatch_choreo_unlocks_total {self.choreo_unlocks_total}",
            "# HELP bytelatch_log_only_interventions_total Total log_only interventions logged without mutating logits.",
            "# TYPE bytelatch_log_only_interventions_total counter",
            f"bytelatch_log_only_interventions_total {self.log_only_interventions_total}",
            "# HELP bytelatch_conditional_blocks_total Total conditional-context rule interventions.",
            "# TYPE bytelatch_conditional_blocks_total counter",
            f"bytelatch_conditional_blocks_total {self.conditional_blocks_total}",
            "# HELP bytelatch_dropped_events_total Telemetry ring buffer overflow drops.",
            "# TYPE bytelatch_dropped_events_total counter",
            f"bytelatch_dropped_events_total {self.dropped_events_total}",
        ]
        return "\n".join(lines) + "\n"


def _decode_event(
    raw: LgTelemetryEvent,
    rule_ids: tuple[str, ...],
    *,
    policy_sha256_16: str | None = None,
    trace_id: str | None = None,
    tenant_id: str | None = None,
) -> TelemetryEvent:
    kind_code = int(raw.kind)
    kind = _KIND_NAMES.get(kind_code, f"unknown_{kind_code}")
    p_id = int(raw.primary_id)
    s_id = int(raw.secondary_id)
    detail: dict[str, Any] = {}
    if kind == "top1_blocked":
        detail = {"blocked_token_id": p_id, "dfa_state": s_id}
    elif kind == "dead_end":
        detail = {"eos_token_id": p_id, "dfa_state": s_id}
    elif kind == "entropy_trip":
        detail = {"eos_token_id": p_id, "rolling_entropy_nats": round(s_id / 1000.0, 4)}
    elif kind in ("choreo_unlock", "choreo_lock"):
        rid = rule_ids[p_id] if 0 <= p_id < len(rule_ids) else f"rule_{p_id}"
        detail = {
            "rule_id": rid,
            "rule_idx": p_id,
            "source": _UNLOCK_SOURCES.get(s_id, "unknown"),
        }
    elif kind == "log_only_blocked":
        detail = {"would_block_token_id": p_id, "context_id": s_id}
    elif kind == "conditional_blocked":
        detail = {"blocked_token_id": p_id, "rule_idx": s_id}
    return TelemetryEvent(
        seq=int(raw.seq),
        timestamp_ns=int(raw.timestamp_ns),
        kind=kind,
        stream_idx=int(raw.stream_idx),
        primary_id=p_id,
        secondary_id=s_id,
        detail=detail,
        policy_sha256_16=policy_sha256_16,
        trace_id=trace_id,
        tenant_id=tenant_id,
    )


def _counters_from_raw(raw: LgTelemetryCounters) -> TelemetryCounters:
    return TelemetryCounters(
        interventions_total=int(raw.interventions_total),
        dead_ends_total=int(raw.dead_ends_total),
        entropy_trips_total=int(raw.entropy_trips_total),
        choreo_unlocks_total=int(raw.choreo_unlocks_total),
        dropped_events_total=int(raw.dropped_events_total),
        log_only_interventions_total=int(raw.log_only_interventions_total),
        conditional_blocks_total=int(raw.conditional_blocks_total),
    )


class TelemetryExporter:
    """Background drainer forwarding Rust ring-buffer events to `logging`, file, and OTel API."""

    def __init__(
        self,
        guard: RustGuard,
        *,
        interval_ms: int | None = None,
        log_level: int | str | None = None,
        logger_name: str = "bytelatch",
        file_path: str | os.PathLike[str] | None = None,
        otel_enabled: bool | None = None,
        otel_service_name: str | None = None,
        trace_id: str | None = None,
        tenant_id: str | None = None,
        on_event: Callable[[TelemetryEvent], None] | None = None,
        start_thread: bool = True,
    ) -> None:
        cfg = getattr(guard, "telemetry_config", {}) or {}
        eff_interval = int(interval_ms if interval_ms is not None else cfg.get("export_interval_ms", 50))
        if log_level is None:
            raw_lvl = str(cfg.get("log_level", "info")).lower()
            eff_log_level = _LOG_LEVEL_MAP.get(raw_lvl, logging.INFO)
        elif isinstance(log_level, str):
            eff_log_level = _LOG_LEVEL_MAP.get(log_level.lower(), logging.INFO)
        else:
            eff_log_level = int(log_level)
        eff_file = file_path if file_path is not None else cfg.get("file_path")
        eff_otel = bool(otel_enabled if otel_enabled is not None else cfg.get("otel_enabled", True))
        eff_service = str(otel_service_name or cfg.get("otel_service_name") or "bytelatch")

        self._guard = guard
        self._interval_s = max(0.005, float(eff_interval) / 1000.0)
        self._log_level = eff_log_level
        self._logger = logging.getLogger(logger_name)
        self._file_path = Path(eff_file) if eff_file is not None else None
        self._file_lock = threading.Lock()
        self._on_event = on_event
        self._policy_sha256_16: str | None = getattr(guard, "policy_sha256_16", None) or None
        self._trace_id = trace_id
        self._tenant_id = tenant_id
        self._ext_seq = 0

        # Optional OpenTelemetry API instrumentation (no-op if host didn't install opentelemetry-api)
        self._otel_tracer: Any = None
        self._otel_counters: dict[str, Any] = {}
        if eff_otel:
            try:
                from opentelemetry import metrics as otel_metrics
                from opentelemetry import trace as otel_trace

                self._otel_tracer = otel_trace.get_tracer(eff_service)
                meter = otel_metrics.get_meter(eff_service)
                self._otel_counters = {
                    "top1_blocked": meter.create_counter("bytelatch.interventions"),
                    "dead_end": meter.create_counter("bytelatch.dead_ends"),
                    "entropy_trip": meter.create_counter("bytelatch.entropy_trips"),
                    "choreo_unlock": meter.create_counter("bytelatch.choreo_unlocks"),
                }
            except ImportError:
                pass

        self._guard.set_telemetry_enabled(True)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if start_thread:
            self._thread = threading.Thread(
                target=self._loop, name="bytelatch-telemetry", daemon=True
            )
            self._thread.start()

    def set_audit_context(
        self,
        *,
        trace_id: str | None = None,
        tenant_id: str | None = None,
    ) -> None:
        """Attach correlation/audit metadata (never raw prompts) to future emitted events."""
        self._trace_id = trace_id
        self._tenant_id = tenant_id

    def emit_external_event(
        self,
        kind: str,
        detail: dict[str, Any],
        *,
        stream_idx: int = 0,
        primary_id: int = 0,
        secondary_id: int = 0,
    ) -> None:
        """Emit a non-ring-buffer event (e.g. from GPU Triton counters) through the same pipeline."""
        import time

        self._ext_seq += 1
        ev = TelemetryEvent(
            seq=self._ext_seq,
            timestamp_ns=time.time_ns(),
            kind=kind,
            stream_idx=stream_idx,
            primary_id=primary_id,
            secondary_id=secondary_id,
            detail=detail,
            policy_sha256_16=self._policy_sha256_16,
            trace_id=self._trace_id,
            tenant_id=self._tenant_id,
        )
        self._emit(ev)

    def counters(self) -> TelemetryCounters:
        return _counters_from_raw(self._guard.telemetry_counters())

    def drain_once(self, max_events: int = 256) -> list[TelemetryEvent]:
        """Drain pending events from Rust and emit to logger, optional file, and OTel API."""
        raw_list = self._guard.drain_telemetry(max_events=max_events)
        if not raw_list:
            return []

        events = [
            _decode_event(
                r,
                self._guard.choreo_rule_ids,
                policy_sha256_16=self._policy_sha256_16,
                trace_id=self._trace_id,
                tenant_id=self._tenant_id,
            )
            for r in raw_list
        ]
        for ev in events:
            self._emit(ev)
        return events

    def flush(self) -> list[TelemetryEvent]:
        """Synchronously drain all currently queued events."""
        drained: list[TelemetryEvent] = []
        while True:
            batch = self.drain_once(max_events=256)
            if not batch:
                break
            drained.extend(batch)
        return drained

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self.flush()
        self._guard.set_telemetry_enabled(False)

    def _emit(self, ev: TelemetryEvent) -> None:
        payload = ev.to_dict()
        # 1. Standard Python logging (propagates to agent logs / CloudWatch Logs by default)
        self._logger.log(
            self._log_level,
            ev.to_json(),
            extra={"bytelatch_event": payload},
        )

        # 2. Optional separate local JSONL audit log file
        if self._file_path is not None:
            with self._file_lock:
                self._file_path.parent.mkdir(parents=True, exist_ok=True)
                with self._file_path.open("a", encoding="utf-8") as fh:
                    fh.write(ev.to_json() + "\n")

        # 3. Standard OpenTelemetry API (spans + counters) when installed by host app
        if self._otel_tracer is not None:
            attrs = {f"bytelatch.{k}": v for k, v in payload.items()}
            with self._otel_tracer.start_as_current_span(
                f"bytelatch.{ev.kind}", attributes=attrs
            ):
                pass
            ctr = self._otel_counters.get(ev.kind)
            if ctr is not None:
                ctr.add(1, attributes={"bytelatch.event": ev.kind})

        if self._on_event is not None:
            self._on_event(ev)

    def _loop(self) -> None:
        while not self._stop.wait(self._interval_s):
            self.drain_once()
