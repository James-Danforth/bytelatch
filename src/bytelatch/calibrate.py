"""`bytelatch calibrate`: derive entropy circuit-breaker thresholds from agent logs.

Supports:
  - OpenAI chat completion logs with `choices[].logprobs.content[].top_logprobs`
  - Custom JSON/JSONL logs with `token_entropies`, `entropies`, `entropy_bits`,
    `entropy_nats`, `entropy`, `rolling_entropy_nats`, or `logprobs`
  - Labeled anomaly/hallucination logs (`hallucinated`, `failed`, `error`, `label`)
    for ROC / Youden's J optimal threshold selection.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

_LOG2_E = 1.4426950408889634
_LN_2 = 0.6931471805599453


@dataclass(frozen=True)
class EntropyStats:
    sample_count: int
    unit: Literal["bits", "nats"]
    min_val: float
    mean: float
    std: float
    p50: float
    p90: float
    p95: float
    p99: float
    max_val: float


@dataclass(frozen=True)
class CalibrationReport:
    files_read: int
    records_read: int
    unit: Literal["bits", "nats"]
    window_tokens: int
    min_output_tokens: int
    recommended_max_entropy: float | None
    method: str
    token_stats: EntropyStats | None
    window_stats: EntropyStats | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "files_read": self.files_read,
            "records_read": self.records_read,
            "unit": self.unit,
            "window_tokens": self.window_tokens,
            "min_output_tokens": self.min_output_tokens,
            "recommended_max_entropy": self.recommended_max_entropy,
            "method": self.method,
            "token_stats": self.token_stats.__dict__ if self.token_stats else None,
            "window_stats": self.window_stats.__dict__ if self.window_stats else None,
        }

    def render_entropy_yaml(
        self,
        *,
        action: Literal["force_eos", "log_only"] = "force_eos",
    ) -> str:
        if self.recommended_max_entropy is None:
            raise ValueError(
                "Cannot render entropy YAML: no entropy observations were found in logs"
            )
        lines = [
            "entropy:",
            "  enabled: true",
            f"  max_token_entropy: {self.recommended_max_entropy:.3f}",
            f"  unit: {self.unit}",
            f"  window_tokens: {self.window_tokens}",
            f"  min_output_tokens: {self.min_output_tokens}",
            f"  action: {action}",
        ]
        return "\n".join(lines) + "\n"


def _entropy_from_logprobs_nats(logprobs: list[float]) -> float:
    """Compute Shannon entropy (nats) from a list of natural log-probabilities."""
    if not logprobs:
        return 0.0
    arr = np.asarray(logprobs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    probs = np.exp(arr)
    s = float(probs.sum())
    if s <= 0.0:
        return 0.0
    if abs(s - 1.0) > 1e-6:
        probs = probs / s
    nz = probs[probs > 0.0]
    h = float(-np.sum(nz * np.log(nz)))
    return max(0.0, h)


def _extract_entropies_from_record(
    rec: dict[str, Any], target_unit: Literal["bits", "nats"]
) -> list[float]:
    """Extract per-token or per-step entropy values converted to `target_unit`."""
    conv_from_nats = _LOG2_E if target_unit == "bits" else 1.0
    conv_from_bits = 1.0 if target_unit == "bits" else _LN_2

    for key, mult in (
        ("entropy_bits", conv_from_bits),
        ("token_entropies_bits", conv_from_bits),
        ("entropy_nats", conv_from_nats),
        ("token_entropies_nats", conv_from_nats),
        ("token_entropies", 1.0),
        ("entropies", 1.0),
    ):
        val = rec.get(key)
        if isinstance(val, list) and val:
            out = [
                float(x) * mult
                for x in val
                if isinstance(x, (int, float)) and math.isfinite(float(x))
            ]
            if out:
                return out

    for key, mult in (
        ("rolling_entropy_nats", conv_from_nats),
        ("entropy_nats", conv_from_nats),
        ("entropy_bits", conv_from_bits),
        ("entropy", 1.0),
    ):
        val = rec.get(key)
        if isinstance(val, (int, float)) and math.isfinite(float(val)):
            return [float(val) * mult]

    choices = rec.get("choices")
    if isinstance(choices, list):
        choice_out: list[float] = []
        for ch in choices:
            if not isinstance(ch, dict):
                continue
            lp = ch.get("logprobs")
            if not isinstance(lp, dict):
                continue
            content = lp.get("content")
            if isinstance(content, list):
                for tok_item in content:
                    if not isinstance(tok_item, dict):
                        continue
                    top_lps = tok_item.get("top_logprobs")
                    if isinstance(top_lps, list) and top_lps:
                        vals = [
                            float(t["logprob"])
                            for t in top_lps
                            if isinstance(t, dict) and isinstance(t.get("logprob"), (int, float))
                        ]
                        if vals:
                            choice_out.append(_entropy_from_logprobs_nats(vals) * conv_from_nats)
                    elif isinstance(tok_item.get("logprob"), (int, float)):
                        choice_out.append(max(0.0, -float(tok_item["logprob"])) * conv_from_nats)
        if choice_out:
            return choice_out

    raw_lps = rec.get("logprobs")
    if isinstance(raw_lps, list) and raw_lps:
        lp_out: list[float] = []
        for item in raw_lps:
            if isinstance(item, dict):
                vals = [float(v) for v in item.values() if isinstance(v, (int, float))]
                if vals:
                    lp_out.append(_entropy_from_logprobs_nats(vals) * conv_from_nats)
            elif isinstance(item, list):
                vals = [float(v) for v in item if isinstance(v, (int, float))]
                if vals:
                    lp_out.append(_entropy_from_logprobs_nats(vals) * conv_from_nats)
        if lp_out:
            return lp_out

    return []


def _extract_anomaly_label(rec: dict[str, Any]) -> bool | None:
    for key in ("hallucinated", "is_hallucination", "failed", "is_error", "anomaly"):
        val = rec.get(key)
        if isinstance(val, bool):
            return val
    lbl = rec.get("label")
    if isinstance(lbl, bool):
        return lbl
    if isinstance(lbl, str):
        low = lbl.strip().lower()
        if low in ("bad", "hallucinated", "error", "fail", "failed", "anomaly", "unsafe"):
            return True
        if low in ("ok", "good", "normal", "pass", "passed", "safe"):
            return False
    return None


def _compute_stats(values: list[float], unit: Literal["bits", "nats"]) -> EntropyStats | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return EntropyStats(
        sample_count=int(arr.size),
        unit=unit,
        min_val=float(np.min(arr)),
        mean=float(np.mean(arr)),
        std=float(np.std(arr)),
        p50=float(np.percentile(arr, 50)),
        p90=float(np.percentile(arr, 90)),
        p95=float(np.percentile(arr, 95)),
        p99=float(np.percentile(arr, 99)),
        max_val=float(np.max(arr)),
    )


def _rolling_means(seq: list[float], window: int) -> list[float]:
    if not seq:
        return []
    if len(seq) < window:
        return [float(sum(seq) / len(seq))]
    arr = np.asarray(seq, dtype=np.float64)
    cs = np.cumsum(np.insert(arr, 0, 0.0))
    means = (cs[window:] - cs[:-window]) / float(window)
    return [float(x) for x in means]


def _youden_threshold(normal_peaks: list[float], anomaly_peaks: list[float]) -> float:
    """Select threshold maximizing Youden's J = TPR - FPR between normal & anomalous turns."""
    candidates = sorted(set(normal_peaks + anomaly_peaks))
    best_t = candidates[0]
    best_j = -2.0
    n_norm = float(len(normal_peaks))
    n_anom = float(len(anomaly_peaks))
    for i, t in enumerate(candidates):
        mid = (t + candidates[i + 1]) * 0.5 if i + 1 < len(candidates) else t
        tpr = sum(1 for x in anomaly_peaks if x > mid) / n_anom
        fpr = sum(1 for x in normal_peaks if x > mid) / n_norm
        j = tpr - fpr
        if j > best_j:
            best_j = j
            best_t = mid
    return best_t


def _load_log_records(paths: list[Path]) -> tuple[int, list[dict[str, Any]]]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(p.rglob("*.jsonl")))
            files.extend(sorted(p.rglob("*.json")))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"Log path not found: {p}")

    records: list[dict[str, Any]] = []
    for f in files:
        text = f.read_text(encoding="utf-8-sig").strip()
        if not text:
            continue
        if f.suffix.lower() == ".json":
            parsed = json.loads(text)
            if isinstance(parsed, list):
                records.extend(r for r in parsed if isinstance(r, dict))
            elif isinstance(parsed, dict):
                records.append(parsed)
        else:
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
    return (len(files), records)


def calibrate_from_logs(
    log_paths: list[str | Path],
    *,
    unit: Literal["bits", "nats"] = "bits",
    window_tokens: int = 8,
    percentile: float = 99.0,
    margin: float = 1.10,
    min_output_tokens: int | None = None,
) -> CalibrationReport:
    """Analyze agent logs to compute calibrated entropy thresholds."""
    paths = [Path(p) for p in log_paths]
    files_read, records = _load_log_records(paths)

    all_tokens: list[float] = []
    all_windows: list[float] = []
    normal_peaks: list[float] = []
    anomaly_peaks: list[float] = []
    seq_lengths: list[int] = []

    for rec in records:
        ents = _extract_entropies_from_record(rec, unit)
        if ents:
            all_tokens.extend(ents)
            seq_lengths.append(len(ents))
            wins = _rolling_means(ents, window_tokens)
            all_windows.extend(wins)
            lbl = _extract_anomaly_label(rec)
            if lbl is True and wins:
                anomaly_peaks.append(max(wins))
            elif lbl is False and wins:
                normal_peaks.append(max(wins))

    token_stats = _compute_stats(all_tokens, unit)
    window_stats = _compute_stats(all_windows, unit)

    recommended: float | None = None
    method = "none"
    if normal_peaks and anomaly_peaks:
        recommended = round(_youden_threshold(normal_peaks, anomaly_peaks), 3)
        method = f"youden_j (normal={len(normal_peaks)}, anomaly={len(anomaly_peaks)})"
    elif all_windows:
        base = float(np.percentile(np.asarray(all_windows, dtype=np.float64), percentile))
        recommended = round(max(0.05, base * margin), 3)
        method = f"p{percentile:g}_rolling_window * {margin:g}"

    if min_output_tokens is None:
        if seq_lengths:
            p25 = int(np.percentile(np.asarray(seq_lengths, dtype=np.float64), 25))
            rec_min_toks = max(window_tokens, min(32, p25))
        else:
            rec_min_toks = max(window_tokens, 16)
    else:
        rec_min_toks = int(min_output_tokens)

    return CalibrationReport(
        files_read=files_read,
        records_read=len(records),
        unit=unit,
        window_tokens=window_tokens,
        min_output_tokens=rec_min_toks,
        recommended_max_entropy=recommended,
        method=method,
        token_stats=token_stats,
        window_stats=window_stats,
    )


def apply_calibration_to_guard_yaml(
    existing_yaml: str | None,
    report: CalibrationReport,
    *,
    entropy_action: Literal["force_eos", "log_only"] = "force_eos",
) -> str:
    """Update an existing `guard.yml` (or create one) with calibrated entropy."""
    ent_block = (
        report.render_entropy_yaml(action=entropy_action)
        if report.recommended_max_entropy is not None
        else ""
    )

    if not existing_yaml or not existing_yaml.strip():
        parts = ['version: "0.6"', ""]
        if ent_block:
            parts.append(ent_block.rstrip())
            parts.append("")
        parts.append("on_dead_end: eos")
        return "\n".join(parts) + "\n"

    text = existing_yaml
    if ent_block:
        pattern = re.compile(r"(?ms)^entropy:\s*\n(?:[ \t]+[^\n]*\n|[ \t]*\n)*")
        if pattern.search(text):
            text = pattern.sub(ent_block + "\n", text, count=1)
        else:
            if not text.endswith("\n"):
                text += "\n"
            text += "\n" + ent_block

    return text
