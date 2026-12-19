"""Latency benchmark for ByteLatch v0.1 (100% Rust core on real Qwen2.5 GGUF)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bytelatch._rust import RustGuard

DEFAULT_GGUF = (
    REPO_ROOT.parent / "hallucination-engine" / "models" / "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
)


def main() -> int:
    p = argparse.ArgumentParser(description="ByteLatch v0.1 Rust Core Latency Benchmark")
    p.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    p.add_argument("--phrases", type=int, default=100)
    p.add_argument("--iters", type=int, default=1000)
    args = p.parse_args()

    words = ["DROP TABLE", "rm -rf", "password"] + [
        f"banned_phrase_{i:04d} secret" for i in range(max(0, args.phrases - 3))
    ]
    yaml_lines = ['version: "0.1"', "block:", "  words:"]
    yaml_lines.extend(f'    - "{w}"' for w in words)
    yaml_text = "\n".join(yaml_lines) + "\n"

    t0 = time.perf_counter()
    guard = RustGuard.from_yaml_and_gguf(yaml_text, args.gguf)
    compile_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"[Rust compile] {len(words)} phrases x {guard.vocab_size} vocab ({args.gguf.name}) -> "
        f"{guard.num_states} DFA states, {(guard.num_states * guard.num_words * 4) / 1048576:.2f} MiB, "
        f"{compile_ms:.1f} ms"
    )

    logits = np.ones((guard.vocab_size,), dtype=np.float32)
    for _ in range(50):
        logits.fill(1.0)
        guard.apply_dense_1d(guard.start_text, logits)
    times_us = np.empty(args.iters, dtype=np.float64)
    for i in range(args.iters):
        logits.fill(1.0)
        t0 = time.perf_counter()
        guard.apply_dense_1d(guard.start_text, logits)
        times_us[i] = (time.perf_counter() - t0) * 1e6
    print(
        f"  [Rust CPU batch=1 ] p50={np.median(times_us):6.2f} us | "
        f"p95={np.percentile(times_us, 95):6.2f} us | p99={np.percentile(times_us, 99):6.2f} us"
    )

    logits16 = np.ones((16, guard.vocab_size), dtype=np.float32)
    states16 = np.full((16,), guard.start_text, dtype=np.int32)
    for _ in range(20):
        logits16.fill(1.0)
        guard.apply_dense_batch(states16, logits16)
    b_times_us = np.empty(min(args.iters, 300), dtype=np.float64)
    for i in range(b_times_us.size):
        logits16.fill(1.0)
        t0 = time.perf_counter()
        guard.apply_dense_batch(states16, logits16)
        b_times_us[i] = (time.perf_counter() - t0) * 1e6
    print(
        f"  [Rust CPU batch=16] p50={np.median(b_times_us):6.2f} us | "
        f"p95={np.percentile(b_times_us, 95):6.2f} us | p99={np.percentile(b_times_us, 99):6.2f} us"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
