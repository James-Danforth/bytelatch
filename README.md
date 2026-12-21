# ByteLatch

[![PyPI version](https://img.shields.io/pypi/v/bytelatch.svg)](https://pypi.org/project/bytelatch/)
[![Python versions](https://img.shields.io/pypi/pyversions/bytelatch.svg)](https://pypi.org/project/bytelatch/)
[![CI & Security Audit](https://github.com/James-Danforth/bytelatch/actions/workflows/ci.yml/badge.svg)](https://github.com/James-Danforth/bytelatch/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Deterministic, tokenization-proof byte-level logit circuit breaker and stateful tool-gating latch engine for LLMs — powered by Rust.**

ByteLatch enforces hard safety, uncertainty, and agentic choreography rules directly on raw next-token logits **before sampling** in **~4.7 µs/step on CPU** (and zero-host-sync Triton kernels on GPU) across **vLLM**, **llama.cpp**, **SGLang**, **HuggingFace Transformers**, and direct native decode loops.

---

## Installation

```bash
pip install bytelatch
```

Prebuilt native wheels bundle the compiled Rust engine (`bytelatch_core`) with zero Rust toolchain required for **Linux (`x86_64` & `aarch64` / AWS Graviton)**, **macOS (`arm64`)**, and **Windows (`amd64`)**.

Validate, inspect packs, or scaffold a policy from the CLI right after installing:

```bash
bytelatch packs
bytelatch init --spec tools.json -o guard.yml --log-only
bytelatch calibrate agent_logs.jsonl --guard guard.yml
bytelatch check guard.yml
bytelatch explain guard.yml --text "DROP TABLE users" --json
bytelatch compile guard.yml --tokenizer meta-llama/Llama-3.2-1B-Instruct -o guard.lgb
```

---

## Why ByteLatch?

- **Tokenization-proof byte-level DFA (v0.1):** Unlike naive token-ID blocklists (`bad_words`), ByteLatch compiles `guard.yml` into a minimized UTF-8 **byte DFA** (`delta[S, 256]`) and packed `u32` ban bitmasks. Mixed casing (`DROP Table`), whitespace/newlines (`DROP\n\tTABLE`), punctuation merges (`` `rm ``, `{"password`), and non-canonical BPE splits (`Pa`+`sS`+`wO`+`rD`) are all blocked deterministically.
- **Rolling Shannon Entropy Circuit Breaker (v0.2):** Computes exact full-vocabulary Shannon entropy (`bits` or `nats`) in Rust/Triton and forces `EOS` when sustained model uncertainty crosses your threshold.
- **Stateful Action Choreography — `require_prior` (v0.3):** Up to 32 rules per policy stored in a single `u32` bit-latch register. Block sensitive tool calls (`transfer_funds`, `delete_user`, `exec_shell`) until a prerequisite is satisfied — including unspoofable **`scope: external`** rules that can *only* be unlocked programmatically by your host tool executor (100% immune to prompt injection and model hallucination). Includes an async off-hot-path `SemanticHook`.
- **Zero-Sync Telemetry (v0.4):** Lock-free Rust ring buffer drained on a background thread into standard Python `logging` (`NullHandler`), optional local JSONL audit logs, **OpenTelemetry API** spans/counters (AWS CloudWatch ADOT, X-Ray, Datadog, Grafana), and Prometheus `/metrics` counters.
- **Anti-Garbling Soft Penalties & SageMaker/Strands vLLM Parity (v0.5):** Optional `soft_penalty` gently steers models away from banned/locked prefixes *before* hitting the hard `-inf` wall (e.g., steering `transfer` → `authenticate_user` at Token 0 instead of truncating to `transfer_fund`), plus full GPU Triton v0.2/v0.3 parity and per-request HTTP `extra_args["bytelatch_unlocked_rules"]` for Strands Agents in AgentCore Runtime talking to SageMaker vLLM endpoints.
- **Conditionals, Curated Protection Packs, `log_only` Mode & Spec/Log CLI (v0.6):**
  - **Context-Gated `conditionals`:** Block patterns like `rm -rf` or `DROP TABLE` *only* inside `<tool_call>` / `run_shell` blocks while letting the model explain them safely in normal prose.
  - **Curated Protection Packs (`packs:` + `exclude:`):** 5 air-gapped, ~50-pattern packs (`secrets`, `shell_destructive`, `sql_destructive`, `ssrf_internal`, `sensitive_paths`) that expand at compile time with zero runtime overhead and per-item `exclude:` opt-outs.
  - **`log_only` Mode & Per-Rule Recovery Actions:** Roll out policies safely with global `mode: log_only` (or runtime `GuardSession(..., log_only=True)`) and per-rule `action: mask | force_eos | log_only`.
  - **Bounded Regex (`patterns:`) & Full Word Boundaries (`word_boundary: none | left | right | both`):** Compile linear-time Thompson-NFA regular expressions (e.g., `sk-[a-zA-Z0-9]{20,}`, `AKIA[0-9A-Z]{16}`) directly into the minimized byte DFA with zero backtracking, and eliminate short-word false positives (`rm` vs `rmdir`) via `word_boundary: both`.
  - **Cross-Backend Parity (CPU, GPU Triton, vLLM, SGLang, C99 `llama.cpp`):** `soft_penalty`, `require_prior`, `entropy`, `log_only`, and zero-sync telemetry (with `policy_sha256_16`, `trace_id`, and `tenant_id` audit metadata) work identically across runtimes.
  - **Onboarding CLI (`bytelatch init`, `bytelatch calibrate`, `bytelatch packs`, `bytelatch explain --tokenizer --json`, `bytelatch compile --tokenizer`):** Scaffold `guard.yml` dependent latches + conditionals directly from MCP, OpenAI, or OpenAPI tool specs, and calibrate `entropy.max_token_entropy` from agent logs (OpenAI logprobs, token entropies, or labeled Youden's J separation).
- **Rust-First & Zero-CVE Core:** Policy parsing (`yaml-rust2`), DFA minimization, streaming GGUF header parsing, parallel `rayon` bitmask compilation, `.lgb` v1 serialization, and logit masking all execute natively in `crates/bytelatch_core` (plus header-only C99 `csrc/include/bytelatch.h` for pure C/C++ `llama.cpp`).

---

## Benchmarks

Measured on real **`Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`** (**151,936 tokens**, Windows x64 CPU via `python bench/bench_apply.py` + v0.6 packs/conditionals harness):

| Metric | Measured Result |
|---|---|
| Cold Rust compile (`guard.yml` 100 phrases + GGUF → 67 DFA states × 151,936 vocab) | **205.4 ms** (`1.21 MiB` ban table) |
| CPU dense masking (`batch=1`, 151,936 vocab) | **p50 = 4.80 µs** · p95 = 11.70 µs · p99 = 12.80 µs |
| CPU dense masking (`batch=16`, 151,936 vocab) | **p50 = 40.40 µs** · p95 = 56.83 µs · p99 = 92.49 µs |
| v0.6 Packs + Conditionals (`secrets` + conditional `shell_destructive`, 100 patterns, `batch=1`) | **compile = 280.8 ms** · inactive **p50 = 6.00 µs** (p95 = 6.50 µs) · active **p50 = 7.70 µs** (p95 = 8.00 µs) |
| Adversarial tokenization leak rate (`DROP Table`, `` `rm -rf` ``, `{"password`) | **0 / 3 leaks** (vs. naive `bad_words`: 1/3 leak; unguarded: 3/3 leaks) |

---

## Quick Start

### 1. Define `guard.yml`
```yaml
version: "0.6"
mode: enforce                  # enforce | log_only
soft_penalty: 4.0              # optional anti-garbling prefix-depth penalty (0.0 = off)

block:
  packs: ["secrets"]           # built-in 50-pattern packs (inspect via `bytelatch packs`)
  words: ["password"]
  patterns: ["sk-[a-zA-Z0-9]{20,}"]  # optional bounded regex patterns (zero-backtracking DFA)
  exclude: ["AKIA"]            # opt out of specific pack entries
  case_sensitive: false
  normalize_whitespace: true
  word_boundary: both          # none | left | right | both
  action: mask                 # mask | force_eos | log_only

conditionals:
  - id: safe_shell_calls
    when_inside:
      enter: ["<tool_call>", "\"name\": \"run_shell\""]
      exit: ["</tool_call>", "}"]
    packs: ["shell_destructive"]
    exclude: ["chmod -R 777"]

entropy:
  enabled: true
  max_token_entropy: 4.0       # calibrate from logs via `bytelatch calibrate`
  unit: bits
  window_tokens: 6
  min_output_tokens: 8
  action: force_eos            # force_eos | log_only

require_prior:
  - id: auth_before_transfer
    block: "transfer_funds"
    scope: external            # unspoofable: only host code via unlock_rule() or HTTP extra_args

on_dead_end: eos
```

### 2. Run in Python (Direct Native)
```python
from bytelatch.session import GuardSession

session = GuardSession.from_policy("guard.yml", "model.gguf")  # or any HF tokenizer
session.enable_telemetry()  # flows to logging.getLogger("bytelatch") + OTel API

# Inside your decode loop:
session.apply(logits)          # masks block + locked require_prior + entropy
session.accept(chosen_token)   # advances DFA + auto-resets turn on EOS (keeps latches!)

# In your host tool executor (unspoofable `scope: external` unlock):
if authenticate_user(pin) == "ok":
    session.unlock_rule("auth_before_transfer")
```

### 3. Framework Adapters (1–2 lines)
- **vLLM (V2 / SageMaker):** `BYTELATCH_POLICY=guard.yml vllm serve <model> --logits-processors bytelatch.adapters.vllm_proc:ByteLatchProcessor` *(pass `extra_args={"bytelatch_unlocked_rules": ["auth_before_transfer"]}` from Strands / AgentCore after tool verification)*
- **`llama-cpp-python`:** `ByteLatchLlamaCppProcessor.from_policy("guard.yml", "model.gguf")`
- **HuggingFace `transformers`:** `ByteLatchHFProcessor.from_policy("guard.yml", tokenizer)`
- **SGLang:** `ByteLatchSGLangProcessor(lgb_path="guard.lgb")`
- **Pure C/C++ `llama.cpp`:** `#include "bytelatch.h"` + `#include "bytelatch_llama.h"`

---

## Development & Building From Source

```bash
# Build Rust native core + standalone CLI (target/release/bytelatch_core + bytelatch)
cargo test
cargo build --release

# Run Python unit & FFI tests
python -m pytest tests/unit -v
```

See [docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md) for full integration guides, multi-turn lifecycle semantics, and [SECURITY.md](SECURITY.md) for our threat model.

## License

MIT — see [LICENSE](LICENSE).
