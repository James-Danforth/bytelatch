# ByteLatch

**Deterministic, tokenization-proof byte-level logit circuit breaker and stateful tool-gating latch engine for LLMs — powered by Rust.**

ByteLatch enforces hard safety, uncertainty, and agentic choreography rules directly on raw next-token logits **before sampling** in **~6 µs/step on CPU** (and zero-host-sync Triton kernels on GPU) across **vLLM**, **llama.cpp**, **SGLang**, **HuggingFace Transformers**, and direct native decode loops.

---

## Why ByteLatch?

- **Tokenization-proof byte-level DFA (v0.1):** Unlike naive token-ID blocklists (`bad_words`), ByteLatch compiles `guard.yml` into a minimized UTF-8 **byte DFA** (`delta[S, 256]`) and packed `u32` ban bitmasks. Mixed casing (`DROP Table`), whitespace/newlines (`DROP\n\tTABLE`), punctuation merges (`` `rm ``, `{"password`), and non-canonical BPE splits (`Pa`+`sS`+`wO`+`rD`) are all blocked deterministically.
- **Rolling Shannon Entropy Circuit Breaker (v0.2):** Computes exact full-vocabulary Shannon entropy (`bits` or `nats`) in Rust/Triton and forces `EOS` when sustained model uncertainty crosses your threshold.
- **Stateful Action Choreography — `require_prior` (v0.3):** Up to 32 rules per policy stored in a single `u32` bit-latch register. Block sensitive tool calls (`transfer_funds`, `delete_user`, `exec_shell`) until a prerequisite is satisfied — including unspoofable **`scope: external`** rules that can *only* be unlocked programmatically by your host tool executor (100% immune to prompt injection and model hallucination). Includes an async off-hot-path `SemanticHook`.
- **Zero-Sync Telemetry (v0.4):** Lock-free Rust ring buffer drained on a background thread into standard Python `logging` (`NullHandler`), optional local JSONL audit logs, **OpenTelemetry API** spans/counters (CloudWatch ADOT, X-Ray, Datadog, Grafana), and Prometheus `/metrics` counters.
- **Rust-First & Framework-Abstracted:** Policy parsing, DFA minimization, GGUF header parsing, parallel `rayon` bitmask compilation (~50–100 ms @ 152k vocab), `.lgb` v1 serialization, and logit masking all execute natively in `crates/bytelatch_core` (plus header-only C99 `csrc/include/bytelatch.h` for pure C/C++ `llama.cpp`).

---

## Quick Start

### 1. Define `guard.yml`
```yaml
version: "0.4"

block:
  words: ["DROP TABLE", "rm -rf", "password"]
  case_sensitive: false
  normalize_whitespace: true
  word_boundary: left

entropy:
  enabled: true
  max_token_entropy: 4.0
  unit: bits
  window_tokens: 6
  min_output_tokens: 8

require_prior:
  - id: auth_before_transfer
    block: "transfer_funds"
    scope: external            # unspoofable: only host code via unlock_rule() can unlock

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
- **vLLM (V2):** `BYTELATCH_POLICY=guard.yml vllm serve <model> --logits-processors bytelatch.adapters.vllm_proc:ByteLatchProcessor`
- **`llama-cpp-python`:** `ByteLatchLlamaCppProcessor.from_policy("guard.yml", "model.gguf")`
- **HuggingFace `transformers`:** `ByteLatchHFProcessor.from_policy("guard.yml", tokenizer)`
- **SGLang:** `ByteLatchSGLangProcessor(lgb_path="guard.lgb")`
- **Pure C/C++ `llama.cpp`:** `#include "bytelatch.h"` + `#include "bytelatch_llama.h"`

---

## Build & Test

```bash
# Build Rust native core + standalone CLI (target/release/bytelatch_core + bytelatch)
cargo test
cargo build --release

# Run Python unit & FFI tests
python -m pytest tests/unit -v
```

See [docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md) for the full integration guide, multi-turn lifecycle semantics, and examples (`examples/fake_bank_agent.py`, `examples/run_guard.py`).

## License

MIT — see [LICENSE](LICENSE).
