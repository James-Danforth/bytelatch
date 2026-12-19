# ByteLatch Developer Guide (v0.4)

ByteLatch is a Rust-native, framework-abstracted byte-level logit circuit breaker and stateful tool-gating latch engine that enforces deterministic safety rules directly on raw next-token logits before sampling.

---

## 1. Architecture Overview

| Layer | Location | Responsibility |
|---|---|---|
| **Rust Native Core** | `crates/bytelatch_core/` | `guard.yml` parser/validator (`policy.rs`), byte-DFA + Hopcroft minimizer (`dfa.rs`), streaming GGUF v2/v3 vocab reader (`gguf.rs`), parallel `rayon` bitmask compiler (`compiler.rs`), `.lgb` v1 binary format (`lgb.rs`), Shannon entropy breaker (`entropy.rs`), 32-rule `require_prior` bit-latch engine (`choreography.rs`), lock-free telemetry ring buffer (`telemetry.rs`), in-place `f32` masking (`engine.rs`), C ABI (`ffi.rs`), and standalone CLI (`main.rs`). |
| **C99 Headers** | `csrc/include/bytelatch.h`, `bytelatch_llama.h` | Zero-dependency header-only `.lgb` reader & `llama_sampler_i` hook for pure C/C++ `llama.cpp`. |
| **Python Package** | `src/bytelatch/` | Thin `ctypes` wrapper (`_rust.py`), multi-stream `GuardSession` (`session.py`), HF/vLLM/Tiktoken CSR extractor (`vocab.py`), async `SemanticHook` (`semantic.py`), background `TelemetryExporter` (`telemetry.py`), zero-sync GPU Triton kernels (`runtime/triton_kernels.py`), and framework adapters (`adapters/`). |

**Design invariants:**
- `import bytelatch` is strictly stdlib-only (never imports `torch`, `triton`, `transformers`, or initializes CUDA) and attaches `logging.NullHandler()` to `logging.getLogger("bytelatch")`.
- GPU Triton kernels perform zero host-device synchronizations.
- `eos_token_id` is never masked so dead-end fallbacks stay O(1).

---

## 2. Policy Schema (`guard.yml`)

A single `guard.yml` configures all four layers (any combination of `block`, `entropy`, and `require_prior` is valid):

```yaml
version: "0.4"

# v0.1 — Hard byte-level blocklist (catches all casing, whitespace, and BPE splits)
block:
  words:
    - "DROP TABLE"
    - "rm -rf"
    - "password"
  case_sensitive: false
  normalize_whitespace: true
  word_boundary: left          # none | left

# v0.2 — Rolling Shannon Entropy Circuit Breaker (forces EOS on sustained uncertainty)
entropy:
  enabled: true
  max_token_entropy: 4.0       # threshold in `unit` (set high or enabled: false to disable)
  unit: bits                   # bits | nats
  window_tokens: 6             # rolling mean window (1..64)
  min_output_tokens: 8         # grace period before breaker arms
  action: force_eos

# v0.3 — Stateful Action Choreography (up to 32 rules in a u32 latch bitmask)
require_prior:
  - id: verify_before_delete
    prior: "VERIFY_2FA_OK"     # string or list of strings
    block: ["DELETE FROM", "delete_user"]
    scope: output              # prerequisite must appear in model output

  - id: auth_before_transfer
    block: "transfer_funds"    # `prior` is optional for scope: external
    scope: external            # unspoofable: only host code via unlock_rule() can unlock

# v0.4 — Zero-sync telemetry settings
telemetry:
  log_level: info              # debug | info | warning
  export_interval_ms: 50       # background ring-buffer drain interval (5..60000)
  # file_path: "guard_audit.jsonl"  # optional separate local JSONL audit file
  otel:
    enabled: true
    service_name: "bytelatch"

on_dead_end: eos               # eos | unmask
```

### Choosing `require_prior` Scope

| Scope | What can unlock the latch? | Prompt-injection safe? | Best for |
|---|---|---|---|
| `output` | Model emits `prior` in its own generated output | No (model can self-print `prior`) | Enforcing disclaimers / steps before an action |
| `prompt_and_output` | `prior` appears in prompt history or model output | No (user prompt is scanned) | Trusted internal prompts / chat templates |
| `external` | **Only** host code calling `session.unlock_rule(rule_id)` | **Yes (100% unspoofable)** | Gating destructive tool calls on real verified tool outputs |

---

## 3. Integration Patterns

### Direct Native Decode Loop (NumPy / PyTorch CPU or GPU)

```python
from bytelatch.session import GuardSession
from bytelatch.semantic import SemanticHook

# 1. Compile guard.yml against your model's GGUF or HF tokenizer (~50-100 ms in Rust)
session = GuardSession.from_policy("guard.yml", "model.gguf")
session.enable_telemetry()  # background drainer -> logging.getLogger("bytelatch") + OTel API
session.semantic_hook = SemanticHook(["wipe all customer records"], threshold=0.55)

# 2. Inside your token decode loop
out_ids: list[int] = []
for step in range(max_tokens):
    session.sync_output_ids(out_ids)      # advances DFA + auto-resets on new turn
    logits = model_next_logits()          # float32 [vocab_size]
    session.apply(logits)                 # masks block + locked require_prior + entropy + semantic EOS
    token_id = sample(logits)
    out_ids.append(token_id)
    session.feed_semantic_text(decode(token_id))  # non-blocking background thread
    if token_id == eos_id:
        session.accept(eos_id)
        break

# 3. In your host tool executor (unspoofable `scope: external` unlock)
if authenticate_user(pin) == "ok":
    session.unlock_rule("auth_before_transfer")

# 4. Clean shutdown (flushes remaining telemetry events)
session.close()
```

### Framework Adapters (1–2 lines)

- **vLLM (V2):**
  ```bash
  BYTELATCH_POLICY=guard.yml vllm serve Qwen/Qwen2.5-7B-Instruct \
    --logits-processors bytelatch.adapters.vllm_proc:ByteLatchProcessor
  ```
- **`llama-cpp-python`:**
  ```python
  from bytelatch.adapters.llamacpp import ByteLatchLlamaCppProcessor
  llm("...", logits_processor=[ByteLatchLlamaCppProcessor.from_policy("guard.yml", "model.gguf")])
  ```
- **HuggingFace `transformers`:**
  ```python
  from bytelatch.adapters.hf_proc import ByteLatchHFProcessor
  model.generate(..., logits_processor=[ByteLatchHFProcessor.from_policy("guard.yml", tokenizer)])
  ```
- **SGLang:**
  ```python
  from bytelatch.adapters.sglang_proc import ByteLatchSGLangProcessor
  proc = ByteLatchSGLangProcessor(lgb_path="guard.lgb")
  ```
- **Strands Agents:** Point `OpenAIModel(client_args={"base_url": "http://localhost:8000/v1"})` at a vLLM server running `ByteLatchProcessor`, or wire a `HookProvider` listening to `AfterToolCallEvent` to call `session.unlock_rule(...)` for in-process local models.
- **Pure C / C++ `llama.cpp`:** Include `csrc/include/bytelatch.h` + `csrc/include/bytelatch_llama.h` and load a precompiled `.lgb` binary built by the Rust CLI (`bytelatch compile guard.yml --gguf model.gguf -o guard.lgb`).

---

## 4. Multi-Turn Lifecycle & Token Cutoff Edge Case

`GuardSession` separates **per-turn state** (base DFA cursor, rolling entropy window, locked rule DFA cursors) from **conversation-level latches** (`require_prior` unlock bitmask):

- **Normal turn end (`EOS` emitted):** `session.accept(eos_token_id)` automatically resets per-turn DFA and entropy state while **preserving unlocked `require_prior` latches** for the next turn.
- **Token cutoff (`max_tokens` hit *without* emitting `EOS`):**
  - If your loop uses **`session.sync_output_ids(out_ids)`** (which all framework adapters do automatically), Turn 2's `out_ids` starts back at length `0` (`< cursor`). `GuardSession` detects the shorter list and automatically resets per-turn state while preserving latches.
  - If your loop calls **`session.accept_prompt(prompt_ids)`** at the start of each turn, it also automatically resets per-turn state (preserving latches) before scanning the new prompt.
  - **Caveat for raw single-token loops:** If you *only* call `session.accept(token_id)` one token at a time and Turn 1 stops at `max_tokens` without emitting `EOS`, `GuardSession` only sees a flat stream of token IDs and cannot detect the turn boundary. Use `session.sync_output_ids(out_ids)` in your loop (recommended — same 1 line) or call `session.reset(keep_latches=True)` between turns.
- **New user / separate conversation:** Always call **`session.reset()`** (default `keep_latches=False`) or create a fresh `GuardSession` when switching users so one user's unlocked latches never leak to another user.

---

## 5. Zero-Sync Telemetry (v0.4)

ByteLatch follows standard OSS Python library logging and OpenTelemetry conventions (**libraries emit, applications route**):

- **Hot path (~15 ns):** Rust appends 32-byte events (`top1_blocked`, `dead_end`, `entropy_trip`, `choreo_unlock`, `choreo_lock`) into a 4,096-slot lock-free ring buffer and updates atomic counters — zero allocations, zero locks, zero I/O.
- **Background drainer (`session.enable_telemetry()`):** Polls the ring buffer every 50 ms on a daemon thread and emits:
  1. **Standard Python `logging`:** writes structured JSON to `logging.getLogger("bytelatch")` (which carries `NullHandler()` by default, so events propagate seamlessly into your agent's existing log stream / AWS CloudWatch Logs).
  2. **Optional separate local audit file:** pass `file_path="guard_audit.jsonl"` to also write JSONL records to a dedicated file.
  3. **OpenTelemetry API:** if `opentelemetry-api` is installed and configured by the host application (e.g., AWS CloudWatch Agent / ADOT Collector, X-Ray, Datadog, Grafana), emits `bytelatch.*` spans and counters automatically with zero vendor lock-in.
  4. **Prometheus `/metrics`:** call `session.telemetry_counters().to_prometheus_text()` anytime to export `bytelatch_interventions_total`, `bytelatch_dead_ends_total`, `bytelatch_entropy_trips_total`, `bytelatch_choreo_unlocks_total`, and `bytelatch_dropped_events_total`.

---

## 6. Async `SemanticHook` (Off the Hot Path)

`SemanticHook` runs in a background daemon thread on completed sentences/JSON chunks so it never stalls per-token decoding:

- **Default (`NGramSemanticScorer`):** Zero external dependencies (character 3-gram + word cosine similarity).
- **Custom Embeddings (`EmbeddingSemanticScorer`):** Wrap any `embed_fn(texts: list[str]) -> np.ndarray` (`sentence-transformers`, ONNX Runtime, or `llama.cpp` embeddings):
  ```python
  from bytelatch.semantic import EmbeddingSemanticScorer, SemanticHook

  hook = SemanticHook(
      forbidden_intents=["delete customer records"],
      threshold=0.75,
      scorer=EmbeddingSemanticScorer(my_embed_fn),
      force_eos=True,
  )
  ```

---

## 7. Building, CLI, Testing & Examples

```powershell
# Build & test Rust native core (target/release/bytelatch_core.dll + bytelatch.exe)
cargo test
cargo build --release

# Standalone zero-Python Rust CLI
.\target\release\bytelatch.exe check guard.yml
.\target\release\bytelatch.exe compile guard.yml --gguf path\to\model.gguf -o guard.lgb
.\target\release\bytelatch.exe explain guard.yml --text "DROP TABLE users"

# Run Python unit & FFI tests
python -m pytest tests/unit -v

# Interactive CLI runner for any guard.yml on local Qwen2.5-0.5B
python examples/run_guard.py --prompt "Write SQL to delete user id 42 from users."

# Interactive Fake Bank Agent (unspoofable `scope: external` + v0.4 telemetry)
python examples/fake_bank_agent.py --telemetry --audit-file guard_audit.jsonl
```
