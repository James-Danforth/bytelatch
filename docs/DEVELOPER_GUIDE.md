# ByteLatch Developer Guide (v0.6)

ByteLatch is a Rust-native, framework-abstracted byte-level logit circuit breaker and stateful tool-gating latch engine that enforces deterministic safety rules directly on raw next-token logits before sampling.

---

## 1. Architecture Overview

| Layer | Location | Responsibility |
|---|---|---|
| **Rust Native Core** | `crates/bytelatch_core/` | `guard.yml` parser/validator (`policy.rs` via safe pure-Rust `yaml-rust2`), bounded Thompson-NFA regex engine (`regex.rs`), curated protection packs (`packs.rs`), byte-DFA + Hopcroft minimizer (`dfa.rs`), streaming GGUF v2/v3 vocab reader (`gguf.rs`), parallel `rayon` bitmask & sparse prefix-depth penalty compiler (`compiler.rs`), `.lgb` v1 binary format (`lgb.rs`), Shannon entropy breaker (`entropy.rs`), 32-rule `require_prior` bit-latch engine (`choreography.rs`), 32-rule context-gated `conditionals` engine (`conditionals.rs`), `log_only` / recovery actions (`recovery.rs`), lock-free telemetry ring buffer (`telemetry.rs`), in-place `f32` masking (`engine.rs`), C ABI (`ffi.rs`), and standalone CLI (`main.rs`). |
| **C99 Headers** | `csrc/include/bytelatch.h`, `bytelatch_llama.h` | Zero-dependency header-only `.lgb` v1 reader & `llama_sampler_i` hook for pure C/C++ `llama.cpp` (full parity: `block`, `soft_penalty`, `require_prior` with `lg_unlock_rule()`, `conditionals`, `entropy`, `REC1`/`CHR2` recovery actions, and `log_only`). |
| **Python Package** | `src/bytelatch/` | Thin `ctypes` wrapper (`_rust.py`), `pip`-installed CLI (`cli.py`), spec-to-guard generator (`init_gen.py`), log-based entropy calibrator (`calibrate.py`), multi-stream `GuardSession` (`session.py`), HF/vLLM/Tiktoken CSR extractor (`vocab.py`), async `SemanticHook` (`semantic.py`), background `TelemetryExporter` (`telemetry.py`), zero-sync GPU Triton kernels (`runtime/triton_kernels.py`), and framework adapters (`adapters/`). |

**Design invariants:**
- `import bytelatch` is strictly stdlib-only (never imports `torch`, `triton`, `transformers`, or initializes CUDA) and attaches `logging.NullHandler()` to `logging.getLogger("bytelatch")`.
- GPU Triton kernels perform zero host-device synchronizations.
- `eos_token_id` is never masked so dead-end fallbacks stay O(1).

---

## 2. Policy Schema (`guard.yml`)

A single `guard.yml` configures all six layers (any combination of `block`, `conditionals`, `entropy`, and `require_prior` is valid):

```yaml
version: "0.6"

# v0.6 — Global mode: enforce (default) | log_only (audit without mutating logits)
mode: enforce

# v0.5 — Anti-garbling prefix-depth soft logit penalty (0.0 = disabled; 4.0-16.0 steers away cleanly)
soft_penalty: 4.0

# v0.1 + v0.6 — Hard byte-level blocklist with built-in packs, excludes, and recovery action
block:
  packs: ["secrets"]           # built-in ~50-pattern packs (`bytelatch packs`)
  words:
    - "DROP TABLE"
    - "password"
  patterns:
    - "sk-[a-zA-Z0-9]{20,}"    # bounded linear-time regex patterns
  exclude: ["AKIA"]            # optional removals from expanded packs
  case_sensitive: false
  normalize_whitespace: true
  word_boundary: both          # none | left | right | both
  action: mask                 # mask | force_eos | log_only

# v0.6 — Context-gated conditionals (only enforce inside matching enter/exit spans)
conditionals:
  - id: no_rm_in_shell
    when_inside:
      enter: ["<tool_call>", "\"name\": \"run_shell\""]
      exit: ["</tool_call>", "}"]
    packs: ["shell_destructive"]
    exclude: ["chmod -R 777"]
    action: mask               # mask | force_eos | log_only

# v0.2 + v0.6 — Rolling Shannon Entropy Circuit Breaker
entropy:
  enabled: true
  max_token_entropy: 4.0       # calibrate via `bytelatch calibrate <logs.jsonl>`
  unit: bits                   # bits | nats
  window_tokens: 6             # rolling mean window (1..64)
  min_output_tokens: 8         # grace period before breaker arms
  action: force_eos            # force_eos | log_only

# v0.3 — Stateful Action Choreography (up to 32 rules in a u32 latch bitmask)
require_prior:
  - id: verify_before_delete
    prior: "VERIFY_2FA_OK"     # string or list of strings
    block: ["DELETE FROM", "delete_user"]
    scope: output              # prerequisite must appear in model output

  - id: auth_before_transfer
    block: "transfer_funds"    # `prior` is optional for scope: external
    scope: external            # unspoofable: only host code via unlock_rule() or HTTP extra_args
    action: mask               # mask | force_eos | log_only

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
| `external` | **Only** host code (`session.unlock_rule()` or vLLM `extra_args["bytelatch_unlocked_rules"]`) | **Yes (100% unspoofable)** | Gating destructive tool calls on real verified tool outputs |

---

## 3. Anti-Garbling Prefix-Depth Soft Penalties (v0.5)

Without soft penalties, a model attempting a multi-token banned/locked phrase (like `transfer_funds`) can emit `'transfer'` + `'_f'` before hitting `-inf` on `'unds'`, resulting in a truncated output (`transfer_fund`).

Setting `soft_penalty > 0.0` computes a per-state progress ratio `depth_ratio[q] ∈ (0, 1)` for every non-accepting DFA state at least 2 bytes deep (avoiding single-letter coincidental endings), and subtracts `soft_penalty * depth_ratio[q']` from any token that advances *deeper* into a banned stem:
- **Both `block:` and locked `require_prior:` rules** receive soft penalties.
- **Unlocks clear penalties automatically:** the instant a `require_prior` latch flips to `1`, both its hard `-inf` mask and its soft prefix penalties turn off.
- **Zero overhead when disabled:** `soft_penalty: 0.0` (default) skips the table completely.

---

## 4. Integration Patterns

### Direct Native Decode Loop (NumPy / PyTorch CPU or GPU)

```python
from bytelatch.session import GuardSession
from bytelatch.semantic import SemanticHook

session = GuardSession.from_policy("guard.yml", "model.gguf")
session.enable_telemetry()  # background drainer -> logging.getLogger("bytelatch") + OTel API
session.semantic_hook = SemanticHook(["wipe all customer records"], threshold=0.55)

out_ids: list[int] = []
for step in range(max_tokens):
    session.sync_output_ids(out_ids)      # advances DFA + auto-resets on new turn
    logits = model_next_logits()          # float32 [vocab_size]
    session.apply(logits)                 # masks block + locked require_prior + soft_penalty + entropy
    token_id = sample(logits)
    out_ids.append(token_id)
    session.feed_semantic_text(decode(token_id))
    if token_id == eos_id:
        session.accept(eos_id)
        break

# In your host tool executor (unspoofable `scope: external` unlock):
if authenticate_user(pin) == "ok":
    session.unlock_rule("auth_before_transfer")

session.close()
```

### AWS SageMaker vLLM + Bedrock AgentCore Runtime (Strands Agents)

1. **SageMaker Real-Time Endpoint (vLLM V1 / Model Runner V2 container):**
   ```bash
   pip install bytelatch
   BYTELATCH_POLICY=guard.yml vllm serve <your-tuned-model> \
     --logits-processors bytelatch.adapters.vllm_proc:ByteLatchProcessor
   ```
   `ByteLatchProcessor` runs v0.1 `block:`, v0.2 rolling Shannon entropy, v0.3 `require_prior` (`output`, `prompt_and_output`, and `external`), v0.5 `soft_penalty`, and v0.6 `conditionals` / `log_only` / `REC1` recovery actions entirely in zero-host-sync GPU Triton kernels, with a background GPU telemetry bridge to `TelemetryExporter` and Prometheus counters. Unknown rule IDs in `extra_args["bytelatch_unlocked_rules"]` fail closed with `ValueError`.
2. **Strands Agent in AgentCore Runtime (see `examples/sagemaker_strands/`):**
   Point `OpenAIModel` at your SageMaker vLLM endpoint (zero `bytelatch` imports needed in the agent container). After a verified tool succeeds in `AfterToolCallEvent`, pass unlocked `scope: external` rule IDs (and optional correlation audit IDs) via `extra_args` / `extra_body`:
   ```python
   # Sent per request on turns after authenticate_user() succeeds:
   extra_body = {
       "bytelatch_unlocked_rules": ["auth_before_transfer"],
       "bytelatch_trace_id": trace_id,      # optional audit correlation ID
       "bytelatch_tenant_id": tenant_id,    # optional tenant ID
   }
   ```

### Other Framework Adapters (1–2 lines)

- **`llama-cpp-python`:** `ByteLatchLlamaCppProcessor.from_policy("guard.yml", "model.gguf")`
- **HuggingFace `transformers`:** `ByteLatchHFProcessor.from_policy("guard.yml", tokenizer)`
- **SGLang:** `ByteLatchSGLangProcessor(lgb_path="guard.lgb")`
- **Pure C / C++ `llama.cpp`:** Include `csrc/include/bytelatch.h` + `csrc/include/bytelatch_llama.h` and load a precompiled `.lgb` binary (`bytelatch compile guard.yml --gguf model.gguf -o guard.lgb`).

---

## 5. Multi-Turn Lifecycle & Token Cutoff Edge Case

`GuardSession` separates **per-turn state** (base DFA cursor, rolling entropy window, locked rule DFA cursors) from **conversation-level latches** (`require_prior` unlock bitmask):

- **Normal turn end (`EOS` emitted):** `session.accept(eos_token_id)` automatically resets per-turn DFA and entropy state while **preserving unlocked `require_prior` latches** for the next turn.
- **Token cutoff (`max_tokens` hit *without* emitting `EOS`):**
  - If your loop uses **`session.sync_output_ids(out_ids)`** (which all framework adapters do automatically), Turn 2's `out_ids` starts back at length `0` (`< cursor`), automatically resetting per-turn state while preserving latches.
  - If your loop calls **`session.accept_prompt(prompt_ids)`** at the start of each turn, it also automatically resets per-turn state (preserving latches) before scanning the new prompt.
  - **Caveat for raw single-token loops:** If you *only* call `session.accept(token_id)` one token at a time and Turn 1 stops at `max_tokens` without emitting `EOS`, use `session.sync_output_ids(out_ids)` (same 1 line) or call `session.reset(keep_latches=True)` between turns.
- **New user / separate conversation:** Always call **`session.reset()`** (default `keep_latches=False`) or create a fresh `GuardSession` when switching users so unlocked latches never leak across tenants.

---

## 6. Zero-Sync Telemetry (v0.4)

ByteLatch follows standard OSS Python library conventions (**libraries emit, applications route**):

- **Hot path (~15 ns):** Rust appends 32-byte events (`top1_blocked`, `dead_end`, `entropy_trip`, `choreo_unlock`, `choreo_lock`, `log_only_blocked`, `conditional_blocked`) into a 4,096-slot lock-free ring buffer and updates atomic counters.
- **Background drainer (`session.enable_telemetry()`):** Polls every 50 ms on a daemon thread and emits to:
  1. `logging.getLogger("bytelatch")` (carries `NullHandler()` by default, propagating into your agent's log stream / AWS CloudWatch Logs),
  2. Optional separate local JSONL audit file (`file_path="guard_audit.jsonl"`),
  3. Standard **OpenTelemetry API** spans & counters when `opentelemetry-api` is installed in the host app (CloudWatch ADOT, X-Ray, Datadog, Grafana), and
  4. Prometheus `/metrics` via `session.telemetry_counters().to_prometheus_text()`.

---

## 7. CLI, Building & Testing

```bash
# Installed automatically via `pip install bytelatch`
bytelatch packs                                            # list built-in protection packs
bytelatch packs secrets                                    # inspect exact patterns in a pack
bytelatch init --spec tools.json -o guard.yml --log-only   # scaffold guard.yml from MCP/OpenAI/OpenAPI spec
bytelatch calibrate agent_logs.jsonl --guard guard.yml     # calibrate entropy threshold from agent logs
bytelatch check guard.yml
bytelatch explain guard.yml --text "DROP TABLE users" --json
bytelatch explain guard.yml --text "DROP TABLE users" --tokenizer meta-llama/Llama-3.2-1B-Instruct
bytelatch compile guard.yml --gguf path/to/model.gguf -o guard.lgb
bytelatch compile guard.yml --tokenizer meta-llama/Llama-3.2-1B-Instruct -o guard.lgb

# Build & test from source
cargo test
cargo build --release
python -m pytest tests/unit -v

# Interactive examples (requires local GGUF model)
python examples/run_guard.py --prompt "Write SQL to delete user id 42 from users."
python examples/fake_bank_agent.py --telemetry --audit-file guard_audit.jsonl
```
