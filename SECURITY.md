# Security Policy & Threat Model

## Supported Versions

| Version | Supported |
|---|---|
| `0.5.x` | Yes |
| `0.4.x` | Yes |
| `< 0.4` | No |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.
Report vulnerabilities privately via GitHub Security Advisories on
`https://github.com/James-Danforth/bytelatch/security/advisories/new`.

We aim to acknowledge reports within 48 hours and provide a fix or mitigation
timeline within 7 days.

---

## Threat Model & Security Controls

### 1. Dependency Supply Chain (Zero-CVE Posture)
- **Rust core (`bytelatch_core`):** Uses only pure-Rust, actively maintained crates (`rayon` for parallel bitmask compilation and `yaml-rust2` for safe pure-Rust YAML 1.2 parsing). Deprecated/unsafe C-FFI YAML parsers (`serde_yaml` / `unsafe-libyaml` / `RUSTSEC-2024-0449`) are explicitly avoided.
- **Python package (`bytelatch`):** Only `numpy>=1.26` is required at runtime; `import bytelatch` is strictly stdlib-only.
- **CI CVE Gate:** Every PR, push, and release runs `cargo audit` (RustSec Advisory DB) and `pip-audit` (PyPA Advisory DB). Releases cannot publish if any known CVE or unmaintained advisory is present.

### 2. Untrusted Input Hardening
- **Policy files (`guard.yml`):** Capped at 1 MiB, max 10,000 words, max 256 UTF-8 bytes/word, NUL bytes rejected, unknown keys rejected, DFA states bounded by `limits.max_dfa_states` (default 4,096) and `limits.max_ban_table_mb` (default 256 MiB).
- **GGUF headers (`.gguf`):** Streaming header parser caps `kv_count` (<= 1,000,000), vocabulary size (<= 2,097,152), metadata nesting depth (<= 16), string length (<= 64 MiB), and array skips (<= 10,000,000) with checked integer arithmetic to prevent OOM or seek-overflow DoS.
- **Binary artifacts (`.lgb` v1):** Validated with IEEE 802.3 CRC-32, 64-byte alignment checks, strict bounds verification, and `eos_token_id` unbanned invariant verification (`verify_tables=true`).

### 3. Prompt Injection & Tool-Gating Boundaries (`require_prior`)
- `scope: output` and `scope: prompt_and_output` evaluate untrusted model/user tokens and are intended for formatting/workflow ordering, **not** security boundaries against adversarial users.
- **`scope: external`** is the security boundary for tool gating: neither user prompts nor model output tokens can flip the latch bit. Only host application code calling `session.unlock_rule(rule_id)` after verifying a real tool execution can unlock the gated action.
- Always call `session.reset()` (default `keep_latches=False`) or allocate a fresh `GuardSession` when switching between distinct users/tenants so unlocked latches never leak across sessions.

### 4. Telemetry & Privacy
- ByteLatch's lock-free ring buffer logs only integer token IDs, DFA states, rule IDs, and numeric entropy values — never raw user prompts, raw completions, or credentials.
- `telemetry.file_path` should only be configured by trusted operators (never populated from untrusted user input).
