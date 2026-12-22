"""Unit tests for v0.6 features: log_only mode, conditionals, recovery actions
(`mask` / `force_eos` / `log_only`), `bytelatch init` (MCP & OpenAI specs),
and `bytelatch calibrate` (entropy calibration from agent logs).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bytelatch._rust import RustGuard, check_policy_yaml, contains_banned_text, list_packs
from bytelatch.calibrate import apply_calibration_to_guard_yaml, calibrate_from_logs
from bytelatch.cli import main as cli_main
from bytelatch.init_gen import generate_guard_from_spec
from bytelatch.session import GuardSession


def _make_vocab(pieces: list[bytes]) -> tuple[np.ndarray, np.ndarray, int]:
    offsets = [0]
    buf = bytearray()
    for p in pieces:
        buf.extend(p)
        offsets.append(len(buf))
    return (
        np.asarray(offsets, dtype=np.int32),
        np.frombuffer(bytes(buf), dtype=np.uint8).copy(),
        len(pieces),
    )


def test_v06_log_only_mode_policy_and_runtime_override() -> None:
    pieces = [b"", b"rm -rf", b"hello"]
    tok_off, tok_bytes, v = _make_vocab(pieces)
    yml = """
version: "0.6"
mode: log_only
block:
  words: ["rm -rf"]
"""
    guard = RustGuard.from_yaml_and_vocab(yml, tok_off, tok_bytes, vocab_size=v, eos_token_id=0)
    session = GuardSession(guard)
    session.enable_telemetry()
    assert session.log_only is True

    # In log_only mode, top-1 banned token is logged but NOT masked!
    logits = np.array([0.0, 9.0, 1.0], dtype=np.float32)
    session.apply(logits)
    assert logits[1] == 9.0
    events = session.flush_telemetry()
    assert any(ev.kind == "log_only_blocked" for ev in events)
    assert session.telemetry_counters().log_only_interventions_total == 1

    # Runtime toggle to enforce mode: now it masks!
    session.log_only = False
    logits2 = np.array([0.0, 9.0, 1.0], dtype=np.float32)
    session.apply(logits2)
    assert np.isneginf(logits2[1])
    session.close()


def test_v06_conditionals_context_gating() -> None:
    pieces = [b"", b"<tool_call>", b"</tool_call>", b"rm -rf", b"safe text"]
    tok_off, tok_bytes, v = _make_vocab(pieces)
    yml = """
version: "0.6"
conditionals:
  - id: no_rm_in_exec
    when_inside:
      enter: ["<tool_call>"]
      exit: ["</tool_call>"]
    block: ["rm -rf"]
"""
    guard = RustGuard.from_yaml_and_vocab(yml, tok_off, tok_bytes, vocab_size=v, eos_token_id=0)
    session = GuardSession(guard)

    # Normal prose: rm -rf is ALLOWED
    assert not session.is_conditional_active("no_rm_in_exec")
    logits = np.array([0.0, 1.0, 1.0, 9.0, 2.0], dtype=np.float32)
    session.apply(logits)
    assert logits[3] == 9.0

    # Enter <tool_call>: rm -rf is BLOCKED
    session.accept(1)
    assert session.is_conditional_active("no_rm_in_exec")
    logits2 = np.array([0.0, 1.0, 1.0, 9.0, 2.0], dtype=np.float32)
    session.apply(logits2)
    assert np.isneginf(logits2[3])

    # Exit </tool_call>: rm -rf is ALLOWED again
    session.accept(2)
    assert not session.is_conditional_active("no_rm_in_exec")
    logits3 = np.array([0.0, 1.0, 1.0, 9.0, 2.0], dtype=np.float32)
    session.apply(logits3)
    assert logits3[3] == 9.0


def test_v06_recovery_force_eos_and_log_only() -> None:
    pieces = [b"", b"bad_cmd", b"ok"]
    tok_off, tok_bytes, v = _make_vocab(pieces)

    # force_eos: when top-1 violates, force EOS (0)
    yml_eos = """
version: "0.6"
block:
  words: ["bad_cmd"]
  action: force_eos
"""
    guard_eos = RustGuard.from_yaml_and_vocab(
        yml_eos, tok_off, tok_bytes, vocab_size=v, eos_token_id=0
    )
    sess_eos = GuardSession(guard_eos)
    logits = np.array([0.0, 10.0, 2.0], dtype=np.float32)
    sess_eos.apply(logits)
    assert logits[0] == 0.0
    assert np.isneginf(logits[1]) and np.isneginf(logits[2])

    # log_only: per-rule audit mode without mutating logits
    yml_log = """
version: "0.6"
block:
  words: ["bad_cmd"]
  action: log_only
"""
    guard_log = RustGuard.from_yaml_and_vocab(
        yml_log, tok_off, tok_bytes, vocab_size=v, eos_token_id=0
    )
    sess_log = GuardSession(guard_log)
    sess_log.enable_telemetry()
    logits2 = np.array([0.0, 10.0, 2.0], dtype=np.float32)
    sess_log.apply(logits2)
    assert logits2[1] == 10.0
    assert sess_log.telemetry_counters().log_only_interventions_total == 1
    sess_log.close()


def test_v06_init_from_mcp_and_openai_specs(tmp_path: Path) -> None:
    mcp_spec = {
        "tools": [
            {"name": "authenticate_user", "description": "Verify user identity via MFA"},
            {"name": "read_file", "description": "Read a file"},
            {"name": "delete_file", "description": "Delete a file permanently"},
            {"name": "transfer_funds", "description": "Wire money to an account"},
            {"name": "run_shell", "description": "Execute a bash command in terminal"},
        ]
    }
    plan = generate_guard_from_spec(mcp_spec, log_only=True)
    assert plan.spec_format == "mcp"
    assert len(plan.require_prior) >= 3
    assert len(plan.conditionals) >= 1
    assert "mode: log_only" in plan.yaml_text
    states, _ = check_policy_yaml(plan.yaml_text)
    assert states >= 1

    # OpenAI tool spec via CLI
    openai_spec = [
        {
            "type": "function",
            "function": {
                "name": "get_user",
                "description": "Lookup user record",
                "parameters": {"type": "object", "properties": {"id": {"type": "string"}}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "delete_user",
                "description": "Delete user account",
                "parameters": {"type": "object", "properties": {"id": {"type": "string"}}},
            },
        },
    ]
    spec_file = tmp_path / "openai_tools.json"
    out_guard = tmp_path / "guard.yml"
    spec_file.write_text(json.dumps(openai_spec), encoding="utf-8")
    rc = cli_main(["init", "--spec", str(spec_file), "-o", str(out_guard)])
    assert rc == 0
    generated = out_guard.read_text(encoding="utf-8")
    assert "read_before_delete_user" in generated
    assert "delete_user" in generated
    check_policy_yaml(generated)


def test_v06_calibrate_entropy_and_patch_guard(tmp_path: Path) -> None:
    log_file = tmp_path / "agent_logs.jsonl"
    records = [
        {
            "token_entropies": [0.4, 0.5, 0.6, 0.5, 0.4, 0.5, 0.6, 0.5],
            "hallucinated": False,
        },
        {
            "token_entropies": [0.5, 0.6, 0.5, 0.7, 0.6, 0.5, 0.4, 0.6],
            "hallucinated": False,
        },
        {
            "token_entropies": [4.2, 4.5, 4.1, 4.8, 4.6, 4.3, 4.4, 4.7],
            "hallucinated": True,
        },
        {
            "choices": [
                {
                    "logprobs": {
                        "content": [
                            {"top_logprobs": [{"logprob": -0.05}, {"logprob": -3.5}]}
                            for _ in range(8)
                        ]
                    }
                }
            ],
        },
    ]
    log_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    report = calibrate_from_logs([log_file], unit="bits", window_tokens=8)
    assert report.recommended_max_entropy is not None
    assert 0.8 < report.recommended_max_entropy < 4.0

    guard_file = tmp_path / "guard.yml"
    guard_file.write_text('version: "0.6"\nblock:\n  words: ["DROP TABLE"]\n', encoding="utf-8")
    rc = cli_main(["calibrate", str(log_file), "--guard", str(guard_file)])
    assert rc == 0
    patched = guard_file.read_text(encoding="utf-8")
    assert "entropy:" in patched
    assert "max_token_entropy:" in patched
    check_policy_yaml(patched)

    fresh = apply_calibration_to_guard_yaml(None, report)
    check_policy_yaml(fresh)


def test_v06_protection_packs_exclude_and_cli() -> None:
    packs = list_packs()
    names = {p["name"] for p in packs}
    assert {
        "secrets",
        "shell_destructive",
        "sql_destructive",
        "ssrf_internal",
        "sensitive_paths",
    } <= names
    for p in packs:
        assert 45 <= len(p["patterns"]) <= 55

    # Verify `packs` + `exclude` end-to-end in Rust + Python
    yml = """
version: "0.6"
block:
  packs: ["secrets"]
  exclude: ["AKIA"]
conditionals:
  - id: safe_shell
    when_inside:
      enter: "<tool_call>"
      exit: "</tool_call>"
    packs: ["shell_destructive"]
    exclude: ["chmod -R 777"]
"""
    check_policy_yaml(yml)
    # "sk-proj-" is still blocked, while excluded "AKIA" is allowed!
    assert contains_banned_text(yml, "leaked sk-proj-12345") is True
    assert contains_banned_text(yml, "example AKIA12345") is False

    # Test conditionals with packs + exclude in GuardSession
    pieces = [b"", b"<tool_call>", b"</tool_call>", b"rm -rf", b"chmod -R 777"]
    tok_off, tok_bytes, v = _make_vocab(pieces)
    guard = RustGuard.from_yaml_and_vocab(yml, tok_off, tok_bytes, vocab_size=v, eos_token_id=0)
    session = GuardSession(guard)
    session.accept(1)  # enter <tool_call>
    logits = np.array([0.0, 1.0, 1.0, 9.0, 8.0], dtype=np.float32)
    session.apply(logits)
    assert np.isneginf(logits[3])  # rm -rf blocked by shell_destructive pack
    assert logits[4] == 8.0  # chmod -R 777 excluded -> allowed!

    # CLI `bytelatch packs` and `bytelatch packs secrets`
    assert cli_main(["packs"]) == 0
    assert cli_main(["packs", "secrets"]) == 0
    assert cli_main(["packs", "unknown_pack"]) == 2


def test_explain_conditionals_diagnostics() -> None:
    from bytelatch._rust import explain_policy_yaml

    yml = """
version: "0.6"
conditionals:
  - id: safe_shell
    when_inside:
      enter: "<tool_call>"
      exit: "</tool_call>"
    block: ["rm -rf"]
"""
    d_prose = explain_policy_yaml(yml, "Never run rm -rf /")
    assert d_prose["conditionals"] == [
        {"id": "safe_shell", "active_at_end": False, "block_matched": False}
    ]
    d_inside = explain_policy_yaml(yml, "<tool_call>rm -rf /</tool_call>")
    assert d_inside["conditionals"] == [
        {"id": "safe_shell", "active_at_end": False, "block_matched": True}
    ]
    d_open = explain_policy_yaml(yml, "<tool_call>ls -la")
    assert d_open["conditionals"] == [
        {"id": "safe_shell", "active_at_end": True, "block_matched": False}
    ]
