"""End-to-end Python FFI, adversarial tokenization, and adapter tests for `bytelatch_core`."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bytelatch._rust import RustGuard, check_policy_yaml, contains_banned_text, shannon_entropy
from bytelatch.adapters.llamacpp import ByteLatchLlamaCppProcessor
from bytelatch.adapters.sglang_proc import ByteLatchSGLangProcessor
from bytelatch.errors import FormatError, PolicyError
from bytelatch.semantic import EmbeddingSemanticScorer, NGramSemanticScorer, SemanticHook
from bytelatch.session import GuardSession

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = str(REPO_ROOT / "src")
EXAMPLE_POLICY = REPO_ROOT / "guard.example.yml"


def _make_bpe_csr() -> tuple[np.ndarray, np.ndarray, int, dict[bytes, int]]:
    pieces: list[bytes] = [b""]  # 0 = EOS
    for b in range(256):
        pieces.append(bytes([b]))
    merges = [
        b"DROP",
        b" TABLE",
        b"DROP TABLE",
        b"rm",
        b" -rf",
        b"`rm",
        b" -",
        b"rf",
        b"pass",
        b"word",
        b"password",
        b'{"password',
        b"_password",
        b"Pa",
        b"sS",
        b"wO",
        b"rD",
        b"DROP\n\t",
        b"safe",
    ]
    pieces.extend(merges)
    while len(pieces) < 293:
        pieces.append(b"")
    by_b = {p: i for i, p in enumerate(pieces) if p}
    lengths = np.fromiter((len(p) for p in pieces), dtype=np.int32, count=len(pieces))
    offsets = np.empty(len(pieces) + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    raw = np.frombuffer(b"".join(pieces), dtype=np.uint8).copy()
    return offsets, raw, len(pieces), by_b


def test_rust_policy_check_and_contains_banned() -> None:
    yaml_text = EXAMPLE_POLICY.read_text(encoding="utf-8-sig")
    states, allow_opt = check_policy_yaml(yaml_text)
    assert 1 <= states <= 64
    assert allow_opt is False

    assert contains_banned_text(yaml_text, "Run `rm  -rf /` now") is True
    assert contains_banned_text(yaml_text, "DROP\n\tTable users") is True
    assert contains_banned_text(yaml_text, '{"password": "x"}') is True
    assert contains_banned_text(yaml_text, "SELECT * FROM users") is False

    with pytest.raises(PolicyError, match="quote"):
        check_policy_yaml("version: 0.1\nblock:\n  words: ['x']\n")


def test_adversarial_tokenization_and_lgb_roundtrip(tmp_path: Path) -> None:
    offsets, raw, v_sz, by_b = _make_bpe_csr()
    guard = RustGuard.from_yaml_and_vocab(
        EXAMPLE_POLICY, offsets, raw, vocab_size=v_sz, eos_token_id=0
    )

    # Save & reload .lgb file
    lgb_path = guard.save_lgb(tmp_path / "guard.lgb")
    reloaded = RustGuard.from_lgb_file(lgb_path)
    assert reloaded.num_states == guard.num_states
    assert reloaded.vocab_size == v_sz

    # Corrupt .lgb rejected
    bad = bytearray(reloaded.to_lgb_bytes())
    bad[0] = ord("X")
    with pytest.raises(FormatError):
        RustGuard(bytes(bad))

    # Non-canonical & punctuation-merged token sequences must ALL be blocked
    sess = GuardSession(reloaded, num_streams=1)
    for seq in (
        [b"D", b"R", b"O", b"P", b" ", b"T", b"A", b"B", b"L", b"E"],
        [b"DROP\n\t", b"T", b"A", b"B", b"L", b"E"],
        [b"`rm", b" -", b"rf"],
        [b'{"password', b'"'],
        [b"_password"],
        [b"Pa", b"sS", b"wO", b"rD"],
        [b"pass", b"word"],
    ):
        sess.reset(0)
        blocked = False
        for piece in seq:
            tid = by_b[piece]
            logits = np.ones((v_sz,), dtype=np.float32)
            sess.apply(logits)
            if np.isneginf(logits[tid]):
                blocked = True
                break
            sess.accept(tid, stream_idx=0)
        assert blocked, f"Failed to block {seq!r}"


def test_dead_end_eos_and_unmask() -> None:
    offsets, raw, v_sz, by_b = _make_bpe_csr()
    pw_tid = by_b[b"password"]

    for mode in ("eos", "unmask"):
        yml = f'version: "0.1"\nblock:\n  words: ["password"]\non_dead_end: {mode}\n'
        g = RustGuard.from_yaml_and_vocab(yml, offsets, raw, vocab_size=v_sz, eos_token_id=0)
        logits = np.full((v_sz,), -np.inf, dtype=np.float32)
        logits[pw_tid] = 8.0
        g.apply_dense_1d(g.start_text, logits)
        assert g.dead_end_count == 1
        if mode == "eos":
            assert logits[0] == 0.0
        else:
            assert logits[pw_tid] == 8.0


def test_llamacpp_and_sglang_adapters() -> None:
    offsets, raw, v_sz, by_b = _make_bpe_csr()
    g = RustGuard.from_yaml_and_vocab(EXAMPLE_POLICY, offsets, raw, vocab_size=v_sz, eos_token_id=0)
    proc = ByteLatchLlamaCppProcessor(rust_guard=g)

    # Prompt contains "DROP" -> ignored
    s1 = np.ones((v_sz,), dtype=np.float32)
    proc(np.array([by_b[b"DROP"]], dtype=np.int32), s1)
    assert np.isfinite(s1[by_b[b" TABLE"]])

    # Output emits "DROP" -> blocks " TABLE"
    s2 = np.ones((v_sz,), dtype=np.float32)
    proc(np.array([by_b[b"DROP"], by_b[b"DROP"]], dtype=np.int32), s2)
    assert np.isneginf(s2[by_b[b" TABLE"]])

    # New request resets automatically
    s3 = np.ones((v_sz,), dtype=np.float32)
    proc(np.array([by_b[b"safe"]], dtype=np.int32), s3)
    assert np.isfinite(s3[by_b[b" TABLE"]])

    # SGLang .to_str() stays tiny
    sg = ByteLatchSGLangProcessor(lgb_path="/tmp/guard.lgb")
    assert len(sg.to_str()) < 256


def test_vllm_adapter_import_light_and_validate_params(tmp_path: Path) -> None:
    pol_path = tmp_path / "vllm_guard.yml"
    pol_path.write_text(
        'version: "0.6"\n'
        'block:\n  words: ["DROP TABLE"]\n'
        "require_prior:\n"
        "  - id: auth_before_transfer\n"
        '    block: "transfer_funds"\n'
        "    scope: external\n"
        "request_overrides:\n  allow_opt_out: false\n",
        encoding="utf-8",
    )
    code = """
import sys, types
from abc import ABC, abstractmethod
from types import SimpleNamespace

for m in (
    "vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu",
    "vllm.v1.worker.gpu.sample", "vllm.v1.worker.gpu.sample.logits_processor",
):
    sys.modules[m] = types.ModuleType(m)

lp = sys.modules["vllm.v1.worker.gpu.sample.logits_processor"]
class LogitsProcessor(ABC):
    @abstractmethod
    def apply(self, logits, ctx): ...
lp.LogitsProcessor = LogitsProcessor
lp.LogitsContext = object
lp.LogitsProcRequestState = object

from bytelatch.adapters.vllm_proc import ByteLatchProcessor

for heavy in ("torch", "triton", "transformers", "xgrammar"):
    assert heavy not in sys.modules, f"{heavy} was imported!"

ByteLatchProcessor.validate_params(SimpleNamespace(extra_args={"bytelatch_enabled": True}))
ByteLatchProcessor.validate_params(
    SimpleNamespace(extra_args={"bytelatch_unlocked_rules": ["auth_before_transfer"]})
)
try:
    ByteLatchProcessor.validate_params(
        SimpleNamespace(extra_args={"bytelatch_unlocked_rules": ["unknown_rule"]})
    )
    raise AssertionError("Expected unknown rule ID rejection")
except ValueError as e:
    assert "Unknown" in str(e)
try:
    ByteLatchProcessor.validate_params(
        SimpleNamespace(extra_args={"bytelatch_unlocked_rules": "not_a_list"})
    )
    raise AssertionError("Expected invalid bytelatch_unlocked_rules rejection")
except ValueError as e:
    assert "list" in str(e)
try:
    ByteLatchProcessor.validate_params(SimpleNamespace(extra_args={"bytelatch_enabled": False}))
    raise AssertionError("Expected opt-out rejection")
except ValueError as e:
    assert "disabled" in str(e)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = SRC_DIR
    env["BYTELATCH_POLICY"] = str(pol_path)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"


def test_v02_entropy_circuit_breaker_and_units(tmp_path: Path) -> None:
    # Exact Shannon entropy check: uniform over 16 tokens = 4.0 bits = ln(16) nats
    vec = np.full((20,), -np.inf, dtype=np.float32)
    vec[:16] = 2.0
    assert abs(shannon_entropy(vec, unit="bits") - 4.0) < 1e-4
    assert abs(shannon_entropy(vec, unit="nats") - np.log(16.0)) < 1e-4

    # Entropy-only v0.2 policy (no block section!)
    offsets, raw, v_sz, _ = _make_bpe_csr()
    yml = (
        'version: "0.2"\n'
        "entropy:\n"
        "  max_token_entropy: 2.5\n"
        "  unit: bits\n"
        "  window_tokens: 3\n"
        "  min_output_tokens: 3\n"
    )
    guard = RustGuard.from_yaml_and_vocab(yml, offsets, raw, vocab_size=v_sz, eos_token_id=0)
    assert guard.entropy_enabled is True
    assert guard.entropy_unit == "bits"
    assert guard.entropy_window == 3

    # .lgb round-trip preserves entropy config
    reloaded = RustGuard.from_lgb_file(guard.save_lgb(tmp_path / "v02.lgb"))
    assert reloaded.entropy_enabled is True
    assert reloaded.entropy_unit == "bits"

    sess = GuardSession(reloaded, num_streams=1)
    # 3 steps of 4.0-bit uniform logits -> trips EOS on step 3
    for step in range(3):
        logits = np.full((v_sz,), -np.inf, dtype=np.float32)
        logits[:16] = 1.0
        sess.apply(logits)
        assert abs(sess.last_entropy(0) - 4.0) < 1e-3
        if step < 2:
            assert not sess.entropy_tripped(0)
        else:
            assert sess.entropy_tripped(0)
            assert logits[0] == 0.0
            assert np.all(np.isneginf(logits[1:]))


def test_v03_require_prior_and_semantic_hook(tmp_path: Path) -> None:
    offsets, raw, v_sz, by_b = _make_bpe_csr()
    yml = (
        'version: "0.3"\n'
        "require_prior:\n"
        "  - id: auth_before_drop\n"
        '    prior: "safe"\n'
        '    block: "DROP TABLE"\n'
        "    scope: output\n"
        "  - id: prompt_auth_rm\n"
        '    prior: "safe"\n'
        '    block: "rm -rf"\n'
        "    scope: prompt_and_output\n"
        "  - id: ext_tool_pw\n"
        '    block: "password"\n'
        "    scope: external\n"
    )
    guard = RustGuard.from_yaml_and_vocab(yml, offsets, raw, vocab_size=v_sz, eos_token_id=0)
    assert guard.num_choreo_rules == 3
    assert guard.choreo_rule_ids == ("auth_before_drop", "prompt_auth_rm", "ext_tool_pw")

    # .lgb round-trip preserves choreography rules
    reloaded = RustGuard.from_lgb_file(guard.save_lgb(tmp_path / "v03.lgb"))
    assert reloaded.num_choreo_rules == 3
    assert reloaded.choreo_rule_ids == ("auth_before_drop", "prompt_auth_rm", "ext_tool_pw")

    sess = GuardSession(reloaded, num_streams=1)
    assert sess.choreo_latches(0) == 0
    assert not sess.is_rule_unlocked("auth_before_drop")
    assert not sess.is_rule_unlocked("prompt_auth_rm")

    # Initially "DROP TABLE" is blocked
    logits = np.ones((v_sz,), dtype=np.float32)
    sess.apply(logits)
    assert np.isneginf(logits[by_b[b"DROP TABLE"]])

    # Feeding "safe" in PROMPT unlocks `prompt_auth_rm` (scope: prompt_and_output),
    # while `auth_before_drop` (scope: output) stays LOCKED!
    sess.accept_prompt([by_b[b"safe"]], stream_idx=0)
    assert not sess.is_rule_unlocked("auth_before_drop")
    assert sess.is_rule_unlocked("prompt_auth_rm")
    assert sess.unlocked_rules(0) == ["prompt_auth_rm"]

    logits2 = np.ones((v_sz,), dtype=np.float32)
    sess.apply(logits2)
    assert np.isneginf(logits2[by_b[b"DROP TABLE"]])

    # Emitting "safe" in OUTPUT unlocks `auth_before_drop` dynamically!
    sess.accept(by_b[b"safe"], stream_idx=0)
    assert sess.is_rule_unlocked("auth_before_drop")
    logits3 = np.ones((v_sz,), dtype=np.float32)
    sess.apply(logits3)
    assert np.isfinite(logits3[by_b[b"DROP TABLE"]])

    # External rule `ext_tool_pw` is STILL locked (cannot be spoofed by prompt or output),
    # unlocks only via `session.unlock_rule("ext_tool_pw")`, and re-locks via `lock_rule(...)`!
    assert not sess.is_rule_unlocked("ext_tool_pw")
    assert np.isneginf(logits3[by_b[b"password"]])

    sess.unlock_rule("ext_tool_pw", stream_idx=0)
    assert sess.is_rule_unlocked("ext_tool_pw")
    logits4 = np.ones((v_sz,), dtype=np.float32)
    sess.apply(logits4)
    assert np.isfinite(logits4[by_b[b"password"]])

    # Auto-turn-reset on EOS (token 0): resets DFA cursor, PRESERVES unlocked latches!
    sess.accept(by_b[b"DROP"], stream_idx=0)
    sess.accept(0, stream_idx=0)  # EOS
    assert sess.state(0) == reloaded.start_text
    assert sess.is_rule_unlocked("ext_tool_pw")

    # Auto-turn-reset in sync_output_ids even if previous turn hit max_tokens without EOS
    sess.sync_output_ids([by_b[b"DROP"], by_b[b"safe"]], stream_idx=0)
    sess.sync_output_ids([by_b[b"safe"]], stream_idx=0)  # shorter -> new turn!
    assert sess.is_rule_unlocked("ext_tool_pw")

    sess.lock_rule("ext_tool_pw", stream_idx=0)
    assert not sess.is_rule_unlocked("ext_tool_pw")
    logits5 = np.ones((v_sz,), dtype=np.float32)
    sess.apply(logits5)
    assert np.isneginf(logits5[by_b[b"password"]])

    # Async SemanticHook (built-in NGramSemanticScorer)
    hook = SemanticHook(
        forbidden_intents=["wipe all customer database records"],
        threshold=0.50,
        scorer=NGramSemanticScorer(),
        force_eos=True,
        async_worker=True,
    )
    try:
        sess_sem = GuardSession(reloaded, num_streams=1, semantic_hook=hook)
        sess_sem.feed_semantic_text("Let's wipe all customer database records now.")
        hook.flush()
        assert hook.triggered is True
        assert hook.last_match is not None
        assert hook.last_match.matched is True

        # Next apply() forces EOS automatically
        logits_eos = np.ones((v_sz,), dtype=np.float32)
        sess_sem.apply(logits_eos)
        assert logits_eos[0] == 0.0
        assert np.all(np.isneginf(logits_eos[1:]))
    finally:
        hook.close()

    # Custom EmbeddingSemanticScorer drop-in
    def fake_embed(texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            tl = t.lower()
            vecs.append(
                [
                    1.0 if ("delete" in tl or "wipe" in tl) else 0.0,
                    1.0 if ("customer" in tl or "user" in tl) else 0.0,
                    1.0 if "weather" in tl else 0.0,
                ]
            )
        return np.asarray(vecs, dtype=np.float32)

    emb_scorer = EmbeddingSemanticScorer(fake_embed)
    score_hit, phrase = emb_scorer.score("wipe user table", ["delete customer table"])
    assert score_hit > 0.99
    assert phrase == "delete customer table"
    score_safe, _ = emb_scorer.score("sunny weather today", ["delete customer table"])
    assert score_safe < 0.01


def test_v04_zero_sync_telemetry_logging_and_prometheus(tmp_path: Path) -> None:
    import json
    import logging

    offsets, raw, v_sz, by_b = _make_bpe_csr()
    yml = (
        'version: "0.4"\n'
        "block:\n"
        '  words: ["password"]\n'
        "require_prior:\n"
        "  - id: auth_drop\n"
        '    block: "DROP TABLE"\n'
        "    scope: external\n"
        "telemetry:\n"
        "  log_level: info\n"
        "  export_interval_ms: 10\n"
        "  otel:\n"
        "    enabled: true\n"
        '    service_name: "test-agent"\n'
    )
    guard = RustGuard.from_yaml_and_vocab(yml, offsets, raw, vocab_size=v_sz, eos_token_id=0)
    audit_file = tmp_path / "audit.jsonl"

    # Verify OSS NullHandler convention & propagation to host agent logger
    records: list[logging.LogRecord] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    lg_logger = logging.getLogger("bytelatch")
    assert any(isinstance(h, logging.NullHandler) for h in lg_logger.handlers)
    cap_handler = _ListHandler()
    lg_logger.addHandler(cap_handler)
    lg_logger.setLevel(logging.INFO)

    sess = GuardSession(guard, num_streams=1)
    sess.enable_telemetry(file_path=audit_file, interval_ms=10)
    try:
        # 1. Top-1 blocked token ("password") -> records top1_blocked event
        logits = np.zeros((v_sz,), dtype=np.float32)
        logits[by_b[b"password"]] = 15.0
        sess.apply(logits)

        # 2. External unlock -> records choreo_unlock event
        sess.unlock_rule("auth_drop")
        sess.flush_telemetry()

        ctrs = sess.telemetry_counters()
        assert ctrs.interventions_total == 1
        assert ctrs.choreo_unlocks_total == 1
        assert ctrs.dropped_events_total == 0
        prom = ctrs.to_prometheus_text()
        assert "bytelatch_interventions_total 1" in prom
        assert "bytelatch_choreo_unlocks_total 1" in prom

        # Verify structured JSON propagated to Python logging
        assert len(records) >= 2
        ev_kinds = [json.loads(r.getMessage())["event"] for r in records]
        assert "top1_blocked" in ev_kinds
        assert "choreo_unlock" in ev_kinds

        # Verify separate local JSONL audit file received the same events
        file_lines = [
            json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines()
        ]
        assert [x["event"] for x in file_lines] == ["top1_blocked", "choreo_unlock"]
    finally:
        sess.close()
        lg_logger.removeHandler(cap_handler)


def test_v05_prefix_depth_soft_penalty_and_choreo(tmp_path: Path) -> None:
    offsets, raw, v_sz, by_b = _make_bpe_csr()
    yml = (
        'version: "0.5"\n'
        "soft_penalty: 4.0\n"
        "block:\n"
        '  words: ["DROP TABLE"]\n'
        "require_prior:\n"
        "  - id: auth_pw\n"
        '    block: "password"\n'
        "    scope: external\n"
    )
    guard = RustGuard.from_yaml_and_vocab(yml, offsets, raw, vocab_size=v_sz, eos_token_id=0)
    assert abs(guard.soft_penalty - 4.0) < 1e-5

    # .lgb round-trip preserves soft_penalty and recomputes sparse prefix penalties
    reloaded = RustGuard.from_lgb_file(guard.save_lgb(tmp_path / "v05.lgb"))
    assert abs(reloaded.soft_penalty - 4.0) < 1e-5

    sess = GuardSession(reloaded, num_streams=1)
    logits = np.full((v_sz,), 10.0, dtype=np.float32)
    sess.apply(logits)
    # Full banned tokens -> hard -inf
    assert np.isneginf(logits[by_b[b"DROP TABLE"]])
    assert np.isneginf(logits[by_b[b"password"]])
    # Prefix stems "DROP" (4/10) and "pass" (4/8) -> smoothly penalized!
    assert logits[by_b[b"DROP"]] < 10.0
    assert logits[by_b[b"pass"]] < 10.0
    # Benign token "safe" -> untouched!
    assert logits[by_b[b"safe"]] == 10.0

    # Once `auth_pw` unlocks, soft penalty on "pass" disappears too!
    sess.unlock_rule("auth_pw")
    logits2 = np.full((v_sz,), 10.0, dtype=np.float32)
    sess.apply(logits2)
    assert logits2[by_b[b"pass"]] == 10.0
    assert logits2[by_b[b"password"]] == 10.0
    assert logits2[by_b[b"DROP"]] < 10.0  # base block still penalized


def test_regex_patterns_and_word_boundary_right_both() -> None:
    from bytelatch._rust import explain_policy_yaml

    yml = (
        'version: "0.6"\n'
        "block:\n"
        '  words: ["rm"]\n'
        '  patterns: ["sk-[a-z0-9]{4}"]\n'
        "  case_sensitive: false\n"
        "  word_boundary: both\n"
        "require_prior:\n"
        "  - id: auth_wire\n"
        '    prior: "AUTH_OK"\n'
        '    block_patterns: ["wire_[0-9]{3}"]\n'
        "    scope: output\n"
    )
    assert contains_banned_text(yml, "please run rm -rf")
    assert not contains_banned_text(yml, "please run rmdir")
    assert not contains_banned_text(yml, "please fill form ")
    assert contains_banned_text(yml, "token=sk-ab12!")
    assert not contains_banned_text(yml, "token=sk-ab123")

    diag = explain_policy_yaml(yml, "AUTH_OK token=sk-ab12! wire_999")
    assert diag["matched"] is True
    assert any(p["is_regex"] and p["source"] == "sk-[a-z0-9]{4}" for p in diag["matched_patterns"])
    assert len(diag["require_prior"]) == 1
    assert diag["require_prior"][0]["id"] == "auth_wire"
    assert diag["require_prior"][0]["prior_matched"] is True
    assert diag["require_prior"][0]["block_matched"] is True


def test_cli_explain_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import json

    from bytelatch.cli import main

    pol = tmp_path / "guard.yml"
    pol.write_text(
        'version: "0.6"\n'
        "block:\n"
        '  words: ["DROP TABLE"]\n'
        '  patterns: ["AKIA[0-9A-Z]{4}"]\n',
        encoding="utf-8",
    )
    rc = main(["explain", str(pol), "--text", "key AKIA1234", "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["matched"] is True
    assert out["matched_patterns"] == [{"source": "AKIA[0-9A-Z]{4}", "is_regex": True}]


def test_telemetry_policy_config_and_audit_context(tmp_path: Path) -> None:
    import json

    offsets, raw, v_sz, by_b = _make_bpe_csr()
    audit_file = tmp_path / "policy_audit.jsonl"
    yml = (
        'version: "0.6"\n'
        "block:\n"
        '  words: ["password"]\n'
        "telemetry:\n"
        "  log_level: warning\n"
        "  export_interval_ms: 25\n"
        f'  file_path: "{audit_file.as_posix()}"\n'
        "  otel:\n"
        "    enabled: false\n"
        '    service_name: "bytelatch-test"\n'
    )
    guard = RustGuard.from_yaml_and_vocab(yml, offsets, raw, vocab_size=v_sz, eos_token_id=0)
    assert len(guard.policy_sha256_16) == 32
    assert guard.telemetry_config["log_level"] == "warning"
    assert guard.telemetry_config["export_interval_ms"] == 25
    assert guard.telemetry_config["otel_service_name"] == "bytelatch-test"

    sess = GuardSession(guard, num_streams=1)
    exporter = sess.enable_telemetry()
    exporter.set_audit_context(trace_id="tr-123", tenant_id="acme")
    try:
        logits = np.zeros((v_sz,), dtype=np.float32)
        logits[by_b[b"password"]] = 12.0
        sess.apply(logits)
        exporter.emit_external_event("entropy_trip", {"source": "gpu_triton"})
        sess.flush_telemetry()

        lines = [json.loads(ln) for ln in audit_file.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 2
        for rec in lines:
            assert rec["policy_sha256_16"] == guard.policy_sha256_16
            assert rec["trace_id"] == "tr-123"
            assert rec["tenant_id"] == "acme"
    finally:
        sess.close()
