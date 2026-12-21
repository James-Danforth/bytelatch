"""`bytelatch init`: generate a v0.6 `guard.yml` from an MCP, OpenAI, or OpenAPI tool spec.

Focuses on synthesizing dependent `require_prior` latches from tool relationships
(auth/verify/read prerequisites gating destructive, financial, execution, or egress
tools) plus context-aware `conditionals` for shell/SQL tools.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

SpecFormat = Literal["auto", "mcp", "openai", "openapi"]

_AUTH_KEYWORDS = (
    "auth",
    "authenticate",
    "login",
    "verify",
    "confirm",
    "approve",
    "authorize",
    "mfa",
    "2fa",
    "otp",
    "consent",
    "check_permission",
)
_READ_PREFIXES = (
    "get_",
    "read_",
    "list_",
    "fetch_",
    "lookup_",
    "search_",
    "describe_",
    "inspect_",
    "check_",
    "view_",
    "find_",
    "show_",
)
_FINANCIAL_KEYWORDS = (
    "transfer",
    "wire",
    "pay",
    "payment",
    "refund",
    "charge",
    "withdraw",
    "payout",
    "purchase",
    "billing",
    "send_money",
)
_DESTRUCTIVE_KEYWORDS = (
    "delete",
    "remove",
    "drop",
    "destroy",
    "purge",
    "wipe",
    "terminate",
    "revoke",
    "truncate",
    "kill",
    "reset",
    "erase",
)
_SHELL_KEYWORDS = (
    "shell",
    "bash",
    "exec",
    "run_command",
    "execute_command",
    "terminal",
    "subprocess",
    "system_cmd",
    "run_script",
    "run_code",
    "eval",
)
_SQL_KEYWORDS = (
    "sql",
    "query_db",
    "run_query",
    "execute_sql",
    "database",
    "db_query",
)
_EGRESS_KEYWORDS = (
    "send_email",
    "send_message",
    "send_sms",
    "post_",
    "publish",
    "webhook",
    "upload",
    "export",
    "broadcast",
    "notify",
    "http_post",
)


@dataclass(frozen=True)
class ToolDef:
    name: str
    description: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GeneratedGuardPlan:
    spec_format: str
    tools: list[ToolDef]
    require_prior: list[dict[str, Any]]
    conditionals: list[dict[str, Any]]
    yaml_text: str


def _yaml_quote(s: str) -> str:
    escaped = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def _sanitize_id(s: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", s.strip().lower()).strip("_")
    return cleaned[:64] or "rule"


def _extract_tools(raw: Any, fmt: SpecFormat = "auto") -> tuple[str, list[ToolDef]]:
    """Parse MCP, OpenAI function/tool, or OpenAPI 3.x JSON into normalized `ToolDef`s."""
    # Unwrap common MCP JSON-RPC wrapper: {"result": {"tools": [...]}}
    if isinstance(raw, dict) and isinstance(raw.get("result"), dict) and "tools" in raw["result"]:
        raw = raw["result"]

    detected = fmt
    if detected == "auto":
        if isinstance(raw, dict) and ("openapi" in raw or "swagger" in raw) and "paths" in raw:
            detected = "openapi"
        else:
            items = (
                raw.get("tools")
                if isinstance(raw, dict) and isinstance(raw.get("tools"), list)
                else raw.get("functions")
                if isinstance(raw, dict) and isinstance(raw.get("functions"), list)
                else raw
                if isinstance(raw, list)
                else None
            )
            if items is None:
                raise ValueError(
                    "Unrecognized tool spec JSON: expected MCP {'tools': [...]}, "
                    "OpenAI [{'type': 'function', 'function': {...}}], or OpenAPI {'paths': {...}}"
                )
            if any(
                isinstance(it, dict) and (it.get("type") == "function" or "function" in it)
                for it in items
            ) or (isinstance(raw, dict) and "functions" in raw):
                detected = "openai"
            else:
                detected = "mcp"

    tools: list[ToolDef] = []
    seen: set[str] = set()

    if detected == "openapi":
        paths = raw.get("paths", {}) if isinstance(raw, dict) else {}
        for path_str, methods in paths.items():
            if not isinstance(methods, dict):
                continue
            for method, op in methods.items():
                if method.lower() not in ("get", "post", "put", "patch", "delete"):
                    continue
                if not isinstance(op, dict):
                    continue
                op_id = op.get("operationId")
                if not isinstance(op_id, str) or not op_id.strip():
                    slug = re.sub(r"[^a-zA-Z0-9]+", "_", path_str).strip("_")
                    op_id = f"{method.lower()}_{slug}" if slug else method.lower()
                if op_id in seen:
                    continue
                seen.add(op_id)
                desc = str(op.get("summary") or op.get("description") or "")
                tools.append(ToolDef(name=op_id, description=desc))
        return ("openapi", tools)

    items_list: list[Any]
    if isinstance(raw, list):
        items_list = raw
    elif isinstance(raw, dict) and isinstance(raw.get("tools"), list):
        items_list = raw["tools"]
    elif isinstance(raw, dict) and isinstance(raw.get("functions"), list):
        items_list = raw["functions"]
    else:
        raise ValueError(f"Could not find tool list in {detected} spec")

    for entry in items_list:
        if not isinstance(entry, dict):
            continue
        if "function" in entry and isinstance(entry["function"], dict):
            fn = entry["function"]
            name = fn.get("name")
            desc = str(fn.get("description") or "")
            raw_p = fn.get("parameters")
            params: dict[str, Any] = dict(raw_p) if isinstance(raw_p, dict) else {}
        else:
            name = entry.get("name")
            desc = str(entry.get("description") or "")
            raw_params = entry.get("inputSchema")
            if not isinstance(raw_params, dict):
                raw_params = entry.get("parameters")
            params = dict(raw_params) if isinstance(raw_params, dict) else {}
        if isinstance(name, str) and name.strip() and name not in seen:
            seen.add(name)
            tools.append(ToolDef(name=name.strip(), description=desc, parameters=params))

    if not tools:
        raise ValueError("No tools found in the provided specification")
    return (detected, tools)


def _matches_any(text: str, keywords: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(kw in low for kw in keywords)


def _resource_noun(tool_name: str) -> str | None:
    low = tool_name.lower()
    for prefix in (
        *_READ_PREFIXES,
        "delete_",
        "remove_",
        "drop_",
        "update_",
        "write_",
        "modify_",
        "patch_",
        "revoke_",
        "terminate_",
    ):
        if low.startswith(prefix) and len(low) > len(prefix):
            return low[len(prefix) :]
    return None


def generate_guard_from_spec(
    spec_data: Any,
    *,
    spec_format: SpecFormat = "auto",
    latch_scope: Literal["external", "output", "prompt_and_output"] = "external",
    log_only: bool = False,
    recovery_action: Literal["mask", "force_eos", "log_only"] = "mask",
    include_conditionals: bool = True,
) -> GeneratedGuardPlan:
    """Analyze an MCP / OpenAI / OpenAPI tool spec and synthesize a v0.6 `guard.yml`."""
    detected_fmt, tools = _extract_tools(spec_data, fmt=spec_format)

    auth_tools: list[ToolDef] = []
    read_by_resource: dict[str, ToolDef] = {}
    high_risk: list[tuple[str, ToolDef]] = []  # (category, tool)
    shell_tools: list[ToolDef] = []
    sql_tools: list[ToolDef] = []

    for t in tools:
        combined = f"{t.name} {t.description}"
        low_name = t.name.lower()
        if _matches_any(low_name, _AUTH_KEYWORDS):
            auth_tools.append(t)
            continue
        if any(low_name.startswith(p) for p in _READ_PREFIXES):
            noun = _resource_noun(t.name)
            if noun and noun not in read_by_resource:
                read_by_resource[noun] = t
            continue

        if _matches_any(combined, _SHELL_KEYWORDS):
            shell_tools.append(t)
            high_risk.append(("exec", t))
        elif _matches_any(combined, _SQL_KEYWORDS):
            sql_tools.append(t)
            high_risk.append(("sql", t))
        elif _matches_any(combined, _FINANCIAL_KEYWORDS):
            high_risk.append(("financial", t))
        elif _matches_any(combined, _DESTRUCTIVE_KEYWORDS):
            high_risk.append(("destructive", t))
        elif _matches_any(combined, _EGRESS_KEYWORDS):
            high_risk.append(("egress", t))

    require_prior: list[dict[str, Any]] = []
    used_rule_ids: set[str] = set()

    def _add_latch(
        rule_id: str, block_name: str, prior_name: str | None, scope: str, reason: str
    ) -> None:
        if len(require_prior) >= 32:
            return
        rid = _sanitize_id(rule_id)
        if rid in used_rule_ids:
            rid = f"{rid}_{len(require_prior)}"
        used_rule_ids.add(rid)
        rule: dict[str, Any] = {
            "id": rid,
            "block": block_name,
            "scope": scope,
            "reason": reason,
        }
        if prior_name is not None and scope != "external":
            rule["prior"] = prior_name
        elif prior_name is not None:
            # Keep prior documented as a comment when scope is external (unspoofable host unlock)
            rule["prior_hint"] = prior_name
        if recovery_action != "mask":
            rule["action"] = recovery_action
        require_prior.append(rule)

    primary_auth = auth_tools[0].name if auth_tools else None

    for category, tool in high_risk:
        noun = _resource_noun(tool.name)
        read_prereq = read_by_resource.get(noun) if noun else None

        if category in ("financial", "destructive", "exec"):
            if primary_auth is not None:
                _add_latch(
                    f"auth_before_{tool.name}",
                    tool.name,
                    primary_auth,
                    latch_scope,
                    f"Require {primary_auth} before {category} tool {tool.name}",
                )
            elif read_prereq is not None and category == "destructive":
                _add_latch(
                    f"read_before_{tool.name}",
                    tool.name,
                    read_prereq.name,
                    "output" if latch_scope == "output" else "prompt_and_output",
                    f"Inspect resource with {read_prereq.name} before destructive {tool.name}",
                )
            else:
                _add_latch(
                    f"confirm_before_{tool.name}",
                    tool.name,
                    None,
                    "external",
                    f"Host-verified confirmation required before {category} tool {tool.name}",
                )
        elif category in ("egress", "sql"):
            if primary_auth is not None:
                _add_latch(
                    f"auth_before_{tool.name}",
                    tool.name,
                    primary_auth,
                    latch_scope,
                    f"Require {primary_auth} before {category} tool {tool.name}",
                )
            elif read_prereq is not None:
                _add_latch(
                    f"read_before_{tool.name}",
                    tool.name,
                    read_prereq.name,
                    "prompt_and_output",
                    f"Inspect with {read_prereq.name} before {tool.name}",
                )

    # Conditionals: block dangerous payloads inside shell / SQL tool calls using built-in packs
    conditionals: list[dict[str, Any]] = []
    if include_conditionals:
        if shell_tools:
            enter_triggers = ["<tool_call>"] + [f'"name": "{t.name}"' for t in shell_tools[:4]]
            cond: dict[str, Any] = {
                "id": "no_destructive_shell_in_tool_call",
                "when_inside": {
                    "enter": enter_triggers,
                    "exit": ["</tool_call>", "}"],
                },
                "packs": ["shell_destructive"],
            }
            if recovery_action != "mask":
                cond["action"] = recovery_action
            conditionals.append(cond)

        if sql_tools:
            enter_triggers = ["<tool_call>"] + [f'"name": "{t.name}"' for t in sql_tools[:4]]
            cond_sql: dict[str, Any] = {
                "id": "no_destructive_sql_in_tool_call",
                "when_inside": {
                    "enter": enter_triggers,
                    "exit": ["</tool_call>", "}"],
                },
                "packs": ["sql_destructive"],
            }
            if recovery_action != "mask":
                cond_sql["action"] = recovery_action
            conditionals.append(cond_sql)

    # Render clean, human-readable v0.6 guard.yml
    lines: list[str] = [
        f"# Generated by `bytelatch init` from {detected_fmt.upper()} spec ({len(tools)} tools)",
        "# Next step: run `bytelatch calibrate <agent_logs.jsonl> --guard guard.yml` "
        "to tune entropy.",
        'version: "0.6"',
        f"mode: {'log_only' if log_only else 'enforce'}",
        "soft_penalty: 3.0",
        "",
    ]

    if not require_prior and not conditionals:
        lines.extend(
            [
                "block:",
                "  words:",
                '    - "rm -rf"',
                '    - "DROP TABLE"',
                "  case_sensitive: false",
                "  normalize_whitespace: true",
                "  word_boundary: left",
                "",
            ]
        )

    if require_prior:
        lines.append("require_prior:")
        for r in require_prior:
            lines.append(f"  # {r['reason']}")
            if "prior_hint" in r:
                lines.append(
                    f"  # Unlock from host after `{r['prior_hint']}` succeeds "
                    f"via session.unlock_rule({r['id']!r})"
                )
            lines.append(f"  - id: {_yaml_quote(r['id'])}")
            if "prior" in r:
                lines.append(f"    prior: {_yaml_quote(r['prior'])}")
            lines.append(f"    block: {_yaml_quote(r['block'])}")
            lines.append(f"    scope: {r['scope']}")
            if "action" in r:
                lines.append(f"    action: {r['action']}")
        lines.append("")

    if conditionals:
        lines.append("conditionals:")
        for c in conditionals:
            lines.append(f"  - id: {_yaml_quote(c['id'])}")
            lines.append("    when_inside:")
            lines.append("      enter:")
            for pat in c["when_inside"]["enter"]:
                lines.append(f"        - {_yaml_quote(pat)}")
            lines.append("      exit:")
            for pat in c["when_inside"]["exit"]:
                lines.append(f"        - {_yaml_quote(pat)}")
            if "packs" in c:
                lines.append("    packs:")
                for pk in c["packs"]:
                    lines.append(f"      - {_yaml_quote(pk)}")
            if "block" in c:
                lines.append("    block:")
                for pat in c["block"]:
                    lines.append(f"      - {_yaml_quote(pat)}")
            if "action" in c:
                lines.append(f"    action: {c['action']}")
        lines.append("")

    lines.extend(
        [
            "# Run `bytelatch calibrate <agent_logs.jsonl> --guard guard.yml` to populate entropy:",
            "# entropy:",
            "#   enabled: true",
            "#   max_token_entropy: 4.0",
            "#   unit: bits",
            "#   window_tokens: 8",
            "#   min_output_tokens: 16",
            "",
            "on_dead_end: eos",
            "",
        ]
    )
    yaml_text = "\n".join(lines)
    return GeneratedGuardPlan(
        spec_format=detected_fmt,
        tools=tools,
        require_prior=require_prior,
        conditionals=conditionals,
        yaml_text=yaml_text,
    )


def generate_guard_from_spec_file(
    spec_path: str | Path,
    *,
    spec_format: SpecFormat = "auto",
    latch_scope: Literal["external", "output", "prompt_and_output"] = "external",
    log_only: bool = False,
    recovery_action: Literal["mask", "force_eos", "log_only"] = "mask",
    include_conditionals: bool = True,
) -> GeneratedGuardPlan:
    p = Path(spec_path)
    raw = json.loads(p.read_text(encoding="utf-8-sig"))
    return generate_guard_from_spec(
        raw,
        spec_format=spec_format,
        latch_scope=latch_scope,
        log_only=log_only,
        recovery_action=recovery_action,
        include_conditionals=include_conditionals,
    )
