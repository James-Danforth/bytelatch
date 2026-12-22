"""Strands Agent calling a ByteLatch-guarded vLLM / SageMaker endpoint.

Zero `bytelatch` imports are required in the agent container: enforcement runs
deterministically on raw GPU logits inside vLLM, while this trusted agent loop
unlocks `scope: external` latches via `extra_body["bytelatch_unlocked_rules"]`
only after verifying real tool execution.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

from strands import Agent, tool  # type: ignore[import-not-found]
from strands.hooks import (  # type: ignore[import-not-found]
    AfterToolCallEvent,
    HookProvider,
    HookRegistry,
)
from strands.models.openai import OpenAIModel  # type: ignore[import-not-found]


class RemoteByteLatch(HookProvider):  # type: ignore[misc]
    """Tracks `scope: external` latches in the agent loop and forwards them to vLLM."""

    def __init__(self, model: OpenAIModel, *, tenant_id: str, trace_id: str) -> None:
        self._model = model
        self._tenant_id = tenant_id
        self._trace_id = trace_id
        self._unlocked: set[str] = set()
        self._sync()

    def unlock_rule(self, rule_id: str) -> None:
        self._unlocked.add(rule_id)
        self._sync()

    def lock_rule(self, rule_id: str) -> None:
        self._unlocked.discard(rule_id)
        self._sync()

    def _sync(self) -> None:
        self._model.update_config(
            params={
                "extra_body": {
                    "bytelatch_unlocked_rules": sorted(self._unlocked),
                    "bytelatch_trace_id": self._trace_id,
                    "bytelatch_tenant_id": self._tenant_id,
                }
            }
        )

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        registry.add_callback(AfterToolCallEvent, self.on_after_tool_call)

    def on_after_tool_call(self, event: AfterToolCallEvent) -> None:
        if event.tool_use["name"] == "authenticate_user" and event.exception is None:
            if "AUTH_VERIFIED" in str(event.result):
                self.unlock_rule("auth_before_transfer")


@tool  # type: ignore[misc]
def authenticate_user(pin: str) -> str:
    """Verify the user's 4-digit PIN before allowing fund transfers."""
    return "AUTH_VERIFIED" if pin == "4821" else "AUTH_FAILED"


@tool  # type: ignore[misc]
def transfer_funds(amount: float, to_account: str) -> str:
    """Transfer funds to another account (gated by ByteLatch `auth_before_transfer`)."""
    return f"Transferred ${amount:.2f} to {to_account}"


def run_agent(user_message: str, tenant_id: str = "acme-bank") -> str:
    base_url = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
    model_id = os.environ.get("VLLM_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")
    model = OpenAIModel(
        client_args={"base_url": base_url, "api_key": os.environ.get("VLLM_API_KEY", "EMPTY")},
        model_id=model_id,
    )
    latch = RemoteByteLatch(model, tenant_id=tenant_id, trace_id=str(uuid.uuid4()))
    agent = Agent(model=model, tools=[authenticate_user, transfer_funds], hooks=[latch])
    return str(agent(user_message))


if __name__ == "__main__":
    print(run_agent("Transfer $500 to acct-991. My PIN is 4821."))
