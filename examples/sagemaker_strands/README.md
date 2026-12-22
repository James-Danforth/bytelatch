# AWS SageMaker vLLM + Strands Agents (and OpenAI SDK / LangGraph)

This example shows how to deploy ByteLatch on an **AWS SageMaker Real-Time Endpoint (vLLM)** and control `scope: external` tool latches from a **Strands Agent** (or any OpenAI-compatible client such as `openai`, LangGraph, or CrewAI) with **zero `bytelatch` runtime dependency in the agent container**.

## Architecture

1. **Inference Layer (SageMaker vLLM DLC + `bytelatch`):** Enforces `block`, `conditionals`, `require_prior`, `soft_penalty`, and `entropy` directly on GPU logits before sampling in zero-host-sync Triton kernels.
2. **Agent Layer (Bedrock AgentCore Runtime / ECS / Lambda):** Executes real tools (e.g., `authenticate_user()`) and passes unlocked `scope: external` rule IDs + audit correlation IDs in `extra_body` on subsequent turns.

## Deploying on SageMaker

### Option A — Thin Custom ECR Image (Recommended for Air-Gapped / Enterprise VPCs)
Use the included `Dockerfile` (extends the official AWS SageMaker vLLM DLC image with `pip install bytelatch` and `guard.yml`). Because ByteLatch registers the `vllm.logits_processors` entry point, vLLM auto-discovers `ByteLatchProcessor` when `BYTELATCH_POLICY` is set.

### Option B — Default AWS DLC Image + `model.tar.gz`
Include `guard.yml` and a `requirements.txt` containing `bytelatch` in your S3 model artifact (`s3://bucket/model/code/requirements.txt`), and set:
- `BYTELATCH_POLICY=/opt/ml/model/guard.yml`
- `BYTELATCH_REQUIRED=1`

## Calling from Any OpenAI-Compatible Client (OpenAI SDK / LangGraph)

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

# Turn 1 (locked): `transfer_funds` is hard-masked on GPU
resp = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Transfer $500 to acct-991."}],
    extra_body={
        "bytelatch_unlocked_rules": [],
        "bytelatch_trace_id": "trace-001",
        "bytelatch_tenant_id": "acme-bank",
    },
)

# Turn 2 (after host verifies authenticate_user()): unlock `auth_before_transfer`
resp2 = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[...],
    extra_body={
        "bytelatch_unlocked_rules": ["auth_before_transfer"],
        "bytelatch_trace_id": "trace-001",
        "bytelatch_tenant_id": "acme-bank",
    },
)
```

See `strands_agent.py` for the full Strands `HookProvider` (`AfterToolCallEvent`) implementation.
