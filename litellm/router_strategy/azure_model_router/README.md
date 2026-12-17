# Azure model router (Microsoft Foundry Rank)

Choose a model for each prompt with the Microsoft Foundry Rank API. You keep your models on any provider, point the
router at a Foundry project, and every request is served by the model Rank ranks best for that request's content and
settings. Rank only decides. The request is sent through the chosen model's own provider, endpoint, and credentials,
and Rank never sees those credentials.

## 1. Set your Foundry project

Copy the project endpoint and key from your Microsoft Foundry project.

```bash
export AZURE_MODEL_ROUTER_PROJECT_ENDPOINT="https://<resource>.services.ai.azure.com/api/projects/<project>"
export AZURE_MODEL_ROUTER_API_KEY="<foundry project key>"
```

Leave `AZURE_MODEL_ROUTER_API_KEY` unset to sign in with Entra ID (`DefaultAzureCredential`) instead.

## 2. Create your router

```python
import asyncio
import os

from litellm import Router

AZURE = {"api_base": os.environ["AZURE_API_BASE"], "api_key": os.environ["AZURE_API_KEY"], "api_version": "2025-04-01-preview"}

azure_model_router_config = {
    "project_endpoint": os.environ["AZURE_MODEL_ROUTER_PROJECT_ENDPOINT"],
    "api_key": os.environ["AZURE_MODEL_ROUTER_API_KEY"],
    "return_raw_model_name": True,
    "routing_config": {
        "models": ["gpt-5.1", "gpt-5.2", "gpt-oss-120b"],
        "mode": "balanced",
        "max_candidate": 2,
    },
}

router = Router(
    model_list=[
        {"model_name": "gpt-5.1", "litellm_params": {"model": "azure/gpt-5.1", **AZURE}},
        {"model_name": "gpt-5.2", "litellm_params": {"model": "azure/gpt-5.2", **AZURE}},
        {"model_name": "gpt-oss-120b", "litellm_params": {"model": "azure/gpt-oss-120b", **AZURE}},
        {
            "model_name": "azure-router",
            "litellm_params": {
                "model": "auto_router/azure_model_router",
                "azure_model_router_config": azure_model_router_config,
                "azure_model_router_default_model": "gpt-5.1",
            },
        },
    ]
)


async def main():
    response = await router.acompletion(
        model="azure-router",
        messages=[{"role": "user", "content": "What is 2+2?"}],
    )
    print("Selected model:", response.model)
    print(response.choices[0].message.content)


if __name__ == "__main__":
    asyncio.run(main())
```

Call `azure-router` from your application. Rank chooses among the listed models for every request. If Rank cannot
answer, the router uses `gpt-5.1`, the default model.

The same entry works in a proxy `config.yaml`, where applications call `azure-router` through `/v1/chat/completions`,
`/v1/responses`, or `/v1/messages`.

```yaml
model_list:
  - model_name: azure-router
    litellm_params:
      model: auto_router/azure_model_router
      azure_model_router_default_model: gpt-5.1
      azure_model_router_config:
        return_raw_model_name: true
        routing_config:
          mode: balanced
          max_candidate: 2
```

## 3. Settings

`azure_model_router_config` holds the connection, LiteLLM-side settings, and Rank's own `routing_config`.

| Field | Default | Meaning |
|---|---|---|
| `project_endpoint` | `AZURE_MODEL_ROUTER_PROJECT_ENDPOINT` | Foundry project endpoint. Accepts `os.environ/...` |
| `api_key` | `AZURE_MODEL_ROUTER_API_KEY` | Foundry key. Accepts `os.environ/...`. Without a key, Entra ID is used |
| `routing_config` | `{}` | Sent to Rank as its `routing_config`, see below |
| `default_model` | none | Same as `azure_model_router_default_model`, used whenever Rank cannot answer |
| `timeout` | `3` | Seconds to wait for Rank |
| `return_raw_model_name` | `false` | Return the selected model in `response.model` instead of the router name |

`routing_config` uses Rank's field names and limits.

| Field | Default | Meaning |
|---|---|---|
| `models` | every rankable model group | Model group names or Rank model IDs Rank may choose from |
| `mode` | `balanced` | `quality`, `balanced`, or `cost` |
| `max_candidate` | `1` | How many ranked candidates Rank returns, 1 to 3. The first serves the request, the others are its failover |
| `require_parameters` | `not litellm.drop_params` | Skip models that cannot honor every request parameter |
| `session_affinity` | none | `{"strategy": "adaptive"}` or `{"strategy": "none"}` |

## 4. Change the routing for one request

Send a `routing_config` under `azure_model_router` in the request metadata. Its fields replace the configured ones for
that request only, and `models` can only narrow the configured list. The endpoint and key cannot be changed per
request, and invalid values return a 400.

```python
response = await router.acompletion(
    model="azure-router",
    messages=[{"role": "user", "content": "Summarise this contract."}],
    metadata={"azure_model_router": {"routing_config": {"mode": "quality", "models": ["gpt-5.2"]}}},
)
```

Through the proxy, send the same `metadata` field in the request body. On `/v1/messages` and `/v1/responses`, use
`litellm_metadata`, because `metadata` is a provider field there.

### Adaptive session affinity

Rank keeps no session state. It reads the conversation history in each request, and each request carries its own
`session_affinity`: `{"strategy": "adaptive"}` on every turn, plus `previous_outcome` from the second turn on. The
outcome names the model that actually served the previous turn (including a fallback), when that inference started,
and its final usage object copied unchanged. Omit `previous_outcome` on the first turn or when the previous turn
failed.

```python
messages, previous_outcome = [], None
for question in questions:
    messages.append({"role": "user", "content": question})
    session_affinity = {"strategy": "adaptive"}
    if previous_outcome is not None:
        session_affinity["previous_outcome"] = previous_outcome
    started_at = int(time.time())
    response = await router.acompletion(
        model="azure-router",
        messages=messages,
        metadata={"azure_model_router": {"routing_config": {"session_affinity": session_affinity}}},
    )
    messages.append({"role": "assistant", "content": response.choices[0].message.content})
    previous_outcome = {
        "served_model": response.model,
        "started_at": started_at,
        "usage": response.usage.model_dump(exclude_none=True),
    }
```

`served_model` may be the model group name, the Rank model ID, or the provider model name in `response.model`, such
as `gpt-5.1-2025-11-13`, and is sent to Rank as the Rank model ID. Rank's affinity decision for the first candidate
(`initialize`, `retain`, or `switch`) is logged as `azure_model_router_affinity_decision`. A `strategy` can also be set
in the configured `routing_config` as a default for every request, but `previous_outcome` is only accepted per
request.

## 5. Which models Rank can choose

Rank ranks the models in its catalog. List them with the project's `model_router:list_models` operation:

```bash
curl -s "$AZURE_MODEL_ROUTER_PROJECT_ENDPOINT/model_router:list_models?api-version=v1&limit=100" \
  -H "api-key: $AZURE_MODEL_ROUTER_API_KEY" \
  -H "Foundry-Features: Rank=V1Preview"
```

The response is `{"data": [{"model": "gpt-5.1"}, ...], "first_id": ..., "last_id": ..., "has_more": ...}`. When
`has_more` is true, request the next page with `&after=<last_id>`. `limit` accepts 1 to 100 and `order` accepts `asc`
or `desc`.

Each model group in your `model_list` is matched to a catalog model by the first of these names that the catalog
contains, so most deployments need no extra configuration. The router reads the catalog once, on the first routed
request, and keeps it for 24 hours. If the read fails, it tries again after 60 seconds and matches the derived names
in the meantime.

1. `model_info.azure_model_router_model`
2. `model_info.base_model` or `litellm_params.base_model`
3. `litellm_params.model` with provider, region, and vendor prefixes and version or date suffixes removed, so
   `bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0` becomes `claude-sonnet-4-5`
4. `model_name`

Model groups that do not match are not offered. When several groups match the same catalog model, the first one in
`model_list` is used. Without `routing_config.models`, proxy requests are only routed to model groups the caller's key
and team may already call.

## 6. Behavior

* The whole native request is sent to Rank as `payload`, so it can skip models that cannot handle it. Rank uses the
  fields it knows and ignores the rest. LiteLLM's own request settings (metadata, keys, proxy headers, retry and
  fallback settings) and `model` are never sent.
* The request is served by Rank's first choice. If it still fails after its retries, Rank's next candidates are
  tried in order, then the default model, then any fallbacks you configured. Rank is not called again.
* Rank timeouts, errors, and unknown choices are served by the default model.
* Rank reads no provider-side state, so send the conversation history in `messages` or `input` on every request.
* The routing decision is logged as `routing_decision` in the standard logging payload, so it reaches spend logs and
  every logging callback (OpenTelemetry, Langfuse, Datadog, custom callbacks). It records Rank's response:

  | Field | From Rank |
  |---|---|
  | `router_type` | `azure_model_router` |
  | `routed_model` | The model group that served the request |
  | `azure_model_router_rank_id` | `id` |
  | `azure_model_router_mode` | `mode` |
  | `azure_model_router_candidates` | `candidates[].model`, best first |
  | `azure_model_router_exclusions` | `exclusions[]` as model to `reason_code` |
  | `azure_model_router_affinity_decision` | `session_affinity.decision` (`initialize`, `retain`, `switch`, or `none`) |
  | `azure_model_router_fallback_reason` | Why the default model served the request, when Rank was not used |
