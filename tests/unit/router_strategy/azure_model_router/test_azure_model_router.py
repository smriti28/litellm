import json
from collections.abc import Callable, Mapping, Sequence
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.router_strategy.azure_model_router.azure_model_router import AzureModelRouter, rankable_model_groups
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

PROJECT: Final = "https://example.services.ai.azure.com/api/projects/demo"
RANK_URL: Final = f"{PROJECT}/model_router:rank"
CATALOG_URL: Final = f"{PROJECT}/model_router:list_models"
DOWN_URL: Final = "https://down.example.com"
CATALOG: Final = ("gpt-5.1", "gpt-5.2", "gpt-oss-120b", "claude-sonnet-4-5", "DeepSeek-V3.2")
HELLO: Final = [{"role": "user", "content": "Prove there are infinitely many primes."}]


@pytest.fixture(autouse=True)
def respx_interceptable_httpx_client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


def deployment(name: str, model: str, **model_info: object) -> dict[str, object]:
    return {
        "model_name": name,
        "litellm_params": {"model": model, "api_key": "provider-key", "mock_response": name},
        "model_info": model_info,
    }


def llm_router(
    routing_config: Mapping[str, object] | None = None, *, strong_fails: bool = False, **config: object
) -> litellm.Router:
    strong: Final = (
        {
            "model_name": "strong",
            "litellm_params": {"model": "azure/gpt-5.2", "api_key": "provider-key", "api_base": DOWN_URL},
        }
        if strong_fails
        else deployment("strong", "azure/gpt-5.2")
    )
    return litellm.Router(
        num_retries=0,
        model_list=[
            deployment("fast", "azure/team-a-deployment", base_model="gpt-5.1"),
            strong,
            deployment("oss", "azure_ai/gpt-oss-120b"),
            deployment("embeddings", "azure/text-embedding-3-large"),
            {
                "model_name": "route",
                "litellm_params": {
                    "model": "auto_router/azure_model_router",
                    "azure_model_router_default_model": "fast",
                    "azure_model_router_config": {
                        "project_endpoint": PROJECT,
                        "api_key": "rank-key",
                        **({"routing_config": routing_config} if routing_config is not None else {}),
                        **config,
                    },
                },
            },
        ],
    )


def mock_foundry(rank: httpx.Response | Callable[[Mapping[str, object]], Sequence[str]]) -> list[Mapping[str, object]]:
    """Serve the catalog and Rank; returns the Rank request bodies."""
    bodies: Final[list[Mapping[str, object]]] = []
    respx.get(url__startswith=CATALOG_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [{"model": m} for m in CATALOG],
                "first_id": CATALOG[0],
                "last_id": CATALOG[-1],
                "has_more": False,
            },
        )
    )

    def answer(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        bodies.append(body)
        assert request.headers["api-key"] == "rank-key"
        assert request.headers["foundry-features"] == "Rank=V1Preview"
        if isinstance(rank, httpx.Response):
            return rank
        affinity: Final = body["routing_config"].get("session_affinity")
        return httpx.Response(
            200,
            json={
                "id": "rank-1",
                "candidates": [{"rank": i + 1, "model": m} for i, m in enumerate(rank(body))],
                **({"session_affinity": {"strategy": affinity["strategy"], "decision": "retain"}} if affinity else {}),
            },
        )

    respx.post(url__startswith=RANK_URL).mock(side_effect=answer)
    return bodies


def first(*models: str) -> Callable[[Mapping[str, object]], Sequence[str]]:
    return lambda _body: models


def content(response: object) -> object:
    return response.choices[0].message.content  # pyright: ignore[reportAttributeAccessIssue]  # non-streaming response


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        (deployment("a", "azure/gpt-5.2"), "gpt-5.2"),
        (deployment("a", "azure/prod-east", base_model="gpt-5.1"), "gpt-5.1"),
        (deployment("a", "anthropic/claude-sonnet-4-5-20250929"), "claude-sonnet-4-5"),
        (deployment("a", "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0"), "claude-sonnet-4-5"),
        (deployment("a", "vertex_ai/claude-sonnet-4-5@20250929"), "claude-sonnet-4-5"),
        (deployment("a", "azure_ai/deepseek-v3.2"), "DeepSeek-V3.2"),
        (deployment("a", "azure/x", azure_model_router_model="gpt-oss-120b"), "gpt-oss-120b"),
    ],
)
def test_provider_model_strings_map_to_rank_ids(entry: Mapping[str, object], expected: str) -> None:
    assert rankable_model_groups([entry], {m.lower(): m for m in CATALOG}) == {expected: "a"}


@pytest.mark.asyncio
@respx.mock
async def test_chat_request_is_served_by_the_model_rank_puts_first() -> None:
    bodies: Final = mock_foundry(first("gpt-oss-120b", "gpt-5.2"))

    response: Final = await llm_router({"mode": "cost"}).acompletion(
        model="route", messages=HELLO, temperature=0.2, metadata={"trace": "t-1"}
    )

    assert content(response) == "oss"
    assert bodies == [
        {
            "payload_format": "chat_completions",
            "routing_config": {
                "models": ["gpt-5.1", "gpt-5.2", "gpt-oss-120b"],
                "mode": "cost",
                "require_parameters": True,
            },
            "payload": {"messages": HELLO, "temperature": 0.2, "stream": False},
        }
    ]


@pytest.mark.asyncio
@respx.mock
async def test_the_whole_native_request_reaches_rank_without_litellm_kwargs() -> None:
    bodies: Final = mock_foundry(first("gpt-5.2"))

    _ = await llm_router().acompletion(
        model="route",
        messages=HELLO,
        verbosity="low",
        provider_extension={"region": "eu"},
        metadata={"trace": "t-1"},
        num_retries=0,
    )

    assert bodies[0]["payload"] == {
        "messages": HELLO,
        "verbosity": "low",
        "provider_extension": {"region": "eu"},
        "stream": False,
    }


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("endpoint", ["anthropic_messages", "aresponses"])
async def test_messages_and_responses_requests_are_ranked_in_their_native_format(endpoint: str) -> None:
    bodies: Final = mock_foundry(first("gpt-5.2"))
    proxy: Final = llm_router()

    if endpoint == "anthropic_messages":
        message: Final = await proxy.aanthropic_messages(
            model="route", messages=HELLO, max_tokens=16, system="Be brief."
        )
        served = message["content"][0]["text"]  # pyright: ignore[reportIndexIssue]  # non-streaming response
        expected_payload = {"messages": HELLO, "max_tokens": 16, "system": "Be brief."}
    else:
        reply: Final = await proxy.aresponses(model="route", input="Why is the sky blue?", instructions="Be brief.")
        served = reply.output[0].content[0].text  # pyright: ignore[reportAttributeAccessIssue]  # non-streaming response
        expected_payload = {"input": "Why is the sky blue?", "instructions": "Be brief."}

    assert served == "strong"
    assert bodies[0]["payload_format"] == {"anthropic_messages": "messages", "aresponses": "responses"}[endpoint]
    assert bodies[0]["payload"] == expected_payload


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize(
    ("ranked", "served"),
    [(("gpt-5.2", "gpt-oss-120b"), "oss"), (("gpt-5.2",), "fast")],
    ids=["by_the_next_candidate", "by_the_default_model"],
)
async def test_a_failing_rank_pick_is_served(ranked: Sequence[str], served: str) -> None:
    bodies: Final = mock_foundry(first(*ranked))
    down: Final = respx.post(url__startswith=DOWN_URL).mock(return_value=httpx.Response(500, json={"error": {}}))

    response: Final = await llm_router(strong_fails=True).acompletion(model="route", messages=HELLO)

    assert content(response) == served
    assert down.call_count == 1
    assert len(bodies) == 1


@pytest.mark.asyncio
@respx.mock
async def test_the_catalog_is_read_once_and_a_new_deployment_is_still_offered() -> None:
    bodies: Final = mock_foundry(first("gpt-5.2"))
    router: Final = llm_router()
    strategy: Final[AzureModelRouter] = router.registry().plugins("azure_model_router")["route"][0].strategy

    for _ in range(3):
        _ = await strategy.async_pre_routing_hook("route", {}, HELLO, call_type="acompletion")
    router.model_list.append(deployment("sonnet", "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0"))
    _ = await strategy.async_pre_routing_hook("route", {}, HELLO, call_type="acompletion")

    catalog_reads: Final = [call for call in respx.calls if "list_models" in str(call.request.url)]
    assert len(catalog_reads) == 1
    assert "claude-sonnet-4-5" not in bodies[2]["routing_config"]["models"]  # pyright: ignore[reportIndexIssue]  # JSON body
    assert "claude-sonnet-4-5" in bodies[3]["routing_config"]["models"]  # pyright: ignore[reportIndexIssue]  # JSON body


@pytest.mark.asyncio
@respx.mock
async def test_max_candidate_reaches_rank_and_every_candidate_is_recorded() -> None:
    bodies: Final = mock_foundry(first("gpt-5.2", "gpt-oss-120b"))
    strategy: Final[AzureModelRouter] = (
        llm_router({"max_candidate": 2}).registry().plugins("azure_model_router")["route"][0].strategy
    )

    routed: Final = await strategy.async_pre_routing_hook("route", {}, HELLO, call_type="acompletion")

    assert bodies[0]["routing_config"]["max_candidate"] == 2  # pyright: ignore[reportIndexIssue]  # JSON body
    assert routed is not None
    assert routed.model == "strong"
    assert routed.routing_decision is not None
    assert routed.routing_decision["azure_model_router_candidates"] == ("gpt-5.2", "gpt-oss-120b")


@pytest.mark.asyncio
@respx.mock
async def test_session_affinity_and_previous_outcome_reach_rank_with_rank_model_ids() -> None:
    bodies: Final = mock_foundry(first("gpt-5.2"))
    strategy: Final[AzureModelRouter] = (
        llm_router({"session_affinity": {"strategy": "adaptive"}})
        .registry()
        .plugins("azure_model_router")["route"][0]
        .strategy
    )
    outcome: Final = {
        "served_model": "gpt-5.2-2025-12-11",
        "started_at": 1797370000,
        "usage": {"prompt_tokens": 120, "completion_tokens": 40},
    }
    request: Final[dict[str, object]] = {
        "metadata": {"azure_model_router": {"routing_config": {"session_affinity": {"previous_outcome": outcome}}}}
    }

    routed: Final = await strategy.async_pre_routing_hook("route", request, HELLO, call_type="acompletion")

    assert bodies[0]["routing_config"]["session_affinity"] == {  # pyright: ignore[reportIndexIssue]  # JSON body
        "strategy": "adaptive",
        "previous_outcome": {**outcome, "served_model": "gpt-5.2"},
    }
    assert routed is not None
    assert routed.routing_decision is not None
    assert routed.routing_decision["azure_model_router_affinity_decision"] == "retain"


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize(
    ("rank", "reason"),
    [
        (httpx.Response(503, json={"error": {"code": "ranking_not_available"}}), "rank returned HTTP 503"),
        (first("gpt-6-sol"), "rank returned a model outside the offered pool"),
        (first(), "rank returned no candidates"),
    ],
)
async def test_rank_failures_are_served_by_the_default_model(
    rank: httpx.Response | Callable[[Mapping[str, object]], Sequence[str]], reason: str
) -> None:
    _ = mock_foundry(rank)
    proxy: Final = llm_router()
    strategy: Final[AzureModelRouter] = proxy.registry().plugins("azure_model_router")["route"][0].strategy

    routed: Final = await strategy.async_pre_routing_hook("route", {}, HELLO, call_type="acompletion")
    response: Final = await proxy.acompletion(model="route", messages=HELLO)

    assert routed is not None
    assert routed.model == "fast"
    assert routed.routing_decision == {
        "router_type": "azure_model_router",
        "router_model_name": "route",
        "routed_model": "fast",
        "cause": "default_fallback",
        "azure_model_router_mode": "balanced",
        "azure_model_router_fallback_reason": reason,
    }
    assert content(response) == "fast"


@pytest.mark.asyncio
@respx.mock
async def test_a_responses_follow_up_is_ranked_on_its_own_history() -> None:
    bodies: Final = mock_foundry(first("gpt-5.2"))
    history: Final = [
        {"role": "user", "content": "Explain adaptive caching."},
        {"role": "assistant", "content": "It adapts what it caches based on usage."},
        {"role": "user", "content": "Give one example."},
    ]

    reply: Final = await llm_router().aresponses(model="route", input=history, previous_response_id="resp_1")

    assert reply.output[0].content[0].text == "strong"  # pyright: ignore[reportAttributeAccessIssue]  # non-streaming
    assert bodies[0]["payload"] == {"input": history, "previous_response_id": "resp_1"}


@pytest.mark.asyncio
@respx.mock
async def test_models_accepts_model_group_names_and_rank_ids() -> None:
    bodies: Final = mock_foundry(first("gpt-5.2"))

    _ = await llm_router({"models": ["strong", "gpt-oss-120b"]}).acompletion(model="route", messages=HELLO)

    assert bodies[0]["routing_config"]["models"] == ["gpt-5.2", "gpt-oss-120b"]  # pyright: ignore[reportIndexIssue]  # JSON body


@pytest.mark.asyncio
@respx.mock
async def test_request_routing_config_overrides_the_mode_and_narrows_the_models_for_one_request() -> None:
    bodies: Final = mock_foundry(first("gpt-5.2"))
    proxy: Final = llm_router({"mode": "quality", "models": ["fast", "strong"]})

    _ = await proxy.acompletion(
        model="route",
        messages=HELLO,
        metadata={"azure_model_router": {"routing_config": {"mode": "cost", "models": ["strong", "oss"]}}},
    )
    _ = await proxy.acompletion(model="route", messages=HELLO)

    assert [(b["routing_config"]["mode"], b["routing_config"]["models"]) for b in bodies] == [  # pyright: ignore[reportIndexIssue]  # JSON bodies
        ("cost", ["gpt-5.2"]),
        ("quality", ["gpt-5.1", "gpt-5.2"]),
    ]


@pytest.mark.asyncio
@respx.mock
async def test_the_implicit_pool_only_offers_models_the_proxy_key_may_call() -> None:
    bodies: Final = mock_foundry(first("gpt-5.2"))
    key: Final = UserAPIKeyAuth(models=["route", "strong", "oss"])

    _ = await llm_router().acompletion(model="route", messages=HELLO, metadata={"user_api_key_auth": key})

    assert bodies[0]["routing_config"]["models"] == ["gpt-5.2", "gpt-oss-120b"]  # pyright: ignore[reportIndexIssue]  # JSON body


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize(
    "options",
    [
        {"routing_config": {"mode": "fastest"}},
        {"routing_config": {"max_candidate": 4}},
        {"routing_config": {"models": []}},
        {"routing_config": {"session_affinity": {"strategy": "none", "previous_outcome": {"served_model": "x"}}}},
        {"project_endpoint": "https://attacker.example"},
    ],
)
async def test_invalid_request_options_are_rejected_without_calling_rank(options: Mapping[str, object]) -> None:
    bodies: Final = mock_foundry(first("gpt-5.2"))

    with pytest.raises(litellm.BadRequestError, match=r"metadata\.azure_model_router"):
        _ = await llm_router().acompletion(model="route", messages=HELLO, metadata={"azure_model_router": options})

    assert bodies == []


@pytest.mark.asyncio
@respx.mock
async def test_the_routing_decision_records_the_rank_response() -> None:
    _ = mock_foundry(
        httpx.Response(
            200,
            json={
                "id": "rank-1",
                "created_at": 1796227200,
                "mode": "cost",
                "candidates": [
                    {"rank": 2, "model": "gpt-5.1"},
                    {"rank": 1, "model": "gpt-5.2", "version": "2025-12-11"},
                ],
                "exclusions": [{"model": "gpt-oss-120b", "reason_code": "unsupported_by_model_capability"}],
                "session_affinity": {"strategy": "adaptive", "decision": "initialize"},
            },
        )
    )
    strategy: Final[AzureModelRouter] = llm_router().registry().plugins("azure_model_router")["route"][0].strategy
    routed: Final = await strategy.async_pre_routing_hook("route", {}, HELLO, call_type="acompletion")

    assert routed is not None
    assert routed.routing_decision == {
        "router_type": "azure_model_router",
        "router_model_name": "route",
        "routed_model": "strong",
        "cause": "external_rank",
        "azure_model_router_mode": "cost",
        "azure_model_router_candidates": ("gpt-5.2", "gpt-5.1"),
        "azure_model_router_exclusions": {"gpt-oss-120b": "unsupported_by_model_capability"},
        "azure_model_router_rank_id": "rank-1",
        "azure_model_router_affinity_decision": "initialize",
    }


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("enabled", [True, False])
async def test_return_raw_model_name_asks_the_proxy_to_show_the_selected_model(enabled: bool) -> None:
    _ = mock_foundry(first("gpt-5.2"))
    strategy: Final[AzureModelRouter] = (
        llm_router(return_raw_model_name=enabled).registry().plugins("azure_model_router")["route"][0].strategy
    )
    request: Final[dict[str, object]] = {"metadata": {}}

    _ = await strategy.async_pre_routing_hook("route", request, HELLO, call_type="acompletion")

    assert request["metadata"] == ({"_complexity_router_return_raw_model_name": True} if enabled else {})


@pytest.mark.parametrize(
    ("litellm_params", "error"),
    [
        ({"azure_model_router_config": {"project_endpoint": PROJECT}}, "azure_model_router_default_model is required"),
        (
            {
                "azure_model_router_default_model": "x",
                "azure_model_router_config": {
                    "project_endpoint": PROJECT,
                    "routing_config": {"session_affinity": {"previous_outcome": {"served_model": "gpt-5.1"}}},
                },
            },
            "send it per request",
        ),
    ],
)
def test_invalid_router_configs_are_rejected(litellm_params: Mapping[str, object], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        _ = litellm.Router(
            model_list=[
                {"model_name": "route", "litellm_params": {"model": "auto_router/azure_model_router", **litellm_params}}
            ]
        )
