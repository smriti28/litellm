from collections.abc import Sequence
from typing import Final

import pytest

import litellm
from litellm.types.router import PreRoutingHookResponse, TaggedPreRoutingStrategy


class _RankedStrategy:
    def __init__(self, pick: str, fallbacks: Sequence[str] | None) -> None:
        self.pick: Final = pick
        self.fallbacks: Final = fallbacks

    async def async_pre_routing_hook(
        self, model, request_kwargs, messages=None, input=None, specific_deployment=False, call_type=None
    ) -> PreRoutingHookResponse:
        return PreRoutingHookResponse(model=self.pick, messages=messages, fallbacks=self.fallbacks)


def _router(hook_fallbacks: Sequence[str] | None, **settings: object) -> litellm.Router:
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "alias", "litellm_params": {"model": "openai/alias", "mock_response": "alias"}},
            {
                "model_name": "down",
                "litellm_params": {"model": "openai/down", "mock_response": "litellm.InternalServerError"},
            },
            {
                "model_name": "down-too",
                "litellm_params": {"model": "openai/down-too", "mock_response": "litellm.InternalServerError"},
            },
            {"model_name": "backup", "litellm_params": {"model": "openai/backup", "mock_response": "backup"}},
            {
                "model_name": "configured",
                "litellm_params": {"model": "openai/configured", "mock_response": "configured"},
            },
        ],
        num_retries=0,
        **settings,
    )
    router.auto_routers = {
        "alias": [TaggedPreRoutingStrategy(tags=(), strategy=_RankedStrategy("down", hook_fallbacks))]
    }
    return router


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hook_fallbacks", "settings", "served"),
    [
        (("down-too", "backup"), {}, "backup"),
        (("backup",), {"fallbacks": [{"down": ["configured"]}]}, "backup"),
        (("down-too",), {"fallbacks": [{"down": ["configured"]}]}, "configured"),
    ],
    ids=["in_order", "before_the_configured_chain", "then_the_configured_chain"],
)
async def test_a_failing_pre_routed_pick_is_served_by_the_hook_fallbacks(
    hook_fallbacks: Sequence[str], settings: dict[str, object], served: str
) -> None:
    response: Final = await _router(hook_fallbacks, **settings).acompletion(
        model="alias", messages=[{"role": "user", "content": "hi"}]
    )

    assert response.choices[0].message.content == served  # pyright: ignore[reportAttributeAccessIssue]  # non-streaming


@pytest.mark.asyncio
async def test_without_hook_fallbacks_a_failing_pre_routed_pick_raises() -> None:
    with pytest.raises(litellm.InternalServerError):
        _ = await _router(None).acompletion(model="alias", messages=[{"role": "user", "content": "hi"}])
