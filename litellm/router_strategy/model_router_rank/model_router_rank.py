"""
Model Router Rank: picks a configured model group per request with the Model Router Rank API.

The marker ``auto_router/model_router_rank`` sends each request's native payload and the Rank IDs of the
configured model groups to ``{project}/model_router:rank``. Rank returns the best model for the request, and the
router serves it through that model group's own provider, endpoint, and credentials. Rank only decides, it never
executes or sees provider credentials. Any Rank failure serves the request with the default model.
"""

import asyncio
import os
import re
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal, Protocol

import httpx
from pydantic import TypeAdapter, ValidationError
from pydantic_core import PydanticSerializationError, to_jsonable_python

import litellm
from litellm._logging import verbose_router_logger
from litellm.constants import RETURN_RAW_MODEL_NAME_METADATA_KEY
from litellm.litellm_core_utils.core_helpers import get_metadata_variable_name_from_kwargs, iter_items
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, get_async_httpx_client
from litellm.router_strategy.model_router_rank.config import (
    API_KEY_ENV,
    MAX_OFFERED_MODELS,
    PROJECT_ENDPOINT_ENV,
    REQUEST_OPTIONS_METADATA_KEY,
    ModelRouterRankConfig,
    ModelRouterRankRequestOptions,
    RankRoutingConfig,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.custom_http import httpxSpecialProvider
from litellm.types.router import PreRoutingHookResponse
from litellm.types.utils import StandardLoggingRoutingDecision, is_litellm_owned_kwarg

if TYPE_CHECKING:
    from litellm.router_api import RoutingContext

PayloadFormat = Literal["chat_completions", "responses", "messages"]

MODEL_OVERRIDE_INFO_KEY: Final = "model_router_rank_model"

_API_VERSION: Final = "v1"
_PREVIEW_HEADER: Final = {"Foundry-Features": "Rank=V1Preview"}
_ENTRA_SCOPE: Final = "https://ai.azure.com/.default"
_CATALOG_TTL_SECONDS: Final = 86400.0
_CATALOG_RETRY_SECONDS: Final = 60.0
_CATALOG_MAX_PAGES: Final = 20
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])

_CALL_FORMATS: Final[Mapping[str, PayloadFormat]] = {
    "completion": "chat_completions",
    "acompletion": "chat_completions",
    "_acompletion": "chat_completions",
    "responses": "responses",
    "aresponses": "responses",
    "anthropic_messages": "messages",
}


_REGION_PREFIX: Final = re.compile(r"^(?:us|eu|apac|global|jp|au|ca|us-gov)\.", re.IGNORECASE)
_VENDOR_PREFIX: Final = re.compile(r"^[a-z]+\.(?=[a-z])", re.IGNORECASE)
_VERTEX_VERSION_SUFFIX: Final = re.compile(r"@[\w.-]+$")
_BEDROCK_VERSION_SUFFIX: Final = re.compile(r"-v\d+(?::\d+)?$", re.IGNORECASE)
_DATE_SUFFIX: Final = re.compile(r"-(?:\d{8}|\d{4}-\d{2}-\d{2})$")


class RankUnavailableError(Exception):
    """Rank could not produce a usable decision, so the default model serves the request."""


@dataclass(frozen=True, slots=True)
class RankDecision:
    request_id: str
    candidates: tuple[str, ...]
    affinity_decision: str | None = None
    mode: str | None = None
    exclusions: Mapping[str, str] = field(default_factory=dict)


def _str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _mapping(value: object) -> Mapping[str, object]:
    try:
        return _JSON_OBJECT.validate_python(value)
    except ValidationError:
        return {}


def canonical_id_candidates(model: str) -> Iterator[str]:
    """Spellings of ``model`` to look up in the Rank catalog, from most to least literal.

    Turns provider model strings such as ``bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0`` or
    ``vertex_ai/claude-sonnet-4-5@20250929`` into the catalog ID ``claude-sonnet-4-5``.
    """
    yield model
    name = model.rsplit("/", 1)[-1]
    yield name
    for pattern in (_REGION_PREFIX, _VENDOR_PREFIX, _VERTEX_VERSION_SUFFIX, _BEDROCK_VERSION_SUFFIX, _DATE_SUFFIX):
        stripped = pattern.sub("", name)
        if stripped != name:
            name = stripped
            yield name


def _deployment_names(deployment: Mapping[str, object]) -> Iterator[str]:
    info: Final = _mapping(deployment.get("model_info"))
    params: Final = _mapping(deployment.get("litellm_params"))
    for value in (
        info.get(MODEL_OVERRIDE_INFO_KEY),
        info.get("base_model"),
        params.get("base_model"),
        params.get("model"),
        deployment.get("model_name"),
    ):
        if name := _str(value):
            yield name


def _rank_id(deployment: Mapping[str, object], catalog: Mapping[str, str] | None) -> str | None:
    names: Final = tuple(_deployment_names(deployment))
    if catalog is None:
        return next((tuple(canonical_id_candidates(name))[-1] for name in names), None)
    return next(
        (
            catalog[candidate.lower()]
            for name in names
            for candidate in canonical_id_candidates(name)
            if candidate.lower() in catalog
        ),
        None,
    )


def rankable_model_groups(deployments: Iterable[object], catalog: Mapping[str, str] | None) -> dict[str, str]:
    """Rank ID -> the first model group serving it, in configured order. Strategy markers are never offered."""
    groups: Final[dict[str, str]] = {}
    for entry in deployments:
        deployment = _mapping(entry)
        group = _str(deployment.get("model_name"))
        model = _str(_mapping(deployment.get("litellm_params")).get("model")) or ""
        if group is None or model.startswith("auto_router/"):
            continue
        if (rank_id := _rank_id(deployment, catalog)) is not None:
            _ = groups.setdefault(rank_id, group)
    return groups


def model_group_rank_ids(deployments: Iterable[object], catalog: Mapping[str, str]) -> dict[str, str | None]:
    """Each model group, strategy markers excluded, and the Rank ID its first matching deployment maps to.

    ``None`` when no deployment of the group is in Rank's catalog.
    """
    groups: Final[dict[str, str | None]] = {}
    for entry in deployments:
        deployment = _mapping(entry)
        group = _str(deployment.get("model_name"))
        model = _str(_mapping(deployment.get("litellm_params")).get("model")) or ""
        if group is None or model.startswith("auto_router/") or groups.get(group) is not None:
            continue
        groups[group] = _rank_id(deployment, catalog)
    return groups


def payload_format_for(call_type: str | None, messages: object, input: object) -> PayloadFormat | None:
    if call_type is not None:
        return _CALL_FORMATS.get(call_type)
    if messages is not None:
        return "chat_completions"
    return "responses" if input is not None else None


def build_rank_payload(
    payload_format: PayloadFormat,
    request_kwargs: Mapping[str, object],
    messages: object = None,
    input: object = None,
) -> dict[str, object]:
    """The caller's native request for Rank: everything except LiteLLM's own kwargs and ``model``.

    Rank reads the fields it knows and ignores the rest, so the native request goes as sent. LiteLLM-owned kwargs
    (metadata, proxy headers, credentials, logging objects, retry settings) and its private ``_`` fields never leave
    the gateway.
    """
    native: Final = {
        key: value
        for key, value in request_kwargs.items()
        if key != "model" and not key.startswith("_") and not is_litellm_owned_kwarg(key)
    }
    if payload_format == "responses":
        if input is not None:
            native["input"] = input
    elif messages is not None:
        native["messages"] = messages
    return {key: jsonable for key, value in native.items() if (jsonable := _jsonable(value)) is not _UNSERIALIZABLE}


_UNSERIALIZABLE: Final = object()


def _jsonable(value: object) -> object:
    try:
        return to_jsonable_python(value)
    except PydanticSerializationError:
        return _UNSERIALIZABLE


class _AccessToken(Protocol):
    @property
    def token(self) -> str: ...

    @property
    def expires_on(self) -> int: ...


class _TokenCredential(Protocol):
    def get_token(self, *scopes: str) -> _AccessToken: ...


class ModelRouterRankClient:
    """Calls a Foundry project's ``model_router:rank`` and ``model_router:list_models`` operations."""

    def __init__(
        self,
        project_endpoint: str,
        api_key: str | None = None,
        timeout: float = 3.0,
        http_client: AsyncHTTPHandler | None = None,
        credential: _TokenCredential | None = None,
    ) -> None:
        self.project_endpoint: Final = project_endpoint.rstrip("/")
        self._api_key: Final = api_key
        self._timeout: Final = timeout
        self._http_client: Final = http_client
        self._credential: _TokenCredential | None = credential
        self._token: _AccessToken | None = None
        self._catalog: Mapping[str, str] | None = None
        self._catalog_expires_at = 0.0
        self._catalog_lock: Final = asyncio.Lock()

    @classmethod
    def from_config(cls, config: ModelRouterRankConfig) -> "ModelRouterRankClient":
        endpoint: Final = _resolve(config.project_endpoint, PROJECT_ENDPOINT_ENV)
        if endpoint is None:
            raise ValueError(
                f"model_router_rank_config.project_endpoint or {PROJECT_ENDPOINT_ENV} is required, "
                "e.g. https://<resource>.services.ai.azure.com/api/projects/<project>"
            )
        return cls(endpoint, api_key=_resolve(config.api_key, API_KEY_ENV), timeout=config.timeout)

    def _client(self) -> AsyncHTTPHandler:
        return self._http_client or get_async_httpx_client(llm_provider=httpxSpecialProvider.PassThroughEndpoint)

    async def _headers(self) -> dict[str, str]:
        if self._api_key is not None:
            return {**_PREVIEW_HEADER, "api-key": self._api_key}
        if self._token is None or self._token.expires_on - 300 < time.time():
            if self._credential is None:
                from azure.identity import DefaultAzureCredential

                self._credential = DefaultAzureCredential()
            self._token = await asyncio.to_thread(self._credential.get_token, _ENTRA_SCOPE)
        return {**_PREVIEW_HEADER, "Authorization": f"Bearer {self._token.token}"}

    async def catalog(self) -> Mapping[str, str] | None:
        """Lower-cased Rank ID -> Rank ID, cached. None while the catalog cannot be read."""
        if time.monotonic() < self._catalog_expires_at:
            return self._catalog
        async with self._catalog_lock:
            if time.monotonic() < self._catalog_expires_at:
                return self._catalog
            try:
                self._catalog = await self._read_catalog()
                self._catalog_expires_at = time.monotonic() + _CATALOG_TTL_SECONDS
            except (httpx.HTTPError, ValidationError, ValueError, KeyError) as error:
                verbose_router_logger.warning(
                    "ModelRouterRank: list_models failed (%s), offering derived model IDs", type(error).__name__
                )
                self._catalog = None
                self._catalog_expires_at = time.monotonic() + _CATALOG_RETRY_SECONDS
            return self._catalog

    async def _read_catalog(self) -> Mapping[str, str]:
        models: Final[dict[str, str]] = {}
        after: str | None = None
        for _ in range(_CATALOG_MAX_PAGES):
            response = await self._client().get(
                f"{self.project_endpoint}/model_router:list_models",
                params={"api-version": _API_VERSION, "limit": "100", **({"after": after} if after else {})},
                headers=await self._headers(),
                timeout=self._timeout,
            )
            page = _JSON_OBJECT.validate_json(response.content)
            for item in iter_items(page["data"]):
                if (model := _str(_mapping(item).get("model"))) is not None:
                    models[model.lower()] = model
            after = _str(page.get("last_id"))
            if page.get("has_more") is not True or after is None:
                break
        return models

    async def rank(
        self,
        payload_format: PayloadFormat,
        payload: Mapping[str, object],
        routing_config: Mapping[str, object],
    ) -> RankDecision:
        try:
            response: Final = await self._client().post(
                f"{self.project_endpoint}/model_router:rank?api-version={_API_VERSION}",
                json={"payload_format": payload_format, "routing_config": routing_config, "payload": payload},
                headers={**await self._headers(), "Content-Type": "application/json"},
                timeout=self._timeout,
            )
            body: Final = _JSON_OBJECT.validate_json(response.content)
        except httpx.HTTPStatusError as error:
            raise RankUnavailableError(f"rank returned HTTP {error.response.status_code}") from error
        except (httpx.HTTPError, ValidationError, ValueError) as error:
            raise RankUnavailableError(f"rank call failed ({type(error).__name__})") from error
        ordered: Final = sorted(
            (_mapping(candidate) for candidate in iter_items(body.get("candidates") or ())),
            key=lambda c: rank if isinstance(rank := c.get("rank"), int) else MAX_OFFERED_MODELS,
        )
        ranked: Final = tuple(model for c in ordered if (model := _str(c.get("model"))) is not None)
        if not ranked:
            raise RankUnavailableError("rank returned no candidates")
        return RankDecision(
            request_id=_str(body.get("id")) or "",
            candidates=ranked,
            affinity_decision=_str(_mapping(body.get("session_affinity")).get("decision")),
            mode=_str(body.get("mode")),
            exclusions={
                model: _str(e.get("reason_code")) or "unknown"
                for e in map(_mapping, iter_items(body.get("exclusions") or ()))
                if (model := _str(e.get("model")))
            },
        )


def _resolve(value: str | None, env_name: str) -> str | None:
    if value is not None:
        return get_secret_str(value) if value.startswith("os.environ/") else value
    return _str(os.environ.get(env_name))


async def _caller_may_use(group: str, request_kwargs: Mapping[str, object], ctx: "RoutingContext") -> bool:
    """Whether the proxy caller's key, and its team, may call ``group``. SDK callers have no key to check."""
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

    metadata: Final = _mapping(request_kwargs.get(get_metadata_variable_name_from_kwargs(request_kwargs)))
    actor: Final = metadata.get("user_api_key_auth")
    if not isinstance(actor, UserAPIKeyAuth):
        return True
    from litellm.proxy.auth.auth_checks import can_key_call_model, can_object_call_model

    try:
        _ = await can_key_call_model(model=group, llm_model_list=None, valid_token=actor, llm_router=ctx)
        if actor.team_models:
            _ = can_object_call_model(
                model=group, llm_router=ctx, models=list(actor.team_models), team_id=actor.team_id, object_type="team"
            )
    except Exception:  # noqa: BLE001  # the access checks signal denial by raising
        return False
    return True


class ModelRouterRank:
    """Pre-routing strategy for ``auto_router/model_router_rank`` deployments."""

    def __init__(
        self,
        model_name: str,
        default_model: str,
        ctx: "RoutingContext",
        config: ModelRouterRankConfig,
        client: ModelRouterRankClient | None = None,
    ) -> None:
        self.model_name: Final = model_name
        self.default_model: Final = default_model
        self.ctx: Final = ctx
        self.config: Final = config
        self.client: Final = client or ModelRouterRankClient.from_config(config)
        self._pool: tuple[tuple[object, ...], Mapping[str, str] | None, Mapping[str, str]] | None = None

    async def async_pre_routing_hook(
        self,
        model: str,
        request_kwargs: dict[str, object],
        messages: list[dict[str, object]] | None = None,
        input: str | Sequence[object] | None = None,
        specific_deployment: bool | None = False,
        call_type: str | None = None,
    ) -> PreRoutingHookResponse | None:
        if model != self.model_name:
            return None
        requested: Final = self._request_options(request_kwargs).routing_config
        routing: Final = self.config.routing_config.overridden_by(requested)
        mode: Final = routing.mode or "balanced"
        if self.config.return_raw_model_name:
            metadata: Final = request_kwargs.setdefault(
                "litellm_metadata" if "litellm_metadata" in request_kwargs else "metadata", {}
            )
            if isinstance(metadata, dict):
                metadata[RETURN_RAW_MODEL_NAME_METADATA_KEY] = True
        try:
            groups, decision = await self._route(request_kwargs, messages, input, call_type, routing, requested.models)
        except RankUnavailableError as error:
            return self._fallback(str(error), messages, mode)
        except Exception as error:  # noqa: BLE001  # ranking is an optimisation and must never fail the request
            verbose_router_logger.exception("ModelRouterRank[%s]: unexpected ranking error", self.model_name)
            return self._fallback(type(error).__name__, messages, mode)
        routing_decision: Final[StandardLoggingRoutingDecision] = {
            "router_type": "model_router_rank",
            "router_model_name": self.model_name,
            "routed_model": groups[0],
            "cause": "external_rank",
            "model_router_rank_mode": decision.mode or mode,
            "model_router_rank_candidates": decision.candidates,
            "model_router_rank_id": decision.request_id,
            "model_router_rank_affinity_decision": decision.affinity_decision or "none",
            **({"model_router_rank_exclusions": decision.exclusions} if decision.exclusions else {}),
        }
        return PreRoutingHookResponse(
            model=groups[0],
            messages=messages,
            routing_decision=routing_decision,
            fallbacks=tuple(dict.fromkeys(g for g in (*groups[1:], self.default_model) if g != groups[0])),
        )

    def _request_options(self, request_kwargs: Mapping[str, object]) -> ModelRouterRankRequestOptions:
        """``metadata.model_router_rank`` (or ``litellm_metadata`` on Anthropic Messages), rejected with a 400 when invalid."""
        for bucket in ("metadata", "litellm_metadata"):
            raw = _mapping(request_kwargs.get(bucket)).get(REQUEST_OPTIONS_METADATA_KEY)
            if raw is None:
                continue
            try:
                return ModelRouterRankRequestOptions.model_validate(raw)
            except ValidationError as error:
                raise litellm.BadRequestError(
                    message=f"Invalid {bucket}.{REQUEST_OPTIONS_METADATA_KEY}: {error}",
                    model=self.model_name,
                    llm_provider="model_router_rank",
                ) from error
        return ModelRouterRankRequestOptions()

    def _fallback(self, reason: str, messages: list[dict[str, object]] | None, mode: str) -> PreRoutingHookResponse:
        verbose_router_logger.warning(
            "ModelRouterRank[%s]: serving default model %s, %s", self.model_name, self.default_model, reason
        )
        routing_decision: Final[StandardLoggingRoutingDecision] = {
            "router_type": "model_router_rank",
            "router_model_name": self.model_name,
            "routed_model": self.default_model,
            "cause": "default_fallback",
            "model_router_rank_mode": mode,
            "model_router_rank_fallback_reason": reason,
        }
        return PreRoutingHookResponse(model=self.default_model, messages=messages, routing_decision=routing_decision)

    async def _route(
        self,
        request_kwargs: Mapping[str, object],
        messages: object,
        input: object,
        call_type: str | None,
        routing: RankRoutingConfig,
        requested_models: Sequence[str] | None,
    ) -> tuple[tuple[str, ...], RankDecision]:
        payload_format: Final = payload_format_for(call_type, messages, input)
        if payload_format is None:
            raise RankUnavailableError(f"call type {call_type} is not ranked")
        payload: Final = build_rank_payload(payload_format, request_kwargs, messages, input)
        catalog: Final = await self.client.catalog()
        offered: Final = await self._offered_models(request_kwargs, catalog, requested_models)
        if not offered:
            raise RankUnavailableError("no configured model group is rankable for this caller")
        decision: Final = await self.client.rank(
            payload_format, payload, self._rank_routing_config(routing, offered, catalog)
        )
        by_lower: Final = {rank_id.lower(): group for rank_id, group in offered.items()}
        if any(candidate.lower() not in by_lower for candidate in decision.candidates):
            raise RankUnavailableError("rank returned a model outside the offered pool")
        return tuple(dict.fromkeys(by_lower[candidate.lower()] for candidate in decision.candidates)), decision

    def _rank_routing_config(
        self, routing: RankRoutingConfig, offered: Mapping[str, str], catalog: Mapping[str, str] | None
    ) -> dict[str, object]:
        """Rank's ``routing_config`` for this request: the offered Rank IDs plus every field set in config or request."""
        affinity: Final = routing.session_affinity
        outcome: Final = affinity.previous_outcome if affinity is not None else None
        return {
            **routing.model_dump(exclude_none=True, exclude={"models", "session_affinity"}),
            "models": list(offered),
            "require_parameters": routing.require_parameters
            if routing.require_parameters is not None
            else not litellm.drop_params,
            **(
                {
                    "session_affinity": {
                        **affinity.model_dump(exclude_none=True, exclude={"previous_outcome"}),
                        **(
                            {
                                "previous_outcome": {
                                    **outcome.model_dump(exclude_none=True),
                                    "served_model": _served_rank_id(outcome.served_model, offered, catalog),
                                }
                            }
                            if outcome is not None
                            else {}
                        ),
                    }
                }
                if affinity is not None
                else {}
            ),
        }

    async def _offered_models(
        self,
        request_kwargs: Mapping[str, object],
        catalog: Mapping[str, str] | None,
        requested: Sequence[str] | None,
    ) -> dict[str, str]:
        groups: Final = self._rankable_groups(catalog)
        configured: Final = self.config.routing_config.models
        selected: Final = _select(_select(groups, configured), requested)
        if configured is not None:
            return selected
        # An implicit pool must not widen what the caller may already call.
        allowed: Final = {
            rank_id: group
            for rank_id, group in selected.items()
            if await _caller_may_use(group, request_kwargs, self.ctx)
        }
        return dict(list(allowed.items())[:MAX_OFFERED_MODELS])

    def _rankable_groups(self, catalog: Mapping[str, str] | None) -> Mapping[str, str]:
        """``rankable_model_groups``, recomputed only when a deployment or the catalog changes.

        The registry keeps one object per deployment until that deployment is written, so identity tells a change.
        """
        deployments: Final = tuple(self.ctx.registry().all())
        if self._pool is not None and self._pool[1] is catalog and _same_objects(self._pool[0], deployments):
            return self._pool[2]
        groups: Final = rankable_model_groups(deployments, catalog)
        self._pool = (deployments, catalog, groups)
        return groups


def _same_objects(cached: Sequence[object], current: Sequence[object]) -> bool:
    return len(cached) == len(current) and all(a is b for a, b in zip(cached, current, strict=True))


def _select(groups: Mapping[str, str], names: Sequence[str] | None) -> dict[str, str]:
    """The groups named by model group name or Rank ID; all of them when ``names`` is None."""
    if names is None:
        return dict(groups)
    wanted: Final = {name.lower() for name in names}
    return {rank_id: group for rank_id, group in groups.items() if group.lower() in wanted or rank_id.lower() in wanted}


def _served_rank_id(served_model: str, offered: Mapping[str, str], catalog: Mapping[str, str] | None) -> str:
    """Rank's ID for the model that served the previous turn, given a group name, Rank ID, or provider model name."""
    by_group: Final = {group.lower(): rank_id for rank_id, group in offered.items()}
    known: Final = {**{rank_id.lower(): rank_id for rank_id in offered}, **(catalog or {})}
    for candidate in canonical_id_candidates(served_model):
        if (rank_id := by_group.get(candidate.lower()) or known.get(candidate.lower())) is not None:
            return rank_id
    return served_model
