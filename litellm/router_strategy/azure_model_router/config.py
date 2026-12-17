from collections.abc import Mapping
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

PROJECT_ENDPOINT_ENV: Final = "AZURE_MODEL_ROUTER_PROJECT_ENDPOINT"
API_KEY_ENV: Final = "AZURE_MODEL_ROUTER_API_KEY"
REQUEST_OPTIONS_METADATA_KEY: Final = "azure_model_router"
MAX_OFFERED_MODELS: Final = 100
MAX_CANDIDATES: Final = 3
RankMode = Literal["quality", "balanced", "cost"]


class PreviousOutcome(BaseModel):
    """The previous turn's result, so Rank can keep an adaptive session on a model whose cache is warm."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    served_model: str = Field(min_length=1, max_length=128)
    started_at: int | None = Field(default=None, ge=0)
    usage: Mapping[str, object] | None = None


class SessionAffinity(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy: Literal["adaptive", "none"] = "adaptive"
    previous_outcome: PreviousOutcome | None = None

    @model_validator(mode="after")
    def outcome_needs_adaptive(self) -> "SessionAffinity":
        if self.previous_outcome is not None and self.strategy != "adaptive":
            raise ValueError("previous_outcome is only supported with the adaptive strategy")
        return self


class RankRoutingConfig(BaseModel):
    """Foundry Rank's ``routing_config``, with the same field names and limits as the Rank API.

    ``models`` accepts Rank model IDs or this router's model group names. Omitted fields use Rank's defaults, except
    ``require_parameters``, which follows ``litellm.drop_params``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    models: tuple[str, ...] | None = Field(default=None, min_length=1, max_length=MAX_OFFERED_MODELS)
    mode: RankMode | None = None
    max_candidate: int | None = Field(default=None, ge=1, le=MAX_CANDIDATES)
    require_parameters: bool | None = None
    session_affinity: SessionAffinity | None = None

    def overridden_by(self, request: "RankRoutingConfig") -> "RankRoutingConfig":
        """This config with the request's fields on top. ``models`` is kept from both, to narrow by each."""
        return RankRoutingConfig.model_validate(
            {**self.model_dump(exclude_none=True), **request.model_dump(exclude_none=True, exclude={"models"})}
        )


class AzureModelRouterConfig(BaseModel):
    """``azure_model_router_config``: the Foundry project, Rank's ``routing_config``, and LiteLLM-side settings.

    ``project_endpoint`` and ``api_key`` accept ``os.environ/...`` references and default to
    ``AZURE_MODEL_ROUTER_PROJECT_ENDPOINT`` and ``AZURE_MODEL_ROUTER_API_KEY``. Without any key the router
    authenticates with Entra ID.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    project_endpoint: str | None = Field(default=None, min_length=1)
    api_key: str | None = Field(default=None, min_length=1)
    routing_config: RankRoutingConfig = Field(default_factory=RankRoutingConfig)
    default_model: str | None = Field(default=None, min_length=1)
    timeout: float = Field(default=3.0, gt=0, le=60)
    return_raw_model_name: bool = False

    @model_validator(mode="after")
    def validate_targets(self) -> "AzureModelRouterConfig":
        targets: Final = (*(self.routing_config.models or ()), self.default_model or "")
        if any(name.startswith("auto_router/") for name in targets):
            raise ValueError("Azure model router targets must be concrete models, not auto-router markers")
        affinity: Final = self.routing_config.session_affinity
        if affinity is not None and affinity.previous_outcome is not None:
            raise ValueError("previous_outcome describes one conversation, so send it per request, not in config")
        return self


class AzureModelRouterRequestOptions(BaseModel):
    """Per-request ``metadata.azure_model_router``. Connection settings are deliberately absent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    routing_config: RankRoutingConfig = Field(default_factory=RankRoutingConfig)


def validate_azure_model_router_config_write(config: Mapping[str, object] | None) -> str | None:
    if config is None:
        return None
    try:
        _ = AzureModelRouterConfig.model_validate(config)
    except ValidationError as error:
        return f"Invalid azure_model_router_config: {error}"
    return None
