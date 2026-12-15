"""Unit tests for MCP OAuth passthrough metadata behavior.

Covers:
- `MCPServer.is_oauth_passthrough` property semantics.
- `/.well-known/oauth-protected-resource/...` pass-through branch (proxies
  upstream metadata, normalizes the `resource` field, caches, and surfaces
  network errors as HTTP 502).
"""

import asyncio
import time
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException, Request

from litellm.proxy._types import MCPTransport
from litellm.proxy.mcp_server import discoverable_endpoints
from litellm.proxy.mcp_server.discoverable_endpoints import (
    _OAUTH_METADATA_CACHE,
    _OAUTH_METADATA_FETCH_LOCKS,
    _build_oauth_protected_resource_response,
)
from litellm.types.mcp import MCPAuth
from litellm.types.mcp_server.mcp_server_manager import MCPServer


@pytest.fixture(autouse=True)
def _mock_mcp_client_ip():
    """Bypass IP-based access control in tests."""
    with patch(
        "litellm.proxy.mcp_server.discoverable_endpoints.IPAddressUtils.get_mcp_client_ip",
        return_value=None,
    ):
        yield


@pytest.fixture(autouse=True)
def _clear_metadata_cache():
    """Prevent cross-test cache bleed for the oauth-protected-resource TTL cache."""
    _OAUTH_METADATA_CACHE.clear()
    _OAUTH_METADATA_FETCH_LOCKS.clear()
    yield
    _OAUTH_METADATA_CACHE.clear()
    _OAUTH_METADATA_FETCH_LOCKS.clear()


def _make_request(base_url: str = "https://gateway.example.com/") -> Request:
    request = MagicMock(spec=Request)
    request.base_url = base_url
    request.headers = {}
    return request


# --------------------------------------------------------------------------
# is_oauth_passthrough property
# --------------------------------------------------------------------------


def test_is_oauth_passthrough_true_when_none_auth_and_authorization_header():
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        oauth_passthrough=True,
    )
    assert server.is_oauth_passthrough is True


def test_is_oauth_passthrough_true_when_auth_type_none_and_mixed_case_header():
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=None,
        extra_headers=["authorization", "x-request-id"],
        oauth_passthrough=True,
    )
    assert server.is_oauth_passthrough is True


def test_is_oauth_passthrough_false_for_oauth2_server():
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        extra_headers=["Authorization"],
        oauth_passthrough=True,
    )
    assert server.is_oauth_passthrough is False


def test_is_oauth_passthrough_false_without_authorization_header():
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["x-api-key"],
        oauth_passthrough=True,
    )
    assert server.is_oauth_passthrough is False


@pytest.mark.parametrize("auth_type", [MCPAuth.true_passthrough, MCPAuth.oauth_delegate])
def test_is_dcr_bridge_true_for_flagged_client_forwarded_modes(auth_type):
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=auth_type,
        dcr_bridge=True,
    )
    assert server.is_dcr_bridge is True


@pytest.mark.parametrize("auth_type", [MCPAuth.true_passthrough, MCPAuth.oauth_delegate])
def test_is_dcr_bridge_false_when_flag_unset(auth_type):
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=auth_type,
    )
    assert server.dcr_bridge is None
    assert server.is_dcr_bridge is False


@pytest.mark.parametrize("auth_type", [MCPAuth.oauth2, MCPAuth.none, MCPAuth.api_key, None])
def test_is_dcr_bridge_false_for_non_client_forwarded_auth_types(auth_type):
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=auth_type,
        dcr_bridge=True,
    )
    assert server.is_dcr_bridge is False


def test_is_oauth_passthrough_false_without_extra_headers():
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        oauth_passthrough=True,
    )
    assert server.is_oauth_passthrough is False


def test_is_oauth_passthrough_false_without_oauth_passthrough_flag():
    """The detection flag must be set explicitly. Without it, the legacy
    behavior is preserved for servers that forward Authorization for
    non-OAuth reasons (static bearer tokens, custom auth schemes)."""
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        # oauth_passthrough defaults to False
    )
    assert server.is_oauth_passthrough is False


def test_is_oauth_passthrough_false_when_oauth_passthrough_explicitly_false():
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        oauth_passthrough=False,
    )
    assert server.is_oauth_passthrough is False


def test_is_oauth_passthrough_false_when_only_delegate_auth_to_upstream_set():
    """Regression guard: ``delegate_auth_to_upstream`` is the oauth2-only
    PKCE-bypass flag and must NOT, on its own, turn a non-oauth2 server into
    an OAuth pass-through server. Pass-through requires the dedicated
    ``oauth_passthrough`` opt-in. This protects existing deployments that set
    ``delegate_auth_to_upstream`` from silently gaining pass-through behavior.
    """
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        delegate_auth_to_upstream=True,
        # oauth_passthrough intentionally left at its default (False)
    )
    assert server.is_oauth_passthrough is False


# --------------------------------------------------------------------------
# _build_oauth_protected_resource_response: pass-through branch
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_oauth_protected_resource_passthrough_proxies_upstream_metadata():
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    global_mcp_server_manager.registry.clear()
    passthrough_server = MCPServer(
        server_id="passthrough-1",
        name="sample_docs",
        server_name="sample_docs",
        alias="sample_docs",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        oauth_passthrough=True,
    )
    global_mcp_server_manager.registry[passthrough_server.server_id] = passthrough_server

    upstream_payload = {
        "resource": "https://upstream.example.com/mcp",
        "authorization_servers": ["https://okta.example.com/oauth2/default"],
        "scopes_supported": ["openid", "profile"],
        "bearer_methods_supported": ["header"],
    }
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = upstream_payload
    mock_client = MagicMock()
    mock_client.get = AsyncMock(return_value=mock_response)

    with patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=mock_client):
        result = await _build_oauth_protected_resource_response(
            request=_make_request(),
            mcp_server_name="sample_docs",
            use_standard_pattern=True,
        )

    assert result["authorization_servers"] == ["https://okta.example.com/oauth2/default"]
    # resource is normalized to the gateway URL so bearers are sent back to us
    assert result["resource"].endswith("/mcp/sample_docs")
    assert result["scopes_supported"] == ["openid", "profile"]


@pytest.mark.asyncio
async def test_oauth_protected_resource_passthrough_cache_hit():
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    global_mcp_server_manager.registry.clear()
    passthrough_server = MCPServer(
        server_id="passthrough-2",
        name="sample_docs",
        server_name="sample_docs",
        alias="sample_docs",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        oauth_passthrough=True,
    )
    global_mcp_server_manager.registry[passthrough_server.server_id] = passthrough_server

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "authorization_servers": ["https://okta.example.com"],
    }
    mock_client = MagicMock()
    mock_client.get = AsyncMock(return_value=mock_response)

    with patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=mock_client):
        await _build_oauth_protected_resource_response(
            request=_make_request(),
            mcp_server_name="sample_docs",
            use_standard_pattern=True,
        )
        await _build_oauth_protected_resource_response(
            request=_make_request(),
            mcp_server_name="sample_docs",
            use_standard_pattern=True,
        )

    assert mock_client.get.await_count == 1


def test_oauth_metadata_cache_prunes_to_max_size():
    now = 1_000_000.0
    max_size = discoverable_endpoints._OAUTH_METADATA_CACHE_MAX_SIZE

    for index in range(max_size + 10):
        _OAUTH_METADATA_CACHE[(f"server-{index}", f"https://upstream/{index}")] = (
            now + index + 1,
            {"index": index},
        )

    discoverable_endpoints._prune_oauth_metadata_cache(now)

    assert len(_OAUTH_METADATA_CACHE) == max_size
    assert ("server-0", "https://upstream/0") not in _OAUTH_METADATA_CACHE
    assert (
        f"server-{max_size + 9}",
        f"https://upstream/{max_size + 9}",
    ) in _OAUTH_METADATA_CACHE


def test_oauth_metadata_fetch_locks_pruned_alongside_cache():
    now = 1_000_000.0
    cached_key = ("server-active", "https://upstream/active")
    expired_key = ("server-expired", "https://upstream/expired")
    orphan_key = ("server-orphan", "https://upstream/orphan")

    _OAUTH_METADATA_CACHE[cached_key] = (now + 100, {"index": 0})
    _OAUTH_METADATA_CACHE[expired_key] = (now - 1, {"index": 1})

    _OAUTH_METADATA_FETCH_LOCKS[cached_key] = asyncio.Lock()
    _OAUTH_METADATA_FETCH_LOCKS[expired_key] = asyncio.Lock()
    _OAUTH_METADATA_FETCH_LOCKS[orphan_key] = asyncio.Lock()

    discoverable_endpoints._prune_oauth_metadata_cache(now)

    assert cached_key in _OAUTH_METADATA_FETCH_LOCKS
    assert expired_key not in _OAUTH_METADATA_FETCH_LOCKS
    assert orphan_key not in _OAUTH_METADATA_FETCH_LOCKS


@pytest.mark.asyncio
async def test_oauth_metadata_fetch_locks_held_lock_preserved_during_prune():
    held_key = ("server-busy", "https://upstream/busy")
    held_lock = asyncio.Lock()
    _OAUTH_METADATA_FETCH_LOCKS[held_key] = held_lock

    async with held_lock:
        discoverable_endpoints._prune_oauth_metadata_cache(time.time())
        assert held_key in _OAUTH_METADATA_FETCH_LOCKS


@pytest.mark.asyncio
async def test_oauth_metadata_cache_expired_entry_is_refetched():
    passthrough_server = MCPServer(
        server_id="expired-cache-server",
        name="sample_docs",
        server_name="sample_docs",
        alias="sample_docs",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        oauth_passthrough=True,
    )
    _OAUTH_METADATA_CACHE[(passthrough_server.server_id, passthrough_server.url)] = (
        0,
        {"authorization_servers": ["https://stale.example.com"]},
    )

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "authorization_servers": ["https://fresh.example.com"],
    }
    mock_client = MagicMock()
    mock_client.get = AsyncMock(return_value=mock_response)

    with patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=mock_client):
        result = await discoverable_endpoints.fetch_upstream_oauth_protected_resource(passthrough_server)

    assert result == {"authorization_servers": ["https://fresh.example.com"]}
    assert mock_client.get.await_count == 1


@pytest.mark.asyncio
async def test_oauth_protected_resource_passthrough_network_error_returns_502():
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    global_mcp_server_manager.registry.clear()
    passthrough_server = MCPServer(
        server_id="passthrough-3",
        name="sample_docs",
        server_name="sample_docs",
        alias="sample_docs",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        oauth_passthrough=True,
    )
    global_mcp_server_manager.registry[passthrough_server.server_id] = passthrough_server

    mock_client = MagicMock()
    mock_client.get = AsyncMock(side_effect=httpx.ConnectError("boom"))

    with patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=mock_client):
        with pytest.raises(HTTPException) as exc_info:
            await _build_oauth_protected_resource_response(
                request=_make_request(),
                mcp_server_name="sample_docs",
                use_standard_pattern=True,
            )

    assert exc_info.value.status_code == 502


@pytest.mark.asyncio
async def test_fetch_upstream_metadata_returns_none_when_not_all_candidates_network_fail():
    passthrough_server = MCPServer(
        server_id="passthrough-partial-network",
        name="sample_docs",
        server_name="sample_docs",
        alias="sample_docs",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        oauth_passthrough=True,
    )

    not_found_response = MagicMock()
    not_found_response.status_code = 404
    mock_client = MagicMock()
    mock_client.get = AsyncMock(side_effect=[not_found_response, httpx.ConnectError("path fallback failed")])

    with patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=mock_client):
        result = await discoverable_endpoints.fetch_upstream_oauth_protected_resource(passthrough_server)

    assert result is None
    assert mock_client.get.await_count == 2


@pytest.mark.asyncio
async def test_oauth_protected_resource_gateway_managed_unchanged():
    """Regression guard: gateway-managed OAuth2 servers advertise the gateway as AS and
    never fetch upstream metadata. Since LIT-4864 the advertised document is the gateway's
    own aggregate authorization server ({base}/mcp), which serves the keyless DCR flow for
    per-server URLs; the per-server relay endpoints remain for the keyed flow."""
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    global_mcp_server_manager.registry.clear()
    oauth2_server = MCPServer(
        server_id="oauth2-1",
        name="keycloak_whoami",
        server_name="keycloak_whoami",
        alias="keycloak_whoami",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        client_id="cid",
        client_secret="cs",
        authorization_url="https://keycloak/auth",
        token_url="https://keycloak/token",
        scopes=["read"],
    )
    global_mcp_server_manager.registry[oauth2_server.server_id] = oauth2_server

    # If the code mistakenly fetched upstream metadata for a gateway-managed
    # server, this spy would catch it.
    mock_client = MagicMock()
    mock_client.get = AsyncMock()

    with patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=mock_client):
        result = await _build_oauth_protected_resource_response(
            request=_make_request(),
            mcp_server_name="keycloak_whoami",
            use_standard_pattern=True,
        )

    mock_client.get.assert_not_awaited()
    assert result["authorization_servers"] == ["https://gateway.example.com/mcp"]
    assert result["scopes_supported"] == ["read"]


def _make_upstream_metadata_client() -> tuple[dict, MagicMock]:
    upstream_payload = {
        "resource": "https://upstream.example.com/mcp",
        "authorization_servers": ["https://okta.example.com/oauth2/default"],
        "scopes_supported": ["openid", "profile"],
        "bearer_methods_supported": ["header"],
    }
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = upstream_payload
    mock_client = MagicMock()
    mock_client.get = AsyncMock(return_value=mock_response)
    return upstream_payload, mock_client


@pytest.mark.asyncio
async def test_oauth_protected_resource_oauth_delegate_returns_upstream_metadata_verbatim():
    """oauth_delegate discovery must return the upstream metadata verbatim,
    resource included. The caller's token is forwarded to and validated by the
    upstream, so its audience must be the upstream; rewriting resource to the
    gateway would make a strict IdP refuse to mint it or the upstream reject it.
    A regression that dropped oauth_delegate from the pass-through predicate would
    fall through to the gateway-AS branch and advertise LiteLLM as the AS."""
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    global_mcp_server_manager.registry.clear()
    delegate_server = MCPServer(
        server_id="delegate-1",
        name="sample_docs",
        server_name="sample_docs",
        alias="sample_docs",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth_delegate,
    )
    global_mcp_server_manager.registry[delegate_server.server_id] = delegate_server

    upstream_payload, mock_client = _make_upstream_metadata_client()
    try:
        with patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=mock_client):
            result = await _build_oauth_protected_resource_response(
                request=_make_request(),
                mcp_server_name="sample_docs",
                use_standard_pattern=True,
            )

        assert result == upstream_payload
        assert result["authorization_servers"] == ["https://okta.example.com/oauth2/default"]
        assert result["resource"] == "https://upstream.example.com/mcp"
    finally:
        global_mcp_server_manager.registry.clear()


@pytest.mark.asyncio
async def test_oauth_protected_resource_true_passthrough_returns_upstream_metadata_verbatim():
    """true_passthrough discovery must return the upstream metadata verbatim,
    resource included, so the client treats the upstream as the resource and
    authorizes directly against it. A regression that rewrote resource (the
    gateway-proxied behavior) would break the transparent-proxy contract."""
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    global_mcp_server_manager.registry.clear()
    true_passthrough_server = MCPServer(
        server_id="tp-1",
        name="sample_docs",
        server_name="sample_docs",
        alias="sample_docs",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.true_passthrough,
    )
    global_mcp_server_manager.registry[true_passthrough_server.server_id] = true_passthrough_server

    upstream_payload, mock_client = _make_upstream_metadata_client()
    try:
        with patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=mock_client):
            result = await _build_oauth_protected_resource_response(
                request=_make_request(),
                mcp_server_name="sample_docs",
                use_standard_pattern=True,
            )

        assert result == upstream_payload
        assert result["resource"] == "https://upstream.example.com/mcp"
    finally:
        global_mcp_server_manager.registry.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("auth_type", [MCPAuth.true_passthrough, MCPAuth.oauth_delegate])
@pytest.mark.parametrize("use_standard_pattern", [True, False])
async def test_oauth_protected_resource_dcr_bridge_returns_gateway_facade(auth_type, use_standard_pattern):
    """With dcr_bridge on, discovery flips from the upstream-verbatim contract to the gateway
    facade: resource is the gateway URL the client dialed and authorization_servers names the
    gateway's per-server AS, so DCR-only clients (which enforce the RFC 9728 resource match)
    can register and sign in through the gateway. No upstream metadata fetch happens."""
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    global_mcp_server_manager.registry.clear()
    bridge_server = MCPServer(
        server_id="bridge-1",
        name="sample_docs",
        server_name="sample_docs",
        alias="sample_docs",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=auth_type,
        dcr_bridge=True,
        scopes=["read"],
        registration_url="https://okta.example.com/register",
    )
    global_mcp_server_manager.registry[bridge_server.server_id] = bridge_server

    try:
        with patch.object(discoverable_endpoints, "get_async_httpx_client") as mock_client_factory:
            result = await _build_oauth_protected_resource_response(
                request=_make_request(),
                mcp_server_name="sample_docs",
                use_standard_pattern=use_standard_pattern,
            )
    finally:
        global_mcp_server_manager.registry.clear()

    expected_resource = (
        "https://gateway.example.com/mcp/sample_docs"
        if use_standard_pattern
        else "https://gateway.example.com/sample_docs/mcp"
    )
    assert result == {
        "authorization_servers": ["https://gateway.example.com/sample_docs"],
        "resource": expected_resource,
        "scopes_supported": ["read"],
    }
    mock_client_factory.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("issuer", ["https://upstream.example.com", "https://identity.example.com/tenant"])
@pytest.mark.parametrize("on_startup", [True, False])
async def test_delegate_configured_metadata_is_lazy_and_rewrites_only_the_requested_resource(
    issuer, on_startup, config_only_mcp_manager_factory
):
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy.mcp_server import mcp_server_manager

    manager: Final = config_only_mcp_manager_factory()
    manager._oauth_discovery_on_startup = on_startup
    metadata_url: Final = "https://upstream.example.com/.well-known/oauth-protected-resource/tools?client_id=a%2Bb&scope=read%20docs&flag=&scope=write"
    config: Final = {
        "url": "https://upstream.example.com/tools/mcp?client_id=a%2Bb",
        "auth_type": "oauth_delegate",
        "transport": "http",
        "upstream_resource_metadata_url": metadata_url,
        "use_litellm_resource_url": True,
        "resource_metadata_cache_ttl_seconds": 20,
    }
    payload: Final = {
        "resource": config["url"],
        "authorization_servers": [issuer],
        "scopes_supported": ["read"],
        "extension": {"value": 42},
    }
    updated: Final = {**payload, "scopes_supported": ["write"]}
    requests: Final[list[str]] = []

    async def upstream(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        await asyncio.sleep(0)
        return httpx.Response(200, json=payload if len(requests) == 1 else updated)

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as http_client:
        client: Final = AsyncHTTPHandler(client=http_client)
        with (
            patch.object(mcp_server_manager, "global_mcp_server_manager", manager),
            patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=client),
            patch.object(discoverable_endpoints, "time") as clock,
            patch.object(manager, "_descovery_metadata", return_value=None) as discover,
            patch.object(mcp_server_manager.verbose_logger, "warning") as warning,
        ):
            clock.time.return_value = 100
            await manager.load_servers_from_config({"docs": config})
            await asyncio.sleep(0)
            with patch.object(manager, "get_tools_from_server", return_value=[]) as list_tools:
                await manager._initialize_tool_name_to_mcp_server_name_mapping()
                list_tools.assert_not_awaited()
            assert requests == []
            discover.assert_not_awaited()
            assert not any("no discovery source" in str(call) for call in warning.call_args_list)

            async def read(standard: bool):
                return await _build_oauth_protected_resource_response(_make_request(), "docs", standard)

            for i in range(discoverable_endpoints._OAUTH_METADATA_CACHE_MAX_SIZE):
                _OAUTH_METADATA_CACHE[(str(i), "other")] = (400, payload)
            results: Final = await asyncio.gather(*(read(i % 2 == 0) for i in range(16)))
            assert len(_OAUTH_METADATA_CACHE) == discoverable_endpoints._OAUTH_METADATA_CACHE_MAX_SIZE
            for index, result in enumerate(results):
                path: Final = "mcp/docs" if index % 2 == 0 else "docs/mcp"
                assert result == {**payload, "resource": f"https://gateway.example.com/{path}"}
            assert requests == [metadata_url]
            clock.time.return_value = 119
            assert await read(True) == results[0]
            clock.time.return_value = 120
            assert await read(False) == {**updated, "resource": "https://gateway.example.com/docs/mcp"}
            assert requests == [metadata_url, metadata_url]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        httpx.Response(404),
        httpx.Response(302),
        httpx.Response(200, text="invalid"),
        httpx.Response(200, json={}),
        httpx.ReadTimeout("timeout"),
        httpx.ConnectError("unavailable"),
    ],
)
async def test_configured_metadata_url_is_authoritative_and_isolates_clients(failure, config_only_mcp_manager_factory):
    from litellm.proxy.mcp_server import mcp_server_manager

    manager: Final = config_only_mcp_manager_factory()
    config: Final = {"url": "https://upstream.example.com/mcp", "auth_type": "oauth_delegate", "transport": "http"}
    endpoint: Final = "https://upstream.example.com/.well-known/oauth-protected-resource?client_id="
    payload, client = _make_upstream_metadata_client()
    client.get_with_response_limit = AsyncMock(side_effect=[failure, httpx.Response(200, json=payload)])
    with (
        patch.object(mcp_server_manager, "global_mcp_server_manager", manager),
        patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=client),
    ):
        await manager.load_servers_from_config({"docs": {**config, "upstream_resource_metadata_url": endpoint + "a"}})
        failures: Final = await asyncio.gather(
            *(_build_oauth_protected_resource_response(_make_request(), "docs", True) for _ in range(8)),
            return_exceptions=True,
        )
        assert all(isinstance(error, HTTPException) and error.status_code == 502 for error in failures)
        client.get_with_response_limit.assert_awaited_once()
        await manager.load_servers_from_config({"docs": {**config, "upstream_resource_metadata_url": endpoint + "b"}})
        assert await _build_oauth_protected_resource_response(_make_request(), "docs", True) == payload
        calls: Final = client.get_with_response_limit.await_args_list
        assert [call.args[0] for call in calls] == [endpoint + "a", endpoint + "b"]
        assert all(call.kwargs["follow_redirects"] is False for call in calls)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid",
    [
        {"use_litellm_resource_url": "false"},
        {"auth_type": "true_passthrough"},
        {"dcr_bridge": True},
        {"upstream_resource_metadata_url": "https://other.example.com/metadata"},
        {"upstream_resource_metadata_url": "relative/path"},
        {"upstream_resource_metadata_url": "https://upstream.example.com/metadata#fragment"},
        {"resource_metadata_cache_ttl_seconds": 0},
        {"resource_metadata_cache_ttl_seconds": True},
    ],
)
async def test_invalid_delegate_discovery_settings_are_rejected(invalid):
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager

    config: Final = {
        "url": "https://upstream.example.com/mcp",
        "transport": "http",
        "auth_type": "oauth_delegate",
        "use_litellm_resource_url": True,
        **invalid,
    }
    with pytest.raises(ValueError, match="docs"):
        await MCPServerManager().load_servers_from_config({"docs": config})


@pytest.mark.asyncio
@pytest.mark.parametrize("manual", [False, True])
async def test_delegate_browser_sign_in_discovers_endpoints_only_when_needed(config_only_mcp_manager_factory, manual):
    from litellm.proxy.mcp_server import mcp_server_manager

    manager: Final = config_only_mcp_manager_factory()
    url: Final = "https://upstream.example.com/mcp"
    issuer: Final = "https://identity.example.com/tenant"
    config: Final = {
        "url": url,
        "auth_type": "oauth_delegate",
        "transport": "http",
        "upstream_resource_metadata_url": url + "/metadata?client_id=docs",
    }
    if manual:
        config.update(authorization_url=issuer + "/authorize", token_url=issuer + "/token")
    document: Final = {"resource": url, "authorization_servers": [issuer], "scopes_supported": ["read"]}
    metadata: Final = mcp_server_manager.MCPOAuthMetadata(
        authorization_url=issuer + "/authorize", token_url=issuer + "/token", registration_url=issuer + "/register"
    )
    with (
        patch.object(mcp_server_manager, "global_mcp_server_manager", manager),
        patch.object(discoverable_endpoints, "fetch_upstream_oauth_protected_resource", return_value=document) as fetch,
        patch.object(manager, "_fetch_authorization_server_metadata", return_value=metadata) as discover,
        patch.object(discoverable_endpoints, "mint_ephemeral_dcr_client", return_value=None) as mint,
        patch.object(discoverable_endpoints, "validate_trusted_redirect_uri"),
    ):
        await manager.load_servers_from_config({"docs": config})
        server: Final = next(iter(manager.config_mcp_servers.values()))
        await manager.ensure_oauth_metadata_discovered(server)
        await asyncio.sleep(0)
        fetch.assert_not_awaited()
        await discoverable_endpoints.resolve_ephemeral_dcr_client(
            _make_request(), server, "a" * 43, "S256", "https://gateway.example.com/callback"
        )
        resolved: Final = mint.await_args.args[1]
        assert resolved.effective_authorization_url == issuer + "/authorize"
        assert resolved.effective_registration_url == issuer + "/register"
        assert resolved.effective_token_url == issuer + "/token"
        assert list(resolved.scopes) == ["read"]
        fetch.assert_awaited_once()
        discover.assert_awaited_once_with([issuer], url)


@pytest.mark.asyncio
async def test_default_discovery_preserves_warm_successes_when_cache_is_full():
    server: Final = MCPServer(
        server_id="other",
        name="other",
        server_name="other",
        url="https://upstream.example.com",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth_delegate,
    )
    expiry: Final = time.time() + 300
    for i in range(discoverable_endpoints._OAUTH_METADATA_CACHE_MAX_SIZE):
        _OAUTH_METADATA_CACHE[(str(i), "warm")] = (expiry, {"resource": "https://upstream.example.com"})
    client: Final = MagicMock()
    client.get = AsyncMock(return_value=httpx.Response(404))
    with patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=client):
        assert await discoverable_endpoints.fetch_upstream_oauth_protected_resource(server) is None
    assert len(_OAUTH_METADATA_CACHE) == discoverable_endpoints._OAUTH_METADATA_CACHE_MAX_SIZE
    assert all(payload is not None for _, payload in _OAUTH_METADATA_CACHE.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("on_startup", [True, False])
async def test_explicit_metadata_preserves_pinned_issuer_precedence(on_startup, config_only_mcp_manager_factory):
    from litellm.proxy.mcp_server import mcp_server_manager

    manager: Final = config_only_mcp_manager_factory()
    manager._oauth_discovery_on_startup = on_startup
    url: Final = "https://upstream.example.com/mcp"
    issuer: Final = "https://identity.example.com/tenant"
    config: Final = {
        "url": url,
        "auth_type": "oauth_delegate",
        "transport": "http",
        "upstream_resource_metadata_url": url + "/metadata?client_id=docs",
        "issuer": issuer,
        "authorization_url": url + "/authorize",
        "token_url": url + "/token",
        "registration_url": url + "/register",
    }
    with (
        patch.object(manager, "_fetch_single_authorization_server_metadata", return_value=None) as fetch,
        patch.object(
            discoverable_endpoints,
            "fetch_upstream_oauth_protected_resource",
            return_value={"resource": url, "authorization_servers": [url]},
        ) as prm,
    ):
        await manager.load_servers_from_config({"docs": config})
        server: Final = next(iter(manager.config_mcp_servers.values()))
        fetch.assert_not_awaited()
        prm.assert_not_awaited()
        assert server.issuer_is_anchored
        assert server.effective_authorization_url is None
        assert server.effective_registration_url is None
        assert server.effective_token_url is None
        assert await manager._discover_oauth_metadata_for_server(server) is None
        fetch.assert_awaited_once_with(issuer, issuer, require_issuer=issuer)

        fetch.return_value = mcp_server_manager.MCPOAuthMetadata(
            authorization_url=issuer + "/authorize", token_url=issuer + "/token", scopes=["profile", "email"]
        )
        resolved: Final = await manager._discover_oauth_metadata_for_server(server)
        assert resolved is not None
        assert resolved.authorization_url == issuer + "/authorize"
        assert resolved.scopes is None
