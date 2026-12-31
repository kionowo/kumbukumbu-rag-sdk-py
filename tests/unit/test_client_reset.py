"""reset_scope and reset_tenant post to the server's two reset endpoints.

The HTTP transport is httpx's MockTransport, so the request the client sends
is the one checked: method, path and body, with no server.
"""

from __future__ import annotations

import json

import httpx
import pytest

from kumbukumbu_rag_sdk import RAGClient


def _client_recording(requests: list) -> RAGClient:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={})

    client = RAGClient(base_url="http://rag.invalid", tenant_id="acme", app_id="chat")
    # The RestClient sends paths relative to its httpx client's base_url.
    client._rest._client = httpx.AsyncClient(
        base_url="http://rag.invalid", transport=httpx.MockTransport(handler)
    )
    return client


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("method, path", [
    ("reset_scope", "/admin/reset"),
    ("reset_tenant", "/admin/tenant-reset"),
])
async def test_each_reset_posts_to_its_endpoint(method, path):
    requests: list[httpx.Request] = []
    client = _client_recording(requests)

    await getattr(client, method)()

    assert len(requests) == 1
    assert requests[0].method == "POST"
    assert requests[0].url.path == path
    assert json.loads(requests[0].content or b"{}") == {}
