"""Pytest configuration and fixtures for Kumbukumbu RAG SDK tests."""

import os
from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from kumbukumbu_rag_sdk import RAGClient

# ============================================================================
# Unit Test Fixtures (Mocked)
# ============================================================================


@pytest.fixture
def mock_httpx_response() -> MagicMock:
    """Create a mock httpx.Response."""
    response = MagicMock(spec=httpx.Response)
    response.status_code = 200
    response.json.return_value = {}
    response.text = ""
    return response


@pytest.fixture
def mock_httpx_client(mock_httpx_response: MagicMock) -> AsyncMock:
    """Create a mock httpx.AsyncClient."""
    client = AsyncMock(spec=httpx.AsyncClient)
    client.request = AsyncMock(return_value=mock_httpx_response)
    client.get = AsyncMock(return_value=mock_httpx_response)
    client.post = AsyncMock(return_value=mock_httpx_response)
    client.delete = AsyncMock(return_value=mock_httpx_response)
    client.aclose = AsyncMock()
    return client


@pytest.fixture
async def rag_client_mocked() -> RAGClient:
    """Create a RAGClient with mocked HTTP layer."""
    return RAGClient(base_url="http://localhost:8000")


# ============================================================================
# Integration Test Fixtures (Real Server)
# ============================================================================


@pytest.fixture
def rag_server_url() -> str:
    """Get RAG server URL from environment or use default."""
    return os.getenv("KUMBUKUMBU_RAG_URL", "http://localhost:8000")


@pytest.fixture
async def rag_client(rag_server_url: str) -> RAGClient:
    """Create a real RAGClient for integration tests.

    Skips test if server is not available.
    """
    client = RAGClient(
        base_url=rag_server_url,
        api_key=os.getenv("KUMBUKUMBU_RAG_API_KEY"),
        tenant_id="sdk-py-live",
    )

    # Try to connect and check if server is ready
    try:
        async with client:
            await client.health.health()
    except Exception as e:
        pytest.skip(f"RAG server not available at {rag_server_url}: {e}")

    # Return client for test
    async with client as c:
        yield c


@pytest.fixture
async def cleanup_collections(rag_client: RAGClient) -> list:
    """Fixture to automatically cleanup test collections.

    Yields a list where tests can add collection names to cleanup.
    """
    collections_to_cleanup = []
    yield collections_to_cleanup

    # Cleanup
    for name in collections_to_cleanup:
        try:
            await rag_client.collections.delete_collection(name)
        except Exception:
            # Ignore cleanup errors
            pass


@pytest.fixture
async def cleanup_documents(rag_client: RAGClient) -> list:
    """Fixture to automatically cleanup test documents.

    Yields a list where tests can add document IDs to cleanup.
    """
    documents_to_cleanup = []
    yield documents_to_cleanup

    # Cleanup
    for doc_id in documents_to_cleanup:
        try:
            await rag_client.documents.delete_document(doc_id)
        except Exception:
            # Ignore cleanup errors
            pass


# ============================================================================
# Helper Functions
# ============================================================================


def create_mock_response(
    status_code: int = 200,
    json_data: Dict[str, Any] | None = None,
) -> MagicMock:
    """Create a mock HTTP response with given status and JSON data."""
    response = MagicMock(spec=httpx.Response)
    response.status_code = status_code
    response.json.return_value = json_data or {}
    response.text = ""
    return response
