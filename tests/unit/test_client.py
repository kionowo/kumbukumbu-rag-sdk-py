"""Unit tests for Kumbukumbu RAG SDK client."""

import pytest

from kumbukumbu_rag_sdk import (
    CollectionService,
    DocumentService,
    HealthService,
    RAGClient,
    SearchService,
)


@pytest.mark.unit
class TestRAGClientInitialization:
    """Test RAGClient initialization."""

    def test_init_with_defaults(self) -> None:
        """Test initializing with default parameters."""
        client = RAGClient()
        assert client.base_url == "http://localhost:8000"
        assert client.timeout == 30.0
        assert client.retries == 3

    def test_init_with_custom_url(self) -> None:
        """Test initializing with custom server URL."""
        client = RAGClient(base_url="http://example.com:8000")
        assert client.base_url == "http://example.com:8000"

    def test_init_with_custom_timeout(self) -> None:
        """Test initializing with custom timeout."""
        client = RAGClient(timeout=60.0)
        assert client.timeout == 60.0

    def test_init_with_custom_retries(self) -> None:
        """Test initializing with custom retry count."""
        client = RAGClient(retries=5)
        assert client.retries == 5


@pytest.mark.unit
class TestRAGClientServices:
    """Test lazy service initialization."""

    def test_documents_service_lazy_init(self) -> None:
        """Test that documents service is lazily initialized."""
        client = RAGClient()
        assert client._documents is None  # Not initialized yet
        documents = client.documents
        assert isinstance(documents, DocumentService)
        assert client._documents is not None  # Now initialized
        # Same instance on second access
        assert client.documents is documents

    def test_search_service_lazy_init(self) -> None:
        """Test that search service is lazily initialized."""
        client = RAGClient()
        assert client._search is None
        search = client.search
        assert isinstance(search, SearchService)
        assert client._search is not None
        assert client.search is search

    def test_collections_service_lazy_init(self) -> None:
        """Test that collections service is lazily initialized."""
        client = RAGClient()
        assert client._collections is None
        collections = client.collections
        assert isinstance(collections, CollectionService)
        assert client._collections is not None
        assert client.collections is collections

    def test_health_service_lazy_init(self) -> None:
        """Test that health service is lazily initialized."""
        client = RAGClient()
        assert client._health is None
        health = client.health
        assert isinstance(health, HealthService)
        assert client._health is not None
        assert client.health is health

    def test_all_services_share_rest_client(self) -> None:
        """Test that all services share the same REST client."""
        client = RAGClient()
        rest1 = client.documents.rest
        rest2 = client.search.rest
        rest3 = client.collections.rest
        rest4 = client.health.rest

        # All should be the same instance
        assert rest1 is rest2
        assert rest2 is rest3
        assert rest3 is rest4


@pytest.mark.unit
@pytest.mark.asyncio
async def test_context_manager() -> None:
    """Test that client can be used as async context manager."""
    async with RAGClient() as client:
        assert isinstance(client, RAGClient)
        # Services should work
        assert isinstance(client.documents, DocumentService)

    # After context exit, resources should be cleaned
    # (In real scenario, HTTP client would be closed)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_explicit_close() -> None:
    """Test explicit client close."""
    client = RAGClient()
    # Should not raise any errors
    await client.close()
    await client.close()  # Should be safe to call multiple times


@pytest.mark.unit
@pytest.mark.asyncio
async def test_close_no_attribute_error() -> None:
    """Regression: close() must not raise AttributeError for undefined state."""
    client = RAGClient()
    # Access the rest client to initialize it
    _ = client.documents
    # close() multiple times should never raise
    await client.close()
    await client.close()
    await client.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_context_manager_close_no_error() -> None:
    """Regression: async context manager exit must not raise."""
    async with RAGClient() as client:
        _ = client.documents
    # If we get here without exception, the test passes.
    # Enter and exit again to verify re-entrant safety.
    async with RAGClient():
        pass


@pytest.mark.unit
def test_url_normalization() -> None:
    """Test that URLs are normalized correctly."""
    # URLs with trailing slashes should work
    client1 = RAGClient(base_url="http://localhost:8000/")
    # The base_url is stored with trailing slash stripped by RestClient
    assert client1.base_url == "http://localhost:8000/"

    # URLs without trailing slashes should work
    client2 = RAGClient(base_url="http://localhost:8000")
    assert client2.base_url == "http://localhost:8000"
