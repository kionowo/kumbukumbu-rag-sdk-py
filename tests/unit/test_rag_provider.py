"""Unit tests for RAGProvider."""

from unittest.mock import AsyncMock

import pytest

from kumbukumbu_rag_sdk import RAGProvider, RetrievedDocument
from kumbukumbu_rag_sdk.models import IngestResponse, SearchResponse, SearchResult

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def provider():
    """RAGProvider with defaults."""
    return RAGProvider(
        default_domain="test_domain",
        tenant_id="t1",
        app_id="a1",
    )


@pytest.fixture
def provider_custom_url():
    """RAGProvider with explicit base_url."""
    return RAGProvider(
        default_domain="docs",
        base_url="http://rag:9000",
        timeout=10.0,
    )


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_server_named_outside(monkeypatch):
    monkeypatch.delenv("KUMBUKUMBU_RAG_URL", raising=False)
    monkeypatch.delenv("KUMBUKUMBU_RAG_API_KEY", raising=False)


@pytest.mark.unit
class TestRAGProviderInit:
    def test_defaults(self, provider):
        assert provider.default_domain == "test_domain"
        assert provider.tenant_id == "t1"
        assert provider.app_id == "a1"
        assert provider.base_url == "http://localhost:8000"
        assert provider._initialized is False
        assert provider._client is None

    def test_custom_url(self, provider_custom_url):
        assert provider_custom_url.base_url == "http://rag:9000"
        assert provider_custom_url.timeout == 10.0

    def test_url_from_env(self, monkeypatch):
        monkeypatch.setenv("KUMBUKUMBU_RAG_URL", "http://env:5000")
        p = RAGProvider()
        assert p.base_url == "http://env:5000"

    def test_explicit_url_overrides_env(self, monkeypatch):
        monkeypatch.setenv("KUMBUKUMBU_RAG_URL", "http://env:5000")
        p = RAGProvider(base_url="http://explicit:6000")
        assert p.base_url == "http://explicit:6000"


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRAGProviderLifecycle:
    async def test_initialize_creates_client(self, provider):
        await provider.initialize()
        assert provider._initialized is True
        assert provider._client is not None
        assert provider._client.tenant_id == "t1"
        assert provider._client.app_id == "a1"

    async def test_double_initialize_is_noop(self, provider):
        await provider.initialize()
        client_ref = provider._client
        await provider.initialize()
        assert provider._client is client_ref

    async def test_close(self, provider):
        await provider.initialize()
        assert provider._initialized is True
        await provider.close()
        assert provider._initialized is False
        assert provider._client is None

    async def test_close_without_init(self, provider):
        # Should not raise
        await provider.close()
        assert provider._initialized is False

    async def test_context_manager(self):
        async with RAGProvider(default_domain="ctx") as p:
            assert p._initialized is True
        assert p._initialized is False

    def test_ensure_client_raises_before_init(self, provider):
        with pytest.raises(RuntimeError, match="not initialized"):
            provider._ensure_client()


# ---------------------------------------------------------------------------
# retrieve_documents
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRetrieveDocuments:
    async def test_retrieve_returns_documents(self, provider):
        await provider.initialize()

        mock_response = SearchResponse(
            query="test query",
            results=[
                SearchResult(
                    id="doc1",
                    score=0.95,
                    text="Hello world",
                    metadata={"title": "Greeting"},
                ),
                SearchResult(
                    id="doc2",
                    score=0.80,
                    text="Goodbye world",
                    metadata={"title": "Farewell"},
                ),
            ],
            latency_ms=12.5,
        )

        provider._client.search.search = AsyncMock(
            return_value=mock_response
        )

        docs = await provider.retrieve_documents("test query", k=2)

        assert len(docs) == 2
        assert isinstance(docs[0], RetrievedDocument)
        assert docs[0].page_content == "Hello world"
        assert docs[0].score == 0.95
        assert docs[0].metadata["title"] == "Greeting"
        assert docs[0].metadata["id"] == "doc1"
        assert docs[1].page_content == "Goodbye world"

    async def test_retrieve_uses_default_domain(self, provider):
        await provider.initialize()

        mock_response = SearchResponse(query="q", results=[], latency_ms=1.0)
        provider._client.search.search = AsyncMock(
            return_value=mock_response
        )

        await provider.retrieve_documents("q")

        request = provider._client.search.search.call_args[0][0]
        assert request.domain == "test_domain"  # default domain applied
        assert request.query == "q"

    async def test_retrieve_with_explicit_domain(self, provider):
        await provider.initialize()

        mock_response = SearchResponse(query="q", results=[], latency_ms=1.0)
        provider._client.search.search = AsyncMock(
            return_value=mock_response
        )

        await provider.retrieve_documents("q", domain="custom")

        request = provider._client.search.search.call_args[0][0]
        assert request.domain == "custom"

    async def test_retrieve_with_threshold(self, provider):
        await provider.initialize()

        mock_response = SearchResponse(query="q", results=[], latency_ms=1.0)
        provider._client.search.search = AsyncMock(
            return_value=mock_response
        )

        await provider.retrieve_documents("q", threshold=0.7)

        request = provider._client.search.search.call_args[0][0]
        assert request.threshold == 0.7

    async def test_retrieve_empty_results(self, provider):
        await provider.initialize()

        mock_response = SearchResponse(query="q", results=[], latency_ms=0.5)
        provider._client.search.search = AsyncMock(
            return_value=mock_response
        )

        docs = await provider.retrieve_documents("nothing")
        assert docs == []


# ---------------------------------------------------------------------------
# ingest_documents
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestIngestDocuments:
    async def test_ingest_documents(self, provider):
        await provider.initialize()

        mock_response = IngestResponse(
            success=True,
            message="Ingested 2 documents",
            documents_processed=2,
            chunks_created=5,
        )
        provider._client.documents.ingest = AsyncMock(return_value=mock_response)

        result = await provider.ingest_documents(
            [
                {"id": "d1", "text": "First doc", "metadata": {"k": "v"}},
                {"id": "d2", "text": "Second doc"},
            ],
            domain="my_domain",
        )

        assert result["success"] is True
        assert result["documents_processed"] == 2
        assert result["chunks_created"] == 5

        request = provider._client.documents.ingest.call_args[0][0]
        assert len(request.documents) == 2
        assert request.documents[0].id == "d1"
        assert request.documents[0].metadata == {"k": "v"}
        assert request.documents[1].metadata == {}
        assert request.domain == "my_domain"

    async def test_ingest_uses_default_domain(self, provider):
        await provider.initialize()

        mock_response = IngestResponse(
            success=True,
            message="ok",
            documents_processed=1,
            chunks_created=1,
        )
        provider._client.documents.ingest = AsyncMock(return_value=mock_response)

        await provider.ingest_documents([{"id": "d1", "text": "t"}])

        request = provider._client.documents.ingest.call_args[0][0]
        assert request.domain == "test_domain"

    async def test_ingest_custom_chunking(self, provider):
        await provider.initialize()

        mock_response = IngestResponse(
            success=True,
            message="ok",
            documents_processed=1,
            chunks_created=3,
        )
        provider._client.documents.ingest = AsyncMock(return_value=mock_response)

        await provider.ingest_documents(
            [{"id": "d1", "text": "t"}],
            chunk_size=100,
            chunk_overlap=20,
        )

        request = provider._client.documents.ingest.call_args[0][0]
        assert request.chunk_size == 100
        assert request.overlap == 20


# ---------------------------------------------------------------------------
# RetrievedDocument dataclass
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRetrievedDocument:
    def test_creation(self):
        doc = RetrievedDocument(
            page_content="hello",
            metadata={"source": "test"},
            score=0.9,
        )
        assert doc.page_content == "hello"
        assert doc.metadata == {"source": "test"}
        assert doc.score == 0.9

    def test_defaults(self):
        doc = RetrievedDocument(page_content="bare")
        assert doc.metadata == {}
        assert doc.score is None
