"""Unit tests for Kumbukumbu RAG SDK services."""

from unittest.mock import AsyncMock

import pytest

from kumbukumbu_rag_sdk import (
    CollectionService,
    DocumentInput,
    DocumentService,
    HealthService,
    IngestRequest,
    SearchRequest,
    SearchService,
)
from kumbukumbu_rag_sdk.rest_client import RestClient


@pytest.mark.unit
@pytest.mark.asyncio
class TestDocumentService:
    """Test DocumentService methods."""

    @pytest.fixture
    async def service(self) -> DocumentService:
        """Create DocumentService with mocked RestClient."""
        mock_rest = AsyncMock(spec=RestClient)
        return DocumentService(mock_rest)

    async def test_list_documents(self, service: DocumentService) -> None:
        """Test listing documents."""
        service.rest.get = AsyncMock(
            return_value={
                "documents": [],
                "total": 0,
                "limit": 100,
                "offset": 0,
            }
        )
        result = await service.list_documents(limit=50, offset=10)
        service.rest.get.assert_called_once_with(
            "/documents",
            params={"limit": 50, "offset": 10},
        )
        assert result.total == 0

    async def test_get_document(self, service: DocumentService) -> None:
        """Test getting a specific document."""
        service.rest.get = AsyncMock(
            return_value={
                "id": "doc1",
                "text": "Content",
                "metadata": {},
            }
        )
        result = await service.get_document("doc1")
        service.rest.get.assert_called_once_with("/documents/doc1")
        assert result.id == "doc1"

    async def test_delete_document(self, service: DocumentService) -> None:
        """Test deleting a document."""
        service.rest.delete = AsyncMock(return_value={"success": True})
        result = await service.delete_document("doc1")
        service.rest.delete.assert_called_once_with("/documents/doc1")
        assert result is True

    async def test_ingest(self, service: DocumentService) -> None:
        """Test ingesting documents."""
        service.rest.post = AsyncMock(
            return_value={
                "success": True,
                "message": "Ingested",
                "documents_processed": 2,
                "chunks_created": 10,
            }
        )
        request = IngestRequest(
            documents=[
                DocumentInput(id="doc1", text="Text 1"),
                DocumentInput(id="doc2", text="Text 2"),
            ]
        )
        result = await service.ingest(request)
        service.rest.post.assert_called_once()
        assert result.success is True
        assert result.documents_processed == 2
        assert result.chunks_created == 10

    async def test_ingest_batch(self, service: DocumentService) -> None:
        """Test batch ingesting documents."""
        service.rest.post = AsyncMock(
            return_value={
                "success": True,
                "message": "Batch ingested",
                "documents_processed": 5,
                "chunks_created": 25,
            }
        )
        request = IngestRequest(documents=[])
        await service.ingest_batch(request)
        service.rest.post.assert_called_once_with(
            "/ingest/batch",
            json=request.model_dump(),
        )


@pytest.mark.unit
@pytest.mark.asyncio
class TestSearchService:
    """Test SearchService methods."""

    @pytest.fixture
    async def service(self) -> SearchService:
        """Create SearchService with mocked RestClient."""
        mock_rest = AsyncMock(spec=RestClient)
        return SearchService(mock_rest)

    async def test_search(self, service: SearchService) -> None:
        """Test searching documents."""
        service.rest.post = AsyncMock(
            return_value={
                "query": "test",
                "results": [
                    {
                        "id": "doc1",
                        "score": 0.95,
                        "text": "Test content",
                        "metadata": {},
                    }
                ],
                "latency_ms": 42.5,
            }
        )
        request = SearchRequest(query="test", k=5)
        result = await service.search(request)
        service.rest.post.assert_called_once_with(
            "/search",
            json=request.model_dump(),
        )
        assert result.query == "test"
        assert len(result.results) == 1

    async def test_search_in_collection(
        self, service: SearchService
    ) -> None:
        """Test searching within a collection."""
        service.rest.post = AsyncMock(
            return_value={
                "query": "test",
                "results": [],
                "latency_ms": 10.0,
            }
        )
        request = SearchRequest(query="test")
        await service.search_in_collection("col1", request)
        service.rest.post.assert_called_once_with(
            "/search/col1",
            json=request.model_dump(),
        )


@pytest.mark.unit
@pytest.mark.asyncio
class TestCollectionService:
    """Test CollectionService methods."""

    @pytest.fixture
    async def service(self) -> CollectionService:
        """Create CollectionService with mocked RestClient."""
        mock_rest = AsyncMock(spec=RestClient)
        return CollectionService(mock_rest)

    async def test_list_collections(self, service: CollectionService) -> None:
        """Test listing collections."""
        service.rest.get = AsyncMock(return_value={"collections": []})
        result = await service.list_collections()
        service.rest.get.assert_called_once_with("/collections")
        assert result.collections == []

    async def test_get_collection(self, service: CollectionService) -> None:
        """Test getting a specific collection."""
        service.rest.get = AsyncMock(
            return_value={
                "name": "col1",
                "document_count": 42,
                "created_at": "2024-01-01T00:00:00Z",
            }
        )
        result = await service.get_collection("col1")
        service.rest.get.assert_called_once_with("/collections/col1")
        assert result.name == "col1"

    async def test_create_collection(self, service: CollectionService) -> None:
        """Test creating a collection."""
        service.rest.post = AsyncMock(
            return_value={
                "name": "new-col",
                "document_count": 0,
                "created_at": "2024-01-01T00:00:00Z",
            }
        )
        result = await service.create_collection("new-col")
        service.rest.post.assert_called_once_with(
            "/collections",
            json={"name": "new-col"},
        )
        assert result.name == "new-col"

    async def test_delete_collection(self, service: CollectionService) -> None:
        """Test deleting a collection."""
        service.rest.delete = AsyncMock(return_value={"success": True})
        result = await service.delete_collection("col1")
        service.rest.delete.assert_called_once_with("/collections/col1")
        assert result is True


@pytest.mark.unit
@pytest.mark.asyncio
class TestHealthService:
    """Test HealthService methods."""

    @pytest.fixture
    async def service(self) -> HealthService:
        """Create HealthService with mocked RestClient."""
        mock_rest = AsyncMock(spec=RestClient)
        return HealthService(mock_rest)

    async def test_health(self, service: HealthService) -> None:
        """Test health check."""
        service.rest.get = AsyncMock(
            return_value={
                "status": "healthy",
                "version": "0.1.0",
                "uptime_seconds": 3600,
                "timestamp": 1234567890,
            }
        )
        result = await service.health()
        service.rest.get.assert_called_once_with("/health")
        assert result.status == "healthy"

    async def test_liveness(self, service: HealthService) -> None:
        """Test liveness probe."""
        service.rest.get = AsyncMock(return_value={"live": True})
        result = await service.liveness()
        service.rest.get.assert_called_once_with("/health/live")
        assert result.live is True

    async def test_readiness(self, service: HealthService) -> None:
        """Test readiness probe."""
        service.rest.get = AsyncMock(
            return_value={"ready": True, "checks": {"store": True}}
        )
        result = await service.readiness()
        service.rest.get.assert_called_once_with("/health/ready")
        assert result.ready is True

    async def test_info(self, service: HealthService) -> None:
        """Test system info."""
        service.rest.get = AsyncMock(
            return_value={
                "name": "kumbukumbu-rag-server",
                "version": "0.1.0",
                "os": "linux",
                "arch": "x86_64",
            }
        )
        result = await service.info()
        service.rest.get.assert_called_once_with("/info")
        assert result.name == "kumbukumbu-rag-server"

    async def test_metrics(self, service: HealthService) -> None:
        """Test metrics endpoint."""
        # Mock the get_text method for metrics (returns plain text)
        metrics_text = "# Metrics\nkumbukumbu_documents_ingested 100\n"
        service.rest.get_text = AsyncMock(return_value=metrics_text)

        result = await service.metrics()
        service.rest.get_text.assert_called_once_with("/metrics")
        assert "kumbukumbu_documents_ingested" in result
