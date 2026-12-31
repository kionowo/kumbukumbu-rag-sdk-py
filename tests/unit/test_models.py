"""Unit tests for Kumbukumbu RAG SDK models."""

import pytest

from kumbukumbu_rag_sdk import (
    Collection,
    DocumentInput,
    HealthResponse,
    InfoResponse,
    IngestRequest,
    IngestResponse,
    ListCollectionsResponse,
    ListDocumentsResponse,
    LivenessResponse,
    ReadinessResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
)


@pytest.mark.unit
class TestRequestModels:
    """Test request model validation and serialization."""

    def test_document_input_minimal(self) -> None:
        """Test DocumentInput with minimal fields."""
        doc = DocumentInput(id="doc1", text="Hello world")
        assert doc.id == "doc1"
        assert doc.text == "Hello world"
        assert doc.metadata == {}

    def test_document_input_with_metadata(self) -> None:
        """Test DocumentInput with metadata."""
        doc = DocumentInput(
            id="doc1",
            text="Hello world",
            metadata={"source": "test", "type": "blog"},
        )
        assert doc.metadata == {"source": "test", "type": "blog"}

    def test_ingest_request_defaults(self) -> None:
        """Test IngestRequest with default chunking parameters."""
        request = IngestRequest(
            documents=[
                DocumentInput(id="doc1", text="Text 1"),
                DocumentInput(id="doc2", text="Text 2"),
            ]
        )
        assert len(request.documents) == 2
        assert request.chunk_size == 256
        assert request.overlap == 50

    def test_ingest_request_custom_chunking(self) -> None:
        """Test IngestRequest with custom chunking."""
        request = IngestRequest(
            documents=[DocumentInput(id="doc1", text="Text")],
            chunk_size=512,
            overlap=100,
        )
        assert request.chunk_size == 512
        assert request.overlap == 100

    def test_search_request_defaults(self) -> None:
        """Test SearchRequest with default parameters."""
        request = SearchRequest(query="machine learning")
        assert request.query == "machine learning"
        assert request.k == 5
        assert request.threshold is None

    def test_search_request_with_threshold(self) -> None:
        """Test SearchRequest with similarity threshold."""
        request = SearchRequest(query="test", k=10, threshold=0.7)
        assert request.threshold == 0.7

    def test_model_serialization(self) -> None:
        """Test that models can be serialized to dict."""
        doc = DocumentInput(id="doc1", text="Test")
        data = doc.model_dump()
        assert data["id"] == "doc1"
        assert data["text"] == "Test"


@pytest.mark.unit
class TestResponseModels:
    """Test response model parsing."""

    def test_ingest_response(self) -> None:
        """Test IngestResponse parsing."""
        response = IngestResponse(
            success=True,
            message="Documents ingested successfully",
            documents_processed=2,
            chunks_created=10,
        )
        assert response.success is True
        assert response.documents_processed == 2
        assert response.chunks_created == 10

    def test_search_result(self) -> None:
        """Test SearchResult parsing."""
        result = SearchResult(
            id="doc1",
            score=0.95,
            text="Machine learning is...",
            metadata={"source": "wiki"},
        )
        assert result.id == "doc1"
        assert result.score == 0.95
        assert result.metadata == {"source": "wiki"}

    def test_search_response(self) -> None:
        """Test SearchResponse parsing."""
        response = SearchResponse(
            query="machine learning",
            results=[
                SearchResult(
                    id="doc1",
                    score=0.95,
                    text="Text 1",
                    metadata={},
                ),
            ],
            latency_ms=42.5,
        )
        assert response.query == "machine learning"
        assert len(response.results) == 1
        assert response.latency_ms == 42.5

    def test_health_response(self) -> None:
        """Test HealthResponse parsing."""
        response = HealthResponse(
            status="healthy",
            version="0.1.0",
            uptime_seconds=3600,
            timestamp=1234567890,
        )
        assert response.status == "healthy"
        assert response.version == "0.1.0"
        assert response.uptime_seconds == 3600

    def test_collection_response(self) -> None:
        """Test Collection response parsing."""
        collection = Collection(
            name="test-docs",
            document_count=42,
            created_at="2024-01-01T00:00:00Z",
        )
        assert collection.name == "test-docs"
        assert collection.document_count == 42

    def test_list_collections_response(self) -> None:
        """Test ListCollectionsResponse parsing."""
        response = ListCollectionsResponse(
            collections=[
                Collection(
                    name="col1",
                    document_count=10,
                    created_at="2024-01-01T00:00:00Z",
                ),
            ]
        )
        assert len(response.collections) == 1
        assert response.collections[0].name == "col1"

    def test_list_documents_response(self) -> None:
        """Test ListDocumentsResponse parsing."""
        from kumbukumbu_rag_sdk import Document

        response = ListDocumentsResponse(
            documents=[
                Document(id="doc1", text="Text 1", metadata={}),
            ],
            total=100,
            limit=10,
            offset=0,
        )
        assert len(response.documents) == 1
        assert response.total == 100
        assert response.limit == 10


@pytest.mark.unit
class TestHealthModels:
    """Test health and monitoring models."""

    def test_liveness_response(self) -> None:
        """Test LivenessResponse."""
        response = LivenessResponse(live=True)
        assert response.live is True

    def test_readiness_response(self) -> None:
        """Test ReadinessResponse."""
        response = ReadinessResponse(
            ready=True,
            checks={"store": True, "metrics": True},
        )
        assert response.ready is True
        assert response.checks["store"] is True

    def test_info_response(self) -> None:
        """Test InfoResponse."""
        response = InfoResponse(
            name="kumbukumbu-rag-server",
            version="0.1.0",
            os="linux",
            arch="x86_64",
        )
        assert response.name == "kumbukumbu-rag-server"
        assert response.os == "linux"
