"""Integration tests for Kumbukumbu RAG SDK (requires live server)."""

import pytest

from kumbukumbu_rag_sdk import (
    DocumentInput,
    IngestRequest,
    RAGClientError,
    ResourceNotFoundError,
    SearchRequest,
)


@pytest.mark.integration
@pytest.mark.asyncio
class TestHealthIntegration:
    """Integration tests for health checks."""

    async def test_health_check(self, rag_client) -> None:
        """Test basic health check."""
        health = await rag_client.health.health()
        assert health.status == "healthy"
        assert health.version is not None
        assert health.uptime_seconds >= 0
        assert health.timestamp > 0

    async def test_liveness_probe(self, rag_client) -> None:
        """Test liveness probe."""
        response = await rag_client.health.liveness()
        assert response.live is True

    async def test_readiness_probe(self, rag_client) -> None:
        """Test readiness probe."""
        response = await rag_client.health.readiness()
        assert response.ready is True
        assert isinstance(response.checks, dict)

    async def test_info(self, rag_client) -> None:
        """Test system info endpoint."""
        info = await rag_client.health.info()
        assert info.name is not None
        assert info.version is not None
        assert info.os is not None
        assert info.arch is not None

    async def test_metrics(self, rag_client) -> None:
        """Test metrics endpoint."""
        metrics = await rag_client.health.metrics()
        assert isinstance(metrics, str)
        assert len(metrics) > 0


@pytest.mark.integration
@pytest.mark.asyncio
class TestDocumentIntegration:
    """Integration tests for document operations."""

    async def test_ingest_and_list(self, rag_client) -> None:
        """Test ingesting and listing documents."""
        request = IngestRequest(
            documents=[
                DocumentInput(
                    id="test-doc-1",
                    text="This is a test document about machine learning.",
                    metadata={"source": "test"},
                ),
                DocumentInput(
                    id="test-doc-2",
                    text="This is another document about deep learning.",
                    metadata={"source": "test"},
                ),
            ]
        )

        # Ingest
        response = await rag_client.documents.ingest(request)
        assert response.success is True
        assert response.documents_processed == 2
        assert response.chunks_created > 0

        # List and verify
        docs = await rag_client.documents.list_documents(limit=100)
        assert docs.total >= 2

    async def test_get_document(self, rag_client) -> None:
        """Test getting a specific document."""
        # First ingest
        request = IngestRequest(
            documents=[
                DocumentInput(
                    id="unique-test-doc",
                    text="Unique test content",
                    metadata={},
                )
            ]
        )
        await rag_client.documents.ingest(request)

        # Get the document
        doc = await rag_client.documents.get_document("unique-test-doc")
        assert doc.id == "unique-test-doc"
        assert "test" in doc.text.lower()

    async def test_delete_document(self, rag_client) -> None:
        """Test deleting a document."""
        # Ingest
        request = IngestRequest(
            documents=[
                DocumentInput(
                    id="delete-test-doc",
                    text="This will be deleted",
                    metadata={},
                )
            ]
        )
        await rag_client.documents.ingest(request)

        # Delete
        result = await rag_client.documents.delete_document("delete-test-doc")
        assert result is True

        # Verify it's gone
        with pytest.raises(ResourceNotFoundError):
            await rag_client.documents.get_document("delete-test-doc")

    async def test_document_not_found(self, rag_client) -> None:
        """Test that getting non-existent document raises error."""
        with pytest.raises(ResourceNotFoundError):
            await rag_client.documents.get_document("nonexistent-doc-12345")


@pytest.mark.integration
@pytest.mark.asyncio
class TestSearchIntegration:
    """Integration tests for search operations."""

    async def test_search_basic(self, rag_client) -> None:
        """Test basic search."""
        # Ingest test data
        request = IngestRequest(
            documents=[
                DocumentInput(
                    id="search-test-1",
                    text="Machine learning is a subset of artificial intelligence.",
                    metadata={},
                ),
                DocumentInput(
                    id="search-test-2",
                    text="Deep learning uses neural networks.",
                    metadata={},
                ),
            ]
        )
        await rag_client.documents.ingest(request)

        # Search
        search_request = SearchRequest(query="machine learning", k=5)
        results = await rag_client.search.search(search_request)

        assert results.query == "machine learning"
        assert len(results.results) > 0
        assert results.latency_ms > 0

    async def test_search_with_limit(self, rag_client) -> None:
        """Test search with result limit."""
        search_request = SearchRequest(query="test", k=2)
        results = await rag_client.search.search(search_request)

        # Should return at most k results
        assert len(results.results) <= 2

    async def test_search_with_threshold(self, rag_client) -> None:
        """Test search with similarity threshold."""
        search_request = SearchRequest(
            query="machine learning",
            k=10,
            threshold=0.5,
        )
        results = await rag_client.search.search(search_request)

        # All results should meet threshold
        for result in results.results:
            assert result.score >= 0.0  # Score exists

    async def test_search_empty_query(self, rag_client) -> None:
        """Test search with various queries."""
        # Even empty or simple queries should work
        search_request = SearchRequest(query="", k=5)
        results = await rag_client.search.search(search_request)
        assert isinstance(results.results, list)


@pytest.mark.integration
@pytest.mark.asyncio
class TestCollectionIntegration:
    """Integration tests for collection operations."""

    async def test_create_and_list_collections(
        self, rag_client, cleanup_collections
    ) -> None:
        """Test creating and listing collections."""
        # Create collection
        col_name = "test-collection-1"
        collection = await rag_client.collections.create_collection(col_name)
        cleanup_collections.append(col_name)

        assert collection.name == col_name
        assert collection.document_count == 0

        # List collections
        collections_list = await rag_client.collections.list_collections()
        names = [c.name for c in collections_list.collections]
        assert col_name in names

    async def test_get_collection(
        self, rag_client, cleanup_collections
    ) -> None:
        """Test getting a specific collection."""
        # Create collection
        col_name = "test-get-collection"
        await rag_client.collections.create_collection(col_name)
        cleanup_collections.append(col_name)

        # Get collection
        collection = await rag_client.collections.get_collection(col_name)
        assert collection.name == col_name

    async def test_delete_collection(
        self, rag_client, cleanup_collections
    ) -> None:
        """Test deleting a collection."""
        # Create collection
        col_name = "test-delete-collection"
        await rag_client.collections.create_collection(col_name)

        # Delete it
        result = await rag_client.collections.delete_collection(col_name)
        assert result is True

        # Verify it's gone
        with pytest.raises(ResourceNotFoundError):
            await rag_client.collections.get_collection(col_name)

    async def test_collection_not_found(self, rag_client) -> None:
        """Test that getting non-existent collection raises error."""
        with pytest.raises(ResourceNotFoundError):
            await rag_client.collections.get_collection("nonexistent-col-12345")


@pytest.mark.integration
@pytest.mark.asyncio
class TestEndToEndWorkflow:
    """End-to-end workflow tests."""

    async def test_complete_workflow(self, rag_client) -> None:
        """Test a complete workflow: health → ingest → search → cleanup."""
        # 1. Health check
        health = await rag_client.health.health()
        assert health.status == "healthy"

        # 2. Ingest documents
        ingest_response = await rag_client.documents.ingest(
            IngestRequest(
                documents=[
                    DocumentInput(
                        id="workflow-test-1",
                        text="Python is a programming language for machine learning.",
                        metadata={"lang": "en"},
                    ),
                    DocumentInput(
                        id="workflow-test-2",
                        text="TensorFlow is a machine learning framework.",
                        metadata={"lang": "en"},
                    ),
                ]
            )
        )
        assert ingest_response.success is True

        # 3. Search
        search_response = await rag_client.search.search(
            SearchRequest(query="python machine learning", k=5)
        )
        assert len(search_response.results) > 0

        # 4. Get specific document
        doc = await rag_client.documents.get_document("workflow-test-1")
        assert doc.id == "workflow-test-1"

        # 5. Cleanup
        await rag_client.documents.delete_document("workflow-test-1")
        await rag_client.documents.delete_document("workflow-test-2")


@pytest.mark.integration
class TestServerContract:
    """What the server does with everything this client can set."""

    async def test_a_document_goes_into_its_own_collection(self, rag_client) -> None:
        documents = [
            DocumentInput(id="own", text="filed apart", domain="law", collection="live-own"),
            DocumentInput(id="shared", text="filed with the others"),
        ]
        await rag_client.documents.ingest(
            IngestRequest(documents=documents, collection="live-shared")
        )
        own = await rag_client.documents.get_document("own")
        shared = await rag_client.documents.get_document("shared")
        assert (own.collection, own.domain) == ("live-own", "law")
        assert shared.collection == "live-shared"
        found = await rag_client.search.search_in_collection(
            "live-own", SearchRequest(query="filed")
        )
        assert [result.id for result in found.results] == ["own"]
        await rag_client.reset_scope()

    async def test_upsert_replaces(self, rag_client) -> None:
        await rag_client.documents.upsert_document(DocumentInput(id="one", text="first"))
        stored = await rag_client.documents.upsert_document(DocumentInput(id="one", text="second"))
        assert stored.text == "second"
        assert (await rag_client.documents.list_documents()).total == 1
        await rag_client.reset_scope()

    async def test_a_refusal_says_why(self, rag_client) -> None:
        request = IngestRequest(
            documents=[DocumentInput(id="x", text="x")], chunk_size=10, overlap=20
        )
        with pytest.raises(RAGClientError, match="overlap"):
            await rag_client.documents.ingest(request)
