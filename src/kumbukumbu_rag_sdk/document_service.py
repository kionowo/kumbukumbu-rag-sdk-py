"""Document management service for Kumbukumbu RAG SDK."""

from .models import Document, DocumentInput, IngestRequest, IngestResponse, ListDocumentsResponse
from .rest_client import RestClient, read_as, segment


class DocumentService:
    """Service for document management operations."""

    def __init__(self, rest: RestClient) -> None:
        """
        Initialize DocumentService.

        Args:
            rest: RestClient instance for HTTP requests
        """
        self.rest = rest

    async def list_documents(
        self,
        limit: int = 100,
        offset: int = 0,
    ) -> ListDocumentsResponse:
        """
        List all documents with pagination.

        Args:
            limit: Maximum number of documents to return (default: 100)
            offset: Number of documents to skip (default: 0)

        Returns:
            ListDocumentsResponse with documents and pagination info
        """
        response = await self.rest.get(
            "/documents",
            params={"limit": limit, "offset": offset},
        )
        return read_as(ListDocumentsResponse, response)

    async def get_document(self, document_id: str) -> Document:
        """
        Get a specific document by ID.

        Args:
            document_id: Document identifier

        Returns:
            Document model

        Raises:
            ResourceNotFoundError: If document not found
        """
        encoded_id = segment(document_id)
        response = await self.rest.get(f"/documents/{encoded_id}")
        return read_as(Document, response)

    async def upsert_document(self, document: DocumentInput) -> Document:
        """
        Store one document, replacing the one that has its id.

        Args:
            document: The document

        Returns:
            The document as the server stored it
        """
        response = await self.rest.post("/documents", json=document.model_dump())
        return read_as(Document, response)

    async def delete_document(self, document_id: str) -> bool:
        """
        Delete a specific document.

        Args:
            document_id: Document identifier

        Returns:
            True if deletion was successful

        Raises:
            ResourceNotFoundError: If document not found
        """
        encoded_id = segment(document_id)
        response = await self.rest.delete(f"/documents/{encoded_id}")
        return bool(response.get("success", True))

    async def ingest(self, request: IngestRequest) -> IngestResponse:
        """
        Ingest documents into the RAG system.

        Args:
            request: IngestRequest with documents and chunking parameters

        Returns:
            IngestResponse with ingestion results

        Example:
            >>> request = IngestRequest(documents=[
            ...     DocumentInput(id="doc1", text="Hello world", metadata={}),
            ... ])
            >>> response = await service.ingest(request)
            >>> print(f"Created {response.chunks_created} chunks")
        """
        response = await self.rest.post("/ingest", json=request.model_dump())
        return read_as(IngestResponse, response)

    async def ingest_batch(self, request: IngestRequest) -> IngestResponse:
        """
        Batch ingest documents into the RAG system.

        Args:
            request: IngestRequest with documents and chunking parameters

        Returns:
            IngestResponse with ingestion results

        Note:
            This endpoint delegates to /ingest internally on the server.
        """
        response = await self.rest.post("/ingest/batch", json=request.model_dump())
        return read_as(IngestResponse, response)
