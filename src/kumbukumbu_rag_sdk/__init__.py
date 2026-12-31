"""Kumbukumbu RAG SDK.

Async client for the Kumbukumbu RAG (retrieval-augmented generation) server:
document ingestion, search and collections.

Example:
    >>> from kumbukumbu_rag_sdk import KumbukumbuRAGClient, IngestRequest, DocumentInput
    >>> async with KumbukumbuRAGClient() as client:
    ...     # Ingest documents
    ...     request = IngestRequest(documents=[
    ...         DocumentInput(id="doc1", text="Hello world", metadata={})
    ...     ])
    ...     response = await client.documents.ingest(request)
    ...     # Search
    ...     from kumbukumbu_rag_sdk import SearchRequest
    ...     results = await client.search.search(SearchRequest(query="hello", k=5))
"""

# Client
from .client import KumbukumbuRAGClient

# Models - Request
# Services
from .collection_service import CollectionService
from .document_service import DocumentService

# Errors
from .errors import (
    ConnectionError,
    RAGClientError,
    ResourceNotFoundError,
    ServerError,
    TimeoutError,
    ValidationError,
)
from .health_service import HealthService

# Models - Response
# Models - Data
from .models import (
    Collection,
    Document,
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

# RAG Provider (high-level facade)
from .rag_provider import RAGProvider, RetrievedDocument
from .search_service import SearchService

__version__ = "0.1.0"

# Convenience alias
RAGClient = KumbukumbuRAGClient

__all__ = [
    # Version
    "__version__",
    # Client
    "KumbukumbuRAGClient",
    "RAGClient",
    # RAG Provider
    "RAGProvider",
    "RetrievedDocument",
    # Services
    "DocumentService",
    "SearchService",
    "CollectionService",
    "HealthService",
    # Request Models
    "DocumentInput",
    "IngestRequest",
    "SearchRequest",
    # Response Models
    "IngestResponse",
    "SearchResponse",
    "SearchResult",
    "Document",
    "Collection",
    "ListDocumentsResponse",
    "ListCollectionsResponse",
    "HealthResponse",
    "LivenessResponse",
    "ReadinessResponse",
    "InfoResponse",
    # Errors
    "RAGClientError",
    "ConnectionError",
    "ServerError",
    "ValidationError",
    "ResourceNotFoundError",
    "TimeoutError",
]
