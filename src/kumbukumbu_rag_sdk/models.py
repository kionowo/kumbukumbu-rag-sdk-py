"""Pydantic models for Kumbukumbu RAG SDK."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

# ============================================================================
# Request Models
# ============================================================================


class _Request(BaseModel):
    """A misspelt field is refused: dropped, it would change nothing in silence."""

    model_config = ConfigDict(extra="forbid")


class DocumentInput(_Request):
    """Input document for ingestion."""

    id: str = Field(..., description="Unique document identifier")
    text: str = Field(..., description="Document content")
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Optional metadata key-value pairs"
    )
    domain: Optional[str] = Field(
        default=None,
        description="Tag for scoped search; the request's own when None",
    )
    collection: Optional[str] = Field(
        default=None,
        description="Collection to file it in; the request's own when None",
    )


class IngestRequest(_Request):
    """Request for document ingestion."""

    documents: List[DocumentInput] = Field(..., description="Documents to ingest")
    chunk_size: int = Field(
        default=256, description="Size of text chunks in characters"
    )
    overlap: int = Field(
        default=50,
        description="Overlap between consecutive chunks in characters",
    )
    domain: Optional[str] = Field(
        default=None, description="Domain for scoped ingestion"
    )
    collection: Optional[str] = Field(
        default=None,
        description=(
            "Collection the documents go into. The server creates it if it "
            "does not exist and counts its documents. Independent of `domain`, "
            "which only tags documents for scoped search."
        ),
    )


class SearchRequest(_Request):
    """Request for document search."""

    query: str = Field(..., description="Search query text")
    k: int = Field(default=5, description="Number of results to return")
    threshold: Optional[float] = Field(
        default=None, description="Optional similarity threshold filter"
    )
    domain: Optional[str] = Field(
        default=None, description="Domain for scoped search"
    )
    rerank: bool = Field(
        default=False,
        description=(
            "Rerank the candidate set with the server's configured reranker "
            "before truncating to k. Fails closed (501) when the server has "
            "no reranker configured."
        ),
    )


# ============================================================================
# Response Models
# ============================================================================


class IngestResponse(BaseModel):
    """Response from document ingestion."""

    success: bool = Field(..., description="Whether ingestion was successful")
    message: str = Field(..., description="Status message")
    documents_processed: int = Field(
        ..., description="Number of documents processed"
    )
    chunks_created: int = Field(..., description="Number of chunks created")


class SearchResult(BaseModel):
    """Single search result."""

    id: str = Field(..., description="Document identifier")
    score: float = Field(..., description="Similarity score (0-1)")
    text: str = Field(..., description="Passage found (server 0.1.0: its first 100 characters)")
    metadata: Dict[str, Any] = Field(..., description="Document metadata")


class SearchResponse(BaseModel):
    """Response from document search."""

    query: str = Field(..., description="Original search query")
    results: List[SearchResult] = Field(..., description="Search results")
    latency_ms: float = Field(..., description="Query execution time in milliseconds")
    reranked: bool = Field(
        default=False,
        description="Whether the server applied reranking to these results",
    )


class Document(BaseModel):
    """Document model."""

    id: str = Field(..., description="Document identifier")
    text: str = Field(..., description="Document content")
    metadata: Dict[str, Any] = Field(..., description="Document metadata")
    collection: Optional[str] = Field(
        default=None, description="Collection the document is filed in, if any"
    )
    domain: Optional[str] = Field(default=None, description="Domain the document is tagged with")
    workspace_id: Optional[str] = Field(default=None, description="Workspace it belongs to, if any")
    version: Optional[str] = Field(default=None, description="Version, if the server keeps one")
    created_at: Optional[str] = Field(default=None, description="Creation timestamp (RFC3339)")
    updated_at: Optional[str] = Field(default=None, description="Last update timestamp (RFC3339)")


class ListDocumentsResponse(BaseModel):
    """Response for listing documents."""

    documents: List[Document] = Field(..., description="List of documents")
    total: int = Field(..., description="Total number of documents")
    limit: int = Field(..., description="Pagination limit")
    offset: int = Field(..., description="Pagination offset")


class Collection(BaseModel):
    """Collection model."""

    name: str = Field(..., description="Collection name")
    document_count: int = Field(..., description="Number of documents in collection")
    created_at: str = Field(..., description="Creation timestamp (RFC3339)")
    workspace_id: Optional[str] = Field(default=None, description="Workspace it belongs to, if any")


class ListCollectionsResponse(BaseModel):
    """Response for listing collections."""

    collections: List[Collection] = Field(..., description="List of collections")


# ============================================================================
# Health & Monitoring Models
# ============================================================================


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(..., description="Health status")
    version: str = Field(..., description="Server version")
    uptime_seconds: int = Field(..., description="Server uptime in seconds")
    timestamp: int = Field(..., description="Unix timestamp")


class LivenessResponse(BaseModel):
    """Liveness probe response."""

    live: bool = Field(..., description="Whether server is live")


class ReadinessResponse(BaseModel):
    """Readiness probe response."""

    ready: bool = Field(..., description="Whether server is ready")
    checks: Dict[str, bool] = Field(..., description="Individual health checks")


class InfoResponse(BaseModel):
    """System information response."""

    name: str = Field(..., description="Server name")
    version: str = Field(..., description="Server version")
    os: str = Field(..., description="Operating system")
    arch: str = Field(..., description="Architecture")
