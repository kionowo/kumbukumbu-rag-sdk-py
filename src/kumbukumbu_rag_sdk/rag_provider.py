"""RAGProvider — high-level facade over the SDK client.

The interface of ``kumbukumbu_rag.rag.RAGProvider``, over HTTP: this package
alone is enough to use it.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .client import KumbukumbuRAGClient
from .models import DocumentInput, IngestRequest, SearchRequest

logger = logging.getLogger(__name__)


@dataclass
class RetrievedDocument:
    """Document returned by :meth:`RAGProvider.retrieve_documents`.

    Mirrors the LangChain ``Document`` shape (``page_content``,
    ``metadata``), plus an optional ``score``.
    """

    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    score: Optional[float] = None


class RAGProvider:
    """High-level RAG facade backed by the Kumbukumbu RAG HTTP server.

    Scoping is done exclusively via the ``domain`` field in the request body
    (``POST /search``).  The ``/search/{collection}`` endpoint applies an
    additional URL-path filter on the ``collection`` document field, which
    would return empty results for documents that only set ``domain``.  This
    provider therefore always uses ``POST /search`` with a body ``domain``
    filter.

    Usage::

        from kumbukumbu_rag_sdk import RAGProvider

        provider = RAGProvider(default_domain="my_docs")
        await provider.initialize()
        docs = await provider.retrieve_documents("what is X?", k=5)
    """

    def __init__(
        self,
        *,
        default_domain: str = "default",
        tenant_id: str = "default_tenant",
        app_id: str = "default_app",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        timeout: float = 30.0,
    ) -> None:
        self.default_domain = default_domain
        self.tenant_id = tenant_id
        self.app_id = app_id
        self.base_url = base_url or os.environ.get(
            "KUMBUKUMBU_RAG_URL", "http://localhost:8000"
        )
        self.api_key = api_key or os.environ.get("KUMBUKUMBU_RAG_API_KEY")
        self.extra_headers = dict(extra_headers) if extra_headers else {}
        self.timeout = timeout
        self._client: Optional[KumbukumbuRAGClient] = None
        self._initialized = False

    async def initialize(self) -> None:
        """Create the underlying HTTP client. Nothing is sent yet."""
        if self._initialized:
            return
        self._client = KumbukumbuRAGClient(
            base_url=self.base_url,
            timeout=self.timeout,
            tenant_id=self.tenant_id,
            app_id=self.app_id,
            api_key=self.api_key,
            extra_headers=self.extra_headers,
        )
        self._initialized = True
        logger.debug(
            "RAGProvider initialized (server=%s, domain=%s)",
            self.base_url,
            self.default_domain,
        )

    def _ensure_client(self) -> KumbukumbuRAGClient:
        if self._client is None:
            raise RuntimeError(
                "RAGProvider not initialized. Call await provider.initialize() first."
            )
        return self._client

    # --------------------------------------------------------------------- #
    # Retrieval
    # --------------------------------------------------------------------- #

    async def retrieve_documents(
        self,
        query: str,
        *,
        domain: Optional[str] = None,
        k: int = 5,
        rerank: bool = False,
        threshold: Optional[float] = None,
    ) -> List[RetrievedDocument]:
        """Search for documents and return them in LangChain-style format.

        Args:
            query: Natural-language search query.
            domain: Domain to search in (defaults to ``default_domain``).
            k: Number of results to return.
            rerank: Ask the server to rerank the candidate set before
                truncating to ``k``. Fails closed (501) when the server has
                no reranker configured.
            threshold: Optional similarity threshold.

        Returns:
            List of :class:`RetrievedDocument` objects.
        """
        client = self._ensure_client()
        request = SearchRequest(
            query=query,
            k=k,
            threshold=threshold,
            domain=domain or self.default_domain,
            rerank=rerank,
        )

        response = await client.search.search(request)

        return [
            RetrievedDocument(
                page_content=result.text,
                metadata={**result.metadata, "id": result.id},
                score=result.score,
            )
            for result in response.results
        ]

    # --------------------------------------------------------------------- #
    # Ingestion
    # --------------------------------------------------------------------- #

    async def ingest_documents(
        self,
        documents: List[Dict[str, Any]],
        *,
        domain: Optional[str] = None,
        chunk_size: int = 256,
        chunk_overlap: int = 50,
    ) -> Dict[str, Any]:
        """Ingest documents into the RAG system.

        Args:
            documents: List of dicts with ``id``, ``text``, and optional
                ``metadata``, ``domain`` and ``collection``.
            domain: Domain of the documents that name none
                (defaults to ``default_domain``).
            chunk_size: Characters per chunk.
            chunk_overlap: Overlap between chunks.

        Returns:
            Dict with ``success``, ``documents_processed``, ``chunks_created``.
        """
        client = self._ensure_client()
        request = IngestRequest(
            documents=[
                DocumentInput(
                    id=doc["id"],
                    text=doc["text"],
                    metadata=doc.get("metadata") or {},
                    domain=doc.get("domain"),
                    collection=doc.get("collection"),
                )
                for doc in documents
            ],
            chunk_size=chunk_size,
            overlap=chunk_overlap,
            domain=domain or self.default_domain,
        )
        response = await client.documents.ingest(request)
        return {
            "success": response.success,
            "documents_processed": response.documents_processed,
            "chunks_created": response.chunks_created,
        }

    # --------------------------------------------------------------------- #
    # Lifecycle
    # --------------------------------------------------------------------- #

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        if self._client is not None:
            await self._client.close()
            self._client = None
        self._initialized = False

    async def __aenter__(self) -> "RAGProvider":
        await self.initialize()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()
