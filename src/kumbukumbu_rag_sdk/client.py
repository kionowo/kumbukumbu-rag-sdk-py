"""Main client for Kumbukumbu RAG SDK."""

from typing import Dict, Optional

from .collection_service import CollectionService
from .document_service import DocumentService
from .health_service import HealthService
from .rest_client import RestClient
from .search_service import SearchService


class KumbukumbuRAGClient:
    """Async client for Kumbukumbu RAG server.

    Provides high-level interface to all RAG server operations with
    proper error handling, retries, and resource management.

    Example:
        >>> async with KumbukumbuRAGClient("http://localhost:8000") as client:
        ...     health = await client.health.health()
        ...     print(f"Status: {health.status}")
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout: float = 30.0,
        retries: int = 3,
        tenant_id: str = "default_tenant",
        app_id: str = "default_app",
        workspace_id: Optional[str] = None,
        api_key: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        connect_retries: int = 0,
    ) -> None:
        """
        Initialize RAGClient.

        Args:
            base_url: Base URL of the RAG server (default: http://localhost:8000)
            timeout: Request timeout in seconds (default: 30.0)
            retries: Number of retries for failed requests (default: 3)
            tenant_id: Tenant identifier for multi-tenancy isolation (default: default_tenant)
            app_id: Application identifier for multi-tenancy isolation (default: default_app)
            workspace_id: Optional workspace partition.
                When set, the client adds ``X-Workspace-ID`` to every
                request; the RAG server stamps it on writes and uses
                it as a filter on reads.  ``None``
                reads every workspace.
            api_key: Optional API key for REST authentication (default: None)
            connect_retries: How many times a refused connection is tried
                again, for a server that sleeps when idle: 6 waits up to 15
                seconds. 0, the default, leaves it to ``retries``.
        """
        self.base_url = base_url
        self.timeout = timeout
        self.retries = retries
        self.connect_retries = connect_retries
        self.tenant_id = tenant_id
        self.app_id = app_id
        self.workspace_id = workspace_id
        self.api_key = api_key
        self.extra_headers = dict(extra_headers) if extra_headers else {}
        self._rest_client: Optional[RestClient] = None

        # Lazy-initialized services
        self._documents: Optional[DocumentService] = None
        self._search: Optional[SearchService] = None
        self._collections: Optional[CollectionService] = None
        self._health: Optional[HealthService] = None

    @property
    def _rest(self) -> RestClient:
        """Get or create RestClient (lazy initialization)."""
        if self._rest_client is None:
            self._rest_client = RestClient(
                base_url=self.base_url,
                timeout=self.timeout,
                retries=self.retries,
                tenant_id=self.tenant_id,
                app_id=self.app_id,
                workspace_id=self.workspace_id,
                api_key=self.api_key,
                extra_headers=self.extra_headers,
                connect_retries=self.connect_retries,
            )
        return self._rest_client

    async def reset_scope(self) -> None:
        """Delete everything of this client's tenant in its application."""
        await self._rest.post("/admin/reset", json={})

    async def reset_tenant(self) -> None:
        """Delete everything of this client's tenant, in every application."""
        await self._rest.post("/admin/tenant-reset", json={})

    @property
    def documents(self) -> DocumentService:
        """Get document service (lazy initialization)."""
        if self._documents is None:
            self._documents = DocumentService(self._rest)
        return self._documents

    @property
    def search(self) -> SearchService:
        """Get search service (lazy initialization)."""
        if self._search is None:
            self._search = SearchService(self._rest)
        return self._search

    @property
    def collections(self) -> CollectionService:
        """Get collection service (lazy initialization)."""
        if self._collections is None:
            self._collections = CollectionService(self._rest)
        return self._collections

    @property
    def health(self) -> HealthService:
        """Get health service (lazy initialization)."""
        if self._health is None:
            self._health = HealthService(self._rest)
        return self._health

    async def __aenter__(self) -> "KumbukumbuRAGClient":
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.close()

    async def close(self) -> None:
        """Close the client and cleanup resources."""
        if self._rest_client is not None:
            await self._rest_client.close()
