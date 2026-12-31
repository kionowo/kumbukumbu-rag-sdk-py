"""Collection management service for Kumbukumbu RAG SDK."""

from .models import Collection, ListCollectionsResponse
from .rest_client import RestClient, read_as, segment


class CollectionService:
    """Service for collection management operations."""

    def __init__(self, rest: RestClient) -> None:
        """
        Initialize CollectionService.

        Args:
            rest: RestClient instance for HTTP requests
        """
        self.rest = rest

    async def list_collections(self) -> ListCollectionsResponse:
        """
        List all collections.

        Returns:
            ListCollectionsResponse with all collections
        """
        response = await self.rest.get("/collections")
        return read_as(ListCollectionsResponse, response)

    async def get_collection(self, name: str) -> Collection:
        """
        Get a specific collection by name.

        Args:
            name: Collection name

        Returns:
            Collection model

        Raises:
            ResourceNotFoundError: If collection not found
        """
        encoded_name = segment(name)
        response = await self.rest.get(f"/collections/{encoded_name}")
        return read_as(Collection, response)

    async def create_collection(self, name: str) -> Collection:
        """
        Create a new collection.

        Args:
            name: Collection name

        Returns:
            Created Collection model

        Raises:
            RAGClientError: ``HTTP_409`` if the collection already exists
        """
        response = await self.rest.post("/collections", json={"name": name})
        return read_as(Collection, response)

    async def delete_collection(self, name: str) -> bool:
        """
        Delete a collection.

        Args:
            name: Collection name

        Returns:
            True if deletion was successful

        Raises:
            ResourceNotFoundError: If collection not found
        """
        encoded_name = segment(name)
        response = await self.rest.delete(f"/collections/{encoded_name}")
        return bool(response.get("success", True))
