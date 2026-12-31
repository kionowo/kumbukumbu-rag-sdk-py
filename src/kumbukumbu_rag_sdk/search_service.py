"""Search service for Kumbukumbu RAG SDK."""

from .models import SearchRequest, SearchResponse
from .rest_client import RestClient, read_as, segment


class SearchService:
    """Service for document search operations."""

    def __init__(self, rest: RestClient) -> None:
        """
        Initialize SearchService.

        Args:
            rest: RestClient instance for HTTP requests
        """
        self.rest = rest

    async def search(self, request: SearchRequest) -> SearchResponse:
        """
        Perform vector search across all documents.

        Args:
            request: SearchRequest with query and search parameters

        Returns:
            SearchResponse with search results

        Example:
            >>> request = SearchRequest(query="machine learning", k=5)
            >>> response = await service.search(request)
            >>> for result in response.results:
            ...     print(f"{result.id}: {result.score}")
        """
        response = await self.rest.post("/search", json=request.model_dump())
        return read_as(SearchResponse, response)

    async def search_in_collection(
        self,
        collection: str,
        request: SearchRequest,
    ) -> SearchResponse:
        """
        Perform vector search within a specific collection.

        Args:
            collection: Collection name
            request: SearchRequest with query and search parameters

        Returns:
            SearchResponse with search results

        Note:
            The collection parameter is enforced server-side. Search results
            are filtered to documents whose collection field matches the
            given name.
        """
        encoded_collection = segment(collection)
        response = await self.rest.post(
            f"/search/{encoded_collection}",
            json=request.model_dump(),
        )
        return read_as(SearchResponse, response)
