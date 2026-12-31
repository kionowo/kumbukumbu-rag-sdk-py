"""Unit tests for REST client."""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from kumbukumbu_rag_sdk.errors import (
    ConnectionError,
    RAGClientError,
    ResourceNotFoundError,
    ServerError,
    TimeoutError,
    ValidationError,
)
from kumbukumbu_rag_sdk.rest_client import RestClient


@pytest.mark.unit
class TestRestClientInitialization:
    """Test RestClient initialization."""

    def test_init_defaults(self) -> None:
        """Test initialization with default values."""
        client = RestClient(base_url="http://localhost:8000")
        assert client.base_url == "http://localhost:8000"
        assert client.timeout == 30.0
        assert client.retries == 3

    def test_init_custom_values(self) -> None:
        """Test initialization with custom values."""
        client = RestClient(
            base_url="http://example.com:8000",
            timeout=60.0,
            retries=5,
        )
        assert client.base_url == "http://example.com:8000"
        assert client.timeout == 60.0
        assert client.retries == 5

    def test_url_normalization(self) -> None:
        """Test that URLs are normalized (trailing slash removed)."""
        client = RestClient(base_url="http://localhost:8000/")
        assert client.base_url == "http://localhost:8000"


@pytest.mark.unit
@pytest.mark.asyncio
class TestRestClientRequests:
    """Test REST client request methods."""

    @pytest.fixture
    async def mock_client(self) -> AsyncMock:
        """Create mock httpx.AsyncClient."""
        return AsyncMock(spec=httpx.AsyncClient)

    async def test_get_request(self, mock_client: AsyncMock) -> None:
        """Test GET request."""
        client = RestClient(base_url="http://localhost:8000")
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {"result": "ok"}
        mock_client.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_client):
            result = await client.get("/test", params={"key": "value"})

        assert result == {"result": "ok"}
        mock_client.request.assert_called_once_with(
            "GET",
            "/test",
            params={"key": "value"},
        )

    async def test_post_request(self, mock_client: AsyncMock) -> None:
        """Test POST request."""
        client = RestClient(base_url="http://localhost:8000")
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 201
        mock_response.json.return_value = {"id": "123"}
        mock_client.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_client):
            result = await client.post("/create", json={"name": "test"})

        assert result == {"id": "123"}
        mock_client.request.assert_called_once_with(
            "POST",
            "/create",
            json={"name": "test"},
        )

    async def test_delete_request(self, mock_client: AsyncMock) -> None:
        """Test DELETE request."""
        client = RestClient(base_url="http://localhost:8000")
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {"success": True}
        mock_client.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_client):
            result = await client.delete("/item/123")

        assert result == {"success": True}
        mock_client.request.assert_called_once_with("DELETE", "/item/123")


@pytest.mark.unit
@pytest.mark.asyncio
class TestRestClientErrorHandling:
    """Test REST client error handling."""

    @pytest.fixture
    async def client(self) -> RestClient:
        """Create RestClient instance."""
        return RestClient(base_url="http://localhost:8000", retries=1)

    async def test_404_error(self, client: RestClient) -> None:
        """Test 404 error handling."""
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 404
        mock_response.json.return_value = {"error": "Not found"}
        mock_client.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_client):
            with pytest.raises(ResourceNotFoundError) as exc_info:
                await client.get("/missing")

            assert exc_info.value.code == "NOT_FOUND"

    async def test_400_error(self, client: RestClient) -> None:
        """Test 400 error handling."""
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 400
        mock_response.json.return_value = {"error": "Bad request"}
        mock_client.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_client):
            with pytest.raises(ValidationError):
                await client.post("/validate", json={})

    async def test_500_error(self, client: RestClient) -> None:
        """Test 500 error handling."""
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 500
        mock_response.json.return_value = {"error": "Server error"}
        mock_client.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_client):
            with pytest.raises(ServerError):
                await client.get("/broken")

    async def test_timeout_error(self, client: RestClient) -> None:
        """Test timeout error handling."""
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.request.side_effect = httpx.TimeoutException("Timeout")

        with patch.object(client, "_get_client", return_value=mock_client):
            with pytest.raises(TimeoutError):
                await client.get("/slow")

    async def test_network_error(self, client: RestClient) -> None:
        """Test network error handling."""
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.request.side_effect = httpx.NetworkError("Connection failed")

        with patch.object(client, "_get_client", return_value=mock_client):
            with pytest.raises(ConnectionError):
                await client.get("/unreachable")


@pytest.mark.unit
@pytest.mark.asyncio
class TestRestClientGetText:
    """Test REST client get_text method for plain text responses."""

    @pytest.fixture
    async def client(self) -> RestClient:
        """Create RestClient instance."""
        return RestClient(base_url="http://localhost:8000", retries=1)

    async def test_get_text_success(self, client: RestClient) -> None:
        """Test successful plain text response."""
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.text = "# Metrics\nkumbukumbu_documents 100\n"
        mock_client.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_client):
            result = await client.get_text("/metrics")

        assert result == "# Metrics\nkumbukumbu_documents 100\n"

    async def test_get_text_with_params(self, client: RestClient) -> None:
        """Test get_text with query parameters."""
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.text = "test data"
        mock_client.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_client):
            result = await client.get_text("/endpoint", params={"key": "value"})

        assert result == "test data"
        mock_client.request.assert_called_once_with(
            "GET",
            "/endpoint",
            params={"key": "value"},
        )

    async def test_get_text_404_error(self, client: RestClient) -> None:
        """Test get_text with 404 error."""
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 404
        mock_response.json.return_value = {"error": "Not found"}
        mock_client.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_client):
            with pytest.raises(ResourceNotFoundError):
                await client.get_text("/missing")

    async def test_get_text_timeout(self, client: RestClient) -> None:
        """Test get_text with timeout error."""
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.request.side_effect = httpx.TimeoutException("Timeout")

        with patch.object(client, "_get_client", return_value=mock_client):
            with pytest.raises(TimeoutError):
                await client.get_text("/slow")

    async def test_get_text_network_error(self, client: RestClient) -> None:
        """Test get_text with network error."""
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.request.side_effect = httpx.NetworkError("Connection failed")

        with patch.object(client, "_get_client", return_value=mock_client):
            with pytest.raises(ConnectionError):
                await client.get_text("/unreachable")

    async def test_get_text_500_error(self, client: RestClient) -> None:
        """Test get_text with 500 server error."""
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 500
        mock_response.json.return_value = {"error": "Server error"}
        mock_client.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_client):
            with pytest.raises(ServerError):
                await client.get_text("/error")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_client_cleanup() -> None:
    """Test client cleanup."""
    client = RestClient(base_url="http://localhost:8000")
    # Should not raise
    await client.close()
    await client.close()  # Should be idempotent


@pytest.mark.unit
@pytest.mark.asyncio
async def test_client_cleanup_with_active_client() -> None:
    """Test closing client that has been initialized."""
    client = RestClient(base_url="http://localhost:8000")
    # Force lazy init
    await client._get_client()
    assert client._client is not None
    await client.close()
    assert client._client is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_client_sets_tenant_headers() -> None:
    """Test that _get_client creates httpx client with tenant headers."""
    client = RestClient(
        base_url="http://localhost:8000",
        tenant_id="t-123",
        app_id="a-456",
    )
    http_client = await client._get_client()
    assert http_client.headers["X-Tenant-ID"] == "t-123"
    assert http_client.headers["X-App-ID"] == "a-456"
    await client.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_client_sets_api_key_headers() -> None:
    """Test that _get_client creates httpx client with auth headers when api_key is set."""
    client = RestClient(
        base_url="http://localhost:8000",
        tenant_id="t-123",
        app_id="a-456",
        api_key="my-secret-key",
    )
    http_client = await client._get_client()
    assert http_client.headers["Authorization"] == "Bearer my-secret-key"
    assert http_client.headers["x-api-key"] == "my-secret-key"
    # Tenant headers should still be present
    assert http_client.headers["X-Tenant-ID"] == "t-123"
    assert http_client.headers["X-App-ID"] == "a-456"
    await client.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_client_no_auth_headers_without_api_key() -> None:
    """Test that _get_client does NOT set auth headers when api_key is None."""
    client = RestClient(
        base_url="http://localhost:8000",
    )
    http_client = await client._get_client()
    assert "Authorization" not in http_client.headers
    assert "x-api-key" not in http_client.headers
    await client.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_client_lazy_singleton() -> None:
    """Test that _get_client returns the same instance."""
    client = RestClient(base_url="http://localhost:8000")
    c1 = await client._get_client()
    c2 = await client._get_client()
    assert c1 is c2
    await client.close()


@pytest.mark.unit
@pytest.mark.asyncio
class TestRestClientRetry:
    """Test retry and backoff logic."""

    @patch("kumbukumbu_rag_sdk.rest_client.asyncio.sleep", new_callable=AsyncMock)
    async def test_request_retries_on_timeout_then_succeeds(self, mock_sleep: AsyncMock) -> None:
        """Test that transient timeout is retried and succeeds."""
        client = RestClient(base_url="http://localhost:8000", retries=2)
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {"ok": True}
        mock_http.request.side_effect = [
            httpx.TimeoutException("timeout"),
            mock_response,
        ]

        with patch.object(client, "_get_client", return_value=mock_http):
            result = await client.get("/test")

        assert result == {"ok": True}
        assert mock_http.request.call_count == 2
        mock_sleep.assert_called_once()

    @patch("kumbukumbu_rag_sdk.rest_client.asyncio.sleep", new_callable=AsyncMock)
    async def test_request_retries_on_network_error_then_succeeds(self, mock_sleep: AsyncMock) -> None:
        """Test that transient network error is retried and succeeds."""
        client = RestClient(base_url="http://localhost:8000", retries=2)
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.json.return_value = {"ok": True}
        mock_http.request.side_effect = [
            httpx.NetworkError("refused"),
            mock_response,
        ]

        with patch.object(client, "_get_client", return_value=mock_http):
            result = await client.get("/test")

        assert result == {"ok": True}
        assert mock_http.request.call_count == 2

    @patch("kumbukumbu_rag_sdk.rest_client.asyncio.sleep", new_callable=AsyncMock)
    async def test_request_does_not_retry_client_error(self, mock_sleep: AsyncMock) -> None:
        """Test that RAGClientError (e.g. 404) is NOT retried."""
        client = RestClient(base_url="http://localhost:8000", retries=3)
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 404
        mock_response.json.return_value = {"error": "gone"}
        mock_http.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_http):
            with pytest.raises(ResourceNotFoundError):
                await client.get("/missing")

        assert mock_http.request.call_count == 1
        mock_sleep.assert_not_called()

    @patch("kumbukumbu_rag_sdk.rest_client.asyncio.sleep", new_callable=AsyncMock)
    async def test_get_text_retries_on_timeout_then_succeeds(self, mock_sleep: AsyncMock) -> None:
        """Test get_text retries transient timeout."""
        client = RestClient(base_url="http://localhost:8000", retries=2)
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.text = "metrics data"
        mock_http.request.side_effect = [
            httpx.TimeoutException("timeout"),
            mock_response,
        ]

        with patch.object(client, "_get_client", return_value=mock_http):
            result = await client.get_text("/metrics")

        assert result == "metrics data"
        assert mock_http.request.call_count == 2

    @patch("kumbukumbu_rag_sdk.rest_client.asyncio.sleep", new_callable=AsyncMock)
    async def test_get_text_retries_on_network_error(self, mock_sleep: AsyncMock) -> None:
        """Test get_text retries network error."""
        client = RestClient(base_url="http://localhost:8000", retries=2)
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.text = "ok"
        mock_http.request.side_effect = [
            httpx.NetworkError("refused"),
            mock_response,
        ]

        with patch.object(client, "_get_client", return_value=mock_http):
            result = await client.get_text("/test")

        assert result == "ok"

    @patch("kumbukumbu_rag_sdk.rest_client.asyncio.sleep", new_callable=AsyncMock)
    async def test_get_text_retries_on_502_then_succeeds(self, mock_sleep: AsyncMock) -> None:
        """Test get_text retries on transient 502 and succeeds."""
        client = RestClient(base_url="http://localhost:8000", retries=2)
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_502 = MagicMock(spec=httpx.Response)
        mock_502.status_code = 502
        mock_502.json.return_value = {"error": "Bad Gateway"}
        mock_ok = MagicMock(spec=httpx.Response)
        mock_ok.status_code = 200
        mock_ok.text = "metrics ok"
        mock_http.request.side_effect = [mock_502, mock_ok]

        with patch.object(client, "_get_client", return_value=mock_http):
            result = await client.get_text("/metrics")

        assert result == "metrics ok"
        assert mock_http.request.call_count == 2
        mock_sleep.assert_called_once()

    @patch("kumbukumbu_rag_sdk.rest_client.asyncio.sleep", new_callable=AsyncMock)
    async def test_get_text_retries_on_503_then_succeeds(self, mock_sleep: AsyncMock) -> None:
        """Test get_text retries on transient 503 and succeeds."""
        client = RestClient(base_url="http://localhost:8000", retries=2)
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_503 = MagicMock(spec=httpx.Response)
        mock_503.status_code = 503
        mock_503.json.return_value = {"error": "Service Unavailable"}
        mock_ok = MagicMock(spec=httpx.Response)
        mock_ok.status_code = 200
        mock_ok.text = "ok"
        mock_http.request.side_effect = [mock_503, mock_ok]

        with patch.object(client, "_get_client", return_value=mock_http):
            result = await client.get_text("/test")

        assert result == "ok"
        assert mock_http.request.call_count == 2

    @patch("kumbukumbu_rag_sdk.rest_client.asyncio.sleep", new_callable=AsyncMock)
    async def test_get_text_retries_on_504_then_succeeds(self, mock_sleep: AsyncMock) -> None:
        """Test get_text retries on transient 504 and succeeds."""
        client = RestClient(base_url="http://localhost:8000", retries=2)
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_504 = MagicMock(spec=httpx.Response)
        mock_504.status_code = 504
        mock_504.json.return_value = {"error": "Gateway Timeout"}
        mock_ok = MagicMock(spec=httpx.Response)
        mock_ok.status_code = 200
        mock_ok.text = "recovered"
        mock_http.request.side_effect = [mock_504, mock_ok]

        with patch.object(client, "_get_client", return_value=mock_http):
            result = await client.get_text("/test")

        assert result == "recovered"
        assert mock_http.request.call_count == 2

    @patch("kumbukumbu_rag_sdk.rest_client.asyncio.sleep", new_callable=AsyncMock)
    async def test_get_text_does_not_retry_500(self, mock_sleep: AsyncMock) -> None:
        """Test get_text does NOT retry 500 (non-transient server error)."""
        client = RestClient(base_url="http://localhost:8000", retries=3)
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_500 = MagicMock(spec=httpx.Response)
        mock_500.status_code = 500
        mock_500.json.return_value = {"error": "Internal Server Error"}
        mock_http.request.return_value = mock_500

        with patch.object(client, "_get_client", return_value=mock_http):
            with pytest.raises(ServerError):
                await client.get_text("/broken")

        assert mock_http.request.call_count == 1
        mock_sleep.assert_not_called()

    @patch("kumbukumbu_rag_sdk.rest_client.asyncio.sleep", new_callable=AsyncMock)
    async def test_get_text_exhausts_retries_on_persistent_502(self, mock_sleep: AsyncMock) -> None:
        """Test get_text raises after exhausting retries on persistent 502."""
        client = RestClient(base_url="http://localhost:8000", retries=2)
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_502 = MagicMock(spec=httpx.Response)
        mock_502.status_code = 502
        mock_502.json.return_value = {"error": "Bad Gateway"}
        mock_http.request.return_value = mock_502

        with patch.object(client, "_get_client", return_value=mock_http):
            with pytest.raises(ServerError):
                await client.get_text("/always-bad")

        assert mock_http.request.call_count == 3  # initial + 2 retries


@pytest.mark.unit
@pytest.mark.asyncio
class TestHandleResponseEdgeCases:
    """Test _handle_response edge cases."""

    def _make_client(self) -> RestClient:
        return RestClient(base_url="http://localhost:8000", retries=0)

    async def test_204_no_content(self) -> None:
        """Test 204 response returns success dict."""
        client = self._make_client()
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 204
        mock_http.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_http):
            result = await client.delete("/item/1")

        assert result == {"success": True}

    async def test_generic_4xx_error(self) -> None:
        """Test generic 4xx error (e.g., 403 Forbidden)."""
        from kumbukumbu_rag_sdk.errors import RAGClientError

        client = self._make_client()
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 403
        mock_response.json.return_value = {"error": "Forbidden"}
        mock_http.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_http):
            with pytest.raises(RAGClientError, match="Forbidden") as exc_info:
                await client.get("/secret")

        assert exc_info.value.code == "HTTP_403"

    async def test_generic_4xx_response_not_read(self) -> None:
        """Test generic 4xx when response body cannot be read."""
        from kumbukumbu_rag_sdk.errors import RAGClientError

        client = self._make_client()
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 429
        mock_response.json.side_effect = ValueError("no body")
        mock_response.text = ""
        mock_http.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_http):
            with pytest.raises(RAGClientError, match="Request failed with status 429"):
                await client.get("/rate-limited")

    async def test_404_response_not_read(self) -> None:
        """Test 404 when response body cannot be read."""
        client = self._make_client()
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 404
        mock_response.json.side_effect = ValueError("no body")
        mock_response.text = ""
        mock_http.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_http):
            with pytest.raises(ResourceNotFoundError, match="Resource not found"):
                await client.get("/gone")

    async def test_400_response_not_read(self) -> None:
        """Test 400 when response body cannot be read."""
        client = self._make_client()
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 400
        mock_response.json.side_effect = ValueError("no body")
        mock_response.text = ""
        mock_http.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_http):
            with pytest.raises(ValidationError, match="Validation failed"):
                await client.post("/bad")

    async def test_500_response_not_read(self) -> None:
        """Test 500 when response body cannot be read."""
        client = self._make_client()
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 500
        mock_response.json.side_effect = ValueError("no body")
        mock_response.text = ""
        mock_http.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_http):
            with pytest.raises(ServerError, match="Server error: 500"):
                await client.get("/broken")



@pytest.mark.unit
@pytest.mark.asyncio
class TestHandleResponseTextEdgeCases:
    """Test _handle_response_text edge cases."""

    def _make_client(self) -> RestClient:
        return RestClient(base_url="http://localhost:8000", retries=0)

    async def test_400_error(self) -> None:
        """Test get_text 400 error."""
        client = self._make_client()
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 400
        mock_response.json.return_value = {"error": "Bad request"}
        mock_http.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_http):
            with pytest.raises(ValidationError):
                await client.get_text("/bad")

    async def test_generic_4xx_error(self) -> None:
        """Test get_text generic 4xx."""
        from kumbukumbu_rag_sdk.errors import RAGClientError

        client = self._make_client()
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 403
        mock_response.json.return_value = {"error": "Forbidden"}
        mock_http.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_http):
            with pytest.raises(RAGClientError, match="Forbidden"):
                await client.get_text("/forbidden")

    async def test_404_response_not_read(self) -> None:
        """Test get_text 404 when body cannot be read."""
        client = self._make_client()
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 404
        mock_response.json.side_effect = ValueError("no body")
        mock_response.text = ""
        mock_http.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_http):
            with pytest.raises(ResourceNotFoundError):
                await client.get_text("/gone")

    async def test_400_response_not_read(self) -> None:
        """Test get_text 400 when body cannot be read."""
        client = self._make_client()
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 400
        mock_response.json.side_effect = ValueError("no body")
        mock_response.text = ""
        mock_http.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_http):
            with pytest.raises(ValidationError):
                await client.get_text("/bad")

    async def test_500_response_not_read(self) -> None:
        """Test get_text 500 when body cannot be read."""
        client = self._make_client()
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 500
        mock_response.json.side_effect = ValueError("no body")
        mock_response.text = ""
        mock_http.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_http):
            with pytest.raises(ServerError, match="Server error: 500"):
                await client.get_text("/broken")

    async def test_generic_4xx_response_not_read(self) -> None:
        """Test get_text generic 4xx when body cannot be read."""
        from kumbukumbu_rag_sdk.errors import RAGClientError

        client = self._make_client()
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 429
        mock_response.json.side_effect = ValueError("no body")
        mock_response.text = ""
        mock_http.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_http):
            with pytest.raises(RAGClientError, match="Request failed with status 429"):
                await client.get_text("/throttled")



@pytest.mark.unit
@pytest.mark.asyncio
class TestBackoff:
    """Test backoff logic."""

    @patch("kumbukumbu_rag_sdk.rest_client.random.uniform", return_value=0.05)
    @patch("kumbukumbu_rag_sdk.rest_client.asyncio.sleep", new_callable=AsyncMock)
    async def test_backoff_exponential(self, mock_sleep: AsyncMock, mock_random: MagicMock) -> None:
        """Test exponential backoff calculation."""
        client = RestClient(base_url="http://localhost:8000")
        await client._backoff(0)  # 2^0 = 1 + 0.05 jitter
        mock_sleep.assert_called_with(1.05)

        mock_sleep.reset_mock()
        await client._backoff(2)  # 2^2 = 4 + 0.05 jitter
        mock_sleep.assert_called_with(4.05)

    @patch("kumbukumbu_rag_sdk.rest_client.random.uniform", return_value=0.0)
    @patch("kumbukumbu_rag_sdk.rest_client.asyncio.sleep", new_callable=AsyncMock)
    async def test_backoff_caps_at_32(self, mock_sleep: AsyncMock, mock_random: MagicMock) -> None:
        """Test backoff is capped at 32 seconds."""
        client = RestClient(base_url="http://localhost:8000")
        await client._backoff(10)  # 2^10 = 1024, capped to 32
        mock_sleep.assert_called_with(32.0)


@pytest.mark.unit
@pytest.mark.asyncio
class TestHandleResponseInvalidJson:
    """Test _handle_response with invalid JSON error bodies."""

    def _make_client(self) -> RestClient:
        return RestClient(base_url="http://localhost:8000", retries=0)

    async def test_400_invalid_json(self) -> None:
        """Test 400 with invalid JSON body raises ValidationError."""
        client = self._make_client()
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 400
        mock_response.json.side_effect = ValueError("no body")
        mock_response.text = ""
        mock_http.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_http):
            with pytest.raises(ValidationError, match="Validation failed"):
                await client.post("/bad", json={})

    async def test_404_invalid_json(self) -> None:
        """Test 404 with invalid JSON body raises ResourceNotFoundError."""
        client = self._make_client()
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 404
        mock_response.json.side_effect = ValueError("no body")
        mock_response.text = ""
        mock_http.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_http):
            with pytest.raises(ResourceNotFoundError, match="Resource not found"):
                await client.get("/missing")

    async def test_429_invalid_json(self) -> None:
        """Test 429 with invalid JSON body raises RAGClientError."""
        client = self._make_client()
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 429
        mock_response.json.side_effect = ValueError("no body")
        mock_response.text = ""
        mock_http.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_http):
            with pytest.raises(RAGClientError, match="Request failed with status 429"):
                await client.get("/rate-limited")

    async def test_500_invalid_json(self) -> None:
        """Test 500 with invalid JSON body raises ServerError."""
        client = self._make_client()
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 500
        mock_response.json.side_effect = ValueError("no body")
        mock_response.text = ""
        mock_http.request.return_value = mock_response

        with patch.object(client, "_get_client", return_value=mock_http):
            with pytest.raises(ServerError, match="Server error: 500"):
                await client.get("/broken")


@pytest.mark.asyncio
class TestRestClientWorkspaceHeader:
    async def test_workspace_id_header_is_sent(self) -> None:
        """workspace_id must materialise as X-Workspace-ID on the client."""
        client = RestClient(
            base_url="http://localhost:8000", workspace_id="ws-1",
        )
        http = await client._get_client()
        try:
            assert http.headers["X-Workspace-ID"] == "ws-1"
        finally:
            await client.close()


@pytest.mark.asyncio
class TestRestClientServerErrorRetry:
    @patch("kumbukumbu_rag_sdk.rest_client.asyncio.sleep", new_callable=AsyncMock)
    async def test_request_retries_transient_503_then_succeeds(
        self, mock_sleep: AsyncMock
    ) -> None:
        """A 503 is transient: backoff then retry (unlike a domain-error 500)."""
        client = RestClient(base_url="http://localhost:8000", retries=2)
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        error_response = MagicMock(spec=httpx.Response)
        error_response.status_code = 503
        error_response.json.return_value = {"error": "busy"}
        error_response.text = "busy"
        ok_response = MagicMock(spec=httpx.Response)
        ok_response.status_code = 200
        ok_response.json.return_value = {"ok": True}
        mock_http.request.side_effect = [error_response, ok_response]

        with patch.object(client, "_get_client", return_value=mock_http):
            result = await client.get("/test")

        assert result == {"ok": True}
        assert mock_http.request.call_count == 2
        mock_sleep.assert_called_once()
