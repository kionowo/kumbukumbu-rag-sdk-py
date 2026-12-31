"""Low-level HTTP client for Kumbukumbu RAG SDK."""

import asyncio
import random
from typing import Any, Callable, Dict, Optional, Type, TypeVar
from urllib.parse import quote

import httpx
from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError

from ._connection import client_options, gave_up_connecting
from .errors import (
    ConnectionError,
    RAGClientError,
    ResourceNotFoundError,
    ServerError,
    TimeoutError,
    ValidationError,
)

_T = TypeVar("_T")
_Model = TypeVar("_Model", bound=BaseModel)


def segment(name: str) -> str:
    """``name`` as one segment of a path.

    No URL can hold an empty segment, ``.`` or ``..``: sent, the request would
    reach another route.
    """
    if name in ("", ".", ".."):
        raise RAGClientError(f"{name!r} cannot be asked for by name", code="INVALID_NAME")
    return quote(name, safe="")


def read_as(model: Type[_Model], body: Dict[str, Any]) -> _Model:
    """The server's answer as a model, or a :class:`RAGClientError`."""
    try:
        return model(**body)
    except PydanticValidationError as e:
        raise RAGClientError(
            f"Not the expected {model.__name__}: is base_url a RAG server?", code="PARSE_ERROR"
        ) from e


def _said(response: httpx.Response, default: str) -> str:
    """Why the server refused, in its own words.

    ``error`` on most routes, ``message`` on ingestion, plain text when the body
    itself was refused.
    """
    try:
        body = response.json()
    except ValueError:
        return response.text.strip()[:500] or default
    if not isinstance(body, dict):
        return default
    return str(body.get("error") or body.get("message") or default)


class RestClient:
    """Low-level HTTP client using httpx with retry logic."""

    def __init__(
        self,
        base_url: str,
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
        Initialize RestClient.

        Args:
            base_url: Base URL of RAG server (e.g., "http://localhost:8000")
            timeout: Request timeout in seconds
            retries: Number of retries for failed requests
            tenant_id: Tenant identifier the documents belong to
            app_id: Application identifier the documents belong to
            workspace_id: Optional workspace partition; forwarded as
                ``X-Workspace-ID`` on every request when set.
            api_key: Optional API key for authentication
            extra_headers: Optional extra request headers merged after the
                built-in ones. Later keys override earlier ones.
            connect_retries: See :class:`RAGClient`.
        """
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.connect_retries = connect_retries
        self.tenant_id = tenant_id
        self.app_id = app_id
        self.workspace_id = workspace_id
        self.api_key = api_key
        self.extra_headers = dict(extra_headers) if extra_headers else {}
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create httpx AsyncClient (lazy initialization)."""
        if self._client is None:
            headers: Dict[str, str] = {
                "X-Tenant-ID": self.tenant_id,
                "X-App-ID": self.app_id,
            }
            if self.workspace_id:
                headers["X-Workspace-ID"] = self.workspace_id
            if self.api_key is not None:
                headers["Authorization"] = f"Bearer {self.api_key}"
                headers["x-api-key"] = self.api_key
            headers.update(self.extra_headers)
            try:
                self._client = httpx.AsyncClient(
                    base_url=self.base_url,
                    headers=headers,
                    **client_options(self.timeout, self.connect_retries),
                )
            except (UnicodeEncodeError, httpx.InvalidURL) as e:
                raise RAGClientError(
                    "base_url, or a value sent as a header, cannot be used", code="CONFIG_ERROR"
                ) from e
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def get(
        self,
        path: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Make GET request.

        Args:
            path: URL path (relative to base_url)
            params: Query parameters

        Returns:
            Parsed JSON response

        Raises:
            RAGClientError: On request failure
        """
        return await self._request("GET", path, params=params)

    async def post(
        self,
        path: str,
        json: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Make POST request.

        Args:
            path: URL path (relative to base_url)
            json: JSON request body

        Returns:
            Parsed JSON response

        Raises:
            RAGClientError: On request failure
        """
        return await self._request("POST", path, json=json)

    async def delete(
        self,
        path: str,
    ) -> Dict[str, Any]:
        """
        Make DELETE request.

        Args:
            path: URL path (relative to base_url)

        Returns:
            Parsed JSON response

        Raises:
            RAGClientError: On request failure
        """
        return await self._request("DELETE", path)

    async def get_text(
        self,
        path: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Make GET request and return plain text response.

        Args:
            path: URL path (relative to base_url)
            params: Query parameters

        Returns:
            Response body as plain text

        Raises:
            RAGClientError: On request failure

        Note:
            This method is useful for endpoints that return plain text (e.g., Prometheus metrics).
            It includes the same retry logic and error handling as other request methods.
        """
        return await self._send("GET", path, self._handle_response_text, params=params)

    async def _request(
        self,
        method: str,
        path: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Make HTTP request with exponential backoff retry logic.

        Retries on transient network errors and 5xx server errors
        (502, 503, 504).  Non-retryable 5xx responses (e.g. 500 with a
        domain-specific error body) are raised immediately.

        Args:
            method: HTTP method (GET, POST, DELETE, etc.)
            path: URL path
            **kwargs: Additional arguments to pass to httpx

        Returns:
            Parsed JSON response

        Raises:
            RAGClientError: On request failure
        """
        return await self._send(method, path, self._handle_response, **kwargs)

    async def _send(
        self, method: str, path: str, read: Callable[[httpx.Response], _T], **kwargs: Any
    ) -> _T:
        """One request with its retries, its answer read by ``read``."""
        client = await self._get_client()

        attempt = -1
        while True:
            attempt += 1
            try:
                response = await client.request(method, path, **kwargs)
                return read(response)

            except httpx.TimeoutException as e:
                if attempt >= self.retries or gave_up_connecting(e, self.connect_retries):
                    raise TimeoutError(
                        f"Request timed out after {attempt + 1} attempts",
                        code="TIMEOUT",
                        details={"method": method, "path": path},
                    ) from e
                await self._backoff(attempt)

            except (httpx.NetworkError, httpx.RemoteProtocolError) as e:
                if attempt >= self.retries or gave_up_connecting(e, self.connect_retries):
                    raise ConnectionError(
                        f"Connection failed after {attempt + 1} attempts",
                        code="CONNECTION_ERROR",
                        details={"method": method, "path": path},
                    ) from e
                await self._backoff(attempt)

            except ServerError as e:
                # Retry on transient 5xx (502, 503, 504) but not on 500
                # (which typically carries a domain error body)
                status_code = (e.details or {}).get("status_code", 0)
                if status_code in (502, 503, 504) and attempt < self.retries:
                    await self._backoff(attempt)
                    continue
                raise

            except RAGClientError:
                # Don't retry on client errors (validation, not found, etc.)
                raise

            except httpx.HTTPError as e:
                raise RAGClientError(
                    f"The request could not be made: {e}",
                    code="REQUEST_ERROR",
                    details={"method": method, "path": path},
                ) from e

    def _raise_for_error_status(self, response: httpx.Response) -> None:
        """Raise the appropriate SDK exception for non-success status codes.

        This centralises HTTP error handling so that both :meth:`_handle_response`
        and :meth:`_handle_response_text` share one code-path for error mapping.
        """
        status = response.status_code
        details = {"status_code": status}
        if 300 <= status < 400:
            to = response.headers.get("location", "elsewhere")
            raise RAGClientError(
                f"Redirected to {to}: use that address as base_url",
                code=f"HTTP_{status}",
                details=details,
            )
        if status == 404:
            raise ResourceNotFoundError(_said(response, "Resource not found"), details=details)
        if status == 400:
            raise ValidationError(_said(response, "Validation failed"), details=details)
        if status >= 500:
            raise ServerError(_said(response, f"Server error: {status}"), details=details)
        if status >= 400:
            raise RAGClientError(
                _said(response, f"Request failed with status {status}"),
                code=f"HTTP_{status}",
                details=details,
            )

    def _handle_response(self, response: httpx.Response) -> Dict[str, Any]:
        """
        Handle HTTP response and raise appropriate errors.

        Args:
            response: httpx Response object

        Returns:
            Parsed JSON response

        Raises:
            RAGClientError: On HTTP error status
        """
        self._raise_for_error_status(response)

        # Handle success responses
        if response.status_code == 204:
            # No content
            return {"success": True}

        if not response.content:
            return {"success": True}
        try:
            body = response.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise RAGClientError(
                "The answer is not a JSON object: is base_url a RAG server?",
                code="PARSE_ERROR",
                details={"status_code": response.status_code},
            )
        return body

    def _handle_response_text(self, response: httpx.Response) -> str:
        """
        Handle HTTP response for text content and raise appropriate errors.

        Args:
            response: httpx Response object

        Returns:
            Response body as plain text

        Raises:
            RAGClientError: On HTTP error status
        """
        self._raise_for_error_status(response)

        return response.text

    async def _backoff(self, attempt: int) -> None:
        """
        Exponential backoff with jitter.

        Args:
            attempt: Attempt number (0-indexed)
        """
        # Exponential backoff: 2^attempt seconds + random jitter
        base_delay = min(2**attempt, 32)  # Cap at 32 seconds
        jitter = random.uniform(0, 0.1 * base_delay)  # 0-10% jitter
        await asyncio.sleep(base_delay + jitter)
