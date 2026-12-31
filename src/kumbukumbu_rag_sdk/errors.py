"""Exception hierarchy for Kumbukumbu RAG SDK."""

from typing import Any, Dict, Optional


class RAGClientError(Exception):
    """Base exception for Kumbukumbu RAG SDK."""

    def __init__(
        self,
        message: str,
        code: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Initialize RAGClientError.

        Args:
            message: Error message
            code: Error code for categorization
            details: Additional error details
        """
        self.message = message
        self.code = code
        self.details = details or {}
        super().__init__(message)

    def __str__(self) -> str:
        """String representation of error."""
        if self.code:
            return f"{self.code}: {self.message}"
        return self.message


class ConnectionError(RAGClientError):
    """Raised when connection to RAG server fails."""

    def __init__(
        self,
        message: str = "Connection to RAG server failed",
        code: str = "CONNECTION_ERROR",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize ConnectionError."""
        super().__init__(message, code, details)


class ServerError(RAGClientError):
    """Raised when RAG server returns an error."""

    def __init__(
        self,
        message: str = "RAG server returned an error",
        code: str = "SERVER_ERROR",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize ServerError."""
        super().__init__(message, code, details)


class ValidationError(RAGClientError):
    """Raised when request validation fails."""

    def __init__(
        self,
        message: str = "Request validation failed",
        code: str = "VALIDATION_ERROR",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize ValidationError."""
        super().__init__(message, code, details)


class ResourceNotFoundError(RAGClientError):
    """Raised when requested resource is not found."""

    def __init__(
        self,
        message: str = "Requested resource not found",
        code: str = "NOT_FOUND",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize ResourceNotFoundError."""
        super().__init__(message, code, details)


class TimeoutError(RAGClientError):
    """Raised when request times out."""

    def __init__(
        self,
        message: str = "Request timed out",
        code: str = "TIMEOUT",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize TimeoutError."""
        super().__init__(message, code, details)
