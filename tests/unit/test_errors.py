"""Unit tests for Kumbukumbu RAG SDK error handling."""

import pytest

from kumbukumbu_rag_sdk import (
    ConnectionError,
    RAGClientError,
    ResourceNotFoundError,
    ServerError,
    TimeoutError,
    ValidationError,
)


@pytest.mark.unit
class TestErrorHierarchy:
    """Test exception hierarchy and structure."""

    def test_base_error_creation(self) -> None:
        """Test creating base RAGClientError."""
        error = RAGClientError("Test error")
        assert error.message == "Test error"
        assert error.code is None
        assert error.details == {}

    def test_error_with_code_and_details(self) -> None:
        """Test error with code and details."""
        error = RAGClientError(
            "Test error",
            code="TEST_ERROR",
            details={"key": "value"},
        )
        assert error.code == "TEST_ERROR"
        assert error.details == {"key": "value"}

    def test_error_string_representation_with_code(self) -> None:
        """Test error string representation with code."""
        error = RAGClientError("Test error", code="TEST_CODE")
        assert str(error) == "TEST_CODE: Test error"

    def test_error_string_representation_without_code(self) -> None:
        """Test error string representation without code."""
        error = RAGClientError("Test error")
        assert str(error) == "Test error"

    def test_error_inheritance(self) -> None:
        """Test that specific errors inherit from base."""
        errors = [
            ConnectionError(),
            ServerError(),
            ValidationError(),
            ResourceNotFoundError(),
            TimeoutError(),
        ]
        for error in errors:
            assert isinstance(error, RAGClientError)
            assert isinstance(error, Exception)

    def test_connection_error_defaults(self) -> None:
        """Test ConnectionError with defaults."""
        error = ConnectionError()
        assert "Connection" in error.message
        assert error.code == "CONNECTION_ERROR"

    def test_server_error_defaults(self) -> None:
        """Test ServerError with defaults."""
        error = ServerError()
        assert "server" in error.message.lower()
        assert error.code == "SERVER_ERROR"

    def test_validation_error_defaults(self) -> None:
        """Test ValidationError with defaults."""
        error = ValidationError()
        assert "validation" in error.message.lower()
        assert error.code == "VALIDATION_ERROR"

    def test_not_found_error_defaults(self) -> None:
        """Test ResourceNotFoundError with defaults."""
        error = ResourceNotFoundError()
        assert "not found" in error.message.lower()
        assert error.code == "NOT_FOUND"

    def test_timeout_error_defaults(self) -> None:
        """Test TimeoutError with defaults."""
        error = TimeoutError()
        assert "timed out" in error.message.lower()
        assert error.code == "TIMEOUT"

    def test_error_can_be_raised_and_caught(self) -> None:
        """Test that errors can be raised and caught."""
        with pytest.raises(RAGClientError):
            raise ValidationError("Invalid request")

        with pytest.raises(ValidationError):
            raise ValidationError("Invalid request")

        with pytest.raises(RAGClientError):
            raise ConnectionError("Network error")

    def test_error_details_preserved(self) -> None:
        """Test that error details are preserved."""
        details = {"status_code": 500, "endpoint": "/search"}
        error = ServerError(details=details)
        assert error.details == details
