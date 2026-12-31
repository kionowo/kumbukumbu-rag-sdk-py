"""Health and monitoring service for Kumbukumbu RAG SDK."""

from .models import HealthResponse, InfoResponse, LivenessResponse, ReadinessResponse
from .rest_client import RestClient, read_as


class HealthService:
    """Service for health checks and monitoring operations."""

    def __init__(self, rest: RestClient) -> None:
        """
        Initialize HealthService.

        Args:
            rest: RestClient instance for HTTP requests
        """
        self.rest = rest

    async def health(self) -> HealthResponse:
        """
        Perform a full health check.

        Returns:
            HealthResponse with health status and system info
        """
        response = await self.rest.get("/health")
        return read_as(HealthResponse, response)

    async def liveness(self) -> LivenessResponse:
        """
        Check if server is alive (Kubernetes liveness probe).

        Returns:
            LivenessResponse with live status
        """
        response = await self.rest.get("/health/live")
        return read_as(LivenessResponse, response)

    async def readiness(self) -> ReadinessResponse:
        """
        Check if server is ready to handle requests (Kubernetes readiness probe).

        Returns:
            ReadinessResponse with ready status and individual checks
        """
        response = await self.rest.get("/health/ready")
        return read_as(ReadinessResponse, response)

    async def metrics(self) -> str:
        """
        Get Prometheus-format metrics.

        Returns:
            Metrics as plain text in Prometheus format
        """
        return await self.rest.get_text("/metrics")

    async def info(self) -> InfoResponse:
        """
        Get system information.

        Returns:
            InfoResponse with server name, version, OS, and architecture
        """
        response = await self.rest.get("/info")
        return read_as(InfoResponse, response)
