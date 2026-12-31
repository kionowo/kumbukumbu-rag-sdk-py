"""A server that sleeps refuses its first connections: `connect_retries` waits."""

import asyncio
import socket
import time

import pytest
import pytest_asyncio

from kumbukumbu_rag_sdk import KumbukumbuRAGClient
from kumbukumbu_rag_sdk.errors import ConnectionError as RAGConnectionError


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest_asyncio.fixture
async def sleeping():
    """A server that starts listening 0.8 s after the first request is made."""
    port, seen, started = _free_port(), [], []

    async def answer(reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        seen.append(head.split(b" ")[0].decode())
        length = next((int(h.split(b":")[1]) for h in head.split(b"\r\n")
                       if h.lower().startswith(b"content-length:")), 0)
        await reader.readexactly(length)
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                     b"Content-Length: 2\r\nConnection: close\r\n\r\n{}")
        await writer.drain()
        writer.close()

    async def wake():
        await asyncio.sleep(0.8)
        started.append(await asyncio.start_server(answer, "127.0.0.1", port))

    task = asyncio.create_task(wake())
    yield f"http://127.0.0.1:{port}", seen
    await task
    started[0].close()


@pytest.mark.asyncio
async def test_a_write_waits_for_the_server_and_arrives_once(sleeping):
    url, seen = sleeping
    async with KumbukumbuRAGClient(base_url=url, retries=0, connect_retries=6) as client:
        await client.reset_scope()
    assert seen == ["POST"]


@pytest.mark.asyncio
async def test_a_server_that_is_down_is_not_waited_for_again():
    url = f"http://127.0.0.1:{_free_port()}"
    async with KumbukumbuRAGClient(base_url=url, connect_retries=2) as client:
        started = time.monotonic()
        with pytest.raises(RAGConnectionError):
            await client.reset_scope()
        assert time.monotonic() - started < 1.2
