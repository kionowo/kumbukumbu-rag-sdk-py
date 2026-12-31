"""How this SDK connects to a server that may be asleep.

A platform that puts idle services to sleep starts them again on the first
connection, which it refuses until the server listens: a few seconds during
which every request fails. ``connect_retries`` waits for it. Only the connection
is retried, by httpx's own transport: a refused one means the request never left,
so a write is as safe to repeat as a read.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import httpx

#: A host that does not answer at all is given up on this fast, per attempt.
_CONNECT_TIMEOUT = 5.0


def client_options(
    timeout: float,
    connect_retries: int,
    *,
    limits: Optional[httpx.Limits] = None,
    http2: bool = False,
) -> Dict[str, Any]:
    """The arguments of an ``httpx.AsyncClient`` that retries its connections.

    httpx waits 0, 0.5, 1, 2, 4... seconds between attempts: 6 retries cover 15.
    Its transport then connects directly, past any proxy the environment names;
    with 0 the client is httpx's usual one.
    """
    limits = limits or httpx.Limits(max_connections=100, max_keepalive_connections=20)
    if connect_retries <= 0:
        return {"timeout": timeout, "limits": limits, "http2": http2}
    return {
        "timeout": httpx.Timeout(timeout, connect=min(timeout, _CONNECT_TIMEOUT)),
        "transport": httpx.AsyncHTTPTransport(
            retries=connect_retries, limits=limits, http2=http2
        ),
    }


def gave_up_connecting(error: Exception, connect_retries: int) -> bool:
    """The transport already waited for this server: asking again only doubles it."""
    return connect_retries > 0 and isinstance(
        error, (httpx.ConnectError, httpx.ConnectTimeout)
    )
