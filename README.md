# Kumbukumbu RAG SDK for Python

Async client for the [Kumbukumbu RAG](https://github.com/kionowo/kumbukumbu-rag)
server: ingestion, search, documents and collections.

```bash
pip install kumbukumbu-rag-sdk-py
```

Python 3.12, 3.13 or 3.14. It depends on `httpx` and `pydantic` only.

A server to try it on:

```bash
docker run -p 8000:8000 -e KUMBUKUMBU_RAG_API_KEY=my-key -e KUMBUKUMBU_RAG_TRUSTED_GATEWAY=1 \
  -e PORT=8000 -e BIND_HOST=0.0.0.0 ghcr.io/kionowo/kumbukumbu-rag:0.1.1
```

## Use it

```python
import asyncio

from kumbukumbu_rag_sdk import DocumentInput, IngestRequest, RAGClient, SearchRequest


async def main():
    async with RAGClient(base_url="http://localhost:8000", api_key="my-key") as client:
        await client.documents.ingest(IngestRequest(documents=[
            DocumentInput(id="doc-1", text="Python is a programming language.", collection="languages"),
            DocumentInput(id="doc-2", text="The baobab stores water in its trunk."),
        ]))

        found = await client.search.search(SearchRequest(query="programming", k=1))
        for result in found.results:
            print(f"{result.score:.3f} {result.id}: {result.text}")


asyncio.run(main())
```

A search result carries the whole passage it found; server 0.1.0 cuts it to 100
characters. `client.documents.get_document(result.id)` returns the full document.

## The client

| Argument | Default | |
|---|---|---|
| `base_url` | `http://localhost:8000` | |
| `api_key` | none | The server's `KUMBUKUMBU_RAG_API_KEY` |
| `tenant_id`, `app_id` | `default_tenant`, `default_app` | Whose documents these are |
| `workspace_id` | none | Part of a tenant; unset, reads see every workspace |
| `timeout` | 30 | Seconds |
| `retries` | 3 | After a timeout, a network failure, or a 502, 503 or 504 |
| `connect_retries` | 0 | For a server that sleeps when idle: 6 waits up to 15 seconds for it |
| `extra_headers` | none | Override the client's own |

Every request belongs to a tenant and an application, and may name a workspace.
The server trusts these names: they separate data, they do not prove who is
calling. If your users reach the server through you, set them on your side.

| Service | Methods |
|---|---|
| `client.documents` | `ingest`, `ingest_batch`, `upsert_document`, `list_documents`, `get_document`, `delete_document` |
| `client.search` | `search`, `search_in_collection` |
| `client.collections` | `create_collection`, `list_collections`, `get_collection`, `delete_collection` |
| `client.health` | `health`, `liveness`, `readiness`, `info`, `metrics` |
| `client` | `reset_scope` (deletes this tenant's documents in this application), `reset_tenant` (in all of them) |

Requests and answers are typed models: your editor lists their fields, and a
misspelt one is refused. An
`IngestRequest` sets the `domain` and `collection` of the documents that name
none; a document's own win.

## Errors

Every error is a `RAGClientError` with a `message`, in the server's words when it
gave a reason, a `code` and `details`.

| Error | When |
|---|---|
| `ConnectionError`, `TimeoutError` | The server was not reached, or did not answer in time |
| `ResourceNotFoundError` | 404 |
| `ValidationError` | 400 |
| `ServerError` | 5xx |
| `RAGClientError` | Any other refusal; `code` is `HTTP_413`, `HTTP_422`..., or `PARSE_ERROR` when the answer is not a RAG server's |

`ConnectionError` and `TimeoutError` have the names of Python's own exceptions
and are different classes: import them from `kumbukumbu_rag_sdk`.

## RAGProvider

A shorter way in, for one domain. It reads `KUMBUKUMBU_RAG_URL` and
`KUMBUKUMBU_RAG_API_KEY` when you pass neither, and returns documents with
LangChain's field names (`page_content`, `metadata`).

```python
from kumbukumbu_rag_sdk import RAGProvider

async with RAGProvider(default_domain="manuals") as provider:
    await provider.ingest_documents([{"id": "d1", "text": "Press the green button."}])
    for document in await provider.retrieve_documents("which button?", k=3):
        print(document.score, document.page_content)
```

## Versions

Until 1.0, a release that can break your code raises the middle number (0.1 to
0.2) and [CHANGELOG.md](CHANGELOG.md) says what to change; the last number
(0.1.0 to 0.1.1) is safe to take.

## License

[Apache-2.0](LICENSE).
