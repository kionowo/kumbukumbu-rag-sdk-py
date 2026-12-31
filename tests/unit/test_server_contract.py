"""What the caller sets reaches the server, and what the server says comes back."""

import json

import httpx
import pytest
from pydantic import ValidationError as PydanticValidationError

from kumbukumbu_rag_sdk import (
    DocumentInput,
    IngestRequest,
    RAGClient,
    RAGClientError,
    RAGProvider,
    SearchRequest,
    ServerError,
)

INGESTED = {"success": True, "message": "", "documents_processed": 1, "chunks_created": 1}


def _serve(client: RAGClient, status: int, **answer) -> list[httpx.Request]:
    """Answer every request of `client` with this, and return what it sent."""
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(status, **answer)

    client._rest._client = httpx.AsyncClient(
        base_url=client.base_url, transport=httpx.MockTransport(handler)
    )
    return sent


async def test_a_document_keeps_its_own_domain_and_collection():
    client = RAGClient()
    sent = _serve(client, 200, json=INGESTED)
    await client.documents.ingest(
        IngestRequest(
            documents=[DocumentInput(id="d", text="t", domain="law", collection="own")],
            collection="shared",
        )
    )
    body = json.loads(sent[0].content)
    assert body["documents"] == [
        {"id": "d", "text": "t", "metadata": {}, "domain": "law", "collection": "own"}
    ]
    assert body["collection"] == "shared"


async def test_the_provider_passes_them_on():
    provider = RAGProvider()
    await provider.initialize()
    sent = _serve(provider._client, 200, json=INGESTED)
    await provider.ingest_documents([{"id": "d", "text": "t", "collection": "own"}])
    body = json.loads(sent[0].content)
    assert body["documents"][0]["collection"] == "own"
    assert body["domain"] == "default"


async def test_one_document_is_stored_and_returned():
    client = RAGClient()
    sent = _serve(
        client,
        201,
        json={"id": "d", "text": "t", "metadata": {}, "collection": "c", "workspace_id": "w"},
    )
    stored = await client.documents.upsert_document(DocumentInput(id="d", text="t", collection="c"))
    assert (sent[0].method, sent[0].url.path) == ("POST", "/documents")
    assert (stored.id, stored.collection, stored.workspace_id) == ("d", "c", "w")


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        ({"json": {"success": False, "message": "too many chunks"}}, "too many chunks"),
        ({"json": {"error": "no such thing"}}, "no such thing"),
        ({"text": "length limit exceeded"}, "length limit exceeded"),
        ({"text": ""}, "Request failed with status 413"),
        ({"json": ["unexpected"]}, "Request failed with status 413"),
    ],
)
async def test_a_refusal_keeps_the_words_of_the_server(answer, said):
    client = RAGClient()
    _serve(client, 413, **answer)
    with pytest.raises(RAGClientError) as refused:
        await client.documents.ingest(IngestRequest(documents=[]))
    assert refused.value.message == said


async def test_a_server_error_keeps_them_too():
    client = RAGClient()
    _serve(client, 501, json={"error": "no reranker"})
    with pytest.raises(ServerError, match="no reranker"):
        await client.health.health()


@pytest.mark.parametrize(
    "answer",
    [{"text": "<html>a website</html>"}, {"json": ["not", "an", "object"]}, {"json": {"other": 1}}],
)
async def test_an_answer_of_something_else_is_an_error_of_the_sdk(answer):
    client = RAGClient()
    _serve(client, 200, **answer)
    with pytest.raises(RAGClientError, match="is base_url a RAG server") as refused:
        await client.health.health()
    assert refused.value.code == "PARSE_ERROR"


async def test_an_empty_answer_is_a_success():
    client = RAGClient()
    _serve(client, 200)
    assert await client.collections.delete_collection("c") is True


async def test_a_redirect_says_where_and_is_not_followed():
    client = RAGClient()
    sent = _serve(client, 307, headers={"location": "https://rag.example"})
    with pytest.raises(RAGClientError, match="https://rag.example"):
        await client.health.health()
    assert len(sent) == 1


@pytest.mark.parametrize("model", [DocumentInput, IngestRequest, SearchRequest])
def test_a_misspelt_field_is_refused(model):
    known = {"id": "d", "text": "t", "documents": [], "query": "q"}
    fields = {name: value for name, value in known.items() if name in model.model_fields}
    model(**fields)
    with pytest.raises(PydanticValidationError, match="misspelt"):
        model(**fields, misspelt=1)


async def test_a_tenant_no_header_can_carry_is_refused():
    with pytest.raises(RAGClientError) as refused:
        await RAGClient(tenant_id="café").health.health()
    assert refused.value.code == "CONFIG_ERROR"


async def test_an_address_that_cannot_be_requested_is_refused_at_once():
    with pytest.raises(RAGClientError) as refused:
        await RAGClient(base_url="localhost:8000").health.health()
    assert refused.value.code == "REQUEST_ERROR"


async def test_a_value_that_is_not_json_is_the_callers_error():
    client = RAGClient()
    sent = _serve(client, 200, json=INGESTED)
    document = DocumentInput(id="d", text="t", metadata={"when": object()})
    with pytest.raises(TypeError):
        await client.documents.ingest(IngestRequest(documents=[document]))
    assert sent == []


async def test_a_client_used_again_after_close_closes_again():
    client = RAGClient()
    documents = client.documents
    await client.close()
    await documents.rest._get_client()
    await client.close()
    assert documents.rest._client is None


@pytest.mark.parametrize("name", ["", ".", ".."])
async def test_a_name_no_path_can_hold_is_refused(name):
    client = RAGClient()
    sent = _serve(client, 200)
    with pytest.raises(RAGClientError) as refused:
        await client.documents.delete_document(name)
    assert refused.value.code == "INVALID_NAME"
    assert sent == []
