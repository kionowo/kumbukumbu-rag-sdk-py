#!/usr/bin/env python
"""Basic usage example for Kumbukumbu RAG SDK.

This example demonstrates:
1. Initializing the RAG client
2. Checking server health
3. Ingesting documents
4. Performing searches
"""

import asyncio
import logging
import os

from kumbukumbu_rag_sdk import (
    DocumentInput,
    IngestRequest,
    RAGClient,
    SearchRequest,
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def main():
    """Run basic usage example."""
    # Initialize client
    async with RAGClient(
        base_url=os.environ.get("KUMBUKUMBU_RAG_URL", "http://localhost:8000"),
        api_key=os.environ.get("KUMBUKUMBU_RAG_API_KEY"),
    ) as client:
        logger.info("RAG Client initialized")

        # 1. Check server health
        logger.info("Checking server health...")
        health = await client.health.health()
        logger.info(f"✓ Server status: {health.status} (v{health.version})")

        # 2. Ingest documents
        logger.info("Ingesting documents...")
        request = IngestRequest(
            documents=[
                DocumentInput(
                    id="python-basics",
                    text="Python is a high-level, interpreted programming language. "
                    "It emphasizes code readability with significant indentation.",
                    metadata={"topic": "programming", "lang": "python"},
                ),
                DocumentInput(
                    id="ml-intro",
                    text="Machine learning is a subset of artificial intelligence that "
                    "focuses on the development of algorithms and statistical models.",
                    metadata={"topic": "machine-learning", "level": "beginner"},
                ),
                DocumentInput(
                    id="deep-learning",
                    text="Deep learning uses artificial neural networks with multiple "
                    "layers to discover the representations needed for detection.",
                    metadata={"topic": "machine-learning", "level": "advanced"},
                ),
            ]
        )
        response = await client.documents.ingest(request)
        logger.info(
            f"✓ Ingested {response.documents_processed} documents, "
            f"created {response.chunks_created} chunks"
        )

        # 3. List documents
        logger.info("Listing documents...")
        docs_response = await client.documents.list_documents(limit=100)
        logger.info(f"✓ Total documents in system: {docs_response.total}")

        # 4. Perform searches
        logger.info("Performing searches...")

        queries = [
            "python programming",
            "machine learning algorithms",
            "deep learning neural networks",
        ]

        for query in queries:
            search_request = SearchRequest(query=query, k=3)
            results = await client.search.search(search_request)

            logger.info(f"\n📍 Query: '{query}'")
            logger.info(f"   Found {len(results.results)} results (latency: {results.latency_ms:.1f}ms)")

            for i, result in enumerate(results.results, 1):
                logger.info(
                    f"   {i}. {result.id}: {result.score:.3f} similarity"
                )
                logger.info(f"      {result.text[:70]}...")

        # 5. Get specific document
        logger.info("\nRetrieving specific document...")
        doc = await client.documents.get_document("python-basics")
        logger.info(f"✓ Retrieved: {doc.id}")
        logger.info(f"  Metadata: {doc.metadata}")

        # 6. Cleanup (optional)
        logger.info("\nCleaning up test documents...")
        for doc_id in ["python-basics", "ml-intro", "deep-learning"]:
            await client.documents.delete_document(doc_id)
        logger.info("✓ Cleanup complete")

        logger.info("\n✅ Example completed successfully!")


if __name__ == "__main__":
    asyncio.run(main())
