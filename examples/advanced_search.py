#!/usr/bin/env python
"""Advanced search example for Kumbukumbu RAG SDK.

This example demonstrates:
1. Search with different parameters
2. Similarity threshold filtering
3. Result ranking and scoring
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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def main():
    """Run advanced search example."""
    async with RAGClient(
        base_url=os.environ.get("KUMBUKUMBU_RAG_URL", "http://localhost:8000"),
        api_key=os.environ.get("KUMBUKUMBU_RAG_API_KEY"),
    ) as client:
        # Prepare test documents
        documents = [
            DocumentInput(
                id="ai-001",
                text="Artificial Intelligence (AI) is the simulation of human intelligence "
                "by machines, particularly computer systems.",
                metadata={"category": "AI", "year": 2023},
            ),
            DocumentInput(
                id="ml-001",
                text="Machine Learning is a method of data analysis that enables computers "
                "to learn from data without being explicitly programmed.",
                metadata={"category": "ML", "year": 2023},
            ),
            DocumentInput(
                id="dl-001",
                text="Deep Learning represents a new generation of machine learning that "
                "uses multi-layered neural networks inspired by the human brain.",
                metadata={"category": "DL", "year": 2023},
            ),
            DocumentInput(
                id="nlp-001",
                text="Natural Language Processing (NLP) is a subfield of linguistics, computer science, "
                "and artificial intelligence concerned with the interactions between computers and human language.",
                metadata={"category": "NLP", "year": 2023},
            ),
            DocumentInput(
                id="cv-001",
                text="Computer Vision is an interdisciplinary scientific field that deals with how digital images "
                "and videos can be processed and analyzed by machines to gain high-level understanding.",
                metadata={"category": "CV", "year": 2023},
            ),
        ]

        # Ingest documents
        logger.info("Ingesting test documents...")
        response = await client.documents.ingest(
            IngestRequest(documents=documents)
        )
        logger.info(f"✓ Ingested {response.documents_processed} documents")

        # Example 1: Basic search with different k values
        logger.info("\n" + "=" * 60)
        logger.info("Example 1: Search with different result limits")
        logger.info("=" * 60)

        query = "machine learning artificial intelligence"
        for k in [1, 3, 5]:
            results = await client.search.search(SearchRequest(query=query, k=k))
            logger.info(f"\nQuery: '{query}' (k={k})")
            logger.info(f"Results ({len(results.results)} returned):")
            for result in results.results:
                logger.info(f"  • {result.id}: {result.score:.4f}")

        # Example 2: Search with similarity threshold
        logger.info("\n" + "=" * 60)
        logger.info("Example 2: Search with similarity threshold")
        logger.info("=" * 60)

        query = "neural networks deep learning"
        thresholds = [0.0, 0.3, 0.5]
        for threshold in thresholds:
            results = await client.search.search(
                SearchRequest(query=query, k=10, threshold=threshold)
            )
            logger.info(f"\nThreshold: {threshold} (found {len(results.results)} results)")
            for result in results.results:
                logger.info(
                    f"  • {result.id}: {result.score:.4f} "
                    f"{'✓' if result.score >= (threshold or 0) else '✗'}"
                )

        # Example 3: Different domain searches
        logger.info("\n" + "=" * 60)
        logger.info("Example 3: Domain-specific searches")
        logger.info("=" * 60)

        domain_queries = [
            ("natural language", "NLP domain"),
            ("visual recognition", "Computer Vision domain"),
            ("statistical models", "ML domain"),
        ]

        for query, description in domain_queries:
            results = await client.search.search(SearchRequest(query=query, k=3))
            logger.info(f"\n{description}: '{query}'")
            logger.info(f"Top result: {results.results[0].id if results.results else 'None'}")
            if results.results:
                logger.info(f"Score: {results.results[0].score:.4f}")

        # Example 4: Search performance analysis
        logger.info("\n" + "=" * 60)
        logger.info("Example 4: Search performance metrics")
        logger.info("=" * 60)

        queries_to_test = [
            "AI",
            "machine learning",
            "deep learning with neural networks",
        ]

        latencies = []
        for query in queries_to_test:
            results = await client.search.search(SearchRequest(query=query, k=5))
            latencies.append(results.latency_ms)
            logger.info(
                f"Query length: {len(query):3d} chars | "
                f"Latency: {results.latency_ms:7.2f}ms | "
                f"Results: {len(results.results)}"
            )

        avg_latency = sum(latencies) / len(latencies)
        logger.info(f"\nAverage latency: {avg_latency:.2f}ms")

        # Cleanup
        logger.info("\n" + "=" * 60)
        logger.info("Cleaning up...")
        for doc in documents:
            await client.documents.delete_document(doc.id)
        logger.info("✓ Cleanup complete")

        logger.info("\n✅ Advanced search example completed!")


if __name__ == "__main__":
    asyncio.run(main())
