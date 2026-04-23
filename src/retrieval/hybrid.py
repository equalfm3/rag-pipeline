"""Hybrid retrieval combining dense and sparse search with fusion."""

import numpy as np
from typing import List, Dict, Optional
from dataclasses import dataclass

from src.retrieval.vector_store import BaseVectorStore, SearchResult
from src.retrieval.bm25 import BM25Retriever
from src.embeddings.embedder import BaseEmbedder


class HybridRetriever:
    """Hybrid retrieval combining dense vector search and BM25 sparse search.

    Uses Reciprocal Rank Fusion (RRF) to merge results from both
    retrieval methods into a single ranked list.

    Args:
        vector_store: Dense vector store.
        bm25: BM25 sparse retriever.
        embedder: Embedding model for query encoding.
        alpha: Weight for dense results (1-alpha for sparse).
        rrf_k: RRF constant (default 60).
    """

    def __init__(
        self,
        vector_store: BaseVectorStore,
        bm25: BM25Retriever,
        embedder: BaseEmbedder,
        alpha: float = 0.5,
        rrf_k: int = 60,
    ):
        self.vector_store = vector_store
        self.bm25 = bm25
        self.embedder = embedder
        self.alpha = alpha
        self.rrf_k = rrf_k

    def _reciprocal_rank_fusion(
        self,
        dense_results: List[SearchResult],
        sparse_results: List[SearchResult],
    ) -> List[SearchResult]:
        """Merge two ranked lists using Reciprocal Rank Fusion.

        RRF score = sum(1 / (k + rank)) across all lists where the
        document appears.

        Args:
            dense_results: Results from dense retrieval.
            sparse_results: Results from sparse retrieval.

        Returns:
            Merged and re-ranked results.
        """
        scores: Dict[str, float] = {}
        chunk_map: Dict[str, SearchResult] = {}

        # Score dense results
        for result in dense_results:
            key = result.chunk.chunk_id
            rrf_score = self.alpha / (self.rrf_k + result.rank + 1)
            scores[key] = scores.get(key, 0) + rrf_score
            chunk_map[key] = result

        # Score sparse results
        for result in sparse_results:
            key = result.chunk.chunk_id
            rrf_score = (1 - self.alpha) / (self.rrf_k + result.rank + 1)
            scores[key] = scores.get(key, 0) + rrf_score
            if key not in chunk_map:
                chunk_map[key] = result

        # Sort by fused score
        sorted_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)

        results = []
        for rank, key in enumerate(sorted_keys):
            original = chunk_map[key]
            results.append(SearchResult(
                chunk=original.chunk,
                score=scores[key],
                rank=rank,
            ))

        return results

    def search(self, query: str, top_k: int = 5, dense_k: int = 20, sparse_k: int = 20) -> List[SearchResult]:
        """Hybrid search combining dense and sparse retrieval.

        Args:
            query: Search query string.
            top_k: Number of final results to return.
            dense_k: Number of candidates from dense retrieval.
            sparse_k: Number of candidates from sparse retrieval.

        Returns:
            List of SearchResult sorted by fused relevance.
        """
        # Dense retrieval
        query_embedding = self.embedder.embed([query])
        dense_results = self.vector_store.search(query_embedding[0], top_k=dense_k)

        # Sparse retrieval
        sparse_results = self.bm25.search(query, top_k=sparse_k)

        # Fuse
        fused = self._reciprocal_rank_fusion(dense_results, sparse_results)

        return fused[:top_k]
