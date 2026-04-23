"""Cross-encoder reranker for improving retrieval precision."""

import numpy as np
from typing import List, Optional

from src.retrieval.vector_store import SearchResult


class CrossEncoderReranker:
    """Rerank search results using a cross-encoder model.

    Cross-encoders jointly encode the query and document, producing
    more accurate relevance scores than bi-encoder similarity.
    Typically used as a second stage after initial retrieval.

    Args:
        model_name: HuggingFace cross-encoder model.
        device: Device to run on.
        batch_size: Batch size for scoring.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: Optional[str] = None,
        batch_size: int = 32,
    ):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, device=device)
        self.batch_size = batch_size

    def rerank(
        self,
        query: str,
        results: List[SearchResult],
        top_k: Optional[int] = None,
    ) -> List[SearchResult]:
        """Rerank search results using the cross-encoder.

        Args:
            query: Original search query.
            results: Initial search results to rerank.
            top_k: Number of results to return (None = all).

        Returns:
            Reranked list of SearchResult.
        """
        if not results:
            return []

        # Create query-document pairs
        pairs = [(query, result.chunk.content) for result in results]

        # Score all pairs
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        # Attach scores and sort
        scored_results = list(zip(results, scores))
        scored_results.sort(key=lambda x: x[1], reverse=True)

        reranked = []
        for rank, (result, score) in enumerate(scored_results):
            reranked.append(SearchResult(
                chunk=result.chunk,
                score=float(score),
                rank=rank,
            ))

        if top_k is not None:
            reranked = reranked[:top_k]

        return reranked
