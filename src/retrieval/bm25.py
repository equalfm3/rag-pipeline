"""BM25 sparse retrieval for keyword-based search."""

import math
import re
from typing import List, Dict, Optional
from collections import Counter
from dataclasses import dataclass

from src.ingestion.chunker import Chunk
from src.retrieval.vector_store import SearchResult


class BM25Retriever:
    """BM25 (Okapi) sparse retrieval implementation.

    Scores documents based on term frequency, inverse document frequency,
    and document length normalization.

    Args:
        k1: Term frequency saturation parameter (typically 1.2-2.0).
        b: Document length normalization (0=none, 1=full).
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks: List[Chunk] = []
        self.doc_freqs: Dict[str, int] = {}  # term -> num docs containing it
        self.doc_term_freqs: List[Dict[str, int]] = []  # per-doc term counts
        self.doc_lengths: List[int] = []
        self.avg_doc_length: float = 0.0
        self.num_docs: int = 0

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Simple whitespace + punctuation tokenizer with lowercasing."""
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        tokens = text.split()
        # Remove very short tokens
        return [t for t in tokens if len(t) > 1]

    def index(self, chunks: List[Chunk]):
        """Build the BM25 index from a list of chunks.

        Args:
            chunks: List of text chunks to index.
        """
        self.chunks = chunks
        self.num_docs = len(chunks)
        self.doc_term_freqs = []
        self.doc_lengths = []
        self.doc_freqs = {}

        for chunk in chunks:
            tokens = self.tokenize(chunk.content)
            term_freq = Counter(tokens)
            self.doc_term_freqs.append(dict(term_freq))
            self.doc_lengths.append(len(tokens))

            # Update document frequencies
            for term in set(tokens):
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1

        self.avg_doc_length = (
            sum(self.doc_lengths) / self.num_docs if self.num_docs > 0 else 0
        )

        print(f"BM25 indexed {self.num_docs} chunks, {len(self.doc_freqs)} unique terms")

    def _idf(self, term: str) -> float:
        """Compute inverse document frequency for a term."""
        df = self.doc_freqs.get(term, 0)
        if df == 0:
            return 0.0
        return math.log((self.num_docs - df + 0.5) / (df + 0.5) + 1.0)

    def _score_document(self, query_terms: List[str], doc_idx: int) -> float:
        """Score a single document against query terms."""
        score = 0.0
        doc_len = self.doc_lengths[doc_idx]
        term_freqs = self.doc_term_freqs[doc_idx]

        for term in query_terms:
            tf = term_freqs.get(term, 0)
            if tf == 0:
                continue

            idf = self._idf(term)
            # BM25 formula
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (
                1 - self.b + self.b * doc_len / max(self.avg_doc_length, 1e-9)
            )
            score += idf * numerator / denominator

        return score

    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """Search for chunks matching the query.

        Args:
            query: Search query string.
            top_k: Number of results to return.

        Returns:
            List of SearchResult sorted by BM25 score.
        """
        query_terms = self.tokenize(query)
        if not query_terms:
            return []

        scores = []
        for idx in range(self.num_docs):
            score = self._score_document(query_terms, idx)
            if score > 0:
                scores.append((idx, score))

        # Sort by score descending
        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for rank, (idx, score) in enumerate(scores[:top_k]):
            results.append(SearchResult(
                chunk=self.chunks[idx],
                score=score,
                rank=rank,
            ))

        return results
