"""Vector store abstraction over FAISS and ChromaDB."""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.ingestion.chunker import Chunk


@dataclass
class SearchResult:
    """A single search result from the vector store."""
    chunk: Chunk
    score: float
    rank: int


class BaseVectorStore(ABC):
    """Abstract vector store interface."""

    @abstractmethod
    def add(self, chunks: List[Chunk], embeddings: np.ndarray):
        pass

    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[SearchResult]:
        pass

    @abstractmethod
    def count(self) -> int:
        pass


class FAISSVectorStore(BaseVectorStore):
    """FAISS-based vector store for fast similarity search.

    Supports flat (exact) and IVF (approximate) index types.

    Args:
        dimension: Embedding dimension.
        index_type: 'flat' for exact search, 'ivf' for approximate.
        nlist: Number of IVF clusters (only for 'ivf').
        metric: 'cosine' or 'l2'.
    """

    def __init__(
        self,
        dimension: int,
        index_type: str = "flat",
        nlist: int = 100,
        metric: str = "cosine",
    ):
        import faiss

        self.dimension = dimension
        self.index_type = index_type
        self.chunks: List[Chunk] = []

        if metric == "cosine":
            # Normalize vectors and use inner product
            if index_type == "flat":
                self.index = faiss.IndexFlatIP(dimension)
            else:
                quantizer = faiss.IndexFlatIP(dimension)
                self.index = faiss.IndexIVFFlat(quantizer, dimension, nlist)
        else:
            if index_type == "flat":
                self.index = faiss.IndexFlatL2(dimension)
            else:
                quantizer = faiss.IndexFlatL2(dimension)
                self.index = faiss.IndexIVFFlat(quantizer, dimension, nlist)

        self._needs_training = index_type == "ivf"
        self._is_trained = False

    def add(self, chunks: List[Chunk], embeddings: np.ndarray):
        """Add chunks with their embeddings to the index.

        Args:
            chunks: List of text chunks.
            embeddings: Corresponding embeddings [n, dimension].
        """
        assert len(chunks) == embeddings.shape[0]
        assert embeddings.shape[1] == self.dimension

        if self._needs_training and not self._is_trained:
            self.index.train(embeddings)
            self._is_trained = True

        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[SearchResult]:
        """Search for the most similar chunks.

        Args:
            query_embedding: Query vector [1, dimension] or [dimension].
            top_k: Number of results to return.

        Returns:
            List of SearchResult sorted by relevance.
        """
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        top_k = min(top_k, self.count())
        if top_k == 0:
            return []

        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append(SearchResult(
                chunk=self.chunks[idx],
                score=float(score),
                rank=rank,
            ))

        return results

    def count(self) -> int:
        return self.index.ntotal


class ChromaVectorStore(BaseVectorStore):
    """ChromaDB-based vector store with persistence.

    Args:
        collection_name: Name of the Chroma collection.
        persist_directory: Directory for persistent storage (None for in-memory).
    """

    def __init__(
        self,
        collection_name: str = "rag_collection",
        persist_directory: Optional[str] = None,
    ):
        import chromadb

        if persist_directory:
            self.client = chromadb.PersistentClient(path=persist_directory)
        else:
            self.client = chromadb.Client()

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._chunks_map: Dict[str, Chunk] = {}

    def add(self, chunks: List[Chunk], embeddings: np.ndarray):
        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        self.collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=documents,
            metadatas=metadatas,
        )

        for chunk in chunks:
            self._chunks_map[chunk.chunk_id] = chunk

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[SearchResult]:
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=min(top_k, self.count()),
        )

        search_results = []
        if results["ids"] and results["ids"][0]:
            for rank, (doc_id, doc, distance) in enumerate(zip(
                results["ids"][0],
                results["documents"][0],
                results["distances"][0],
            )):
                chunk = self._chunks_map.get(doc_id, Chunk(content=doc, chunk_id=doc_id))
                search_results.append(SearchResult(
                    chunk=chunk,
                    score=1.0 - distance,  # Convert distance to similarity
                    rank=rank,
                ))

        return search_results

    def count(self) -> int:
        return self.collection.count()
