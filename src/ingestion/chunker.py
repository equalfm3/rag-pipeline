"""Document chunking strategies for RAG pipelines."""

import re
from typing import List, Optional
from dataclasses import dataclass, field
from src.ingestion.loader import Document


@dataclass
class Chunk:
    """A chunk of text derived from a document."""
    content: str
    metadata: dict = field(default_factory=dict)
    chunk_id: Optional[str] = None
    doc_id: Optional[str] = None
    chunk_index: int = 0

    def __post_init__(self):
        if self.chunk_id is None:
            self.chunk_id = f"{self.doc_id}_{self.chunk_index}"


class FixedSizeChunker:
    """Split documents into fixed-size chunks with overlap.

    Args:
        chunk_size: Target chunk size in characters.
        overlap: Number of overlapping characters between chunks.
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, document: Document) -> List[Chunk]:
        text = document.content
        chunks = []
        start = 0
        idx = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]

            if chunk_text.strip():
                chunks.append(Chunk(
                    content=chunk_text.strip(),
                    metadata={**document.metadata, "chunk_start": start},
                    doc_id=document.doc_id,
                    chunk_index=idx,
                ))
                idx += 1

            start = end - self.overlap
            if start >= len(text):
                break

        return chunks


class RecursiveChunker:
    """Recursively split text using a hierarchy of separators.

    Tries to split on paragraph breaks first, then sentences,
    then words, preserving semantic boundaries where possible.

    Args:
        chunk_size: Target chunk size in characters.
        overlap: Overlap between chunks.
        separators: List of separators to try in order.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        overlap: int = 50,
        separators: Optional[List[str]] = None,
    ):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text using the separator hierarchy."""
        if not separators:
            return [text]

        separator = separators[0]
        remaining_separators = separators[1:]

        if separator == "":
            # Character-level split as last resort
            splits = list(text)
        else:
            splits = text.split(separator)

        # Merge small splits back together
        merged = []
        current = ""

        for split in splits:
            piece = split if separator == "" else split + separator
            if len(current) + len(piece) <= self.chunk_size:
                current += piece
            else:
                if current:
                    merged.append(current.rstrip(separator))
                if len(piece) > self.chunk_size and remaining_separators:
                    # Piece is too large, recurse with next separator
                    sub_splits = self._split_text(piece, remaining_separators)
                    merged.extend(sub_splits)
                    current = ""
                else:
                    current = piece

        if current.strip():
            merged.append(current.rstrip(separator))

        return merged

    def chunk(self, document: Document) -> List[Chunk]:
        texts = self._split_text(document.content, self.separators)
        chunks = []

        for idx, text in enumerate(texts):
            if text.strip():
                chunks.append(Chunk(
                    content=text.strip(),
                    metadata={**document.metadata},
                    doc_id=document.doc_id,
                    chunk_index=idx,
                ))

        return chunks


class SemanticChunker:
    """Split documents at semantic boundaries using sentence embeddings.

    Computes embeddings for each sentence, then splits where
    consecutive sentence similarity drops below a threshold.

    Args:
        embedding_model: Sentence-transformers model name.
        threshold: Cosine similarity threshold for splitting.
        min_chunk_size: Minimum chunk size in characters.
    """

    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        threshold: float = 0.5,
        min_chunk_size: int = 100,
    ):
        self.threshold = threshold
        self.min_chunk_size = min_chunk_size
        self._model = None
        self._model_name = embedding_model

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def _split_sentences(self, text: str) -> List[str]:
        """Simple sentence splitting."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def chunk(self, document: Document) -> List[Chunk]:
        import numpy as np

        sentences = self._split_sentences(document.content)
        if len(sentences) <= 1:
            return [Chunk(
                content=document.content,
                metadata=document.metadata,
                doc_id=document.doc_id,
                chunk_index=0,
            )]

        model = self._get_model()
        embeddings = model.encode(sentences)

        # Compute cosine similarity between consecutive sentences
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = np.dot(embeddings[i], embeddings[i + 1]) / (
                np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i + 1])
            )
            similarities.append(sim)

        # Find split points where similarity drops
        chunks = []
        current_sentences = [sentences[0]]

        for i, sim in enumerate(similarities):
            if sim < self.threshold and len(" ".join(current_sentences)) >= self.min_chunk_size:
                chunks.append(" ".join(current_sentences))
                current_sentences = [sentences[i + 1]]
            else:
                current_sentences.append(sentences[i + 1])

        if current_sentences:
            chunks.append(" ".join(current_sentences))

        return [
            Chunk(
                content=text,
                metadata=document.metadata,
                doc_id=document.doc_id,
                chunk_index=idx,
            )
            for idx, text in enumerate(chunks)
            if text.strip()
        ]


def chunk_documents(
    documents: List[Document],
    strategy: str = "recursive",
    chunk_size: int = 512,
    overlap: int = 50,
) -> List[Chunk]:
    """Chunk a list of documents using the specified strategy.

    Args:
        documents: List of Documents to chunk.
        strategy: 'fixed', 'recursive', or 'semantic'.
        chunk_size: Target chunk size.
        overlap: Overlap between chunks (fixed/recursive only).

    Returns:
        List of Chunks.
    """
    chunkers = {
        "fixed": lambda: FixedSizeChunker(chunk_size, overlap),
        "recursive": lambda: RecursiveChunker(chunk_size, overlap),
        "semantic": lambda: SemanticChunker(),
    }

    if strategy not in chunkers:
        raise ValueError(f"Unknown strategy: {strategy}. Choose from {list(chunkers.keys())}")

    chunker = chunkers[strategy]()
    all_chunks = []

    for doc in documents:
        chunks = chunker.chunk(doc)
        all_chunks.extend(chunks)

    print(f"Created {len(all_chunks)} chunks from {len(documents)} documents (strategy={strategy})")
    return all_chunks
