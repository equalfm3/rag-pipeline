"""Embedding model wrapper for encoding text into dense vectors."""

import numpy as np
from typing import List, Optional, Union
from abc import ABC, abstractmethod


class BaseEmbedder(ABC):
    """Abstract base class for embedding models."""

    @abstractmethod
    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed a list of texts into dense vectors.

        Args:
            texts: List of text strings.

        Returns:
            numpy array of shape [len(texts), embedding_dim].
        """
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        pass


class SentenceTransformerEmbedder(BaseEmbedder):
    """Embedding using sentence-transformers models.

    Args:
        model_name: HuggingFace model identifier.
        batch_size: Batch size for encoding.
        normalize: Whether to L2-normalize embeddings.
        device: Device to run on ('cpu', 'cuda').
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 64,
        normalize: bool = True,
        device: Optional[str] = None,
    ):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size
        self.normalize = normalize
        self._dimension = self.model.get_sentence_embedding_dimension()

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, texts: List[str]) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=len(texts) > 100,
        )
        return np.array(embeddings, dtype=np.float32)


class HuggingFaceEmbedder(BaseEmbedder):
    """Embedding using any HuggingFace transformer with mean pooling.

    Args:
        model_name: HuggingFace model identifier.
        max_length: Maximum token length.
        device: Device to run on.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        max_length: int = 512,
        device: Optional[str] = None,
    ):
        import torch
        from transformers import AutoTokenizer, AutoModel

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.max_length = max_length
        self._dimension = self.model.config.hidden_size

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, texts: List[str]) -> np.ndarray:
        import torch

        encoded = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**encoded)
            # Mean pooling over non-padding tokens
            attention_mask = encoded["attention_mask"].unsqueeze(-1)
            token_embeddings = outputs.last_hidden_state
            summed = (token_embeddings * attention_mask).sum(dim=1)
            counts = attention_mask.sum(dim=1).clamp(min=1e-9)
            embeddings = summed / counts

        # L2 normalize
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        return embeddings.cpu().numpy().astype(np.float32)


def get_embedder(
    model_name: str = "all-MiniLM-L6-v2",
    backend: str = "sentence_transformers",
    **kwargs,
) -> BaseEmbedder:
    """Factory function to create an embedder.

    Args:
        model_name: Model identifier.
        backend: 'sentence_transformers' or 'huggingface'.

    Returns:
        An embedder instance.
    """
    if backend == "sentence_transformers":
        return SentenceTransformerEmbedder(model_name, **kwargs)
    elif backend == "huggingface":
        return HuggingFaceEmbedder(model_name, **kwargs)
    else:
        raise ValueError(f"Unknown backend: {backend}")
