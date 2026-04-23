"""RAG chain: retrieve context and generate answers with an LLM."""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field

from src.retrieval.vector_store import SearchResult


RAG_PROMPT_TEMPLATE = """Answer the question based on the provided context. If the context doesn't contain enough information, say so.

Context:
{context}

Question: {question}

Answer:"""


@dataclass
class RAGResponse:
    """Response from the RAG pipeline."""
    answer: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    context_used: str = ""
    num_chunks_retrieved: int = 0
    num_chunks_after_rerank: int = 0


class RAGChain:
    """End-to-end RAG pipeline: retrieve → (rerank) → generate.

    Args:
        retriever: Any retriever with a .search(query, top_k) method.
        llm_client: LLM client with a .generate(prompt) method.
        reranker: Optional cross-encoder reranker.
        top_k_retrieval: Number of chunks to retrieve.
        top_k_rerank: Number of chunks after reranking.
        prompt_template: Template for the RAG prompt.
    """

    def __init__(
        self,
        retriever,
        llm_client=None,
        reranker=None,
        top_k_retrieval: int = 10,
        top_k_rerank: int = 3,
        prompt_template: str = RAG_PROMPT_TEMPLATE,
    ):
        self.retriever = retriever
        self.llm_client = llm_client
        self.reranker = reranker
        self.top_k_retrieval = top_k_retrieval
        self.top_k_rerank = top_k_rerank
        self.prompt_template = prompt_template

    def _build_context(self, results: List[SearchResult]) -> str:
        """Build context string from search results."""
        context_parts = []
        for i, result in enumerate(results):
            source = result.chunk.metadata.get("source", "unknown")
            context_parts.append(
                f"[{i+1}] (source: {source})\n{result.chunk.content}"
            )
        return "\n\n".join(context_parts)

    def _build_sources(self, results: List[SearchResult]) -> List[Dict[str, Any]]:
        """Extract source metadata from results."""
        sources = []
        for result in results:
            sources.append({
                "content_preview": result.chunk.content[:200],
                "score": round(result.score, 4),
                "metadata": result.chunk.metadata,
            })
        return sources

    def query(self, question: str) -> RAGResponse:
        """Run the full RAG pipeline.

        Args:
            question: User's question.

        Returns:
            RAGResponse with answer, sources, and metadata.
        """
        # Step 1: Retrieve
        results = self.retriever.search(question, top_k=self.top_k_retrieval)
        num_retrieved = len(results)

        # Step 2: Rerank (optional)
        if self.reranker and results:
            results = self.reranker.rerank(
                question, results, top_k=self.top_k_rerank
            )

        num_after_rerank = len(results)

        # Step 3: Build context
        context = self._build_context(results)
        sources = self._build_sources(results)

        # Step 4: Generate answer
        if self.llm_client is not None:
            prompt = self.prompt_template.format(
                context=context, question=question
            )
            answer = self.llm_client.generate(prompt)
        else:
            answer = f"[No LLM configured. Context retrieved from {len(results)} chunks.]"

        return RAGResponse(
            answer=answer,
            sources=sources,
            context_used=context,
            num_chunks_retrieved=num_retrieved,
            num_chunks_after_rerank=num_after_rerank,
        )


class SimpleLLMClient:
    """Simple LLM client using HuggingFace transformers.

    Args:
        model_name: HuggingFace model identifier.
        max_new_tokens: Maximum tokens to generate.
        temperature: Sampling temperature.
    """

    def __init__(
        self,
        model_name: str = "microsoft/phi-2",
        max_new_tokens: int = 512,
        temperature: float = 0.3,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate(self, prompt: str) -> str:
        """Generate text from a prompt.

        Args:
            prompt: Input prompt.

        Returns:
            Generated text (excluding the prompt).
        """
        import torch

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=self.temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        generated = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True)
