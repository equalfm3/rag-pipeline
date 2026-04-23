# Retrieval-Augmented Generation (RAG)

RAG is a technique that enhances language model outputs by retrieving relevant information from external knowledge sources before generating a response.

## How RAG Works

1. **Indexing**: Documents are split into chunks, embedded into vectors, and stored in a vector database.
2. **Retrieval**: When a query arrives, it is embedded and used to find the most similar document chunks.
3. **Generation**: The retrieved chunks are provided as context to the language model, which generates an answer grounded in the retrieved information.

## Benefits

- Reduces hallucination by grounding responses in real documents
- Allows updating knowledge without retraining the model
- Provides source attribution for generated answers
- More cost-effective than fine-tuning for knowledge-intensive tasks

## Retrieval Strategies

### Dense Retrieval
Uses neural embeddings to find semantically similar documents. Models like sentence-transformers encode both queries and documents into the same vector space.

### Sparse Retrieval (BM25)
Traditional keyword-based retrieval using term frequency and inverse document frequency. Still competitive for exact keyword matching.

### Hybrid Retrieval
Combines dense and sparse retrieval using techniques like Reciprocal Rank Fusion (RRF) to get the best of both approaches.

## Evaluation

RAG systems are evaluated on:
- **Faithfulness**: Is the answer supported by the retrieved context?
- **Answer Relevance**: Does the answer address the question?
- **Context Relevance**: Are the retrieved documents relevant?
- **Context Recall**: Does the context contain the necessary information?

## Challenges

- Chunk size selection affects retrieval quality
- Embedding model choice impacts semantic matching
- Long contexts can exceed LLM context windows
- Latency from retrieval adds to response time
