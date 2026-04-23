# RAG Pipeline with Vector Search

Production-grade Retrieval-Augmented Generation pipeline with document ingestion, chunking strategies, embedding models, vector stores (FAISS, ChromaDB), hybrid search (BM25 + semantic), cross-encoder reranking, and evaluation (faithfulness, relevance, context recall).

## Theory & Background

### The Retrieval-Augmented Generation Paradigm

Large language models store knowledge implicitly in their parameters. This works remarkably well — until the model encounters a question about something that happened after training, a niche domain it saw little data for, or a fact it simply memorized incorrectly. The result is hallucination: confident, fluent, wrong answers with no way to verify them.

Retrieval-Augmented Generation (RAG) addresses this by separating *what the model knows* from *what it can look up*. Given a query, the system first retrieves relevant passages from an external corpus, then conditions the LLM on those passages to produce a grounded answer. Think of it as giving the model an open-book exam instead of relying on memorization.

The core insight is separation of concerns — a retriever handles *what to read* while a generator handles *how to answer*. This makes the knowledge base updatable without retraining, auditable through source citations, and domain-adaptable by swapping the corpus. A medical RAG system and a legal RAG system can share the same LLM; only the retrieval corpus differs.

But retrieval quality is everything. If the retriever surfaces irrelevant passages, the generator hallucinates with extra confidence (it now has "evidence" to cite). If it misses the right passage, the answer is incomplete. This pipeline implements a multi-stage retrieval strategy — sparse search, dense search, fusion, and reranking — to maximize the chance that the right context reaches the generator.

### Pipeline Architecture

Before diving into individual components, here's how the full system fits together. Documents flow through ingestion (left), queries flow through retrieval (center), and answers are produced and evaluated (right):

```mermaid
flowchart TD
    subgraph Ingestion
        A[Documents<br/>PDF / HTML / MD] --> B[Loader]
        B --> C{Chunking Strategy}
        C -->|Fixed-size| D1[Fixed Chunks]
        C -->|Recursive| D2[Recursive Chunks]
        C -->|Semantic| D3[Semantic Chunks]
    end

    subgraph Indexing
        D1 --> E[Embedding Model]
        D2 --> E
        D3 --> E
        E --> F[Vector Store<br/>FAISS / ChromaDB]
        D1 --> G[BM25 Index]
        D2 --> G
        D3 --> G
    end

    subgraph Retrieval
        Q[User Query] --> H[Dense Retrieval]
        Q --> I[BM25 Retrieval]
        F --> H
        G --> I
        H --> J[Reciprocal Rank Fusion]
        I --> J
        J --> K[Cross-Encoder Reranker]
    end

    subgraph Generation
        K --> L[Context Assembly]
        Q --> L
        L --> M[LLM Generation]
        M --> N[Answer + Citations]
    end

    subgraph Evaluation
        N --> O[Faithfulness]
        N --> P[Answer Relevance]
        K --> R[Context Recall]
        K --> S["NDCG@k"]
    end
```

### Embedding and Semantic Search

The first retrieval strategy is dense (semantic) search. Documents and queries are mapped to dense vectors via an encoder (e.g., sentence-transformers), and retrieval reduces to nearest-neighbor search in embedding space.

The intuition is geometric: if two pieces of text mean similar things, their embedding vectors should point in similar directions. "The car broke down on the highway" and "The automobile malfunctioned on the freeway" end up near each other in vector space, even though they share almost no words. This is the fundamental advantage over keyword search.

The standard similarity metric is cosine similarity, which measures the angle between two vectors regardless of their magnitude:

```math
\text{sim}(q, d) = \frac{q \cdot d}{\|q\| \, \|d\|} = \frac{\sum_{i=1}^{n} q_i \, d_i}{\sqrt{\sum_{i=1}^{n} q_i^2} \; \sqrt{\sum_{i=1}^{n} d_i^2}}
```

Here $q$ is the query embedding and $d$ is the document embedding, both in $\mathbb{R}^n$ where $n$ is the embedding dimension (typically 384–1024). The result ranges from $-1$ (opposite) to $1$ (identical direction), with $0$ indicating orthogonality (no semantic relationship).

For retrieval, we want the top-$k$ documents with highest similarity. With FAISS, this is an approximate nearest-neighbor search using an IVF (Inverted File) index that partitions the vector space into Voronoi cells, searching only the nearest cells rather than the full corpus. This reduces search from $O(N)$ to roughly $O(\sqrt{N})$ at the cost of occasionally missing a relevant document in an adjacent cell.

**Where dense retrieval fails**: Semantic search excels at paraphrase matching but struggles with exact keyword matches. A query for "error code E-4012" may not retrieve a document containing that exact code if the embedding model hasn't learned to treat error codes as semantically meaningful tokens. This is why we need a complementary sparse retrieval path.

### BM25 Sparse Retrieval

BM25 is the classic probabilistic ranking function for lexical (keyword) retrieval. Where dense search asks "do these texts mean the same thing?", BM25 asks "do these texts share the same words, weighted by how informative those words are?"

The scoring function balances three factors: how often a term appears in the document (term frequency), how rare the term is across the corpus (inverse document frequency), and how long the document is (length normalization):

```math
\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}
```

where $f(t, d)$ is the term frequency of term $t$ in document $d$, $|d|$ is the document length in tokens, $\text{avgdl}$ is the average document length across the corpus, and $k_1$ and $b$ are tunable parameters. The standard values $k_1 = 1.2$ and $b = 0.75$ work well across most domains.

The IDF component measures how informative a term is — common words like "the" get low weight, while rare terms like "PagedAttention" get high weight:

```math
\text{IDF}(t) = \log \frac{N - n(t) + 0.5}{n(t) + 0.5}
```

where $N$ is the total number of documents and $n(t)$ is the number of documents containing term $t$. A term appearing in every document has $\text{IDF} \approx 0$; a term appearing in one document out of a million has $\text{IDF} \approx 14$.

**Why BM25 still matters in the age of embeddings**: BM25 is unbeatable for exact-match queries (product IDs, error codes, proper nouns), zero-shot domains where the embedding model has no training signal, and as a cheap first-pass filter. It requires no GPU, no model loading, and runs in microseconds per query. The combination of BM25 and dense search covers each other's blind spots.

### Hybrid Retrieval and Reciprocal Rank Fusion

Neither dense nor sparse retrieval dominates across all query types. Factoid questions favor dense search; keyword-heavy technical queries favor BM25. Hybrid retrieval combines both to get the best of each.

The challenge is merging two ranked lists whose scores are on completely different scales. BM25 scores might range from 0 to 30; cosine similarities range from 0 to 1. Normalizing scores is fragile because the distributions shift with query type and corpus size.

Reciprocal Rank Fusion (RRF) sidesteps this entirely by ignoring scores and using only rank positions:

```math
\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}
```

where $R$ is the set of rankers (BM25 and dense retrieval), $\text{rank}_r(d)$ is the rank of document $d$ in ranker $r$, and $k$ is a smoothing constant (typically 60). A document ranked 1st by both retrievers gets $\text{RRF} = \frac{1}{61} + \frac{1}{61} \approx 0.033$. A document ranked 1st by one and 50th by the other gets $\frac{1}{61} + \frac{1}{110} \approx 0.026$.

The smoothing constant $k$ controls how much weight is given to lower-ranked documents. A larger $k$ flattens the rank curve, giving more credit to documents that appear in multiple lists even if ranked low. A smaller $k$ concentrates weight on the top positions.

**Why RRF over learned fusion**: Learned score combination (e.g., training a linear model on $\alpha \cdot \text{dense} + (1 - \alpha) \cdot \text{sparse}$) requires labeled relevance data and is sensitive to score distribution shifts. RRF is parameter-free (aside from $k$), requires no training data, and has been shown to outperform individual rankers and most learned fusion methods in practice.

### Cross-Encoder Reranking

Initial retrieval (whether dense, sparse, or hybrid) uses a bi-encoder architecture: the query and document are encoded independently, then compared via a simple similarity function. This is fast — you can pre-compute all document embeddings — but it means the model never sees the query and document together. It can't reason about fine-grained interactions between query terms and document content.

A cross-encoder fixes this by concatenating the query and document into a single input and passing them jointly through a transformer. The model can attend across both texts simultaneously, enabling much richer relevance judgments:

```math
\text{relevance}(q, d) = \sigma\!\left(W \cdot \text{BERT}([q; \text{SEP}; d]) + b\right)
```

where $\sigma$ is the sigmoid function, $\text{BERT}([q; \text{SEP}; d])$ is the pooled representation from jointly encoding the query-document pair, and $W$ and $b$ are learned parameters. The output is a relevance probability in $[0, 1]$.

The cost is quadratic: a cross-encoder must run a full forward pass for every query-document pair, so scoring 1000 documents takes 1000 forward passes. This is why cross-encoders are used as a second stage — the bi-encoder retrieves a broad candidate set (top-100) cheaply in ~10ms, then the cross-encoder reranks the top-20 in ~200ms. This two-stage design balances latency and accuracy.

### Retrieval Flow Detail

The following sequence shows how a single query flows through the multi-stage retrieval pipeline, from initial encoding through final reranked results:

```mermaid
sequenceDiagram
    participant U as User
    participant E as Embedder
    participant VS as Vector Store
    participant BM as BM25 Index
    participant RRF as Rank Fusion
    participant RR as Cross-Encoder
    participant LLM as Generator

    U->>E: Encode query to dense vector
    E->>VS: Approximate k-NN search (top-100)
    U->>BM: Lexical search (top-100)
    VS->>RRF: Dense results with ranks
    BM->>RRF: Sparse results with ranks
    RRF->>RR: Fused candidates (top-20)
    RR->>RR: Joint query-doc encoding
    RR->>LLM: Reranked passages (top-5)
    U->>LLM: Original query + context
    LLM->>U: Answer with citations
```

### RAG Evaluation Metrics

Evaluating a RAG system is harder than evaluating a standalone LLM because there are two failure modes: the retriever can fail to find the right context, or the generator can fail to use the context correctly. We need metrics for both stages.

**Retrieval quality** is measured by how well the retrieved documents cover the relevant information, with position-sensitive weighting. Normalized Discounted Cumulative Gain (NDCG) captures this by giving more credit to relevant documents that appear higher in the ranking:

```math
\text{NDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}, \quad \text{DCG@}k = \sum_{i=1}^{k} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}
```

where $\text{rel}_i$ is the relevance grade of the document at position $i$, and $\text{IDCG@}k$ is the DCG of the ideal ranking (documents sorted by relevance). The logarithmic discount means a relevant document at position 1 contributes roughly $3\times$ more than the same document at position 5.

Mean Reciprocal Rank (MRR) measures how quickly the first relevant document appears:

```math
\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_q}
```

where $\text{rank}_q$ is the position of the first relevant document for query $q$. MRR is particularly useful for RAG because the generator often relies most heavily on the first few passages.

**Generation quality** is measured through three complementary metrics from the RAGAS framework:

- **Faithfulness**: What fraction of claims in the generated answer are actually supported by the retrieved context? This catches hallucination — the model inventing facts not present in the passages. Measured by decomposing the answer into atomic claims and checking each against the context via NLI (natural language inference).

- **Answer relevance**: Does the answer actually address the question? Measured by the semantic similarity between the generated answer and the original query. A faithful answer that doesn't address the question scores low here.

- **Context recall**: What fraction of the ground-truth facts are present in the retrieved passages? This measures retriever completeness — even a perfect generator can't include facts that weren't retrieved. Measured by token overlap between retrieved context and reference answers.

### Query Lifecycle

A query moves through distinct phases as it flows through the pipeline. Understanding this lifecycle helps diagnose where latency or quality issues originate:

```mermaid
stateDiagram-v2
    [*] --> Received: Query submitted
    Received --> Embedding: Encode query
    Embedding --> Retrieval: Dense + sparse search
    Retrieval --> Fusion: RRF merge
    Fusion --> Reranking: Cross-encoder scoring
    Reranking --> ContextAssembly: Select top-k passages
    ContextAssembly --> Generation: LLM prompt construction
    Generation --> Evaluation: Compute metrics
    Evaluation --> [*]: Return answer + scores

    Retrieval --> NoResults: Empty result set
    NoResults --> Fallback: Use LLM without context
    Fallback --> [*]
```

- **Received → Embedding**: The query is tokenized and encoded into a dense vector (~5ms for a sentence-transformer)
- **Retrieval**: Dense and sparse searches run in parallel against their respective indices (~10ms each)
- **Fusion**: RRF merges the two ranked lists into a single candidate set (~1ms)
- **Reranking**: The cross-encoder scores each candidate pair (~200ms for 20 candidates)
- **Context Assembly**: Top-$k$ passages are formatted into the LLM prompt with source metadata
- **Generation**: The LLM produces an answer conditioned on the assembled context
- **Evaluation**: Faithfulness, relevance, and recall metrics are computed for monitoring

### Pipeline Processing Phases

The following timeline shows how the major phases overlap during query processing. Retrieval is I/O-bound (index lookups), reranking is compute-bound (transformer forward passes), and generation is memory-bandwidth-bound (LLM decoding):

```mermaid
gantt
    title RAG Query Processing Timeline
    dateFormat X
    axisFormat %s

    section Indexing (offline)
        Document loading     :0, 2
        Chunking             :2, 4
        Embedding generation :4, 8
        Index building       :8, 10

    section Query Processing
        Query embedding      :10, 11
        Dense retrieval      :11, 12
        BM25 retrieval       :11, 12
        Rank fusion          :12, 13
        Cross-encoder rerank :13, 15

    section Generation
        Context assembly     :15, 16
        LLM generation       :16, 22
        Metric computation   :22, 23
```

### Chunking Strategies: Tradeoffs

How you split documents into chunks fundamentally affects retrieval quality. Chunks that are too large dilute the relevant signal with noise; chunks that are too small lose context needed for the answer.

| Strategy | How It Works | Strengths | Weaknesses |
|----------|-------------|-----------|------------|
| Fixed-size | Split every $N$ tokens with $M$-token overlap | Simple, predictable chunk sizes | Splits mid-sentence, ignores structure |
| Recursive | Split by headers → paragraphs → sentences | Respects document structure | Uneven chunk sizes, complex logic |
| Semantic | Split when embedding similarity between adjacent segments drops below threshold $\tau$ | Chunks are topically coherent | Requires embedding computation at ingest time, sensitive to $\tau$ |

The overlap parameter in fixed-size chunking is critical. With zero overlap, a relevant sentence that straddles a chunk boundary is split across two chunks, and neither chunk alone may be retrieved. An overlap of 10–20% of the chunk size mitigates this at the cost of increased index size.

Semantic chunking uses the embedding similarity between consecutive text segments to detect topic boundaries. Given segments $s_i$ and $s_{i+1}$, a split is placed when:

```math
\text{sim}(\text{embed}(s_i), \text{embed}(s_{i+1})) < \tau
```

where $\tau$ is a threshold typically set at the 5th–10th percentile of all pairwise similarities in the document. This produces chunks that are topically coherent — each chunk discusses one idea — which improves retrieval precision.

### Tradeoffs and Alternatives

| Decision | Choice | Alternative | Why |
|----------|--------|-------------|-----|
| Dense retrieval | Bi-encoder + FAISS | ColBERT (late interaction) | Bi-encoder is simpler, faster indexing; ColBERT trades 10× storage for ~5% better recall |
| Sparse retrieval | BM25 | TF-IDF, SPLADE | BM25 is the strongest unsupervised baseline; SPLADE needs training data |
| Fusion | RRF ($k = 60$) | Learned score combination | RRF is parameter-free, no training data needed, robust across domains |
| Reranking | Cross-encoder | No reranking, ColBERT reranking | Cross-encoder gives the largest quality boost per compute dollar |
| Vector store | FAISS (in-memory) | ChromaDB (persistent), Pinecone (managed) | FAISS is fastest for single-node; ChromaDB adds metadata filtering and persistence |
| Chunking | Recursive (default) | Fixed-size, semantic | Best balance of structure-awareness and simplicity |
| Evaluation | RAGAS-style (faithfulness + relevance + recall) | Human evaluation, LLM-as-judge | Automated, reproducible, correlates well with human judgments |

**When hybrid retrieval hurts**: On highly specialized corpora where all queries are semantic (e.g., "find papers similar to X"), adding BM25 can introduce noise from keyword matches that are semantically irrelevant. In these cases, dense-only retrieval with a reranker often performs better.

**When reranking isn't worth it**: For latency-critical applications (sub-100ms requirement), the ~200ms cross-encoder pass is too expensive. In this regime, using a stronger bi-encoder (e.g., a larger sentence-transformer) or ColBERT-style late interaction is a better tradeoff.

### Key References

- Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (2020) — [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
- Robertson & Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond" (2009) — [Foundations and Trends in IR](https://doi.org/10.1561/1500000019)
- Cormack et al., "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods" (2009) — [SIGIR](https://doi.org/10.1145/1571941.1572114)
- Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question Answering" (2020) — [arXiv:2004.04906](https://arxiv.org/abs/2004.04906)
- Es et al., "RAGAS: Automated Evaluation of Retrieval Augmented Generation" (2023) — [arXiv:2309.15217](https://arxiv.org/abs/2309.15217)
- Nogueira & Cho, "Passage Re-ranking with BERT" (2019) — [arXiv:1901.04085](https://arxiv.org/abs/1901.04085)
- Khattab & Zaharia, "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT" (2020) — [arXiv:2004.12832](https://arxiv.org/abs/2004.12832)

## Real-World Applications

RAG lets organizations give AI systems access to their own documents and data — so answers come from verified internal sources rather than the model's training data. This means fewer wrong answers, traceable citations, and the ability to keep knowledge current without retraining the model.

| Industry | Use Case | Impact |
|----------|----------|--------|
| Legal | Attorneys query case law, contracts, and regulatory filings in natural language and get answers with exact source citations | Research that took hours of manual review is completed in minutes, with every claim linked to a specific document |
| Healthcare | Clinicians ask questions against clinical guidelines, drug databases, and patient records to support diagnostic decisions | Reduces information retrieval time by 70–80% while grounding every recommendation in published medical evidence |
| Enterprise Knowledge Management | Employees search across internal wikis, Confluence pages, Slack history, and policy documents from a single interface | Eliminates knowledge silos — new hires and cross-functional teams access institutional knowledge instantly |
| Customer Support | Support agents get AI-suggested answers pulled from product documentation, past tickets, and troubleshooting guides | First-contact resolution rates improve 30–40% because agents get accurate, source-backed answers in real time |
| Compliance & Audit | Compliance teams query regulatory frameworks and internal policies to verify adherence and prepare audit responses | Audit preparation time drops from weeks to days, with every finding traceable to the governing regulation |

The core value is trust. By retrieving and citing real documents, RAG systems give stakeholders confidence that AI-generated answers are grounded in fact, not fabrication.

## Project Structure

```
rag-pipeline/
├── src/
│   ├── ingestion/
│   │   ├── loader.py            # Document loaders (PDF, HTML, Markdown, text)
│   │   └── chunker.py           # Chunking strategies (fixed, recursive, semantic)
│   ├── embeddings/
│   │   └── embedder.py          # Embedding model wrapper (sentence-transformers)
│   ├── retrieval/
│   │   ├── vector_store.py      # FAISS / ChromaDB abstraction
│   │   ├── bm25.py              # BM25 sparse retrieval
│   │   ├── hybrid.py            # Reciprocal rank fusion
│   │   └── reranker.py          # Cross-encoder reranking
│   ├── generation/
│   │   └── rag_chain.py         # RAG chain with LLM generation
│   └── evaluation/
│       └── rag_eval.py          # Faithfulness, relevance, context recall, NDCG
├── data/
│   └── sample_docs/             # Sample documents for demo
├── notebooks/
│   └── walkthrough.ipynb
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Ingest and index sample documents
python -m src.ingestion.loader --input data/sample_docs/

# Run a RAG query
python -m src.generation.rag_chain --query "What is attention?"

# Evaluate retrieval quality
python -m src.evaluation.rag_eval --dataset data/sample_docs/
```

## Implementation Details

### What makes this non-trivial

- **Chunking strategies**: Fixed-size splits at token boundaries with configurable overlap, recursive splitting by document structure (headers → paragraphs → sentences), and semantic splitting using embedding similarity thresholds between adjacent segments — each strategy produces different retrieval characteristics
- **Vector store abstraction**: Unified interface over FAISS (in-memory, IVF-based approximate search) and ChromaDB (persistent, metadata filtering) — swap backends via config without changing retrieval code
- **Hybrid fusion**: RRF with configurable $k$ parameter; no score normalization needed since fusion operates on rank positions only, making it robust to score distribution differences between retrievers
- **Two-stage retrieval**: Bi-encoder retrieves top-100 candidates in ~10ms, cross-encoder reranks top-20 in ~200ms — the reranker sees query-document pairs jointly, catching relevance signals that independent encoding misses
- **Evaluation suite**: Implements RAGAS-style metrics (faithfulness via NLI decomposition, relevance via embedding similarity, recall via token overlap) plus standard IR metrics (NDCG, MRR, Precision@$k$) for end-to-end pipeline monitoring
