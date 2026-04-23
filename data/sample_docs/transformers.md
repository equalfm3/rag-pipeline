# Transformer Architecture

The Transformer is a deep learning architecture introduced in the paper "Attention Is All You Need" by Vaswani et al. in 2017. It relies entirely on self-attention mechanisms, dispensing with recurrence and convolutions.

## Key Components

### Self-Attention

Self-attention allows each position in a sequence to attend to all other positions. It computes attention weights using queries, keys, and values derived from the input.

The attention function is computed as:
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V

### Multi-Head Attention

Instead of performing a single attention function, multi-head attention runs multiple attention operations in parallel. Each head can learn different aspects of the relationships between tokens.

### Position-wise Feed-Forward Networks

Each layer contains a fully connected feed-forward network applied to each position independently. It consists of two linear transformations with a ReLU activation in between.

### Positional Encoding

Since the transformer has no recurrence, positional encodings are added to give the model information about the position of tokens in the sequence. The original paper uses sinusoidal functions.

## Applications

Transformers have become the foundation for:
- Large Language Models (GPT, BERT, LLaMA)
- Machine Translation
- Text Summarization
- Question Answering
- Code Generation

## Scaling Laws

Research has shown that transformer performance scales predictably with model size, dataset size, and compute budget. This has led to the development of increasingly large models.
