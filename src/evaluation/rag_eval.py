"""RAG evaluation metrics: faithfulness, relevance, and context recall."""

import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class RAGEvalResult:
    """Evaluation results for a single RAG query."""
    question: str
    answer: str
    context_relevance: float = 0.0
    answer_relevance: float = 0.0
    faithfulness: float = 0.0
    context_recall: Optional[float] = None  # Requires ground truth


class RAGEvaluator:
    """Evaluate RAG pipeline quality.

    Metrics:
    - Context Relevance: How relevant are the retrieved chunks to the question?
    - Answer Relevance: How relevant is the answer to the question?
    - Faithfulness: Is the answer grounded in the retrieved context?
    - Context Recall: Does the context contain the ground truth info?

    Uses simple heuristic scoring. For production, replace with
    LLM-as-judge or dedicated evaluation models.
    """

    def __init__(self, use_llm_judge: bool = False, llm_client=None):
        self.use_llm_judge = use_llm_judge
        self.llm_client = llm_client

    def _word_overlap(self, text_a: str, text_b: str) -> float:
        """Compute word-level Jaccard overlap between two texts."""
        words_a = set(text_a.lower().split())
        words_b = set(text_b.lower().split())
        if not words_a or not words_b:
            return 0.0
        intersection = words_a & words_b
        union = words_a | words_b
        return len(intersection) / len(union)

    def _sentence_overlap(self, answer: str, context: str) -> float:
        """Check what fraction of answer sentences are supported by context."""
        answer_sentences = re.split(r'[.!?]+', answer)
        answer_sentences = [s.strip() for s in answer_sentences if len(s.strip()) > 10]

        if not answer_sentences:
            return 1.0

        supported = 0
        for sentence in answer_sentences:
            # Check if key words from the sentence appear in context
            overlap = self._word_overlap(sentence, context)
            if overlap > 0.15:  # Threshold for "supported"
                supported += 1

        return supported / len(answer_sentences)

    def evaluate_single(
        self,
        question: str,
        answer: str,
        context: str,
        ground_truth: Optional[str] = None,
    ) -> RAGEvalResult:
        """Evaluate a single RAG response.

        Args:
            question: The user's question.
            answer: The generated answer.
            context: The retrieved context used for generation.
            ground_truth: Optional ground truth answer for recall.

        Returns:
            RAGEvalResult with all computed metrics.
        """
        result = RAGEvalResult(question=question, answer=answer)

        # Context Relevance: overlap between question and context
        result.context_relevance = min(1.0, self._word_overlap(question, context) * 5)

        # Answer Relevance: overlap between question and answer
        result.answer_relevance = min(1.0, self._word_overlap(question, answer) * 5)

        # Faithfulness: is the answer grounded in context?
        result.faithfulness = self._sentence_overlap(answer, context)

        # Context Recall: does context contain ground truth info?
        if ground_truth:
            result.context_recall = self._word_overlap(ground_truth, context)

        return result

    def evaluate_batch(
        self,
        questions: List[str],
        answers: List[str],
        contexts: List[str],
        ground_truths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Evaluate a batch of RAG responses.

        Args:
            questions: List of questions.
            answers: List of generated answers.
            contexts: List of retrieved contexts.
            ground_truths: Optional list of ground truth answers.

        Returns:
            Dict with per-metric averages and individual results.
        """
        results = []
        for i in range(len(questions)):
            gt = ground_truths[i] if ground_truths else None
            result = self.evaluate_single(
                questions[i], answers[i], contexts[i], gt
            )
            results.append(result)

        # Aggregate
        avg_context_rel = sum(r.context_relevance for r in results) / len(results)
        avg_answer_rel = sum(r.answer_relevance for r in results) / len(results)
        avg_faithfulness = sum(r.faithfulness for r in results) / len(results)

        summary = {
            "num_samples": len(results),
            "avg_context_relevance": round(avg_context_rel, 4),
            "avg_answer_relevance": round(avg_answer_rel, 4),
            "avg_faithfulness": round(avg_faithfulness, 4),
        }

        if ground_truths:
            recalls = [r.context_recall for r in results if r.context_recall is not None]
            if recalls:
                summary["avg_context_recall"] = round(sum(recalls) / len(recalls), 4)

        return {"summary": summary, "results": results}
