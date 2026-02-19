"""
RAG Evaluation Metrics

Implements various metrics for evaluating RAG systems:
- Retrieval metrics: Precision, Recall, MRR, NDCG
- Generation metrics: BLEU, ROUGE, BERTScore
- RAG-specific metrics: Faithfulness, Answer Relevancy, Context Relevancy
"""

from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Set
import numpy as np
from collections import Counter
import re


@dataclass
class RetrievalMetrics:
    """Retrieval evaluation metrics."""
    precision_at_k: float
    recall_at_k: float
    mrr: float  # Mean Reciprocal Rank
    ndcg: float  # Normalized Discounted Cumulative Gain
    hit_rate: float
    map_score: float  # Mean Average Precision


@dataclass
class GenerationMetrics:
    """Generation evaluation metrics."""
    bleu_score: float
    rouge_1: float
    rouge_2: float
    rouge_l: float
    bert_score: Optional[float] = None
    semantic_similarity: Optional[float] = None


@dataclass
class RAGMetrics:
    """Combined RAG evaluation metrics."""
    retrieval: RetrievalMetrics
    generation: GenerationMetrics
    faithfulness: float  # How faithful is answer to context
    answer_relevancy: float  # How relevant is answer to question
    context_relevancy: float  # How relevant is context to question
    context_utilization: float  # How much context is used


def _tokenize(text: str) -> List[str]:
    """Simple word tokenization."""
    return re.findall(r'\b\w+\b', text.lower())


def _get_ngrams(tokens: List[str], n: int) -> List[tuple]:
    """Get n-grams from tokens."""
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def precision_at_k(
    retrieved_ids: List[str],
    relevant_ids: Set[str],
    k: int
) -> float:
    """Calculate Precision@K."""
    if k == 0:
        return 0.0
    retrieved_at_k = retrieved_ids[:k]
    relevant_retrieved = sum(1 for doc_id in retrieved_at_k if doc_id in relevant_ids)
    return relevant_retrieved / k


def recall_at_k(
    retrieved_ids: List[str],
    relevant_ids: Set[str],
    k: int
) -> float:
    """Calculate Recall@K."""
    if not relevant_ids:
        return 0.0
    retrieved_at_k = retrieved_ids[:k]
    relevant_retrieved = sum(1 for doc_id in retrieved_at_k if doc_id in relevant_ids)
    return relevant_retrieved / len(relevant_ids)


def mean_reciprocal_rank(
    retrieved_ids: List[str],
    relevant_ids: Set[str]
) -> float:
    """Calculate Mean Reciprocal Rank."""
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(
    retrieved_ids: List[str],
    relevant_ids: Set[str],
    relevance_scores: Optional[Dict[str, float]] = None,
    k: int = 10
) -> float:
    """Calculate Normalized Discounted Cumulative Gain."""
    if not relevant_ids:
        return 0.0

    # Get relevance scores (binary if not provided)
    def get_relevance(doc_id: str) -> float:
        if relevance_scores:
            return relevance_scores.get(doc_id, 0.0)
        return 1.0 if doc_id in relevant_ids else 0.0

    # DCG
    dcg = 0.0
    for i, doc_id in enumerate(retrieved_ids[:k]):
        rel = get_relevance(doc_id)
        dcg += rel / np.log2(i + 2)

    # IDCG (ideal DCG)
    if relevance_scores:
        ideal_rels = sorted(relevance_scores.values(), reverse=True)[:k]
    else:
        ideal_rels = [1.0] * min(k, len(relevant_ids))

    idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_rels))

    return dcg / idcg if idcg > 0 else 0.0


def hit_rate(
    retrieved_ids: List[str],
    relevant_ids: Set[str],
    k: int
) -> float:
    """Calculate Hit Rate (whether any relevant doc is in top-k)."""
    retrieved_at_k = set(retrieved_ids[:k])
    return 1.0 if retrieved_at_k & relevant_ids else 0.0


def mean_average_precision(
    retrieved_ids: List[str],
    relevant_ids: Set[str]
) -> float:
    """Calculate Mean Average Precision."""
    if not relevant_ids:
        return 0.0

    precisions = []
    relevant_found = 0

    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_ids:
            relevant_found += 1
            precisions.append(relevant_found / (i + 1))

    return sum(precisions) / len(relevant_ids) if precisions else 0.0


def evaluate_retrieval(
    retrieved_ids: List[str],
    relevant_ids: Set[str],
    k: int = 10,
    relevance_scores: Optional[Dict[str, float]] = None
) -> RetrievalMetrics:
    """Evaluate retrieval performance."""
    return RetrievalMetrics(
        precision_at_k=precision_at_k(retrieved_ids, relevant_ids, k),
        recall_at_k=recall_at_k(retrieved_ids, relevant_ids, k),
        mrr=mean_reciprocal_rank(retrieved_ids, relevant_ids),
        ndcg=ndcg_at_k(retrieved_ids, relevant_ids, relevance_scores, k),
        hit_rate=hit_rate(retrieved_ids, relevant_ids, k),
        map_score=mean_average_precision(retrieved_ids, relevant_ids)
    )


def bleu_score(
    reference: str,
    hypothesis: str,
    max_n: int = 4
) -> float:
    """Calculate BLEU score."""
    ref_tokens = _tokenize(reference)
    hyp_tokens = _tokenize(hypothesis)

    if not hyp_tokens:
        return 0.0

    # Calculate n-gram precisions
    precisions = []
    for n in range(1, max_n + 1):
        ref_ngrams = Counter(_get_ngrams(ref_tokens, n))
        hyp_ngrams = Counter(_get_ngrams(hyp_tokens, n))

        if not hyp_ngrams:
            precisions.append(0.0)
            continue

        matches = sum(min(hyp_ngrams[ng], ref_ngrams[ng]) for ng in hyp_ngrams)
        total = sum(hyp_ngrams.values())
        precisions.append(matches / total if total > 0 else 0.0)

    # Geometric mean
    if 0 in precisions:
        return 0.0

    geo_mean = np.exp(np.mean(np.log(precisions)))

    # Brevity penalty
    bp = min(1.0, np.exp(1 - len(ref_tokens) / len(hyp_tokens))) if hyp_tokens else 0.0

    return float(bp * geo_mean)


def rouge_n(reference: str, hypothesis: str, n: int = 1) -> float:
    """Calculate ROUGE-N score."""
    ref_tokens = _tokenize(reference)
    hyp_tokens = _tokenize(hypothesis)

    ref_ngrams = Counter(_get_ngrams(ref_tokens, n))
    hyp_ngrams = Counter(_get_ngrams(hyp_tokens, n))

    if not ref_ngrams:
        return 0.0

    matches = sum(min(hyp_ngrams[ng], ref_ngrams[ng]) for ng in ref_ngrams)
    total = sum(ref_ngrams.values())

    return matches / total if total > 0 else 0.0


def rouge_l(reference: str, hypothesis: str) -> float:
    """Calculate ROUGE-L score using LCS."""
    ref_tokens = _tokenize(reference)
    hyp_tokens = _tokenize(hypothesis)

    if not ref_tokens or not hyp_tokens:
        return 0.0

    # LCS length
    m, n = len(ref_tokens), len(hyp_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_tokens[i - 1] == hyp_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs_length = dp[m][n]

    precision = lcs_length / n if n > 0 else 0.0
    recall = lcs_length / m if m > 0 else 0.0

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def evaluate_generation(
    reference: str,
    hypothesis: str,
    compute_bert_score: bool = False
) -> GenerationMetrics:
    """Evaluate generation quality."""
    metrics = GenerationMetrics(
        bleu_score=bleu_score(reference, hypothesis),
        rouge_1=rouge_n(reference, hypothesis, 1),
        rouge_2=rouge_n(reference, hypothesis, 2),
        rouge_l=rouge_l(reference, hypothesis)
    )

    if compute_bert_score:
        try:
            from bert_score import score
            P, R, F1 = score([hypothesis], [reference], lang="en", verbose=False)
            metrics.bert_score = float(F1[0])
        except ImportError:
            pass

    return metrics


def faithfulness_score(
    answer: str,
    context: str,
    embedding_model: Optional[Any] = None
) -> float:
    """
    Measure how faithful the answer is to the provided context.
    Higher score means answer is more grounded in context.
    """
    answer_tokens = set(_tokenize(answer))
    context_tokens = set(_tokenize(context))

    if not answer_tokens:
        return 0.0

    # Simple overlap measure
    overlap = len(answer_tokens & context_tokens)
    coverage = overlap / len(answer_tokens)

    # If embedding model provided, also compute semantic similarity
    if embedding_model:
        answer_emb = embedding_model.embed_query(answer)
        context_emb = embedding_model.embed_query(context)
        semantic_sim = np.dot(answer_emb, context_emb) / (
            np.linalg.norm(answer_emb) * np.linalg.norm(context_emb)
        )
        return 0.5 * coverage + 0.5 * semantic_sim

    return coverage


def answer_relevancy_score(
    question: str,
    answer: str,
    embedding_model: Optional[Any] = None
) -> float:
    """
    Measure how relevant the answer is to the question.
    """
    question_tokens = set(_tokenize(question))
    answer_tokens = set(_tokenize(answer))

    # Keyword overlap
    if not question_tokens:
        return 0.0

    overlap = len(question_tokens & answer_tokens)
    keyword_relevance = overlap / len(question_tokens)

    # Semantic similarity if model provided
    if embedding_model:
        q_emb = embedding_model.embed_query(question)
        a_emb = embedding_model.embed_query(answer)
        semantic_sim = np.dot(q_emb, a_emb) / (
            np.linalg.norm(q_emb) * np.linalg.norm(a_emb)
        )
        return 0.3 * keyword_relevance + 0.7 * semantic_sim

    return keyword_relevance


def context_relevancy_score(
    question: str,
    context: str,
    embedding_model: Optional[Any] = None
) -> float:
    """
    Measure how relevant the retrieved context is to the question.
    """
    return answer_relevancy_score(question, context, embedding_model)


def context_utilization_score(
    answer: str,
    context: str
) -> float:
    """
    Measure how much of the context is utilized in the answer.
    """
    # Split context into sentences
    context_sentences = re.split(r'[.!?]+', context)
    context_sentences = [s.strip() for s in context_sentences if s.strip()]

    if not context_sentences:
        return 0.0

    answer_lower = answer.lower()
    utilized = 0

    for sentence in context_sentences:
        # Check if key phrases from sentence appear in answer
        sentence_tokens = set(_tokenize(sentence))
        answer_tokens = set(_tokenize(answer_lower))

        overlap = len(sentence_tokens & answer_tokens)
        if overlap >= min(3, len(sentence_tokens) * 0.5):
            utilized += 1

    return utilized / len(context_sentences)
