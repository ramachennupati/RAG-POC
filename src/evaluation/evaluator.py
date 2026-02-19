"""
RAG Evaluator Module

Comprehensive evaluation of RAG pipelines.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Callable
import json
from datetime import datetime

from .metrics import (
    RetrievalMetrics,
    GenerationMetrics,
    RAGMetrics,
    evaluate_retrieval,
    evaluate_generation,
    faithfulness_score,
    answer_relevancy_score,
    context_relevancy_score,
    context_utilization_score,
)
from .dataset import EvaluationDataset, TestCase


@dataclass
class EvaluationResult:
    """Result from RAG evaluation."""
    test_case_id: str
    question: str
    generated_answer: str
    reference_answer: Optional[str]
    retrieved_docs: List[Dict[str, Any]]
    retrieval_metrics: Optional[RetrievalMetrics]
    generation_metrics: Optional[GenerationMetrics]
    faithfulness: float
    answer_relevancy: float
    context_relevancy: float
    context_utilization: float
    latency_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationReport:
    """Aggregate evaluation report."""
    total_cases: int
    avg_retrieval_metrics: Dict[str, float]
    avg_generation_metrics: Dict[str, float]
    avg_rag_metrics: Dict[str, float]
    avg_latency_ms: float
    individual_results: List[EvaluationResult]
    timestamp: str
    config: Dict[str, Any] = field(default_factory=dict)


class RAGEvaluator:
    """Evaluator for RAG pipelines."""

    def __init__(
        self,
        embedding_model: Optional[Any] = None,
        use_llm_judge: bool = False,
        llm_judge: Optional[Any] = None,
        custom_metrics: Optional[Dict[str, Callable]] = None
    ):
        self.embedding_model = embedding_model
        self.use_llm_judge = use_llm_judge
        self.llm_judge = llm_judge
        self.custom_metrics = custom_metrics or {}

    def evaluate_single(
        self,
        test_case: TestCase,
        generated_answer: str,
        retrieved_docs: List[Dict[str, Any]],
        context: str,
        latency_ms: float
    ) -> EvaluationResult:
        """Evaluate a single test case."""
        # Retrieval metrics (if ground truth available)
        retrieval_metrics = None
        if test_case.relevant_doc_ids:
            retrieved_ids = [doc.get("id", str(i)) for i, doc in enumerate(retrieved_docs)]
            retrieval_metrics = evaluate_retrieval(
                retrieved_ids,
                set(test_case.relevant_doc_ids),
                k=len(retrieved_docs)
            )

        # Generation metrics (if reference answer available)
        generation_metrics = None
        if test_case.reference_answer:
            generation_metrics = evaluate_generation(
                test_case.reference_answer,
                generated_answer,
                compute_bert_score=False
            )

        # RAG-specific metrics
        faithfulness = faithfulness_score(
            generated_answer,
            context,
            self.embedding_model
        )

        answer_relevancy = answer_relevancy_score(
            test_case.question,
            generated_answer,
            self.embedding_model
        )

        context_rel = context_relevancy_score(
            test_case.question,
            context,
            self.embedding_model
        )

        context_util = context_utilization_score(generated_answer, context)

        # LLM-as-judge evaluation
        llm_scores = {}
        if self.use_llm_judge and self.llm_judge:
            llm_scores = self._llm_judge_evaluate(
                test_case.question,
                generated_answer,
                context,
                test_case.reference_answer
            )

        # Custom metrics
        custom_scores = {}
        for metric_name, metric_fn in self.custom_metrics.items():
            try:
                custom_scores[metric_name] = metric_fn(
                    question=test_case.question,
                    answer=generated_answer,
                    context=context,
                    reference=test_case.reference_answer
                )
            except Exception as e:
                custom_scores[metric_name] = None

        return EvaluationResult(
            test_case_id=test_case.id,
            question=test_case.question,
            generated_answer=generated_answer,
            reference_answer=test_case.reference_answer,
            retrieved_docs=retrieved_docs,
            retrieval_metrics=retrieval_metrics,
            generation_metrics=generation_metrics,
            faithfulness=faithfulness,
            answer_relevancy=answer_relevancy,
            context_relevancy=context_rel,
            context_utilization=context_util,
            latency_ms=latency_ms,
            metadata={
                "llm_judge_scores": llm_scores,
                "custom_metrics": custom_scores
            }
        )

    def _llm_judge_evaluate(
        self,
        question: str,
        answer: str,
        context: str,
        reference: Optional[str] = None
    ) -> Dict[str, float]:
        """Use LLM as judge for evaluation."""
        prompt = f"""Evaluate the following RAG response on a scale of 1-5 for each criterion.

Question: {question}

Context provided:
{context[:2000]}

Generated Answer: {answer}

{"Reference Answer: " + reference if reference else ""}

Rate the following (1-5 scale):
1. Correctness: Is the answer factually correct based on the context?
2. Completeness: Does the answer fully address the question?
3. Conciseness: Is the answer appropriately concise without unnecessary information?
4. Coherence: Is the answer well-structured and easy to understand?

Respond in JSON format:
{{"correctness": X, "completeness": X, "conciseness": X, "coherence": X}}"""

        try:
            response = self.llm_judge.generate(prompt)
            import re
            json_match = re.search(r'\{[^}]+\}', response.content)
            if json_match:
                scores = json.loads(json_match.group())
                # Normalize to 0-1
                return {k: v / 5.0 for k, v in scores.items()}
        except Exception:
            pass

        return {}

    def evaluate_dataset(
        self,
        dataset: EvaluationDataset,
        rag_pipeline: Any,
        progress_callback: Optional[Callable] = None
    ) -> EvaluationReport:
        """Evaluate RAG pipeline on a dataset."""
        import time

        results = []
        total = len(dataset.test_cases)

        for i, test_case in enumerate(dataset.test_cases):
            # Run RAG pipeline
            start_time = time.time()
            rag_response = rag_pipeline.query(
                test_case.question,
                filter=test_case.metadata_filter
            )
            latency_ms = (time.time() - start_time) * 1000

            # Format context
            context = "\n\n".join([
                doc.content for doc in rag_response.retrieval_result.documents
            ])

            # Evaluate
            result = self.evaluate_single(
                test_case=test_case,
                generated_answer=rag_response.answer,
                retrieved_docs=[
                    {"id": doc.id, "content": doc.content, "score": doc.score}
                    for doc in rag_response.retrieval_result.documents
                ],
                context=context,
                latency_ms=latency_ms
            )
            results.append(result)

            if progress_callback:
                progress_callback(i + 1, total, result)

        # Aggregate metrics
        report = self._aggregate_results(results, dataset.metadata)
        return report

    def _aggregate_results(
        self,
        results: List[EvaluationResult],
        config: Dict[str, Any]
    ) -> EvaluationReport:
        """Aggregate individual results into a report."""
        if not results:
            return EvaluationReport(
                total_cases=0,
                avg_retrieval_metrics={},
                avg_generation_metrics={},
                avg_rag_metrics={},
                avg_latency_ms=0,
                individual_results=[],
                timestamp=datetime.now().isoformat(),
                config=config
            )

        # Average retrieval metrics
        retrieval_results = [r for r in results if r.retrieval_metrics]
        avg_retrieval = {}
        if retrieval_results:
            avg_retrieval = {
                "precision_at_k": sum(r.retrieval_metrics.precision_at_k for r in retrieval_results) / len(retrieval_results),
                "recall_at_k": sum(r.retrieval_metrics.recall_at_k for r in retrieval_results) / len(retrieval_results),
                "mrr": sum(r.retrieval_metrics.mrr for r in retrieval_results) / len(retrieval_results),
                "ndcg": sum(r.retrieval_metrics.ndcg for r in retrieval_results) / len(retrieval_results),
                "hit_rate": sum(r.retrieval_metrics.hit_rate for r in retrieval_results) / len(retrieval_results),
                "map_score": sum(r.retrieval_metrics.map_score for r in retrieval_results) / len(retrieval_results),
            }

        # Average generation metrics
        generation_results = [r for r in results if r.generation_metrics]
        avg_generation = {}
        if generation_results:
            avg_generation = {
                "bleu_score": sum(r.generation_metrics.bleu_score for r in generation_results) / len(generation_results),
                "rouge_1": sum(r.generation_metrics.rouge_1 for r in generation_results) / len(generation_results),
                "rouge_2": sum(r.generation_metrics.rouge_2 for r in generation_results) / len(generation_results),
                "rouge_l": sum(r.generation_metrics.rouge_l for r in generation_results) / len(generation_results),
            }

        # Average RAG metrics
        avg_rag = {
            "faithfulness": sum(r.faithfulness for r in results) / len(results),
            "answer_relevancy": sum(r.answer_relevancy for r in results) / len(results),
            "context_relevancy": sum(r.context_relevancy for r in results) / len(results),
            "context_utilization": sum(r.context_utilization for r in results) / len(results),
        }

        # Average latency
        avg_latency = sum(r.latency_ms for r in results) / len(results)

        return EvaluationReport(
            total_cases=len(results),
            avg_retrieval_metrics=avg_retrieval,
            avg_generation_metrics=avg_generation,
            avg_rag_metrics=avg_rag,
            avg_latency_ms=avg_latency,
            individual_results=results,
            timestamp=datetime.now().isoformat(),
            config=config
        )

    def to_json(self, report: EvaluationReport) -> str:
        """Convert report to JSON string."""
        def serialize(obj):
            if hasattr(obj, '__dict__'):
                return {k: serialize(v) for k, v in obj.__dict__.items()}
            elif isinstance(obj, list):
                return [serialize(item) for item in obj]
            elif isinstance(obj, dict):
                return {k: serialize(v) for k, v in obj.items()}
            else:
                return obj

        return json.dumps(serialize(report), indent=2)

    def save_report(self, report: EvaluationReport, filepath: str) -> None:
        """Save evaluation report to file."""
        with open(filepath, 'w') as f:
            f.write(self.to_json(report))
