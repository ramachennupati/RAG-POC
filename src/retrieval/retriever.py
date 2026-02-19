"""
Retriever Module

Provides different retrieval strategies for RAG:
- Dense retrieval: Vector similarity search
- Hybrid retrieval: Combines dense and sparse
- Re-ranking: Two-stage retrieval with re-ranking
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Callable
import numpy as np

from ..vectordb.base import VectorStore, SearchResult
from ..embeddings.embedding_models import EmbeddingModel


@dataclass
class RetrievalResult:
    """Result from retrieval."""
    documents: List[SearchResult]
    query: str
    retrieval_strategy: str
    metadata: Dict[str, Any] = None


class Retriever(ABC):
    """Abstract base class for retrievers."""

    @abstractmethod
    def retrieve(
        self,
        query: str,
        k: int = 10,
        filter: Optional[Dict[str, Any]] = None
    ) -> RetrievalResult:
        """Retrieve relevant documents for a query."""
        pass


class DenseRetriever(Retriever):
    """Dense retrieval using vector similarity."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_model: EmbeddingModel,
        similarity_threshold: Optional[float] = None,
        use_mmr: bool = False,
        mmr_lambda: float = 0.5
    ):
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.similarity_threshold = similarity_threshold
        self.use_mmr = use_mmr
        self.mmr_lambda = mmr_lambda

    def retrieve(
        self,
        query: str,
        k: int = 10,
        filter: Optional[Dict[str, Any]] = None
    ) -> RetrievalResult:
        """Retrieve documents using dense embeddings."""
        # Embed query
        query_embedding = self.embedding_model.embed_query(query)

        # Search
        if self.use_mmr:
            results = self.vector_store.mmr_search(
                query_embedding,
                k=k,
                lambda_mult=self.mmr_lambda,
                filter=filter
            )
        else:
            results = self.vector_store.similarity_search(
                query_embedding,
                k=k,
                threshold=self.similarity_threshold,
                filter=filter
            )

        return RetrievalResult(
            documents=results,
            query=query,
            retrieval_strategy="dense",
            metadata={
                "use_mmr": self.use_mmr,
                "threshold": self.similarity_threshold
            }
        )


class HybridRetriever(Retriever):
    """Hybrid retrieval combining dense and sparse search."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_model: EmbeddingModel,
        sparse_weight: float = 0.3,
        use_rrf: bool = True,
        rrf_k: int = 60
    ):
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.sparse_weight = sparse_weight
        self.use_rrf = use_rrf
        self.rrf_k = rrf_k

        # BM25-style sparse search
        self.vocabulary: Dict[str, int] = {}
        self.idf_scores: Dict[str, float] = {}

    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization."""
        import re
        return re.findall(r'\b\w+\b', text.lower())

    def _sparse_search(
        self,
        query: str,
        documents: List[SearchResult]
    ) -> List[SearchResult]:
        """Re-rank using BM25-style sparse matching."""
        query_tokens = set(self._tokenize(query))

        scored = []
        for doc in documents:
            doc_tokens = set(self._tokenize(doc.content))
            # Simple keyword overlap score
            overlap = len(query_tokens & doc_tokens)
            total = len(query_tokens)
            sparse_score = overlap / total if total > 0 else 0

            scored.append((doc, sparse_score))

        # Sort by sparse score
        scored.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in scored]

    def _reciprocal_rank_fusion(
        self,
        rankings: List[List[SearchResult]]
    ) -> List[SearchResult]:
        """Combine rankings using Reciprocal Rank Fusion."""
        scores: Dict[str, float] = {}
        doc_map: Dict[str, SearchResult] = {}

        for ranking in rankings:
            for rank, doc in enumerate(ranking):
                if doc.id not in scores:
                    scores[doc.id] = 0
                    doc_map[doc.id] = doc
                scores[doc.id] += 1 / (self.rrf_k + rank + 1)

        # Sort by RRF score
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

        results = []
        for doc_id in sorted_ids:
            doc = doc_map[doc_id]
            # Update score to RRF score
            results.append(SearchResult(
                id=doc.id,
                content=doc.content,
                score=scores[doc_id],
                metadata=doc.metadata
            ))

        return results

    def retrieve(
        self,
        query: str,
        k: int = 10,
        filter: Optional[Dict[str, Any]] = None
    ) -> RetrievalResult:
        """Hybrid retrieval combining dense and sparse."""
        # Dense search
        query_embedding = self.embedding_model.embed_query(query)
        dense_results = self.vector_store.search(
            query_embedding,
            k=k * 2,  # Fetch more for fusion
            filter=filter
        )

        # Sparse search (re-ranking of dense results)
        sparse_results = self._sparse_search(query, dense_results)

        if self.use_rrf:
            # Reciprocal Rank Fusion
            combined = self._reciprocal_rank_fusion([dense_results, sparse_results])
        else:
            # Weighted combination
            combined = []
            doc_scores: Dict[str, float] = {}
            doc_map: Dict[str, SearchResult] = {}

            for rank, doc in enumerate(dense_results):
                doc_map[doc.id] = doc
                doc_scores[doc.id] = (1 - self.sparse_weight) * (1 / (rank + 1))

            for rank, doc in enumerate(sparse_results):
                if doc.id in doc_scores:
                    doc_scores[doc.id] += self.sparse_weight * (1 / (rank + 1))
                else:
                    doc_map[doc.id] = doc
                    doc_scores[doc.id] = self.sparse_weight * (1 / (rank + 1))

            sorted_ids = sorted(doc_scores.keys(), key=lambda x: doc_scores[x], reverse=True)
            combined = [
                SearchResult(
                    id=doc_id,
                    content=doc_map[doc_id].content,
                    score=doc_scores[doc_id],
                    metadata=doc_map[doc_id].metadata
                )
                for doc_id in sorted_ids
            ]

        return RetrievalResult(
            documents=combined[:k],
            query=query,
            retrieval_strategy="hybrid",
            metadata={
                "sparse_weight": self.sparse_weight,
                "use_rrf": self.use_rrf
            }
        )


class ReRankRetriever(Retriever):
    """Two-stage retrieval with re-ranking."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_model: EmbeddingModel,
        reranker: Optional[Any] = None,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        initial_k: int = 50
    ):
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.initial_k = initial_k
        self.reranker_model = reranker_model

        # Initialize reranker
        if reranker:
            self.reranker = reranker
        else:
            self._init_reranker()

    def _init_reranker(self):
        """Initialize the cross-encoder reranker."""
        try:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(self.reranker_model)
        except ImportError:
            raise ImportError(
                "sentence-transformers required for reranking. "
                "Install with: pip install sentence-transformers"
            )

    def retrieve(
        self,
        query: str,
        k: int = 10,
        filter: Optional[Dict[str, Any]] = None
    ) -> RetrievalResult:
        """Two-stage retrieval with re-ranking."""
        # Stage 1: Initial retrieval
        query_embedding = self.embedding_model.embed_query(query)
        initial_results = self.vector_store.search(
            query_embedding,
            k=self.initial_k,
            filter=filter
        )

        if not initial_results:
            return RetrievalResult(
                documents=[],
                query=query,
                retrieval_strategy="rerank",
                metadata={"initial_k": self.initial_k}
            )

        # Stage 2: Re-rank with cross-encoder
        pairs = [(query, doc.content) for doc in initial_results]
        scores = self.reranker.predict(pairs)

        # Combine with new scores
        reranked = []
        for doc, score in zip(initial_results, scores):
            reranked.append(SearchResult(
                id=doc.id,
                content=doc.content,
                score=float(score),
                metadata=doc.metadata
            ))

        # Sort by reranker score
        reranked.sort(key=lambda x: x.score, reverse=True)

        return RetrievalResult(
            documents=reranked[:k],
            query=query,
            retrieval_strategy="rerank",
            metadata={
                "initial_k": self.initial_k,
                "reranker_model": self.reranker_model
            }
        )


class ContextualCompressionRetriever(Retriever):
    """Retriever that compresses context to relevant parts."""

    def __init__(
        self,
        base_retriever: Retriever,
        compressor: Optional[Callable] = None,
        llm_compress: bool = True
    ):
        self.base_retriever = base_retriever
        self.compressor = compressor
        self.llm_compress = llm_compress

    def _extract_relevant_sentences(
        self,
        query: str,
        content: str,
        max_sentences: int = 5
    ) -> str:
        """Extract most relevant sentences from content."""
        import re

        sentences = re.split(r'(?<=[.!?])\s+', content)
        if len(sentences) <= max_sentences:
            return content

        # Simple keyword-based relevance
        query_words = set(query.lower().split())
        scored = []

        for sent in sentences:
            sent_words = set(sent.lower().split())
            overlap = len(query_words & sent_words)
            scored.append((sent, overlap))

        scored.sort(key=lambda x: x[1], reverse=True)
        top_sentences = [s[0] for s in scored[:max_sentences]]

        # Maintain original order
        result = []
        for sent in sentences:
            if sent in top_sentences:
                result.append(sent)

        return " ".join(result)

    def retrieve(
        self,
        query: str,
        k: int = 10,
        filter: Optional[Dict[str, Any]] = None
    ) -> RetrievalResult:
        """Retrieve and compress context."""
        # Get base results
        base_results = self.base_retriever.retrieve(query, k=k, filter=filter)

        # Compress each document
        compressed_docs = []
        for doc in base_results.documents:
            if self.compressor:
                compressed_content = self.compressor(query, doc.content)
            else:
                compressed_content = self._extract_relevant_sentences(query, doc.content)

            compressed_docs.append(SearchResult(
                id=doc.id,
                content=compressed_content,
                score=doc.score,
                metadata={**doc.metadata, "compressed": True}
            ))

        return RetrievalResult(
            documents=compressed_docs,
            query=query,
            retrieval_strategy="compressed",
            metadata={
                "base_strategy": base_results.retrieval_strategy,
                "compression": "sentence_extraction"
            }
        )
