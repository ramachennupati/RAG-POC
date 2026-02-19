"""
Embedding Strategies Module

Provides different strategies for generating embeddings:
- Single embedding: Standard single-vector embedding
- Hybrid embedding: Combines dense and sparse embeddings
- Contextual embedding: Adds context to chunks before embedding
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass
import numpy as np

from .embedding_models import EmbeddingModel


@dataclass
class EmbeddedChunk:
    """Chunk with its embedding."""
    content: str
    embedding: List[float]
    metadata: Dict[str, Any]
    sparse_embedding: Optional[Dict[str, float]] = None


class EmbeddingStrategy(ABC):
    """Abstract base class for embedding strategies."""

    @abstractmethod
    def embed_chunks(self, chunks: List[Dict]) -> List[EmbeddedChunk]:
        """Embed a list of chunks."""
        pass

    @abstractmethod
    def embed_query(self, query: str) -> Tuple[List[float], Optional[Dict[str, float]]]:
        """Embed a query, returns (dense_embedding, sparse_embedding)."""
        pass


class SingleEmbedding(EmbeddingStrategy):
    """Standard single-vector dense embedding strategy."""

    def __init__(self, embedding_model: EmbeddingModel):
        self.embedding_model = embedding_model

    def embed_chunks(self, chunks: List[Dict]) -> List[EmbeddedChunk]:
        """Embed chunks using the dense embedding model."""
        texts = [chunk["content"] for chunk in chunks]
        result = self.embedding_model.embed_texts(texts)

        embedded_chunks = []
        for chunk, embedding in zip(chunks, result.embeddings):
            embedded_chunks.append(EmbeddedChunk(
                content=chunk["content"],
                embedding=embedding,
                metadata=chunk.get("metadata", {})
            ))

        return embedded_chunks

    def embed_query(self, query: str) -> Tuple[List[float], Optional[Dict[str, float]]]:
        """Embed query using dense embedding."""
        embedding = self.embedding_model.embed_query(query)
        return embedding, None


class HybridEmbedding(EmbeddingStrategy):
    """
    Hybrid embedding strategy combining dense and sparse (BM25-style) embeddings.
    Useful for combining semantic search with keyword matching.
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        sparse_weight: float = 0.3,
        use_bm25: bool = True
    ):
        self.embedding_model = embedding_model
        self.sparse_weight = sparse_weight
        self.use_bm25 = use_bm25
        self.vocabulary: Dict[str, int] = {}
        self.idf_scores: Dict[str, float] = {}
        self.avg_doc_length = 0

    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization."""
        import re
        tokens = re.findall(r'\b\w+\b', text.lower())
        return tokens

    def _compute_tf(self, tokens: List[str]) -> Dict[str, float]:
        """Compute term frequency."""
        tf = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        return tf

    def _compute_bm25_sparse(
        self,
        text: str,
        k1: float = 1.5,
        b: float = 0.75
    ) -> Dict[str, float]:
        """Compute BM25-style sparse embedding."""
        tokens = self._tokenize(text)
        tf = self._compute_tf(tokens)
        doc_length = len(tokens)

        sparse = {}
        for term, freq in tf.items():
            if term in self.idf_scores:
                idf = self.idf_scores[term]
                numerator = freq * (k1 + 1)
                denominator = freq + k1 * (1 - b + b * doc_length / self.avg_doc_length)
                sparse[term] = idf * numerator / denominator

        return sparse

    def _compute_simple_sparse(self, text: str) -> Dict[str, float]:
        """Compute simple TF-based sparse embedding."""
        tokens = self._tokenize(text)
        tf = self._compute_tf(tokens)
        # Normalize
        max_tf = max(tf.values()) if tf else 1
        return {term: freq / max_tf for term, freq in tf.items()}

    def fit(self, texts: List[str]) -> None:
        """Fit the sparse model on a corpus to compute IDF scores."""
        import math

        # Build vocabulary and document frequencies
        doc_freqs: Dict[str, int] = {}
        total_tokens = 0

        for text in texts:
            tokens = set(self._tokenize(text))
            total_tokens += len(self._tokenize(text))
            for token in tokens:
                doc_freqs[token] = doc_freqs.get(token, 0) + 1
                if token not in self.vocabulary:
                    self.vocabulary[token] = len(self.vocabulary)

        # Compute IDF
        n_docs = len(texts)
        for term, df in doc_freqs.items():
            self.idf_scores[term] = math.log((n_docs - df + 0.5) / (df + 0.5) + 1)

        self.avg_doc_length = total_tokens / n_docs if n_docs > 0 else 0

    def embed_chunks(self, chunks: List[Dict]) -> List[EmbeddedChunk]:
        """Embed chunks with both dense and sparse embeddings."""
        texts = [chunk["content"] for chunk in chunks]

        # Fit sparse model if not already fitted
        if not self.vocabulary:
            self.fit(texts)

        # Get dense embeddings
        result = self.embedding_model.embed_texts(texts)

        embedded_chunks = []
        for chunk, embedding in zip(chunks, result.embeddings):
            if self.use_bm25:
                sparse = self._compute_bm25_sparse(chunk["content"])
            else:
                sparse = self._compute_simple_sparse(chunk["content"])

            embedded_chunks.append(EmbeddedChunk(
                content=chunk["content"],
                embedding=embedding,
                metadata=chunk.get("metadata", {}),
                sparse_embedding=sparse
            ))

        return embedded_chunks

    def embed_query(self, query: str) -> Tuple[List[float], Optional[Dict[str, float]]]:
        """Embed query with both dense and sparse embeddings."""
        dense = self.embedding_model.embed_query(query)

        if self.use_bm25 and self.vocabulary:
            sparse = self._compute_bm25_sparse(query)
        else:
            sparse = self._compute_simple_sparse(query)

        return dense, sparse

    def hybrid_score(
        self,
        query_dense: List[float],
        query_sparse: Dict[str, float],
        doc_dense: List[float],
        doc_sparse: Dict[str, float]
    ) -> float:
        """Compute hybrid score combining dense and sparse similarities."""
        # Dense cosine similarity
        dense_sim = np.dot(query_dense, doc_dense) / (
            np.linalg.norm(query_dense) * np.linalg.norm(doc_dense)
        )

        # Sparse dot product
        sparse_sim = sum(
            query_sparse.get(term, 0) * doc_sparse.get(term, 0)
            for term in set(query_sparse.keys()) | set(doc_sparse.keys())
        )

        # Combine scores
        return (1 - self.sparse_weight) * dense_sim + self.sparse_weight * sparse_sim


class ContextualEmbedding(EmbeddingStrategy):
    """
    Contextual embedding strategy that prepends context to chunks before embedding.
    Improves retrieval by adding document-level context to each chunk.
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        context_template: str = "Document: {title}\n\n{content}",
        include_metadata_fields: Optional[List[str]] = None
    ):
        self.embedding_model = embedding_model
        self.context_template = context_template
        self.include_metadata_fields = include_metadata_fields or ["title", "source"]

    def _add_context(self, chunk: Dict) -> str:
        """Add context to chunk content."""
        metadata = chunk.get("metadata", {})

        # Build context dict
        context = {"content": chunk["content"]}
        for field in self.include_metadata_fields:
            if field in metadata:
                context[field] = metadata[field]

        try:
            return self.context_template.format(**context)
        except KeyError:
            # Fall back to just content if template fails
            return chunk["content"]

    def embed_chunks(self, chunks: List[Dict]) -> List[EmbeddedChunk]:
        """Embed chunks with added context."""
        contextualized = [self._add_context(chunk) for chunk in chunks]
        result = self.embedding_model.embed_texts(contextualized)

        embedded_chunks = []
        for chunk, embedding in zip(chunks, result.embeddings):
            embedded_chunks.append(EmbeddedChunk(
                content=chunk["content"],
                embedding=embedding,
                metadata={
                    **chunk.get("metadata", {}),
                    "contextualized": True
                }
            ))

        return embedded_chunks

    def embed_query(self, query: str) -> Tuple[List[float], Optional[Dict[str, float]]]:
        """Embed query (no context added for queries)."""
        embedding = self.embedding_model.embed_query(query)
        return embedding, None


class LateInteractionEmbedding(EmbeddingStrategy):
    """
    Late interaction embedding strategy (ColBERT-style).
    Stores token-level embeddings for more fine-grained matching.
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        max_tokens: int = 512
    ):
        self.embedding_model = embedding_model
        self.max_tokens = max_tokens

    def _tokenize_and_embed(self, text: str) -> List[List[float]]:
        """Get token-level embeddings."""
        # This is a simplified version - full ColBERT uses special token-level models
        # Here we use sentence embeddings for chunks of text
        words = text.split()
        chunk_size = max(1, len(words) // 10)  # Create ~10 chunks

        chunks = []
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i:i + chunk_size])
            chunks.append(chunk)

        if not chunks:
            chunks = [text]

        result = self.embedding_model.embed_texts(chunks)
        return result.embeddings

    def embed_chunks(self, chunks: List[Dict]) -> List[EmbeddedChunk]:
        """Embed chunks with multi-vector representation."""
        embedded_chunks = []

        for chunk in chunks:
            token_embeddings = self._tokenize_and_embed(chunk["content"])
            # Use mean of token embeddings as primary embedding
            mean_embedding = np.mean(token_embeddings, axis=0).tolist()

            embedded_chunks.append(EmbeddedChunk(
                content=chunk["content"],
                embedding=mean_embedding,
                metadata={
                    **chunk.get("metadata", {}),
                    "token_embeddings": token_embeddings,
                    "late_interaction": True
                }
            ))

        return embedded_chunks

    def embed_query(self, query: str) -> Tuple[List[float], Optional[Dict[str, float]]]:
        """Embed query with token-level embeddings stored in metadata."""
        token_embeddings = self._tokenize_and_embed(query)
        mean_embedding = np.mean(token_embeddings, axis=0).tolist()
        return mean_embedding, {"token_embeddings": token_embeddings}

    def max_sim_score(
        self,
        query_tokens: List[List[float]],
        doc_tokens: List[List[float]]
    ) -> float:
        """Compute MaxSim score for late interaction."""
        total_score = 0
        for q_emb in query_tokens:
            max_sim = max(
                np.dot(q_emb, d_emb) / (np.linalg.norm(q_emb) * np.linalg.norm(d_emb))
                for d_emb in doc_tokens
            )
            total_score += max_sim
        return total_score / len(query_tokens)
