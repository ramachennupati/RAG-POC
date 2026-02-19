"""
Vector Database Base Classes

Defines the abstract interface for vector stores.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple


@dataclass
class SearchResult:
    """Result from a vector search."""
    id: str
    content: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None


class VectorStore(ABC):
    """Abstract base class for vector stores."""

    @abstractmethod
    def add_documents(
        self,
        documents: List[Dict[str, Any]],
        embeddings: List[List[float]],
        ids: Optional[List[str]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """
        Add documents to the vector store.

        Args:
            documents: List of documents with 'content' key
            embeddings: Corresponding embeddings
            ids: Optional document IDs
            metadatas: Optional metadata dicts

        Returns:
            List of document IDs
        """
        pass

    @abstractmethod
    def search(
        self,
        query_embedding: List[float],
        k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
        include_embeddings: bool = False
    ) -> List[SearchResult]:
        """
        Search for similar documents.

        Args:
            query_embedding: Query vector
            k: Number of results to return
            filter: Optional metadata filter
            include_embeddings: Whether to include embeddings in results

        Returns:
            List of search results
        """
        pass

    @abstractmethod
    def delete(self, ids: List[str]) -> bool:
        """Delete documents by IDs."""
        pass

    @abstractmethod
    def update(
        self,
        ids: List[str],
        embeddings: Optional[List[List[float]]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        documents: Optional[List[str]] = None
    ) -> bool:
        """Update documents in the store."""
        pass

    @abstractmethod
    def get(self, ids: List[str]) -> List[Dict[str, Any]]:
        """Get documents by IDs."""
        pass

    @abstractmethod
    def count(self) -> int:
        """Return the number of documents in the store."""
        pass

    def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 10,
        threshold: Optional[float] = None,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Search with optional similarity threshold.

        Args:
            query_embedding: Query vector
            k: Maximum number of results
            threshold: Minimum similarity score
            filter: Optional metadata filter

        Returns:
            Filtered search results
        """
        results = self.search(query_embedding, k=k, filter=filter)

        if threshold is not None:
            results = [r for r in results if r.score >= threshold]

        return results

    def mmr_search(
        self,
        query_embedding: List[float],
        k: int = 10,
        fetch_k: int = 50,
        lambda_mult: float = 0.5,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Maximal Marginal Relevance search for diversity.

        Args:
            query_embedding: Query vector
            k: Number of results to return
            fetch_k: Number of candidates to fetch
            lambda_mult: Balance between relevance and diversity (0-1)
            filter: Optional metadata filter

        Returns:
            Diverse search results
        """
        import numpy as np

        # Fetch candidates
        candidates = self.search(
            query_embedding,
            k=fetch_k,
            filter=filter,
            include_embeddings=True
        )

        if not candidates:
            return []

        # MMR selection
        selected = []
        selected_embeddings = []

        while len(selected) < k and candidates:
            best_score = -float('inf')
            best_idx = 0

            query_emb = np.array(query_embedding)

            for i, candidate in enumerate(candidates):
                if candidate.embedding is None:
                    continue

                cand_emb = np.array(candidate.embedding)

                # Relevance to query
                relevance = np.dot(query_emb, cand_emb) / (
                    np.linalg.norm(query_emb) * np.linalg.norm(cand_emb)
                )

                # Diversity from selected
                if selected_embeddings:
                    max_sim = max(
                        np.dot(cand_emb, sel_emb) / (
                            np.linalg.norm(cand_emb) * np.linalg.norm(sel_emb)
                        )
                        for sel_emb in selected_embeddings
                    )
                else:
                    max_sim = 0

                # MMR score
                mmr_score = lambda_mult * relevance - (1 - lambda_mult) * max_sim

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i

            selected.append(candidates[best_idx])
            if candidates[best_idx].embedding:
                selected_embeddings.append(np.array(candidates[best_idx].embedding))
            candidates.pop(best_idx)

        return selected
