"""
FAISS Vector Store Implementation
"""

import os
import json
import pickle
from typing import List, Optional, Dict, Any
import uuid

import numpy as np

from .base import VectorStore, SearchResult


class FAISSVectorStore(VectorStore):
    """FAISS vector store implementation."""

    def __init__(
        self,
        dimension: int,
        index_type: str = "flat",
        metric: str = "cosine",
        persist_directory: Optional[str] = None,
        nlist: int = 100  # For IVF indices
    ):
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu required. Install with: pip install faiss-cpu")

        self.dimension = dimension
        self.index_type = index_type
        self.metric = metric
        self.persist_directory = persist_directory
        self.nlist = nlist

        # Storage for documents and metadata
        self.documents: Dict[str, str] = {}
        self.metadatas: Dict[str, Dict[str, Any]] = {}
        self.id_to_idx: Dict[str, int] = {}
        self.idx_to_id: Dict[int, str] = {}

        # Create index
        self.index = self._create_index()

        # Load if persistence directory exists
        if persist_directory and os.path.exists(persist_directory):
            self.load()

    def _create_index(self):
        """Create FAISS index based on configuration."""
        import faiss

        # Normalize for cosine similarity
        if self.metric == "cosine":
            if self.index_type == "flat":
                index = faiss.IndexFlatIP(self.dimension)
            elif self.index_type == "ivf":
                quantizer = faiss.IndexFlatIP(self.dimension)
                index = faiss.IndexIVFFlat(quantizer, self.dimension, self.nlist)
            elif self.index_type == "hnsw":
                index = faiss.IndexHNSWFlat(self.dimension, 32)
            else:
                index = faiss.IndexFlatIP(self.dimension)
        else:  # L2 distance
            if self.index_type == "flat":
                index = faiss.IndexFlatL2(self.dimension)
            elif self.index_type == "ivf":
                quantizer = faiss.IndexFlatL2(self.dimension)
                index = faiss.IndexIVFFlat(quantizer, self.dimension, self.nlist)
            elif self.index_type == "hnsw":
                index = faiss.IndexHNSWFlat(self.dimension, 32)
            else:
                index = faiss.IndexFlatL2(self.dimension)

        return index

    def _normalize(self, embeddings: np.ndarray) -> np.ndarray:
        """Normalize embeddings for cosine similarity."""
        if self.metric == "cosine":
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            return embeddings / np.maximum(norms, 1e-10)
        return embeddings

    def add_documents(
        self,
        documents: List[Dict[str, Any]],
        embeddings: List[List[float]],
        ids: Optional[List[str]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """Add documents to FAISS."""
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in documents]

        if metadatas is None:
            metadatas = [doc.get("metadata", {}) for doc in documents]

        # Convert embeddings
        emb_array = np.array(embeddings, dtype=np.float32)
        emb_array = self._normalize(emb_array)

        # Train IVF index if needed
        if hasattr(self.index, 'is_trained') and not self.index.is_trained:
            self.index.train(emb_array)

        # Add to index
        start_idx = self.index.ntotal
        self.index.add(emb_array)

        # Store documents and metadata
        for i, (doc_id, doc, meta) in enumerate(zip(ids, documents, metadatas)):
            idx = start_idx + i
            content = doc["content"] if isinstance(doc, dict) else doc

            self.documents[doc_id] = content
            self.metadatas[doc_id] = meta
            self.id_to_idx[doc_id] = idx
            self.idx_to_id[idx] = doc_id

        # Auto-save if persist directory specified
        if self.persist_directory:
            self.save()

        return ids

    def search(
        self,
        query_embedding: List[float],
        k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
        include_embeddings: bool = False
    ) -> List[SearchResult]:
        """Search FAISS index."""
        if self.index.ntotal == 0:
            return []

        # Prepare query
        query = np.array([query_embedding], dtype=np.float32)
        query = self._normalize(query)

        # Search
        search_k = min(k * 10 if filter else k, self.index.ntotal)
        distances, indices = self.index.search(query, search_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue

            doc_id = self.idx_to_id.get(idx)
            if doc_id is None:
                continue

            metadata = self.metadatas.get(doc_id, {})

            # Apply filter
            if filter:
                match = all(
                    metadata.get(key) == value
                    for key, value in filter.items()
                )
                if not match:
                    continue

            # Convert distance to score
            if self.metric == "cosine":
                score = float(dist)  # Inner product for normalized vectors
            else:
                score = 1 / (1 + float(dist))  # Convert L2 distance

            results.append(SearchResult(
                id=doc_id,
                content=self.documents.get(doc_id, ""),
                score=score,
                metadata=metadata
            ))

            if len(results) >= k:
                break

        return results

    def delete(self, ids: List[str]) -> bool:
        """Delete documents (FAISS doesn't support direct deletion)."""
        # Mark as deleted but can't remove from index
        for doc_id in ids:
            if doc_id in self.documents:
                del self.documents[doc_id]
            if doc_id in self.metadatas:
                del self.metadatas[doc_id]

        # Note: FAISS doesn't support deletion, need to rebuild index
        return True

    def update(
        self,
        ids: List[str],
        embeddings: Optional[List[List[float]]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        documents: Optional[List[str]] = None
    ) -> bool:
        """Update documents (requires rebuild for embeddings)."""
        for i, doc_id in enumerate(ids):
            if metadatas and doc_id in self.metadatas:
                self.metadatas[doc_id].update(metadatas[i])
            if documents and doc_id in self.documents:
                self.documents[doc_id] = documents[i]
        return True

    def get(self, ids: List[str]) -> List[Dict[str, Any]]:
        """Get documents by IDs."""
        return [
            {
                "id": doc_id,
                "content": self.documents.get(doc_id, ""),
                "metadata": self.metadatas.get(doc_id, {})
            }
            for doc_id in ids
            if doc_id in self.documents
        ]

    def count(self) -> int:
        """Return document count."""
        return len(self.documents)

    def save(self) -> None:
        """Save index and metadata to disk."""
        import faiss

        if not self.persist_directory:
            return

        os.makedirs(self.persist_directory, exist_ok=True)

        # Save FAISS index
        faiss.write_index(
            self.index,
            os.path.join(self.persist_directory, "index.faiss")
        )

        # Save metadata
        metadata = {
            "documents": self.documents,
            "metadatas": self.metadatas,
            "id_to_idx": self.id_to_idx,
            "idx_to_id": {str(k): v for k, v in self.idx_to_id.items()},
            "dimension": self.dimension,
            "index_type": self.index_type,
            "metric": self.metric
        }
        with open(os.path.join(self.persist_directory, "metadata.json"), "w") as f:
            json.dump(metadata, f)

    def load(self) -> None:
        """Load index and metadata from disk."""
        import faiss

        if not self.persist_directory:
            return

        index_path = os.path.join(self.persist_directory, "index.faiss")
        meta_path = os.path.join(self.persist_directory, "metadata.json")

        if os.path.exists(index_path):
            self.index = faiss.read_index(index_path)

        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                metadata = json.load(f)

            self.documents = metadata["documents"]
            self.metadatas = metadata["metadatas"]
            self.id_to_idx = metadata["id_to_idx"]
            self.idx_to_id = {int(k): v for k, v in metadata["idx_to_id"].items()}
