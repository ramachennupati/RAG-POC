"""
Pinecone Vector Store Implementation
"""

import os
from typing import List, Optional, Dict, Any
import uuid

from .base import VectorStore, SearchResult


class PineconeVectorStore(VectorStore):
    """Pinecone vector store implementation."""

    def __init__(
        self,
        index_name: str,
        api_key: Optional[str] = None,
        environment: Optional[str] = None,
        namespace: str = "",
        dimension: int = 1536,
        metric: str = "cosine",
        create_if_not_exists: bool = True
    ):
        try:
            from pinecone import Pinecone, ServerlessSpec
        except ImportError:
            raise ImportError("pinecone-client required. Install with: pip install pinecone-client")

        self.api_key = api_key or os.getenv("PINECONE_API_KEY")
        self.environment = environment or os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
        self.index_name = index_name
        self.namespace = namespace
        self.dimension = dimension
        self.metric = metric

        if not self.api_key:
            raise ValueError("Pinecone API key is required")

        # Initialize Pinecone
        self.pc = Pinecone(api_key=self.api_key)

        # Check if index exists
        existing_indexes = [idx.name for idx in self.pc.list_indexes()]

        if index_name not in existing_indexes:
            if create_if_not_exists:
                self.pc.create_index(
                    name=index_name,
                    dimension=dimension,
                    metric=metric,
                    spec=ServerlessSpec(
                        cloud="aws",
                        region=self.environment
                    )
                )
            else:
                raise ValueError(f"Index {index_name} does not exist")

        self.index = self.pc.Index(index_name)

    def add_documents(
        self,
        documents: List[Dict[str, Any]],
        embeddings: List[List[float]],
        ids: Optional[List[str]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """Add documents to Pinecone."""
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in documents]

        if metadatas is None:
            metadatas = [doc.get("metadata", {}) for doc in documents]

        # Prepare vectors
        vectors = []
        for i, (doc_id, emb, doc, meta) in enumerate(zip(ids, embeddings, documents, metadatas)):
            content = doc["content"] if isinstance(doc, dict) else doc

            # Pinecone metadata must be flat
            flat_meta = {"content": content}
            for k, v in meta.items():
                if isinstance(v, (str, int, float, bool, list)):
                    flat_meta[k] = v

            vectors.append({
                "id": doc_id,
                "values": emb,
                "metadata": flat_meta
            })

        # Upsert in batches
        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            self.index.upsert(vectors=batch, namespace=self.namespace)

        return ids

    def search(
        self,
        query_embedding: List[float],
        k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
        include_embeddings: bool = False
    ) -> List[SearchResult]:
        """Search Pinecone index."""
        results = self.index.query(
            vector=query_embedding,
            top_k=k,
            filter=filter,
            include_metadata=True,
            include_values=include_embeddings,
            namespace=self.namespace
        )

        search_results = []
        for match in results.matches:
            metadata = match.metadata or {}
            content = metadata.pop("content", "")

            search_results.append(SearchResult(
                id=match.id,
                content=content,
                score=match.score,
                metadata=metadata,
                embedding=match.values if include_embeddings else None
            ))

        return search_results

    def delete(self, ids: List[str]) -> bool:
        """Delete documents from Pinecone."""
        try:
            self.index.delete(ids=ids, namespace=self.namespace)
            return True
        except Exception:
            return False

    def update(
        self,
        ids: List[str],
        embeddings: Optional[List[List[float]]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        documents: Optional[List[str]] = None
    ) -> bool:
        """Update documents in Pinecone."""
        try:
            for i, doc_id in enumerate(ids):
                update_data = {}

                if embeddings:
                    update_data["values"] = embeddings[i]

                if metadatas or documents:
                    set_metadata = {}
                    if metadatas:
                        set_metadata.update(metadatas[i])
                    if documents:
                        set_metadata["content"] = documents[i]
                    update_data["set_metadata"] = set_metadata

                if update_data:
                    self.index.update(
                        id=doc_id,
                        namespace=self.namespace,
                        **update_data
                    )

            return True
        except Exception:
            return False

    def get(self, ids: List[str]) -> List[Dict[str, Any]]:
        """Get documents by IDs."""
        results = self.index.fetch(ids=ids, namespace=self.namespace)

        documents = []
        for doc_id, vector in results.vectors.items():
            metadata = vector.metadata or {}
            content = metadata.pop("content", "")

            documents.append({
                "id": doc_id,
                "content": content,
                "metadata": metadata,
                "embedding": vector.values
            })

        return documents

    def count(self) -> int:
        """Return approximate document count."""
        stats = self.index.describe_index_stats()
        ns_stats = stats.namespaces.get(self.namespace, {})
        return ns_stats.get("vector_count", 0)

    def delete_all(self) -> bool:
        """Delete all vectors in namespace."""
        try:
            self.index.delete(delete_all=True, namespace=self.namespace)
            return True
        except Exception:
            return False
