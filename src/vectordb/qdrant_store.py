"""
Qdrant Vector Store Implementation
"""

import os
from typing import List, Optional, Dict, Any
import uuid

from .base import VectorStore, SearchResult


class QdrantVectorStore(VectorStore):
    """Qdrant vector store implementation."""

    def __init__(
        self,
        collection_name: str,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        dimension: int = 1536,
        distance: str = "cosine",
        in_memory: bool = False,
        path: Optional[str] = None
    ):
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
        except ImportError:
            raise ImportError("qdrant-client required. Install with: pip install qdrant-client")

        self.collection_name = collection_name
        self.dimension = dimension

        # Distance mapping
        distance_map = {
            "cosine": Distance.COSINE,
            "euclidean": Distance.EUCLID,
            "dot": Distance.DOT
        }
        self.distance = distance_map.get(distance.lower(), Distance.COSINE)

        # Initialize client
        if in_memory:
            self.client = QdrantClient(":memory:")
        elif path:
            self.client = QdrantClient(path=path)
        else:
            url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
            api_key = api_key or os.getenv("QDRANT_API_KEY")
            self.client = QdrantClient(url=url, api_key=api_key)

        # Create collection if not exists
        collections = [c.name for c in self.client.get_collections().collections]
        if collection_name not in collections:
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=dimension,
                    distance=self.distance
                )
            )

    def _generate_point_id(self) -> str:
        """Generate a unique point ID."""
        return str(uuid.uuid4())

    def add_documents(
        self,
        documents: List[Dict[str, Any]],
        embeddings: List[List[float]],
        ids: Optional[List[str]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """Add documents to Qdrant."""
        from qdrant_client.models import PointStruct

        if ids is None:
            ids = [self._generate_point_id() for _ in documents]

        if metadatas is None:
            metadatas = [doc.get("metadata", {}) for doc in documents]

        points = []
        for doc_id, emb, doc, meta in zip(ids, embeddings, documents, metadatas):
            content = doc["content"] if isinstance(doc, dict) else doc

            payload = {
                "content": content,
                **meta
            }

            points.append(PointStruct(
                id=doc_id,
                vector=emb,
                payload=payload
            ))

        # Upsert in batches
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch
            )

        return ids

    def search(
        self,
        query_embedding: List[float],
        k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
        include_embeddings: bool = False
    ) -> List[SearchResult]:
        """Search Qdrant collection."""
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        # Build filter
        qdrant_filter = None
        if filter:
            conditions = [
                FieldCondition(key=key, match=MatchValue(value=value))
                for key, value in filter.items()
            ]
            qdrant_filter = Filter(must=conditions)

        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            limit=k,
            query_filter=qdrant_filter,
            with_payload=True,
            with_vectors=include_embeddings
        )

        search_results = []
        for hit in results:
            payload = hit.payload or {}
            content = payload.pop("content", "")

            search_results.append(SearchResult(
                id=str(hit.id),
                content=content,
                score=hit.score,
                metadata=payload,
                embedding=hit.vector if include_embeddings else None
            ))

        return search_results

    def delete(self, ids: List[str]) -> bool:
        """Delete documents from Qdrant."""
        from qdrant_client.models import PointIdsList

        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=PointIdsList(points=ids)
            )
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
        """Update documents in Qdrant."""
        try:
            for i, doc_id in enumerate(ids):
                payload = {}
                if metadatas:
                    payload.update(metadatas[i])
                if documents:
                    payload["content"] = documents[i]

                if payload:
                    self.client.set_payload(
                        collection_name=self.collection_name,
                        payload=payload,
                        points=[doc_id]
                    )

                if embeddings:
                    self.client.update_vectors(
                        collection_name=self.collection_name,
                        points=[{
                            "id": doc_id,
                            "vector": embeddings[i]
                        }]
                    )

            return True
        except Exception:
            return False

    def get(self, ids: List[str]) -> List[Dict[str, Any]]:
        """Get documents by IDs."""
        results = self.client.retrieve(
            collection_name=self.collection_name,
            ids=ids,
            with_payload=True,
            with_vectors=True
        )

        documents = []
        for point in results:
            payload = point.payload or {}
            content = payload.pop("content", "")

            documents.append({
                "id": str(point.id),
                "content": content,
                "metadata": payload,
                "embedding": point.vector
            })

        return documents

    def count(self) -> int:
        """Return document count."""
        info = self.client.get_collection(self.collection_name)
        return info.points_count

    def delete_collection(self) -> bool:
        """Delete the entire collection."""
        try:
            self.client.delete_collection(self.collection_name)
            return True
        except Exception:
            return False
