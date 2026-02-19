"""
ChromaDB Vector Store Implementation
"""

from typing import List, Optional, Dict, Any
import uuid

from .base import VectorStore, SearchResult


class ChromaVectorStore(VectorStore):
    """ChromaDB vector store implementation."""

    def __init__(
        self,
        collection_name: str = "default",
        persist_directory: Optional[str] = None,
        embedding_function: Optional[Any] = None,
        distance_metric: str = "cosine"
    ):
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError:
            raise ImportError("chromadb required. Install with: pip install chromadb")

        self.collection_name = collection_name
        self.persist_directory = persist_directory

        # Initialize client
        if persist_directory:
            self.client = chromadb.PersistentClient(path=persist_directory)
        else:
            self.client = chromadb.Client()

        # Distance function mapping
        distance_map = {
            "cosine": "cosine",
            "l2": "l2",
            "ip": "ip"  # inner product
        }

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": distance_map.get(distance_metric, "cosine")},
            embedding_function=embedding_function
        )

    def add_documents(
        self,
        documents: List[Dict[str, Any]],
        embeddings: List[List[float]],
        ids: Optional[List[str]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """Add documents to ChromaDB."""
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in documents]

        if metadatas is None:
            metadatas = [doc.get("metadata", {}) for doc in documents]

        # Extract content
        contents = [doc["content"] if isinstance(doc, dict) else doc for doc in documents]

        # ChromaDB requires string values in metadata
        cleaned_metadatas = []
        for meta in metadatas:
            cleaned = {}
            for k, v in meta.items():
                if isinstance(v, (str, int, float, bool)):
                    cleaned[k] = v
                else:
                    cleaned[k] = str(v)
            cleaned_metadatas.append(cleaned)

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=contents,
            metadatas=cleaned_metadatas
        )

        return ids

    def search(
        self,
        query_embedding: List[float],
        k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
        include_embeddings: bool = False
    ) -> List[SearchResult]:
        """Search ChromaDB."""
        include = ["documents", "metadatas", "distances"]
        if include_embeddings:
            include.append("embeddings")

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=filter,
            include=include
        )

        search_results = []
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                # Convert distance to similarity score
                distance = results["distances"][0][i] if results["distances"] else 0
                score = 1 - distance  # For cosine distance

                embedding = None
                if include_embeddings and results.get("embeddings"):
                    embedding = results["embeddings"][0][i]

                search_results.append(SearchResult(
                    id=doc_id,
                    content=results["documents"][0][i] if results["documents"] else "",
                    score=score,
                    metadata=results["metadatas"][0][i] if results["metadatas"] else {},
                    embedding=embedding
                ))

        return search_results

    def delete(self, ids: List[str]) -> bool:
        """Delete documents from ChromaDB."""
        try:
            self.collection.delete(ids=ids)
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
        """Update documents in ChromaDB."""
        try:
            self.collection.update(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=documents
            )
            return True
        except Exception:
            return False

    def get(self, ids: List[str]) -> List[Dict[str, Any]]:
        """Get documents by IDs."""
        results = self.collection.get(
            ids=ids,
            include=["documents", "metadatas", "embeddings"]
        )

        documents = []
        if results["ids"]:
            for i, doc_id in enumerate(results["ids"]):
                documents.append({
                    "id": doc_id,
                    "content": results["documents"][i] if results["documents"] else "",
                    "metadata": results["metadatas"][i] if results["metadatas"] else {},
                    "embedding": results["embeddings"][i] if results.get("embeddings") else None
                })

        return documents

    def count(self) -> int:
        """Return document count."""
        return self.collection.count()

    def clear(self) -> bool:
        """Clear all documents from collection."""
        try:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.create_collection(self.collection_name)
            return True
        except Exception:
            return False
