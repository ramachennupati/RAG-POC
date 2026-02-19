"""
Vector Store Factory

Creates vector store instances based on configuration.
"""

from typing import Optional, Dict, Any

from .base import VectorStore
from .chroma_store import ChromaVectorStore
from .faiss_store import FAISSVectorStore
from .pinecone_store import PineconeVectorStore
from .qdrant_store import QdrantVectorStore


class VectorStoreFactory:
    """Factory for creating vector store instances."""

    STORES = {
        "chroma": ChromaVectorStore,
        "chromadb": ChromaVectorStore,
        "faiss": FAISSVectorStore,
        "pinecone": PineconeVectorStore,
        "qdrant": QdrantVectorStore,
    }

    @classmethod
    def create(
        cls,
        provider: str,
        **kwargs
    ) -> VectorStore:
        """
        Create a vector store instance.

        Args:
            provider: One of 'chroma', 'faiss', 'pinecone', 'qdrant'
            **kwargs: Provider-specific arguments

        Returns:
            VectorStore instance
        """
        provider_lower = provider.lower()

        if provider_lower not in cls.STORES:
            raise ValueError(
                f"Unknown vector store provider: {provider}. "
                f"Choose from: {list(cls.STORES.keys())}"
            )

        store_class = cls.STORES[provider_lower]
        return store_class(**kwargs)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> VectorStore:
        """
        Create a vector store from a configuration dictionary.

        Args:
            config: Dictionary with 'provider' key and provider-specific settings

        Returns:
            VectorStore instance
        """
        provider = config.pop("provider")
        return cls.create(provider, **config)

    @classmethod
    def get_available_providers(cls) -> list:
        """Return list of available vector store providers."""
        return list(set(cls.STORES.keys()))
