"""
Embedding Models Module

Provides multiple embedding model implementations:
- OpenAI embeddings (text-embedding-ada-002, text-embedding-3-small/large)
- HuggingFace embeddings (sentence-transformers)
- Cohere embeddings
"""

import os
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
import numpy as np


@dataclass
class EmbeddingResult:
    """Result from embedding operation."""
    embeddings: List[List[float]]
    model: str
    dimensions: int
    token_usage: Optional[Dict[str, int]] = None


class EmbeddingModel(ABC):
    """Abstract base class for embedding models."""

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Return the embedding dimensions."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the model name."""
        pass

    @abstractmethod
    def embed_texts(self, texts: List[str]) -> EmbeddingResult:
        """Embed a list of texts."""
        pass

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """Embed a single query (may use different model for queries)."""
        pass

    def __call__(self, texts: List[str]) -> List[List[float]]:
        """Callable interface for embedding texts."""
        result = self.embed_texts(texts)
        return result.embeddings


class OpenAIEmbeddings(EmbeddingModel):
    """OpenAI embedding models."""

    MODELS = {
        "text-embedding-ada-002": 1536,
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
    }

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
        dimensions: Optional[int] = None,
        batch_size: int = 100
    ):
        self._model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._dimensions = dimensions or self.MODELS.get(model, 1536)
        self.batch_size = batch_size

        if not self.api_key:
            raise ValueError("OpenAI API key is required")

        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key)
        except ImportError:
            raise ImportError("openai package required. Install with: pip install openai")

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model_name(self) -> str:
        return self._model

    def embed_texts(self, texts: List[str]) -> EmbeddingResult:
        """Embed a list of texts using OpenAI API."""
        all_embeddings = []
        total_tokens = 0

        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]

            kwargs = {"input": batch, "model": self._model}
            if self._model in ["text-embedding-3-small", "text-embedding-3-large"]:
                kwargs["dimensions"] = self._dimensions

            response = self.client.embeddings.create(**kwargs)

            for item in response.data:
                all_embeddings.append(item.embedding)

            total_tokens += response.usage.total_tokens

        return EmbeddingResult(
            embeddings=all_embeddings,
            model=self._model,
            dimensions=self._dimensions,
            token_usage={"total_tokens": total_tokens}
        )

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query."""
        result = self.embed_texts([query])
        return result.embeddings[0]


class HuggingFaceEmbeddings(EmbeddingModel):
    """HuggingFace sentence-transformers embeddings."""

    POPULAR_MODELS = {
        "all-MiniLM-L6-v2": 384,
        "all-mpnet-base-v2": 768,
        "paraphrase-multilingual-MiniLM-L12-v2": 384,
        "multi-qa-mpnet-base-dot-v1": 768,
        "bge-large-en-v1.5": 1024,
        "bge-small-en-v1.5": 384,
        "e5-large-v2": 1024,
        "e5-small-v2": 384,
    }

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: Optional[str] = None,
        normalize_embeddings: bool = True,
        batch_size: int = 32
    ):
        self._model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        self.batch_size = batch_size

        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name, device=device)
        except ImportError:
            raise ImportError(
                "sentence-transformers required. Install with: pip install sentence-transformers"
            )

        self._dimensions = self.model.get_sentence_embedding_dimension()

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed_texts(self, texts: List[str]) -> EmbeddingResult:
        """Embed texts using sentence-transformers."""
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False
        )

        return EmbeddingResult(
            embeddings=embeddings.tolist(),
            model=self._model_name,
            dimensions=self._dimensions
        )

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query."""
        embedding = self.model.encode(
            query,
            normalize_embeddings=self.normalize_embeddings
        )
        return embedding.tolist()


class CohereEmbeddings(EmbeddingModel):
    """Cohere embedding models."""

    MODELS = {
        "embed-english-v3.0": 1024,
        "embed-multilingual-v3.0": 1024,
        "embed-english-light-v3.0": 384,
        "embed-multilingual-light-v3.0": 384,
    }

    def __init__(
        self,
        model: str = "embed-english-v3.0",
        api_key: Optional[str] = None,
        input_type: str = "search_document",
        batch_size: int = 96
    ):
        self._model = model
        self.api_key = api_key or os.getenv("COHERE_API_KEY")
        self.input_type = input_type
        self.batch_size = batch_size
        self._dimensions = self.MODELS.get(model, 1024)

        if not self.api_key:
            raise ValueError("Cohere API key is required")

        try:
            import cohere
            self.client = cohere.Client(self.api_key)
        except ImportError:
            raise ImportError("cohere package required. Install with: pip install cohere")

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model_name(self) -> str:
        return self._model

    def embed_texts(self, texts: List[str]) -> EmbeddingResult:
        """Embed texts using Cohere API."""
        all_embeddings = []

        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            response = self.client.embed(
                texts=batch,
                model=self._model,
                input_type=self.input_type
            )
            all_embeddings.extend(response.embeddings)

        return EmbeddingResult(
            embeddings=all_embeddings,
            model=self._model,
            dimensions=self._dimensions
        )

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query."""
        response = self.client.embed(
            texts=[query],
            model=self._model,
            input_type="search_query"
        )
        return response.embeddings[0]


class EmbeddingFactory:
    """Factory for creating embedding models."""

    @staticmethod
    def create(
        provider: str,
        model_name: Optional[str] = None,
        **kwargs
    ) -> EmbeddingModel:
        """
        Create an embedding model instance.

        Args:
            provider: One of 'openai', 'huggingface', 'cohere'
            model_name: Specific model name (optional)
            **kwargs: Additional arguments for the model

        Returns:
            EmbeddingModel instance
        """
        providers = {
            "openai": OpenAIEmbeddings,
            "huggingface": HuggingFaceEmbeddings,
            "cohere": CohereEmbeddings,
        }

        if provider.lower() not in providers:
            raise ValueError(f"Unknown provider: {provider}. Choose from: {list(providers.keys())}")

        model_class = providers[provider.lower()]

        if model_name:
            if provider.lower() == "huggingface":
                kwargs["model_name"] = model_name
            else:
                kwargs["model"] = model_name

        return model_class(**kwargs)
