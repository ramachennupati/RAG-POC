"""
Text Chunking Strategies

Provides multiple chunking strategies for splitting documents into smaller pieces
for embedding and retrieval.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Callable
from enum import Enum
import re

from .loaders import Document


class ChunkingStrategy(Enum):
    """Available chunking strategies."""
    FIXED_SIZE = "fixed_size"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"
    SENTENCE = "sentence"
    PARAGRAPH = "paragraph"


@dataclass
class Chunk:
    """Represents a chunk of text from a document."""
    content: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: dict


class BaseChunker(ABC):
    """Abstract base class for text chunkers."""

    @abstractmethod
    def chunk(self, document: Document) -> List[Chunk]:
        """Split a document into chunks."""
        pass


class FixedSizeChunker(BaseChunker):
    """Split text into fixed-size chunks with optional overlap."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, document: Document) -> List[Chunk]:
        """Split document into fixed-size chunks."""
        text = document.content
        chunks = []
        start = 0
        chunk_index = 0

        while start < len(text):
            end = start + self.chunk_size

            # Try to break at a word boundary
            if end < len(text):
                # Look for the last space within the chunk
                last_space = text.rfind(" ", start, end)
                if last_space > start:
                    end = last_space

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(Chunk(
                    content=chunk_text,
                    chunk_index=chunk_index,
                    start_char=start,
                    end_char=end,
                    metadata={
                        **document.metadata,
                        "doc_id": document.doc_id,
                        "chunking_strategy": "fixed_size"
                    }
                ))
                chunk_index += 1

            start = end - self.chunk_overlap
            if start >= len(text):
                break

        return chunks


class RecursiveChunker(BaseChunker):
    """
    Recursively split text using multiple separators.
    Tries to keep semantically related text together.
    """

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Optional[List[str]] = None
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or self.DEFAULT_SEPARATORS

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text using separators."""
        if not separators:
            return [text]

        separator = separators[0]
        if separator == "":
            return list(text)

        splits = text.split(separator)
        good_splits = []
        current_chunk = ""

        for split in splits:
            potential_chunk = current_chunk + separator + split if current_chunk else split

            if len(potential_chunk) <= self.chunk_size:
                current_chunk = potential_chunk
            else:
                if current_chunk:
                    good_splits.append(current_chunk)

                if len(split) > self.chunk_size:
                    # Recursively split with next separator
                    sub_splits = self._split_text(split, separators[1:])
                    good_splits.extend(sub_splits)
                    current_chunk = ""
                else:
                    current_chunk = split

        if current_chunk:
            good_splits.append(current_chunk)

        return good_splits

    def chunk(self, document: Document) -> List[Chunk]:
        """Split document using recursive chunking."""
        text = document.content
        splits = self._split_text(text, self.separators)

        chunks = []
        current_pos = 0

        for idx, split in enumerate(splits):
            start_char = text.find(split, current_pos)
            if start_char == -1:
                start_char = current_pos
            end_char = start_char + len(split)

            chunks.append(Chunk(
                content=split.strip(),
                chunk_index=idx,
                start_char=start_char,
                end_char=end_char,
                metadata={
                    **document.metadata,
                    "doc_id": document.doc_id,
                    "chunking_strategy": "recursive"
                }
            ))
            current_pos = end_char

        return chunks


class SentenceChunker(BaseChunker):
    """Split text into chunks based on sentences."""

    def __init__(
        self,
        sentences_per_chunk: int = 5,
        overlap_sentences: int = 1
    ):
        self.sentences_per_chunk = sentences_per_chunk
        self.overlap_sentences = overlap_sentences
        # Simple sentence boundary detection
        self.sentence_pattern = re.compile(r'(?<=[.!?])\s+')

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        sentences = self.sentence_pattern.split(text)
        return [s.strip() for s in sentences if s.strip()]

    def chunk(self, document: Document) -> List[Chunk]:
        """Split document into sentence-based chunks."""
        sentences = self._split_sentences(document.content)
        chunks = []
        chunk_index = 0

        i = 0
        while i < len(sentences):
            chunk_sentences = sentences[i:i + self.sentences_per_chunk]
            chunk_text = " ".join(chunk_sentences)

            # Calculate character positions
            start_char = document.content.find(chunk_sentences[0])
            end_char = document.content.find(chunk_sentences[-1]) + len(chunk_sentences[-1])

            chunks.append(Chunk(
                content=chunk_text,
                chunk_index=chunk_index,
                start_char=start_char if start_char != -1 else 0,
                end_char=end_char,
                metadata={
                    **document.metadata,
                    "doc_id": document.doc_id,
                    "chunking_strategy": "sentence",
                    "num_sentences": len(chunk_sentences)
                }
            ))

            chunk_index += 1
            i += self.sentences_per_chunk - self.overlap_sentences

        return chunks


class SemanticChunker(BaseChunker):
    """
    Split text based on semantic similarity between adjacent segments.
    Uses embeddings to determine natural breakpoints.
    """

    def __init__(
        self,
        embedding_function: Callable,
        similarity_threshold: float = 0.5,
        min_chunk_size: int = 100,
        max_chunk_size: int = 2000
    ):
        self.embedding_function = embedding_function
        self.similarity_threshold = similarity_threshold
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        import numpy as np
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

    def chunk(self, document: Document) -> List[Chunk]:
        """Split document based on semantic similarity."""
        # First split into sentences
        sentence_pattern = re.compile(r'(?<=[.!?])\s+')
        sentences = sentence_pattern.split(document.content)
        sentences = [s.strip() for s in sentences if s.strip()]

        if len(sentences) <= 1:
            return [Chunk(
                content=document.content,
                chunk_index=0,
                start_char=0,
                end_char=len(document.content),
                metadata={
                    **document.metadata,
                    "doc_id": document.doc_id,
                    "chunking_strategy": "semantic"
                }
            )]

        # Get embeddings for each sentence
        embeddings = self.embedding_function(sentences)

        # Find breakpoints based on similarity
        breakpoints = [0]
        current_chunk_text = sentences[0]

        for i in range(1, len(sentences)):
            similarity = self._cosine_similarity(embeddings[i - 1], embeddings[i])

            potential_chunk = current_chunk_text + " " + sentences[i]

            if (similarity < self.similarity_threshold and
                len(current_chunk_text) >= self.min_chunk_size) or \
               len(potential_chunk) > self.max_chunk_size:
                breakpoints.append(i)
                current_chunk_text = sentences[i]
            else:
                current_chunk_text = potential_chunk

        breakpoints.append(len(sentences))

        # Create chunks
        chunks = []
        for idx in range(len(breakpoints) - 1):
            start_idx = breakpoints[idx]
            end_idx = breakpoints[idx + 1]
            chunk_sentences = sentences[start_idx:end_idx]
            chunk_text = " ".join(chunk_sentences)

            start_char = document.content.find(chunk_sentences[0])
            end_char = document.content.find(chunk_sentences[-1]) + len(chunk_sentences[-1])

            chunks.append(Chunk(
                content=chunk_text,
                chunk_index=idx,
                start_char=start_char if start_char != -1 else 0,
                end_char=end_char,
                metadata={
                    **document.metadata,
                    "doc_id": document.doc_id,
                    "chunking_strategy": "semantic"
                }
            ))

        return chunks


class TextChunker:
    """
    Unified text chunker that supports multiple chunking strategies.
    """

    def __init__(
        self,
        strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        **kwargs
    ):
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.kwargs = kwargs

        self._chunker = self._create_chunker()

    def _create_chunker(self) -> BaseChunker:
        """Create the appropriate chunker based on strategy."""
        if self.strategy == ChunkingStrategy.FIXED_SIZE:
            return FixedSizeChunker(self.chunk_size, self.chunk_overlap)
        elif self.strategy == ChunkingStrategy.RECURSIVE:
            return RecursiveChunker(self.chunk_size, self.chunk_overlap)
        elif self.strategy == ChunkingStrategy.SENTENCE:
            return SentenceChunker(**self.kwargs)
        elif self.strategy == ChunkingStrategy.SEMANTIC:
            if "embedding_function" not in self.kwargs:
                raise ValueError("embedding_function required for semantic chunking")
            return SemanticChunker(**self.kwargs)
        else:
            raise ValueError(f"Unknown chunking strategy: {self.strategy}")

    def chunk(self, document: Document) -> List[Chunk]:
        """Chunk a single document."""
        return self._chunker.chunk(document)

    def chunk_documents(self, documents: List[Document]) -> List[Chunk]:
        """Chunk multiple documents."""
        all_chunks = []
        for doc in documents:
            all_chunks.extend(self.chunk(doc))
        return all_chunks
