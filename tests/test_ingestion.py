"""
Tests for data ingestion module.
"""

import pytest
import os
import tempfile

from src.ingestion.loaders import Document, TextLoader, DocumentLoader
from src.ingestion.chunking import (
    TextChunker,
    ChunkingStrategy,
    FixedSizeChunker,
    RecursiveChunker,
)
from src.ingestion.preprocessor import DocumentPreprocessor, PreprocessingConfig


class TestDocument:
    def test_document_creation(self):
        doc = Document(content="Test content", metadata={"source": "test"})
        assert doc.content == "Test content"
        assert doc.metadata["source"] == "test"
        assert doc.doc_id is not None

    def test_document_auto_id(self):
        doc1 = Document(content="Same content")
        doc2 = Document(content="Same content")
        assert doc1.doc_id == doc2.doc_id  # Same content = same hash


class TestTextLoader:
    def test_load_text_file(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("Test content for loading")
            temp_path = f.name

        try:
            loader = TextLoader()
            documents = loader.load(temp_path)

            assert len(documents) == 1
            assert documents[0].content == "Test content for loading"
            assert documents[0].metadata["file_type"] == "text"
        finally:
            os.unlink(temp_path)

    def test_load_nonexistent_file(self):
        loader = TextLoader()
        with pytest.raises(FileNotFoundError):
            loader.load("nonexistent_file.txt")


class TestChunking:
    def test_fixed_size_chunker(self):
        doc = Document(
            content="This is a test document. " * 20,
            metadata={"source": "test"}
        )
        chunker = FixedSizeChunker(chunk_size=100, chunk_overlap=20)
        chunks = chunker.chunk(doc)

        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.content) <= 100 + 50  # Allow some flexibility

    def test_recursive_chunker(self):
        doc = Document(
            content="Paragraph one.\n\nParagraph two.\n\nParagraph three.",
            metadata={"source": "test"}
        )
        chunker = RecursiveChunker(chunk_size=50, chunk_overlap=0)
        chunks = chunker.chunk(doc)

        assert len(chunks) >= 1

    def test_text_chunker_factory(self):
        doc = Document(content="Test content " * 50)

        # Test fixed size strategy
        chunker = TextChunker(strategy=ChunkingStrategy.FIXED_SIZE, chunk_size=100)
        chunks = chunker.chunk(doc)
        assert len(chunks) >= 1

        # Test recursive strategy
        chunker = TextChunker(strategy=ChunkingStrategy.RECURSIVE, chunk_size=100)
        chunks = chunker.chunk(doc)
        assert len(chunks) >= 1


class TestPreprocessor:
    def test_basic_preprocessing(self):
        config = PreprocessingConfig(
            remove_extra_whitespace=True,
            lowercase=False
        )
        preprocessor = DocumentPreprocessor(config)

        result = preprocessor.preprocess("  Hello   World  ")
        assert result == "Hello World"

    def test_url_removal(self):
        config = PreprocessingConfig(remove_urls=True)
        preprocessor = DocumentPreprocessor(config)

        result = preprocessor.preprocess("Visit https://example.com for more")
        assert "https://example.com" not in result

    def test_email_removal(self):
        config = PreprocessingConfig(remove_emails=True)
        preprocessor = DocumentPreprocessor(config)

        result = preprocessor.preprocess("Contact test@example.com for info")
        assert "test@example.com" not in result

    def test_min_length_filter(self):
        config = PreprocessingConfig(min_length=20)
        preprocessor = DocumentPreprocessor(config)

        doc = Document(content="Short")
        result = preprocessor.preprocess_document(doc)
        assert result is None  # Should be filtered out


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
