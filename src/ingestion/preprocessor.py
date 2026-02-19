"""
Document Preprocessing Module

Provides text cleaning, normalization, and preprocessing utilities
for documents before embedding.
"""

import re
from typing import List, Optional, Callable
from dataclasses import dataclass

from .loaders import Document


@dataclass
class PreprocessingConfig:
    """Configuration for document preprocessing."""
    lowercase: bool = False
    remove_extra_whitespace: bool = True
    remove_urls: bool = False
    remove_emails: bool = False
    remove_numbers: bool = False
    remove_punctuation: bool = False
    remove_special_chars: bool = False
    min_length: int = 10
    max_length: Optional[int] = None
    custom_patterns_to_remove: Optional[List[str]] = None
    custom_replacements: Optional[dict] = None


class DocumentPreprocessor:
    """Preprocess documents for RAG pipeline."""

    def __init__(self, config: Optional[PreprocessingConfig] = None):
        self.config = config or PreprocessingConfig()

        # Compile regex patterns
        self.url_pattern = re.compile(
            r'https?://\S+|www\.\S+'
        )
        self.email_pattern = re.compile(
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        )
        self.whitespace_pattern = re.compile(r'\s+')
        self.number_pattern = re.compile(r'\d+')
        self.punctuation_pattern = re.compile(r'[^\w\s]')
        self.special_char_pattern = re.compile(r'[^a-zA-Z0-9\s]')

    def preprocess(self, text: str) -> str:
        """Apply all preprocessing steps to text."""
        if not text:
            return text

        # Apply custom replacements first
        if self.config.custom_replacements:
            for pattern, replacement in self.config.custom_replacements.items():
                text = text.replace(pattern, replacement)

        # Remove custom patterns
        if self.config.custom_patterns_to_remove:
            for pattern in self.config.custom_patterns_to_remove:
                text = re.sub(pattern, '', text)

        # Remove URLs
        if self.config.remove_urls:
            text = self.url_pattern.sub('', text)

        # Remove emails
        if self.config.remove_emails:
            text = self.email_pattern.sub('', text)

        # Remove numbers
        if self.config.remove_numbers:
            text = self.number_pattern.sub('', text)

        # Remove punctuation
        if self.config.remove_punctuation:
            text = self.punctuation_pattern.sub(' ', text)

        # Remove special characters
        if self.config.remove_special_chars:
            text = self.special_char_pattern.sub(' ', text)

        # Normalize whitespace
        if self.config.remove_extra_whitespace:
            text = self.whitespace_pattern.sub(' ', text)
            text = text.strip()

        # Lowercase
        if self.config.lowercase:
            text = text.lower()

        # Apply length constraints
        if self.config.max_length and len(text) > self.config.max_length:
            text = text[:self.config.max_length]

        return text

    def preprocess_document(self, document: Document) -> Optional[Document]:
        """Preprocess a single document."""
        processed_content = self.preprocess(document.content)

        # Filter by minimum length
        if len(processed_content) < self.config.min_length:
            return None

        return Document(
            content=processed_content,
            metadata={
                **document.metadata,
                "preprocessed": True
            },
            doc_id=document.doc_id
        )

    def preprocess_documents(self, documents: List[Document]) -> List[Document]:
        """Preprocess multiple documents, filtering out invalid ones."""
        processed = []
        for doc in documents:
            result = self.preprocess_document(doc)
            if result:
                processed.append(result)
        return processed


class TextCleaner:
    """Additional text cleaning utilities."""

    @staticmethod
    def remove_html_tags(text: str) -> str:
        """Remove HTML tags from text."""
        clean = re.compile('<.*?>')
        return re.sub(clean, '', text)

    @staticmethod
    def normalize_unicode(text: str) -> str:
        """Normalize unicode characters."""
        import unicodedata
        return unicodedata.normalize('NFKD', text)

    @staticmethod
    def remove_control_characters(text: str) -> str:
        """Remove control characters from text."""
        return ''.join(char for char in text if not unicodedata.category(char).startswith('C'))

    @staticmethod
    def fix_encoding_issues(text: str) -> str:
        """Fix common encoding issues."""
        replacements = {
            'â€™': "'",
            'â€œ': '"',
            'â€': '"',
            'â€"': '-',
            'â€"': '-',
            'Ã©': 'é',
            'Ã¨': 'è',
            'Ã ': 'à',
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text

    @staticmethod
    def deduplicate_lines(text: str) -> str:
        """Remove duplicate consecutive lines."""
        lines = text.split('\n')
        deduped = []
        prev_line = None
        for line in lines:
            if line.strip() != prev_line:
                deduped.append(line)
                prev_line = line.strip()
        return '\n'.join(deduped)
