"""
Data Ingestion Module - Document Loaders

Supports multiple document formats:
- PDF files
- Text files
- Web pages
- CSV files
- Word documents
"""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from pathlib import Path
import hashlib

import requests
from bs4 import BeautifulSoup


@dataclass
class Document:
    """Represents a loaded document with content and metadata."""
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    doc_id: Optional[str] = None

    def __post_init__(self):
        if self.doc_id is None:
            self.doc_id = hashlib.md5(self.content.encode()).hexdigest()[:12]


class BaseLoader(ABC):
    """Abstract base class for document loaders."""

    @abstractmethod
    def load(self, source: str) -> List[Document]:
        """Load documents from the given source."""
        pass

    @abstractmethod
    def load_batch(self, sources: List[str]) -> List[Document]:
        """Load documents from multiple sources."""
        pass


class PDFLoader(BaseLoader):
    """Load documents from PDF files."""

    def __init__(self, extract_images: bool = False):
        self.extract_images = extract_images

    def load(self, source: str) -> List[Document]:
        """Load a single PDF file."""
        try:
            from pypdf import PdfReader
        except ImportError:
            raise ImportError("pypdf is required for PDF loading. Install with: pip install pypdf")

        if not os.path.exists(source):
            raise FileNotFoundError(f"PDF file not found: {source}")

        reader = PdfReader(source)
        documents = []

        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text.strip():
                doc = Document(
                    content=text,
                    metadata={
                        "source": source,
                        "page_number": page_num + 1,
                        "total_pages": len(reader.pages),
                        "file_type": "pdf"
                    }
                )
                documents.append(doc)

        return documents

    def load_batch(self, sources: List[str]) -> List[Document]:
        """Load multiple PDF files."""
        documents = []
        for source in sources:
            documents.extend(self.load(source))
        return documents


class TextLoader(BaseLoader):
    """Load documents from text files."""

    def __init__(self, encoding: str = "utf-8"):
        self.encoding = encoding

    def load(self, source: str) -> List[Document]:
        """Load a single text file."""
        if not os.path.exists(source):
            raise FileNotFoundError(f"Text file not found: {source}")

        with open(source, "r", encoding=self.encoding) as f:
            content = f.read()

        return [Document(
            content=content,
            metadata={
                "source": source,
                "file_type": "text",
                "encoding": self.encoding
            }
        )]

    def load_batch(self, sources: List[str]) -> List[Document]:
        """Load multiple text files."""
        documents = []
        for source in sources:
            documents.extend(self.load(source))
        return documents


class WebLoader(BaseLoader):
    """Load documents from web pages."""

    def __init__(
        self,
        headers: Optional[Dict[str, str]] = None,
        timeout: int = 30,
        extract_links: bool = False
    ):
        self.headers = headers or {
            "User-Agent": "Mozilla/5.0 (compatible; RAG-POC/1.0)"
        }
        self.timeout = timeout
        self.extract_links = extract_links

    def load(self, source: str) -> List[Document]:
        """Load content from a single URL."""
        response = requests.get(
            source,
            headers=self.headers,
            timeout=self.timeout
        )
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove script and style elements
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.decompose()

        # Extract text
        text = soup.get_text(separator="\n", strip=True)

        # Extract title
        title = soup.title.string if soup.title else ""

        metadata = {
            "source": source,
            "file_type": "web",
            "title": title,
            "status_code": response.status_code
        }

        if self.extract_links:
            links = [a.get("href") for a in soup.find_all("a", href=True)]
            metadata["links"] = links

        return [Document(content=text, metadata=metadata)]

    def load_batch(self, sources: List[str]) -> List[Document]:
        """Load content from multiple URLs."""
        documents = []
        for source in sources:
            try:
                documents.extend(self.load(source))
            except Exception as e:
                print(f"Error loading {source}: {e}")
        return documents


class CSVLoader(BaseLoader):
    """Load documents from CSV files."""

    def __init__(
        self,
        content_column: Optional[str] = None,
        metadata_columns: Optional[List[str]] = None,
        delimiter: str = ","
    ):
        self.content_column = content_column
        self.metadata_columns = metadata_columns or []
        self.delimiter = delimiter

    def load(self, source: str) -> List[Document]:
        """Load a single CSV file."""
        import pandas as pd

        if not os.path.exists(source):
            raise FileNotFoundError(f"CSV file not found: {source}")

        df = pd.read_csv(source, delimiter=self.delimiter)
        documents = []

        # If no content column specified, concatenate all columns
        if self.content_column is None:
            for idx, row in df.iterrows():
                content = " ".join(str(v) for v in row.values if pd.notna(v))
                doc = Document(
                    content=content,
                    metadata={
                        "source": source,
                        "row_index": idx,
                        "file_type": "csv"
                    }
                )
                documents.append(doc)
        else:
            for idx, row in df.iterrows():
                content = str(row[self.content_column])
                metadata = {
                    "source": source,
                    "row_index": idx,
                    "file_type": "csv"
                }
                for col in self.metadata_columns:
                    if col in row:
                        metadata[col] = row[col]

                doc = Document(content=content, metadata=metadata)
                documents.append(doc)

        return documents

    def load_batch(self, sources: List[str]) -> List[Document]:
        """Load multiple CSV files."""
        documents = []
        for source in sources:
            documents.extend(self.load(source))
        return documents


class DocumentLoader:
    """Unified document loader that automatically selects the appropriate loader."""

    LOADERS = {
        ".pdf": PDFLoader,
        ".txt": TextLoader,
        ".md": TextLoader,
        ".csv": CSVLoader,
    }

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def load(self, source: str) -> List[Document]:
        """Load documents from any supported source."""
        # Check if it's a URL
        if source.startswith(("http://", "https://")):
            loader = WebLoader(**self.kwargs)
            return loader.load(source)

        # Check file extension
        ext = Path(source).suffix.lower()
        if ext in self.LOADERS:
            loader = self.LOADERS[ext](**self.kwargs)
            return loader.load(source)

        # Default to text loader
        loader = TextLoader(**self.kwargs)
        return loader.load(source)

    def load_directory(
        self,
        directory: str,
        recursive: bool = True,
        extensions: Optional[List[str]] = None
    ) -> List[Document]:
        """Load all documents from a directory."""
        documents = []
        path = Path(directory)

        if not path.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        pattern = "**/*" if recursive else "*"
        for file_path in path.glob(pattern):
            if file_path.is_file():
                if extensions is None or file_path.suffix.lower() in extensions:
                    try:
                        documents.extend(self.load(str(file_path)))
                    except Exception as e:
                        print(f"Error loading {file_path}: {e}")

        return documents
