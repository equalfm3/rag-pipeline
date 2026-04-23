"""Document loaders for various file formats."""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional
from abc import ABC, abstractmethod


@dataclass
class Document:
    """A loaded document with content and metadata."""
    content: str
    metadata: dict = field(default_factory=dict)
    doc_id: Optional[str] = None

    def __post_init__(self):
        if self.doc_id is None:
            self.doc_id = str(hash(self.content[:200]))


class BaseLoader(ABC):
    """Abstract base class for document loaders."""

    @abstractmethod
    def load(self, path: str) -> List[Document]:
        pass


class TextLoader(BaseLoader):
    """Load plain text files."""

    def load(self, path: str) -> List[Document]:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        return [Document(
            content=content,
            metadata={"source": path, "type": "text"},
        )]


class MarkdownLoader(BaseLoader):
    """Load Markdown files, preserving structure."""

    def load(self, path: str) -> List[Document]:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        return [Document(
            content=content,
            metadata={"source": path, "type": "markdown"},
        )]


class PDFLoader(BaseLoader):
    """Load PDF files using pdfplumber (if available) or pypdf."""

    def load(self, path: str) -> List[Document]:
        try:
            import pdfplumber
            return self._load_pdfplumber(path)
        except ImportError:
            pass

        try:
            from pypdf import PdfReader
            return self._load_pypdf(path)
        except ImportError:
            raise ImportError("Install pdfplumber or pypdf to load PDFs")

    def _load_pdfplumber(self, path: str) -> List[Document]:
        import pdfplumber
        docs = []
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append(Document(
                        content=text,
                        metadata={"source": path, "page": i + 1, "type": "pdf"},
                    ))
        return docs

    def _load_pypdf(self, path: str) -> List[Document]:
        from pypdf import PdfReader
        reader = PdfReader(path)
        docs = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(Document(
                    content=text,
                    metadata={"source": path, "page": i + 1, "type": "pdf"},
                ))
        return docs


class HTMLLoader(BaseLoader):
    """Load HTML files, extracting text content."""

    def load(self, path: str) -> List[Document]:
        from bs4 import BeautifulSoup
        with open(path, "r", encoding="utf-8") as f:
            soup = BeautifulSoup(f.read(), "html.parser")

        # Remove script and style elements
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)
        return [Document(
            content=text,
            metadata={"source": path, "type": "html",
                       "title": soup.title.string if soup.title else ""},
        )]


# Loader registry
LOADERS = {
    ".txt": TextLoader,
    ".md": MarkdownLoader,
    ".pdf": PDFLoader,
    ".html": HTMLLoader,
    ".htm": HTMLLoader,
}


def load_documents(path: str, recursive: bool = True) -> List[Document]:
    """Load documents from a file or directory.

    Auto-detects file type and uses the appropriate loader.

    Args:
        path: File or directory path.
        recursive: Whether to recurse into subdirectories.

    Returns:
        List of loaded Documents.
    """
    path = Path(path)
    documents = []

    if path.is_file():
        ext = path.suffix.lower()
        loader_cls = LOADERS.get(ext)
        if loader_cls:
            loader = loader_cls()
            documents.extend(loader.load(str(path)))
        else:
            print(f"Skipping unsupported file type: {ext}")
    elif path.is_dir():
        pattern = "**/*" if recursive else "*"
        for file_path in sorted(path.glob(pattern)):
            if file_path.is_file():
                ext = file_path.suffix.lower()
                loader_cls = LOADERS.get(ext)
                if loader_cls:
                    try:
                        loader = loader_cls()
                        documents.extend(loader.load(str(file_path)))
                    except Exception as e:
                        print(f"Error loading {file_path}: {e}")

    print(f"Loaded {len(documents)} documents from {path}")
    return documents
