"""PDF ingestion and page-level extraction module for AEG-RAG.

Leverages PyMuPDF (fitz) for high-performance, local extraction of text
and metadata from PDF documents, preserving accurate 1-based page indexing
and detecting scanned or empty pages.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

try:
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf

logger = logging.getLogger(__name__)


class PDFLoaderError(Exception):
    """Base exception for all PDF loader failures."""
    pass


class PDFNotFoundError(PDFLoaderError, FileNotFoundError):
    """Raised when the target PDF file does not exist on disk."""
    pass


class PDFInvalidError(PDFLoaderError, ValueError):
    """Raised when the target file is corrupted, empty, or not a valid PDF."""
    pass


class PDFPasswordProtectedError(PDFLoaderError, PermissionError):
    """Raised when the PDF is encrypted and requires an authorized password."""
    pass


@dataclass(frozen=True)
class PDFPage:
    """Structured container for an extracted PDF page.

    Attributes:
        filename: Basename of the source document.
        total_pages: Total number of pages in the parent document.
        page_number: 1-based index of the page (1, 2, ..., total_pages).
        text: Raw extracted text content of the page.
        is_scanned: True if the page contains no or negligible extractable text.
        char_count: Character count of the extracted text.
    """

    filename: str
    total_pages: int
    page_number: int
    text: str
    is_scanned: bool = False
    char_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert page metadata and content to a dictionary representation."""
        return asdict(self)


@dataclass
class PDFDocument:
    """Structured representation of an ingested PDF document.

    Attributes:
        filename: Basename of the file.
        file_path: Absolute filesystem path to the PDF.
        total_pages: Total number of pages.
        pages: List of PDFPage instances preserving sequential page order.
        metadata: Embedded PDF metadata dictionary (title, author, creation date, etc.).
    """

    filename: str
    file_path: str
    total_pages: int
    pages: list[PDFPage]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def has_scanned_pages(self) -> bool:
        """Indicates whether any page within the document was flagged as scanned."""
        return any(p.is_scanned for p in self.pages)

    @property
    def scanned_page_numbers(self) -> list[int]:
        """Returns 1-based page numbers of pages with no extractable text."""
        return [p.page_number for p in self.pages if p.is_scanned]

    @property
    def total_characters(self) -> int:
        """Total characters extracted across all pages."""
        return sum(p.char_count for p in self.pages)

    def to_dict(self) -> dict[str, Any]:
        """Serialize document and page structure into a dictionary."""
        return {
            "filename": self.filename,
            "file_path": self.file_path,
            "total_pages": self.total_pages,
            "has_scanned_pages": self.has_scanned_pages,
            "scanned_page_numbers": self.scanned_page_numbers,
            "total_characters": self.total_characters,
            "metadata": self.metadata,
            "pages": [p.to_dict() for p in self.pages],
        }

    def to_records(self) -> list[dict[str, Any]]:
        """Return flattened page records suitable for chunking and downstream indexing."""
        return [p.to_dict() for p in self.pages]


class PDFLoader:
    """Production-grade PDF loader for extracting page-level text using PyMuPDF.

    Ensures zero silent page drops, maintains strict 1-based page numbers,
    and identifies pages requiring downstream OCR processing.
    """

    def __init__(self, min_char_threshold: int = 5) -> None:
        """Initialize the PDFLoader.

        Args:
            min_char_threshold: Minimum non-whitespace characters required to
                treat a page as having machine-readable text. Pages below
                this threshold are marked `is_scanned=True`.
        """
        self.min_char_threshold = max(1, min_char_threshold)

    def load(
        self,
        file_path: Union[str, Path],
        password: Optional[str] = None,
    ) -> PDFDocument:
        """Load a PDF document, validate its integrity, and extract all pages.

        Args:
            file_path: Path to the target PDF file.
            password: Optional decryption password for protected files.

        Returns:
            PDFDocument with sequential, 1-based PDFPage instances.

        Raises:
            PDFNotFoundError: If the file does not exist on disk.
            PDFInvalidError: If the file is not a valid PDF or is 0 bytes.
            PDFPasswordProtectedError: If the file is encrypted and cannot be opened.
        """
        path = Path(file_path).resolve()
        logger.info(f"Loading PDF document: {path}")

        if not path.exists() or not path.is_file():
            logger.error(f"File not found: {path}")
            raise PDFNotFoundError(f"PDF file does not exist at: {path}")

        if path.stat().st_size == 0:
            logger.error(f"File is empty (0 bytes): {path}")
            raise PDFInvalidError(f"PDF file is empty (0 bytes): {path.name}")

        try:
            doc = pymupdf.open(str(path))
        except pymupdf.FileDataError as exc:
            logger.error(f"Invalid PDF file structure for '{path.name}': {exc}")
            raise PDFInvalidError(f"Corrupted or invalid PDF file '{path.name}': {exc}") from exc
        except Exception as exc:
            logger.error(f"Unexpected error opening '{path.name}': {exc}")
            raise PDFInvalidError(f"Failed to open '{path.name}': {exc}") from exc

        try:
            # Handle password protection / encryption
            if doc.needs_pass or doc.is_encrypted:
                if password:
                    authenticated = doc.authenticate(password)
                    if not authenticated:
                        logger.warning(f"Invalid password provided for protected PDF: {path.name}")
                        raise PDFPasswordProtectedError(
                            f"Incorrect password provided for encrypted PDF '{path.name}'."
                        )
                else:
                    # Attempt authentication with empty string (standard for some encrypted PDFs)
                    authenticated = doc.authenticate("")
                    if not authenticated:
                        logger.warning(f"PDF is password-protected and requires credentials: {path.name}")
                        raise PDFPasswordProtectedError(
                            f"PDF '{path.name}' is password-protected and requires a password."
                        )

            total_pages = doc.page_count
            if total_pages == 0:
                logger.error(f"PDF has 0 pages: {path.name}")
                raise PDFInvalidError(f"PDF document '{path.name}' contains 0 pages.")

            extracted_pages: list[PDFPage] = []

            for page_idx in range(total_pages):
                page_number = page_idx + 1  # 1-based page numbering
                page = doc[page_idx]

                raw_text = page.get_text("text") or ""
                stripped = raw_text.strip()
                char_count = len(stripped)

                is_scanned = char_count < self.min_char_threshold

                if is_scanned:
                    logger.warning(
                        f"Page {page_number}/{total_pages} of '{path.name}' contains no or minimal "
                        f"extractable text ({char_count} chars). Flagged as potentially scanned."
                    )

                extracted_pages.append(
                    PDFPage(
                        filename=path.name,
                        total_pages=total_pages,
                        page_number=page_number,
                        text=raw_text,
                        is_scanned=is_scanned,
                        char_count=len(raw_text),
                    )
                )

            metadata = dict(doc.metadata) if doc.metadata else {}

            logger.info(
                f"Successfully extracted {total_pages} pages from '{path.name}'. "
                f"Scanned/empty pages: {sum(1 for p in extracted_pages if p.is_scanned)}."
            )

            return PDFDocument(
                filename=path.name,
                file_path=str(path),
                total_pages=total_pages,
                pages=extracted_pages,
                metadata=metadata,
            )

        finally:
            doc.close()


def load_pdf(
    file_path: Union[str, Path],
    password: Optional[str] = None,
    min_char_threshold: int = 5,
) -> PDFDocument:
    """Convenience helper to extract pages from a PDF file using PDFLoader.

    Args:
        file_path: Path to the target PDF file.
        password: Optional password for protected PDFs.
        min_char_threshold: Character threshold for flagging scanned pages.

    Returns:
        PDFDocument containing structured page data.
    """
    loader = PDFLoader(min_char_threshold=min_char_threshold)
    return loader.load(file_path=file_path, password=password)
