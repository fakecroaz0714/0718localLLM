"""Token-bounded, page-isolated chunking module for AEG-RAG.

Performs deterministic sliding-window chunking using tiktoken (cl100k_base).
Crucially, chunking is performed per-page and never crosses PDF page boundaries,
guaranteeing unambiguous, 1-based page attribution for claim-level verification
and evidence citations.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import tiktoken

from src.ingestion.pdf_loader import PDFDocument, PDFPage
from src.ingestion.text_cleaner import clean_text

logger = logging.getLogger(__name__)

# Configure local tiktoken cache directory if not explicitly provided in environment
if "TIKTOKEN_CACHE_DIR" not in os.environ and "DATA_GYM_CACHE_DIR" not in os.environ:
    _workspace_cache = Path(__file__).resolve().parent.parent.parent / ".cache" / "tiktoken"
    if _workspace_cache.exists():
        os.environ["TIKTOKEN_CACHE_DIR"] = str(_workspace_cache)
    elif Path("/tmp/data-gym-cache").exists():
        os.environ["TIKTOKEN_CACHE_DIR"] = "/tmp/data-gym-cache"


@dataclass(frozen=True)
class TextChunk:
    """Immutable representation of a token-bounded document chunk.

    Attributes:
        chunk_id: Unique deterministic chunk identifier ({doc_hash}_{page_number}_{chunk_index}).
        doc_hash: Stable SHA-256 hash of the parent document content and identity.
        filename: Name of the source document file.
        page_number: 1-based index of the source PDF page.
        chunk_index: 0-based sequential index of the chunk within the source page.
        text: Decoded text content of the token window.
        token_count: Number of tokens contained in this chunk.
        total_pages: Total page count of the parent document.
    """

    chunk_id: str
    doc_hash: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    token_count: int
    total_pages: int

    def to_dict(self) -> dict[str, Any]:
        """Convert chunk attributes to a dictionary representation."""
        return asdict(self)


def compute_document_hash(document: PDFDocument, hash_len: int = 12) -> str:
    """Compute a stable, deterministic SHA-256 hash representing a document.

    Combines the document filename, page numbers, and page text contents to
    guarantee that identical documents yield identical hashes, while content
    modifications alter the hash.

    Args:
        document: The source PDFDocument instance.
        hash_len: Length of the returned hexadecimal hash prefix (default: 12).

    Returns:
        Hexadecimal hash string representing the document.
    """
    hasher = hashlib.sha256()
    hasher.update(document.filename.encode("utf-8"))
    for page in document.pages:
        hasher.update(f"|p{page.page_number}|{page.text}".encode("utf-8"))
    return hasher.hexdigest()[:hash_len]


def chunk_document(
    document: PDFDocument,
    chunk_size: int = 400,
    overlap: int = 60,
    encoding_name: str = "cl100k_base",
    clean: bool = True,
) -> list[TextChunk]:
    """Partition a PDF document into token-bounded, page-isolated chunks.

    Chunks are produced independently per page using a sliding token window.
    Content is never merged across page boundaries, ensuring strict, unambiguous
    page attribution for downstream claim verification and citations.

    Args:
        document: PDFDocument instance holding extracted pages and metadata.
        chunk_size: Maximum token count per chunk (must be positive integer).
        overlap: Token overlap between consecutive chunks on the same page
            (must be non-negative and strictly smaller than chunk_size).
        encoding_name: Tiktoken BPE encoding name (default: "cl100k_base").
        clean: Whether to apply text cleaning and Unicode NFC normalization
            before tokenization (default: True).

    Returns:
        List of TextChunk instances ordered by page number and chunk index.

    Raises:
        ValueError: If chunk_size or overlap parameter constraints are violated.
        TypeError: If document is not a PDFDocument instance.
    """
    if not isinstance(document, PDFDocument):
        raise TypeError(f"Expected document to be an instance of PDFDocument, got {type(document).__name__}")

    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size}")

    if not isinstance(overlap, int) or overlap < 0:
        raise ValueError(f"overlap must be a non-negative integer, got {overlap}")

    if overlap >= chunk_size:
        raise ValueError(f"overlap ({overlap}) must be strictly smaller than chunk_size ({chunk_size})")

    encoding = tiktoken.get_encoding(encoding_name)
    doc_hash = compute_document_hash(document)
    step = chunk_size - overlap

    logger.info(
        f"Chunking document '{document.filename}' (pages: {document.total_pages}, "
        f"chunk_size: {chunk_size}, overlap: {overlap}, hash: {doc_hash})"
    )

    all_chunks: list[TextChunk] = []

    for page in document.pages:
        raw_text = page.text
        if not raw_text or not raw_text.strip():
            logger.debug(f"Skipping empty or whitespace-only page {page.page_number} in '{document.filename}'.")
            continue

        text_to_chunk = clean_text(raw_text) if clean else raw_text
        if not text_to_chunk or not text_to_chunk.strip():
            logger.debug(f"Page {page.page_number} yielded empty text after cleaning; skipping.")
            continue

        # Encode text to tokens deterministically (allowing special tokens as plain text)
        tokens = encoding.encode(text_to_chunk, disallowed_special=())
        total_tokens = len(tokens)

        if total_tokens == 0:
            continue

        # Single chunk fits on page
        if total_tokens <= chunk_size:
            chunk_text = encoding.decode(tokens)
            chunk_id = f"{doc_hash}_{page.page_number}_0"
            all_chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    doc_hash=doc_hash,
                    filename=document.filename,
                    page_number=page.page_number,
                    chunk_index=0,
                    text=chunk_text,
                    token_count=total_tokens,
                    total_pages=document.total_pages,
                )
            )
            continue

        # Multi-chunk sliding window on this page
        start = 0
        chunk_index = 0

        while start < total_tokens:
            end = min(start + chunk_size, total_tokens)
            window_tokens = tokens[start:end]
            chunk_text = encoding.decode(window_tokens)
            chunk_id = f"{doc_hash}_{page.page_number}_{chunk_index}"

            all_chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    doc_hash=doc_hash,
                    filename=document.filename,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    text=chunk_text,
                    token_count=len(window_tokens),
                    total_pages=document.total_pages,
                )
            )

            chunk_index += 1
            if end == total_tokens:
                break
            start += step

    logger.info(
        f"Completed chunking for '{document.filename}': generated {len(all_chunks)} chunks "
        f"across {document.total_pages} pages."
    )
    return all_chunks


def chunk_pages(
    pages: list[PDFPage],
    filename: str = "document.pdf",
    total_pages: Optional[int] = None,
    chunk_size: int = 400,
    overlap: int = 60,
    encoding_name: str = "cl100k_base",
    clean: bool = True,
) -> list[TextChunk]:
    """Convenience helper to chunk a list of PDFPage objects directly.

    Args:
        pages: List of PDFPage instances.
        filename: Basename of the originating file.
        total_pages: Optional total page count (defaults to len(pages)).
        chunk_size: Maximum token count per chunk.
        overlap: Token overlap between consecutive chunks.
        encoding_name: Tiktoken encoding name.
        clean: Whether to apply clean_text before chunking.

    Returns:
        List of TextChunk instances.
    """
    tot_pages = total_pages if total_pages is not None else len(pages)
    doc = PDFDocument(
        filename=filename,
        file_path=filename,
        total_pages=tot_pages,
        pages=pages,
    )
    return chunk_document(
        document=doc,
        chunk_size=chunk_size,
        overlap=overlap,
        encoding_name=encoding_name,
        clean=clean,
    )
