"""Unit tests for token-bounded, page-isolated document chunking."""

from __future__ import annotations

import os
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import tiktoken

from src.ingestion.chunker import (
    TextChunk,
    chunk_document,
    chunk_pages,
    compute_document_hash,
)
from src.ingestion.pdf_loader import PDFDocument, PDFPage

# Ensure local offline cache is picked up for test runs
_workspace_cache = Path(__file__).resolve().parent.parent / ".cache" / "tiktoken"
if _workspace_cache.exists():
    os.environ["TIKTOKEN_CACHE_DIR"] = str(_workspace_cache)


def _make_document(pages_content: list[str], filename: str = "test_doc.pdf") -> PDFDocument:
    """Helper to construct a mock PDFDocument from text contents."""
    pages = [
        PDFPage(
            filename=filename,
            total_pages=len(pages_content),
            page_number=idx + 1,
            text=content,
            is_scanned=len(content.strip()) < 5,
            char_count=len(content),
        )
        for idx, content in enumerate(pages_content)
    ]
    return PDFDocument(
        filename=filename,
        file_path=f"/mock/{filename}",
        total_pages=len(pages_content),
        pages=pages,
    )


class TestChunkerBasicFunctionality:
    """Tests for core chunking behavior, sizing, and single vs multi-chunk generation."""

    def test_short_single_page_produces_one_chunk(self) -> None:
        """Verify that text shorter than chunk_size produces exactly one chunk."""
        doc = _make_document(["AEG-RAG Project: Resource-Aware Adaptive Retrieval."])
        chunks = chunk_document(doc, chunk_size=400, overlap=60)

        assert len(chunks) == 1
        chunk = chunks[0]
        assert isinstance(chunk, TextChunk)
        assert chunk.page_number == 1
        assert chunk.chunk_index == 0
        assert chunk.total_pages == 1
        assert chunk.token_count <= 400
        assert "AEG-RAG Project" in chunk.text
        assert chunk.chunk_id == f"{chunk.doc_hash}_1_0"

    def test_long_page_produces_multiple_chunks(self) -> None:
        """Verify that a page with tokens exceeding chunk_size produces multiple overlapping chunks."""
        # Repeat sentence to exceed 200 tokens
        sentence = "Adaptive retrieval dynamically switches between BM25, FAISS, and MiniLM reranker. "
        long_content = sentence * 40  # ~440 tokens
        doc = _make_document([long_content])

        chunks = chunk_document(doc, chunk_size=150, overlap=30)
        assert len(chunks) > 1

        for idx, chunk in enumerate(chunks):
            assert chunk.chunk_index == idx
            assert chunk.page_number == 1
            assert chunk.token_count <= 150
            assert chunk.chunk_id == f"{chunk.doc_hash}_1_{idx}"

    def test_every_chunk_within_configured_token_limit(self) -> None:
        """Verify that no chunk exceeds the specified chunk_size."""
        enc = tiktoken.get_encoding("cl100k_base")
        sentence = "Resource-aware claim verification on Apple Silicon M4 with unified memory. "
        doc = _make_document([sentence * 60])

        chunk_size = 120
        chunks = chunk_document(doc, chunk_size=chunk_size, overlap=25)

        for chunk in chunks:
            tokens = enc.encode(chunk.text)
            assert len(tokens) <= chunk_size
            assert chunk.token_count <= chunk_size


class TestChunkerSlidingWindowAndOverlap:
    """Tests for sliding window mechanics and exact token overlap."""

    def test_consecutive_chunks_have_expected_token_overlap(self) -> None:
        """Verify that consecutive chunks on the same page overlap by the specified token count."""
        enc = tiktoken.get_encoding("cl100k_base")
        # Build text with predictable sequential words
        words = [f"token{i}" for i in range(300)]
        doc = _make_document([" ".join(words)])

        chunk_size = 100
        overlap = 30
        chunks = chunk_document(doc, chunk_size=chunk_size, overlap=overlap, clean=False)

        assert len(chunks) >= 3

        for i in range(len(chunks) - 1):
            c1_tokens = enc.encode(chunks[i].text)
            c2_tokens = enc.encode(chunks[i + 1].text)

            # End of chunk i should match start of chunk i+1
            c1_tail = c1_tokens[-overlap:]
            c2_head = c2_tokens[:overlap]
            assert c1_tail == c2_head, f"Mismatch in overlap between chunk {i} and {i+1}"

    def test_text_content_not_silently_truncated(self) -> None:
        """Verify that the first and last tokens of a long page are preserved."""
        words = ["FIRST_SPECIAL_TOKEN"] + [f"word{i}" for i in range(350)] + ["LAST_SPECIAL_TOKEN"]
        doc = _make_document([" ".join(words)])

        chunks = chunk_document(doc, chunk_size=120, overlap=20, clean=False)

        assert "FIRST_SPECIAL_TOKEN" in chunks[0].text
        assert "LAST_SPECIAL_TOKEN" in chunks[-1].text


class TestChunkerPageIsolation:
    """Tests guaranteeing that chunks never cross PDF page boundaries."""

    def test_chunking_never_crosses_page_boundaries(self) -> None:
        """Verify strict isolation of chunks per source page."""
        p1_text = "Page 1: Ingestion and PDF parsing pipeline."
        p2_text = "Page 2: Vector store dual-indexing with FAISS and BM25."
        p3_text = "Page 3: Atomic claim verification with NLI."
        doc = _make_document([p1_text, p2_text, p3_text])

        chunks = chunk_document(doc, chunk_size=400, overlap=60)
        assert len(chunks) == 3

        # Chunk for page 1 must only have page 1 text
        assert chunks[0].page_number == 1
        assert "Page 1" in chunks[0].text
        assert "Page 2" not in chunks[0].text

        # Chunk for page 2 must only have page 2 text
        assert chunks[1].page_number == 2
        assert "Page 2" in chunks[1].text
        assert "Page 1" not in chunks[1].text

        # Chunk for page 3 must only have page 3 text
        assert chunks[2].page_number == 3
        assert "Page 3" in chunks[2].text
        assert "Page 1" not in chunks[2].text

    def test_chunk_indices_restart_on_each_page(self) -> None:
        """Verify that chunk_index restarts at 0 on every distinct page."""
        long_content = "AEG-RAG modular pipeline test sentence for multi-chunk page verification. " * 30
        doc = _make_document([long_content, long_content])

        chunks = chunk_document(doc, chunk_size=100, overlap=20)

        p1_chunks = [c for c in chunks if c.page_number == 1]
        p2_chunks = [c for c in chunks if c.page_number == 2]

        assert len(p1_chunks) > 1
        assert len(p2_chunks) > 1

        assert [c.chunk_index for c in p1_chunks] == list(range(len(p1_chunks)))
        assert [c.chunk_index for c in p2_chunks] == list(range(len(p2_chunks)))

    def test_page_numbers_remain_1_based(self) -> None:
        """Verify page numbers remain strictly 1-based across chunks."""
        doc = _make_document(["Page A", "Page B", "Page C"])
        chunks = chunk_document(doc)

        assert [c.page_number for c in chunks] == [1, 2, 3]


class TestChunkerEmptyAndWhitespacePages:
    """Tests for graceful handling of empty or blank pages."""

    def test_empty_pages_do_not_produce_empty_chunks(self) -> None:
        """Verify empty pages are skipped and zero empty chunks are generated."""
        doc = _make_document(["Content on Page 1.", "", "Content on Page 3."])
        chunks = chunk_document(doc)

        assert len(chunks) == 2
        assert chunks[0].page_number == 1
        assert chunks[1].page_number == 3
        assert all(len(c.text.strip()) > 0 for c in chunks)

    def test_whitespace_only_pages_handled_safely(self) -> None:
        """Verify whitespace-only pages are cleanly skipped."""
        doc = _make_document(["   \n\t\n   ", "Valid content."])
        chunks = chunk_document(doc)

        assert len(chunks) == 1
        assert chunks[0].page_number == 2

    def test_page_empty_after_cleaning_skipped(self) -> None:
        """Verify pages containing only zero-width or formatting artifacts are skipped."""
        doc = _make_document(["\u200b\u200c\ufeff", "Page 2 valid content."])
        chunks = chunk_document(doc)

        assert len(chunks) == 1
        assert chunks[0].page_number == 2


class TestChunkerHashingAndDeterminism:
    """Tests for deterministic SHA-256 document hashing and chunk IDs."""

    def test_chunk_ids_deterministic_across_repeated_runs(self) -> None:
        """Verify repeated chunking of the same document produces identical IDs and text."""
        doc = _make_document(["Deterministic chunking test content."] * 3)

        run1 = chunk_document(doc, chunk_size=200, overlap=30)
        run2 = chunk_document(doc, chunk_size=200, overlap=30)

        assert len(run1) == len(run2)
        for c1, c2 in zip(run1, run2):
            assert c1.chunk_id == c2.chunk_id
            assert c1.doc_hash == c2.doc_hash
            assert c1.text == c2.text
            assert c1.token_count == c2.token_count

    def test_different_document_content_produces_different_hashes(self) -> None:
        """Verify distinct document content produces distinct SHA-256 hashes."""
        doc_a = _make_document(["Content of architecture A."])
        doc_b = _make_document(["Content of architecture B."])

        hash_a = compute_document_hash(doc_a)
        hash_b = compute_document_hash(doc_b)

        assert hash_a != hash_b
        chunks_a = chunk_document(doc_a)
        chunks_b = chunk_document(doc_b)
        assert chunks_a[0].doc_hash != chunks_b[0].doc_hash


class TestChunkerValidationAndErrors:
    """Tests for parameter validation and error handling."""

    def test_invalid_chunk_size_raises_value_error(self) -> None:
        """Verify non-positive chunk_size raises ValueError."""
        doc = _make_document(["Test"])
        with pytest.raises(ValueError, match="chunk_size must be a positive integer"):
            chunk_document(doc, chunk_size=0)
        with pytest.raises(ValueError, match="chunk_size must be a positive integer"):
            chunk_document(doc, chunk_size=-50)

    def test_invalid_overlap_raises_value_error(self) -> None:
        """Verify negative overlap or overlap >= chunk_size raises ValueError."""
        doc = _make_document(["Test"])
        with pytest.raises(ValueError, match="overlap must be a non-negative integer"):
            chunk_document(doc, chunk_size=100, overlap=-1)
        with pytest.raises(ValueError, match="strictly smaller than chunk_size"):
            chunk_document(doc, chunk_size=100, overlap=100)
        with pytest.raises(ValueError, match="strictly smaller than chunk_size"):
            chunk_document(doc, chunk_size=100, overlap=150)

    def test_invalid_document_type_raises_type_error(self) -> None:
        """Verify passing non-PDFDocument raises TypeError."""
        with pytest.raises(TypeError, match="Expected document to be an instance of PDFDocument"):
            chunk_document("not_a_doc")  # type: ignore[arg-type]

    def test_text_chunk_is_immutable(self) -> None:
        """Verify TextChunk dataclass is frozen and immutable."""
        chunk = TextChunk(
            chunk_id="test_id",
            doc_hash="hash123",
            filename="file.pdf",
            page_number=1,
            chunk_index=0,
            text="chunk text",
            token_count=2,
            total_pages=1,
        )
        with pytest.raises(FrozenInstanceError):
            chunk.text = "modified text"  # type: ignore[misc]

    def test_text_chunk_to_dict(self) -> None:
        """Verify to_dict serialization of TextChunk."""
        chunk = TextChunk(
            chunk_id="h123_1_0",
            doc_hash="h123",
            filename="file.pdf",
            page_number=1,
            chunk_index=0,
            text="sample text",
            token_count=2,
            total_pages=5,
        )
        data = chunk.to_dict()
        assert data["chunk_id"] == "h123_1_0"
        assert data["doc_hash"] == "h123"
        assert data["page_number"] == 1
        assert data["chunk_index"] == 0
        assert data["token_count"] == 2
        assert data["total_pages"] == 5

    def test_convenience_function_chunk_pages(self) -> None:
        """Verify chunk_pages functional wrapper works as expected."""
        pages = [
            PDFPage(filename="f.pdf", total_pages=1, page_number=1, text="Direct page test.", char_count=17)
        ]
        chunks = chunk_pages(pages, filename="f.pdf")
        assert len(chunks) == 1
        assert chunks[0].filename == "f.pdf"
        assert "Direct page test." in chunks[0].text


class TestSpecialTokenPreservation:
    """Tests verifying that literal special-token strings are chunked cleanly without errors."""

    def test_special_tokens_do_not_raise_and_are_preserved(self) -> None:
        """Verify text containing literal tokens like <|endoftext|> is chunked and preserved."""
        special_text = "Text with <|endoftext|> and <|fim_prefix|> tokens in technical passages."
        doc = _make_document([special_text], filename="special_tokens.pdf")
        chunks = chunk_document(doc)
        assert len(chunks) == 1
        assert "<|endoftext|>" in chunks[0].text
        assert "<|fim_prefix|>" in chunks[0].text

    def test_special_tokens_chunk_id_determinism(self) -> None:
        """Verify chunk IDs and hashes are deterministic when special tokens are present."""
        special_text = "Sample LLM code with <|endoftext|> token."
        doc1 = _make_document([special_text], filename="doc_special.pdf")
        doc2 = _make_document([special_text], filename="doc_special.pdf")
        chunks1 = chunk_document(doc1)
        chunks2 = chunk_document(doc2)
        assert chunks1[0].chunk_id == chunks2[0].chunk_id
        assert chunks1[0].doc_hash == chunks2[0].doc_hash
        assert chunks1[0].text == chunks2[0].text
