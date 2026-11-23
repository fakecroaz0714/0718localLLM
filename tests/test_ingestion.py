"""Tests for PDF ingestion and page-level extraction."""

from __future__ import annotations

from pathlib import Path

import pytest

try:
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf

from src.ingestion.pdf_loader import (
    PDFDocument,
    PDFInvalidError,
    PDFLoader,
    PDFNotFoundError,
    PDFPage,
    PDFPasswordProtectedError,
    load_pdf,
)


def create_sample_pdf(file_path: Path, pages_content: list[str]) -> Path:
    """Helper to programmatically create a multi-page PDF with custom page text."""
    doc = pymupdf.open()
    for content in pages_content:
        page = doc.new_page(width=595, height=842)  # Standard A4
        if content:
            page.insert_text((50, 72), content, fontsize=12)
    doc.save(str(file_path))
    doc.close()
    return file_path


def create_encrypted_pdf(file_path: Path, content: str, password: str) -> Path:
    """Helper to programmatically create an AES-256 encrypted PDF."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 72), content, fontsize=12)
    doc.save(
        str(file_path),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw=password,
        owner_pw="master_admin_password",
    )
    doc.close()
    return file_path


class TestPDFLoaderValidExtraction:
    """Test suite for valid PDF extraction workflows."""

    def test_valid_pdf_multi_page_extraction(self, tmp_path: Path) -> None:
        """Verify extraction of multi-page PDF with accurate text and structure."""
        pdf_file = tmp_path / "valid_document.pdf"
        page_texts = [
            "AEG-RAG Project Overview: Adaptive Retrieval and Evidence Verification.",
            "Chapter 2: Resource-Aware Scheduling on Apple Silicon M4.",
            "Chapter 3: Claim-Level Natural Language Inference.",
        ]
        create_sample_pdf(pdf_file, page_texts)

        loader = PDFLoader()
        doc = loader.load(pdf_file)

        assert isinstance(doc, PDFDocument)
        assert doc.filename == "valid_document.pdf"
        assert doc.file_path == str(pdf_file.resolve())
        assert doc.total_pages == 3
        assert len(doc.pages) == 3
        assert doc.has_scanned_pages is False
        assert doc.scanned_page_numbers == []

        for idx, expected_text in enumerate(page_texts):
            page = doc.pages[idx]
            assert isinstance(page, PDFPage)
            assert expected_text in page.text
            assert page.is_scanned is False
            assert page.char_count > 0

    def test_correct_1_based_page_numbering(self, tmp_path: Path) -> None:
        """Verify that page numbering strictly starts at 1 and increases monotonically."""
        pdf_file = tmp_path / "numbered_doc.pdf"
        page_texts = [f"Content of page {i}" for i in range(1, 6)]
        create_sample_pdf(pdf_file, page_texts)

        doc = load_pdf(pdf_file)

        assert doc.total_pages == 5
        for idx, page in enumerate(doc.pages):
            expected_page_num = idx + 1
            assert page.page_number == expected_page_num
            assert page.total_pages == 5
            assert f"page {expected_page_num}" in page.text

    def test_convenience_function_load_pdf(self, tmp_path: Path) -> None:
        """Verify functional load_pdf interface behaves identically to class method."""
        pdf_file = tmp_path / "test_func.pdf"
        create_sample_pdf(pdf_file, ["Functional test content."])

        doc = load_pdf(pdf_file)
        assert doc.total_pages == 1
        assert "Functional test content." in doc.pages[0].text


class TestPDFLoaderEmptyAndScannedPages:
    """Test suite for empty pages, scanned detection, and zero-page-drop policy."""

    def test_empty_pages_detected_and_not_discarded(self, tmp_path: Path) -> None:
        """Verify empty pages are flagged as scanned while strictly preserving 1-based indexing."""
        pdf_file = tmp_path / "mixed_scanned_doc.pdf"
        # Page 1: text, Page 2: blank, Page 3: text, Page 4: whitespace only
        pages_content = [
            "Page 1 has valid text.",
            "",
            "Page 3 has valid text.",
            "   \n\t  ",
        ]
        create_sample_pdf(pdf_file, pages_content)

        loader = PDFLoader(min_char_threshold=5)
        doc = loader.load(pdf_file)

        # Ensure no pages were discarded
        assert doc.total_pages == 4
        assert len(doc.pages) == 4

        # Page 1: valid
        assert doc.pages[0].page_number == 1
        assert doc.pages[0].is_scanned is False
        assert "Page 1" in doc.pages[0].text

        # Page 2: empty -> flagged
        assert doc.pages[1].page_number == 2
        assert doc.pages[1].is_scanned is True

        # Page 3: valid
        assert doc.pages[2].page_number == 3
        assert doc.pages[2].is_scanned is False
        assert "Page 3" in doc.pages[2].text

        # Page 4: whitespace only -> flagged
        assert doc.pages[3].page_number == 4
        assert doc.pages[3].is_scanned is True

        # Document level summary
        assert doc.has_scanned_pages is True
        assert doc.scanned_page_numbers == [2, 4]

    def test_all_pages_scanned_flag(self, tmp_path: Path) -> None:
        """Verify handling of documents with completely blank/scanned pages."""
        pdf_file = tmp_path / "completely_blank.pdf"
        create_sample_pdf(pdf_file, ["", ""])

        doc = load_pdf(pdf_file)
        assert doc.total_pages == 2
        assert doc.has_scanned_pages is True
        assert doc.scanned_page_numbers == [1, 2]
        assert all(p.is_scanned for p in doc.pages)


class TestPDFLoaderExceptionsAndSecurity:
    """Test suite for error conditions, corrupted files, and encryption."""

    def test_missing_pdf_file_raises_not_found(self, tmp_path: Path) -> None:
        """Verify PDFNotFoundError is raised when file does not exist."""
        non_existent = tmp_path / "ghost_file.pdf"
        loader = PDFLoader()

        with pytest.raises(PDFNotFoundError, match="PDF file does not exist"):
            loader.load(non_existent)

    def test_invalid_corrupted_file_raises_invalid_error(self, tmp_path: Path) -> None:
        """Verify PDFInvalidError is raised for non-PDF or corrupt binary content."""
        corrupt_file = tmp_path / "corrupt.pdf"
        corrupt_file.write_bytes(b"NON_PDF_GARBAGE_CONTENT_HEADER_XYZ")

        loader = PDFLoader()
        with pytest.raises(PDFInvalidError, match="Corrupted or invalid PDF file"):
            loader.load(corrupt_file)

    def test_zero_byte_file_raises_invalid_error(self, tmp_path: Path) -> None:
        """Verify PDFInvalidError is raised for an empty 0-byte file."""
        empty_file = tmp_path / "zero_bytes.pdf"
        empty_file.touch()

        loader = PDFLoader()
        with pytest.raises(PDFInvalidError, match="PDF file is empty \\(0 bytes\\)"):
            loader.load(empty_file)

    def test_password_protected_pdf_without_password_raises(self, tmp_path: Path) -> None:
        """Verify PDFPasswordProtectedError is raised when no password is provided for encrypted PDF."""
        encrypted_file = tmp_path / "secret.pdf"
        create_encrypted_pdf(encrypted_file, "Classified research data.", password="secret_key_42")

        loader = PDFLoader()
        with pytest.raises(PDFPasswordProtectedError, match="is password-protected and requires a password"):
            loader.load(encrypted_file)

    def test_password_protected_pdf_with_wrong_password_raises(self, tmp_path: Path) -> None:
        """Verify PDFPasswordProtectedError is raised when an incorrect password is provided."""
        encrypted_file = tmp_path / "secret_wrong.pdf"
        create_encrypted_pdf(encrypted_file, "Classified research data.", password="secret_key_42")

        loader = PDFLoader()
        with pytest.raises(PDFPasswordProtectedError, match="Incorrect password provided"):
            loader.load(encrypted_file, password="wrong_password")

    def test_password_protected_pdf_with_correct_password_succeeds(self, tmp_path: Path) -> None:
        """Verify successful decryption and text extraction when correct password is provided."""
        encrypted_file = tmp_path / "secret_auth.pdf"
        create_encrypted_pdf(encrypted_file, "Classified research data.", password="secret_key_42")

        loader = PDFLoader()
        doc = loader.load(encrypted_file, password="secret_key_42")

        assert doc.total_pages == 1
        assert "Classified research data." in doc.pages[0].text
        assert doc.pages[0].page_number == 1


class TestPDFDocumentSerialization:
    """Test suite for dictionary conversion and records export."""

    def test_document_to_dict_and_to_records(self, tmp_path: Path) -> None:
        """Verify JSON/dictionary serialization structures."""
        pdf_file = tmp_path / "serialize.pdf"
        create_sample_pdf(pdf_file, ["Record content on Page 1."])

        doc = load_pdf(pdf_file)
        data = doc.to_dict()

        assert data["filename"] == "serialize.pdf"
        assert data["total_pages"] == 1
        assert len(data["pages"]) == 1
        assert data["pages"][0]["page_number"] == 1
        assert "Record content" in data["pages"][0]["text"]

        records = doc.to_records()
        assert isinstance(records, list)
        assert len(records) == 1
        assert records[0]["filename"] == "serialize.pdf"
        assert records[0]["page_number"] == 1
