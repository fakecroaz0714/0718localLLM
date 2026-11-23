"""Unit tests for the text cleaning and normalization module."""

from __future__ import annotations

import unicodedata
import pytest

from src.ingestion.text_cleaner import clean_text


class TestUnicodeNormalization:
    """Tests for Unicode NFC normalization."""

    def test_combining_characters_composed_to_nfc(self) -> None:
        """Verify decomposed characters (e.g., 'e' + acute) are composed into single NFC glyphs."""
        nfd_text = "re\u0301sume\u0301"
        assert not unicodedata.is_normalized("NFC", nfd_text)

        cleaned = clean_text(nfd_text)
        assert cleaned == "résumé"
        assert unicodedata.is_normalized("NFC", cleaned)

    def test_unicode_special_spaces_normalized(self) -> None:
        """Verify non-breaking and thin spaces are converted to standard spaces."""
        text = "Word1\u00a0Word2\u2009Word3\u202fWord4"
        cleaned = clean_text(text)
        assert cleaned == "Word1 Word2 Word3 Word4"

    def test_zero_width_characters_removed(self) -> None:
        """Verify zero-width spaces and BOM marks are stripped."""
        text = "Clean\u200bText\ufeffHere"
        cleaned = clean_text(text)
        assert cleaned == "CleanTextHere"


class TestHyphenatedLineBreakRepair:
    """Tests for repairing split words while preserving known and unknown technical compounds."""

    def test_standard_split_word_repaired_retrieval(self) -> None:
        """Verify 'retriev-\\nal' -> 'retrieval'."""
        text = "This is a retriev-\nal system for document analysis."
        expected = "This is a retrieval system for document analysis."
        assert clean_text(text) == expected

    def test_unknown_technical_compound_preserved_tensor_network(self) -> None:
        """Verify unknown technical compound 'tensor-\\nnetwork' -> 'tensor-network'."""
        text = "We evaluate a tensor-\nnetwork decomposition model."
        expected = "We evaluate a tensor-network decomposition model."
        assert clean_text(text) == expected

    def test_known_compound_words_preserved_resource_aware(self) -> None:
        """Verify known compound 'resource-\\naware' -> 'resource-aware'."""
        text = "This is a resource-\naware architecture with fine-\ntuned components."
        expected = "This is a resource-aware architecture with fine-tuned components."
        assert clean_text(text) == expected

    def test_ordinary_inline_hyphenated_words_remain_unchanged(self) -> None:
        """Verify in-line hyphenated words on the same line are never altered."""
        text = (
            "The tensor-network and resource-aware models are "
            "state-of-the-art and fine-tuned for high performance."
        )
        assert clean_text(text) == text

    def test_split_word_with_trailing_spaces(self) -> None:
        """Verify hyphen followed by spaces before newline is handled."""
        text = "The informa-  \n   tion was accu-\nrate."
        expected = "The information was accurate."
        assert clean_text(text) == expected

    def test_soft_hyphen_line_break_repair(self) -> None:
        """Verify soft hyphen (\\u00ad) at line breaks is repaired."""
        text = "High per\u00ad\nformance computing."
        expected = "High performance computing."
        assert clean_text(text) == expected

    def test_additional_technical_compounds_preserved(self) -> None:
        """Verify ambiguous technical compounds preserve their hyphen."""
        samples = [
            ("quantum-\ncircuit", "quantum-circuit"),
            ("loss-\nfunction", "loss-function"),
            ("attention-\nmechanism", "attention-mechanism"),
            ("vector-\ndatabase", "vector-database"),
        ]
        for raw, expected in samples:
            assert clean_text(raw) == expected

    def test_additional_academic_split_words_repaired(self) -> None:
        """Verify common academic split words are merged correctly."""
        samples = [
            ("docu-\nment", "document"),
            ("experi-\nment", "experiment"),
            ("approxi-\nmate", "approximate"),
            ("algo-\nrithm", "algorithm"),
            ("disprov-\ned", "disproved"),
            ("str-\ning", "string"),
        ]
        for raw, expected in samples:
            assert clean_text(raw) == expected


class TestWhitespaceCleanup:
    """Tests for normalizing spaces, tabs, and newlines."""

    def test_repeated_spaces_and_tabs_collapsed(self) -> None:
        """Verify consecutive spaces and tabs collapse to a single space."""
        text = "Text   with    multiple   spaces\tand\t\ttabs."
        expected = "Text with multiple spaces and tabs."
        assert clean_text(text) == expected

    def test_blank_line_cleanup_preserves_paragraph_boundaries(self) -> None:
        """Verify excessive blank lines collapse to standard paragraph break (\\n\\n)."""
        text = "Paragraph 1.\n\n\n\n\n\nParagraph 2."
        expected = "Paragraph 1.\n\nParagraph 2."
        assert clean_text(text) == expected

    def test_leading_and_trailing_whitespace_stripped(self) -> None:
        """Verify leading and trailing whitespace are trimmed."""
        text = "   \n\t  Surrounding whitespace string.   \t\n  "
        expected = "Surrounding whitespace string."
        assert clean_text(text) == expected

    def test_single_newlines_preserved(self) -> None:
        """Verify single line breaks between consecutive lines are preserved."""
        text = "Line 1.\nLine 2.\nLine 3."
        assert clean_text(text) == text


class TestSafeInputHandling:
    """Tests for edge cases, non-string inputs, and empty strings."""

    def test_empty_string_returns_empty(self) -> None:
        """Verify empty string returns empty string."""
        assert clean_text("") == ""

    def test_whitespace_only_string_returns_empty(self) -> None:
        """Verify whitespace-only string returns empty string."""
        assert clean_text("   \n\t\n   ") == ""

    def test_non_string_input_raises_type_error(self) -> None:
        """Verify non-string inputs raise TypeError."""
        for invalid_val in [None, 123, 45.6, ["text"], {"key": "val"}, True]:
            with pytest.raises(TypeError, match="Input text must be a string"):
                clean_text(invalid_val)  # type: ignore[arg-type]

    def test_idempotent_cleaning(self) -> None:
        """Verify running clean_text multiple times produces identical output."""
        text = "  A complex  retriev-\nal   string   with   tensor-\nnetwork.  "
        cleaned_once = clean_text(text)
        cleaned_twice = clean_text(cleaned_once)
        assert cleaned_once == cleaned_twice
        assert "retrieval" in cleaned_once
        assert "tensor-network" in cleaned_once


class TestMultilingualAndScientificContent:
    """Tests ensuring non-English scripts, math symbols, and punctuation are preserved."""

    def test_multilingual_text_preserved(self) -> None:
        """Verify various non-English languages are not damaged."""
        multilingual_samples = [
            "German: Rückkopplung, Überwachung und künstliche Intelligenz.",
            "French: L'ingénierie des données et la vérification des faits.",
            "Spanish: Modelos de lenguaje y extracción de información según el contexto.",
            "Chinese: 自然语言处理与检索增强生成技术。",
            "Japanese: 機械学習と自然言語処理の評価。",
            "Arabic: معالجة اللغات الطبيعية واسترجاع المعلومات بدقة عالية.",
        ]
        for sample in multilingual_samples:
            assert clean_text(sample) == sample

    def test_mathematical_notation_and_symbols_preserved(self) -> None:
        """Verify mathematical formulas, Greek letters, and logic symbols are preserved."""
        math_text = "∑_{i=1}^n x_i ≤ 100 ± 5, ∀x ∈ ℝ: α + β = γ, E = mc², f(x) → y ≠ 0"
        assert clean_text(math_text) == math_text

    def test_punctuation_and_quotes_preserved(self) -> None:
        """Verify typographic quotes, dashes, and standard punctuation are preserved."""
        punct_text = "“Smart quotes”, ‘single quotes’, «guillemets», em—dash, en–dash, and arrows (→, ↔)."
        assert clean_text(punct_text) == punct_text
