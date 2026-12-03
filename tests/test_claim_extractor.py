"""Unit tests for Phase 7A Atomic Claim Extraction (src/verification/claim_extractor.py).

Verifies deterministic extraction of atomic propositions, compound sentence splitting,
citation preservation and association, protection of abbreviations, decimals, and technical
identifiers, safe handling of truncated/thinking outputs, and verifiability classification.
"""

from __future__ import annotations

import pytest

from src.generation.generator import GroundedGenerationResult
from src.generation.prompt_builder import SourceReference
from src.verification.claim_extractor import (
    AtomicClaim,
    ClaimExtractor,
)


@pytest.fixture
def extractor() -> ClaimExtractor:
    return ClaimExtractor()


# ---------------------------------------------------------------------------
# 1. Simple Factual Sentences & Citations
# ---------------------------------------------------------------------------


def test_extract_simple_factual_sentence(extractor: ClaimExtractor) -> None:
    text = "FAISS provides efficient similarity search over dense vector embeddings [S1]."
    claims = extractor.extract_claims(text)

    assert len(claims) == 1
    c = claims[0]
    assert isinstance(c, AtomicClaim)
    assert c.claim_id == "claim_0_0"
    assert c.text == "FAISS provides efficient similarity search over dense vector embeddings."
    assert c.source_citations == ["S1"]
    assert c.sentence_index == 0
    assert c.claim_index == 0
    assert c.is_verifiable is True
    assert c.extraction_method == "atomic_sentence"
    assert c.original_sentence == text


def test_extract_multiple_factual_sentences(extractor: ClaimExtractor) -> None:
    text = (
        "FAISS provides efficient similarity search [S1]. "
        "Apple Silicon MPS accelerates machine learning workloads [S2]."
    )
    claims = extractor.extract_claims(text)

    assert len(claims) == 2
    assert claims[0].text == "FAISS provides efficient similarity search."
    assert claims[0].source_citations == ["S1"]
    assert claims[0].sentence_index == 0
    assert claims[0].claim_index == 0

    assert claims[1].text == "Apple Silicon MPS accelerates machine learning workloads."
    assert claims[1].source_citations == ["S2"]
    assert claims[1].sentence_index == 1
    assert claims[1].claim_index == 1


# ---------------------------------------------------------------------------
# 2. Compound Sentence Splitting
# ---------------------------------------------------------------------------


def test_extract_compound_sentence_conjunction(extractor: ClaimExtractor) -> None:
    text = (
        "FAISS IndexFlatIP executes brute-force search [S1], "
        "and it computes exact cosine similarities without quantization error [S1]."
    )
    claims = extractor.extract_claims(text)

    assert len(claims) == 2
    assert claims[0].sentence_index == 0
    assert claims[0].claim_index == 0
    assert "FAISS IndexFlatIP executes brute-force search" in claims[0].text
    assert claims[0].source_citations == ["S1"]

    assert claims[1].sentence_index == 0
    assert claims[1].claim_index == 1
    assert "computes exact cosine similarities" in claims[1].text
    assert claims[1].source_citations == ["S1"]


def test_extract_compound_sentence_semicolon(extractor: ClaimExtractor) -> None:
    text = "FAISS handles dense vector retrieval [S1]; BM25 handles sparse lexical retrieval [S2]."
    claims = extractor.extract_claims(text)

    assert len(claims) == 2
    assert claims[0].extraction_method == "semicolon_clause"
    assert "FAISS handles dense vector retrieval" in claims[0].text
    assert claims[0].source_citations == ["S1"]

    assert claims[1].extraction_method == "semicolon_clause"
    assert "BM25 handles sparse lexical retrieval" in claims[1].text
    assert claims[1].source_citations == ["S2"]


def test_extract_contrastive_clauses(extractor: ClaimExtractor) -> None:
    text = (
        "IndexFlatIP performs exact brute-force search [S1], "
        "while IndexIVFFlat uses inverted file indexing for approximate search [S2]."
    )
    claims = extractor.extract_claims(text)

    assert len(claims) == 2
    assert "IndexFlatIP performs exact brute-force search" in claims[0].text
    assert claims[0].source_citations == ["S1"]
    assert "IndexIVFFlat uses inverted file indexing" in claims[1].text
    assert claims[1].source_citations == ["S2"]


def test_compound_noun_not_incorrectly_split(extractor: ClaimExtractor) -> None:
    # "CPU and GPU" is a compound noun phrase, not a compound sentence
    text = "Unified memory allows the CPU and GPU to access shared physical memory [S1]."
    claims = extractor.extract_claims(text)

    assert len(claims) == 1
    assert "CPU and GPU" in claims[0].text
    assert claims[0].extraction_method == "atomic_sentence"


# ---------------------------------------------------------------------------
# 3. Citation Preservation and Association
# ---------------------------------------------------------------------------


def test_citation_provenance_scenario_a_only_second_clause_cited(extractor: ClaimExtractor) -> None:
    """Scenario A: FAISS supports dense retrieval, and BM25 supports sparse retrieval [S2].

    Clause 1 has [], Clause 2 has ['S2']. Clause 1 must NOT inherit ['S2'].
    """
    text = "FAISS supports dense retrieval, and BM25 supports sparse retrieval [S2]."
    claims = extractor.extract_claims(text)

    assert len(claims) == 2
    assert claims[0].text == "FAISS supports dense retrieval."
    assert claims[0].source_citations == []
    assert claims[0].sentence_index == 0
    assert claims[0].claim_index == 0

    assert claims[1].text == "BM25 supports sparse retrieval."
    assert claims[1].source_citations == ["S2"]
    assert claims[1].sentence_index == 0
    assert claims[1].claim_index == 1


def test_citation_provenance_scenario_b_both_clauses_cited(extractor: ClaimExtractor) -> None:
    """Scenario B: FAISS supports dense retrieval [S1], and BM25 supports sparse retrieval [S2].

    Clause 1 has ['S1'], Clause 2 has ['S2'].
    """
    text = "FAISS supports dense retrieval [S1], and BM25 supports sparse retrieval [S2]."
    claims = extractor.extract_claims(text)

    assert len(claims) == 2
    assert claims[0].text == "FAISS supports dense retrieval."
    assert claims[0].source_citations == ["S1"]

    assert claims[1].text == "BM25 supports sparse retrieval."
    assert claims[1].source_citations == ["S2"]


def test_citation_provenance_scenario_c_semicolon_only_first_clause_cited(extractor: ClaimExtractor) -> None:
    """Scenario C: FAISS supports dense retrieval [S1]; BM25 supports sparse retrieval.

    Clause 1 has ['S1'], Clause 2 has []. Clause 2 must NOT inherit ['S1'].
    """
    text = "FAISS supports dense retrieval [S1]; BM25 supports sparse retrieval."
    claims = extractor.extract_claims(text)

    assert len(claims) == 2
    assert claims[0].text == "FAISS supports dense retrieval."
    assert claims[0].source_citations == ["S1"]

    assert claims[1].text == "BM25 supports sparse retrieval."
    assert claims[1].source_citations == []


def test_citation_provenance_scenario_d_multi_citation_second_clause(extractor: ClaimExtractor) -> None:
    """Scenario D: FAISS supports dense retrieval [S1], and BM25 supports sparse retrieval [S2, S3].

    Clause 1 has ['S1'], Clause 2 has ['S2', 'S3'].
    """
    text = "FAISS supports dense retrieval [S1], and BM25 supports sparse retrieval [S2, S3]."
    claims = extractor.extract_claims(text)

    assert len(claims) == 2
    assert claims[0].text == "FAISS supports dense retrieval."
    assert claims[0].source_citations == ["S1"]

    assert claims[1].text == "BM25 supports sparse retrieval."
    assert claims[1].source_citations == ["S2", "S3"]


def test_citation_provenance_subject_augmented_clause_no_leakage(extractor: ClaimExtractor) -> None:
    """Subject-augmented second clause must NOT inherit citations from the leading subject phrase."""
    text = "FAISS builds dense inverted indices [S1], and accelerates nearest neighbor queries."
    claims = extractor.extract_claims(text)

    assert len(claims) == 2
    assert claims[0].text == "FAISS builds dense inverted indices."
    assert claims[0].source_citations == ["S1"]

    assert claims[1].extraction_method == "conjunction_clause_augmented"
    assert claims[1].text.startswith("FAISS accelerates nearest neighbor queries.")
    assert claims[1].source_citations == []


def test_citation_multiple_in_single_bracket(extractor: ClaimExtractor) -> None:
    text = "BGE embeddings map queries and passages to dense 384-dimensional vectors [S1, S2]."
    claims = extractor.extract_claims(text)

    assert len(claims) == 1
    assert claims[0].source_citations == ["S1", "S2"]


def test_citation_adjacent_brackets(extractor: ClaimExtractor) -> None:
    text = "Unified memory reduces PCIe transfer overhead on Apple Silicon [S1][S2]."
    claims = extractor.extract_claims(text)

    assert len(claims) == 1
    assert claims[0].source_citations == ["S1", "S2"]


def test_sentence_without_citation(extractor: ClaimExtractor) -> None:
    text = "Sentence without citation still extracts as an atomic claim."
    claims = extractor.extract_claims(text)

    assert len(claims) == 1
    assert claims[0].source_citations == []
    assert claims[0].is_verifiable is True


# ---------------------------------------------------------------------------
# 4. Bullet and Numbered Lists
# ---------------------------------------------------------------------------


def test_extract_bullet_list_hyphen(extractor: ClaimExtractor) -> None:
    text = (
        "- FAISS IndexFlatIP computes exact inner product [S1].\n"
        "- Apple Silicon MPS accelerates matrix multiplications [S2].\n"
        "- Reciprocal Rank Fusion combines sparse and dense rankings [S3]."
    )
    claims = extractor.extract_claims(text)

    assert len(claims) == 3
    assert claims[0].text == "FAISS IndexFlatIP computes exact inner product."
    assert claims[0].source_citations == ["S1"]
    assert claims[1].text == "Apple Silicon MPS accelerates matrix multiplications."
    assert claims[1].source_citations == ["S2"]
    assert claims[2].text == "Reciprocal Rank Fusion combines sparse and dense rankings."
    assert claims[2].source_citations == ["S3"]


def test_extract_bullet_list_symbols(extractor: ClaimExtractor) -> None:
    text = (
        "• Vector indexing operates in RAM [S1].\n"
        "* BM25 relies on inverted word frequencies [S2]."
    )
    claims = extractor.extract_claims(text)

    assert len(claims) == 2
    assert claims[0].text == "Vector indexing operates in RAM."
    assert claims[1].text == "BM25 relies on inverted word frequencies."


def test_extract_numbered_list(extractor: ClaimExtractor) -> None:
    text = (
        "1. Ingestion chunks PDF pages semantically [S1].\n"
        "2. Embedding generates dense representations [S2].\n"
        "3) Verification validates atomic claims [S3]."
    )
    claims = extractor.extract_claims(text)

    assert len(claims) == 3
    assert claims[0].text == "Ingestion chunks PDF pages semantically."
    assert claims[1].text == "Embedding generates dense representations."
    assert claims[2].text == "Verification validates atomic claims."


# ---------------------------------------------------------------------------
# 5. Decimal Numbers, Abbreviations, and Technical Identifiers
# ---------------------------------------------------------------------------


def test_decimal_numbers_do_not_split_sentence(extractor: ClaimExtractor) -> None:
    text = (
        "The model achieves a 3.14 ms median latency and 0.05% error rate [S1]. "
        "Recall at rank 10 is 99.5% for all tested queries [S2]."
    )
    claims = extractor.extract_claims(text)

    assert len(claims) == 2
    assert "3.14 ms" in claims[0].text
    assert "0.05%" in claims[0].text
    assert "99.5%" in claims[1].text


def test_abbreviations_do_not_split_sentence(extractor: ClaimExtractor) -> None:
    text = (
        "As noted by Devlin et al., e.g., in Tab. 2, the model outperforms baselines vs. prior art [S1]. "
        "Refer to Fig. 4 for architecture details [S2]."
    )
    claims = extractor.extract_claims(text)

    assert len(claims) == 2
    assert "Devlin et al." in claims[0].text
    assert "e.g." in claims[0].text
    assert "Tab. 2" in claims[0].text
    assert "vs." in claims[0].text
    assert "Fig. 4" in claims[1].text


def test_technical_identifiers_preserved(extractor: ClaimExtractor) -> None:
    text = (
        "We benchmarked `cross-encoder/ms-marco-MiniLM-L-6-v2` on Python 3.11 with v2.1 of the driver [S1]. "
        "FAISS IndexFlatIP operates without quantization [S2]."
    )
    claims = extractor.extract_claims(text)

    assert len(claims) == 2
    assert "`cross-encoder/ms-marco-MiniLM-L-6-v2`" in claims[0].text
    assert "Python 3.11" in claims[0].text
    assert "v2.1" in claims[0].text
    assert "IndexFlatIP" in claims[1].text


# ---------------------------------------------------------------------------
# 6. Markdown Headings and Structural Dividers
# ---------------------------------------------------------------------------


def test_headings_and_dividers_ignored(extractor: ClaimExtractor) -> None:
    text = (
        "# Summary of Retrieval Architecture\n\n"
        "--- \n\n"
        "FAISS provides dense search [S1].\n\n"
        "### Performance Metrics\n"
        "***\n"
        "Latency is under 50 ms [S2]."
    )
    claims = extractor.extract_claims(text)

    assert len(claims) == 2
    assert claims[0].text == "FAISS provides dense search."
    assert claims[1].text == "Latency is under 50 ms."


# ---------------------------------------------------------------------------
# 7. Truncated Answers and Unclosed Thinking Blocks
# ---------------------------------------------------------------------------


def test_unclosed_think_block_discarded(extractor: ClaimExtractor) -> None:
    text = "<think>\nLet's analyze whether FAISS IndexFlatIP is exact. Evidence chunk S1 says...\nNo answer emitted"
    claims = extractor.extract_claims(text)
    assert len(claims) == 0


def test_completed_think_block_stripped(extractor: ClaimExtractor) -> None:
    text = (
        "<think>\nEvaluating evidence S1...\n</think>\n\n"
        "FAISS IndexFlatIP performs exact similarity search [S1]."
    )
    claims = extractor.extract_claims(text)

    assert len(claims) == 1
    assert claims[0].text == "FAISS IndexFlatIP performs exact similarity search."
    assert claims[0].source_citations == ["S1"]


def test_truncated_deliberation_header_stripped(extractor: ClaimExtractor) -> None:
    text = (
        "[Truncated Answer: Response cut off at token limit]\n\n"
        "FAISS IndexFlatIP executes inner product search [S1]."
    )
    claims = extractor.extract_claims(text)

    assert len(claims) == 1
    assert claims[0].text == "FAISS IndexFlatIP executes inner product search."
    assert claims[0].is_from_truncated is True


def test_truncated_deliberation_raw_string_returns_empty(extractor: ClaimExtractor) -> None:
    """Raw truncated deliberation string must return empty claims list."""
    text = (
        "[Truncated Deliberation: Response reached token budget during reasoning "
        "before final answer was generated]\n\n"
        "Let's evaluate whether FAISS IndexFlatIP is exact. Evidence chunk S1 says..."
    )
    claims = extractor.extract_claims(text)
    assert len(claims) == 0


def test_truncated_answer_with_complete_and_incomplete_fragment(extractor: ClaimExtractor) -> None:
    """Truncated result with 1 complete sentence and 1 incomplete fragment preserves only the complete claim."""
    result = GroundedGenerationResult(
        query="Explain retrieval methods",
        answer=(
            "[Truncated Answer: Response cut off at token limit]\n\n"
            "FAISS provides dense retrieval [S1]. BM25 uses sparse"
        ),
        sources=[],
        retrieval_strategy="dense",
        retrieval_latency_ms=1.0,
        generation_latency_ms=10.0,
        model_load_latency_ms=0.0,
        total_latency_ms=11.0,
        prompt_tokens=100,
        completion_tokens=1024,
        model_name="qwen3:4b",
        done_reason="length",
        is_truncated=True,
    )
    claims = extractor.extract_claims(result)

    assert len(claims) == 1
    assert claims[0].text == "FAISS provides dense retrieval."
    assert claims[0].source_citations == ["S1"]
    assert claims[0].is_from_truncated is True


def test_truncated_answer_with_no_reliably_completed_sentence(extractor: ClaimExtractor) -> None:
    """Truncated result containing only an incomplete sentence fragment returns empty list."""
    result = GroundedGenerationResult(
        query="Explain BM25",
        answer=(
            "[Truncated Answer: Response cut off at token limit]\n\n"
            "BM25 calculates term frequencies based on"
        ),
        sources=[],
        retrieval_strategy="sparse",
        retrieval_latency_ms=1.0,
        generation_latency_ms=10.0,
        model_load_latency_ms=0.0,
        total_latency_ms=11.0,
        prompt_tokens=100,
        completion_tokens=1024,
        model_name="qwen3:4b",
        done_reason="length",
        is_truncated=True,
    )
    claims = extractor.extract_claims(result)
    assert len(claims) == 0


def test_truncated_answer_ending_on_ambiguous_abbreviation(extractor: ClaimExtractor) -> None:
    """Sentence ending on abbreviation in truncated output is conservatively rejected as ambiguous."""
    result = GroundedGenerationResult(
        query="Explain algorithms",
        answer=(
            "[Truncated Answer: Response cut off at token limit]\n\n"
            "FAISS provides dense similarity search [S1]. The system uses several methods, e.g."
        ),
        sources=[],
        retrieval_strategy="dense",
        retrieval_latency_ms=1.0,
        generation_latency_ms=10.0,
        model_load_latency_ms=0.0,
        total_latency_ms=11.0,
        prompt_tokens=100,
        completion_tokens=1024,
        model_name="qwen3:4b",
        done_reason="length",
        is_truncated=True,
    )
    claims = extractor.extract_claims(result)

    assert len(claims) == 1
    assert claims[0].text == "FAISS provides dense similarity search."
    assert claims[0].source_citations == ["S1"]
    assert claims[0].is_from_truncated is True


def test_truncated_answer_with_all_reliably_completed_sentences(extractor: ClaimExtractor) -> None:
    """Truncated result where all sentences have reliable boundaries extracts all claims with is_from_truncated=True."""
    result = GroundedGenerationResult(
        query="Explain retrieval",
        answer=(
            "[Truncated Answer: Response cut off at token limit]\n\n"
            "FAISS handles dense retrieval [S1]. BM25 handles sparse retrieval [S2]."
        ),
        sources=[],
        retrieval_strategy="hybrid",
        retrieval_latency_ms=1.0,
        generation_latency_ms=10.0,
        model_load_latency_ms=0.0,
        total_latency_ms=11.0,
        prompt_tokens=100,
        completion_tokens=1024,
        model_name="qwen3:4b",
        done_reason="length",
        is_truncated=True,
    )
    claims = extractor.extract_claims(result)

    assert len(claims) == 2
    assert claims[0].text == "FAISS handles dense retrieval."
    assert claims[0].source_citations == ["S1"]
    assert claims[0].is_from_truncated is True

    assert claims[1].text == "BM25 handles sparse retrieval."
    assert claims[1].source_citations == ["S2"]
    assert claims[1].is_from_truncated is True


def test_non_truncated_result_flags_is_from_truncated_false(extractor: ClaimExtractor) -> None:
    """Completed non-truncated results must have is_from_truncated=False."""
    result = GroundedGenerationResult(
        query="Explain FAISS",
        answer="FAISS handles dense retrieval [S1].",
        sources=[],
        retrieval_strategy="dense",
        retrieval_latency_ms=1.0,
        generation_latency_ms=10.0,
        model_load_latency_ms=0.0,
        total_latency_ms=11.0,
        prompt_tokens=100,
        completion_tokens=50,
        model_name="qwen3:4b",
        done_reason="stop",
        is_truncated=False,
    )
    claims = extractor.extract_claims(result)

    assert len(claims) == 1
    assert claims[0].text == "FAISS handles dense retrieval."
    assert claims[0].is_from_truncated is False


def test_grounded_result_truncated_deliberation_returns_empty(extractor: ClaimExtractor) -> None:
    trunc_prefix = (
        "[Truncated Deliberation: Response reached token budget during reasoning "
        "before final answer was generated]\n\nLet's analyze..."
    )
    result = GroundedGenerationResult(
        query="Test query",
        answer=trunc_prefix,
        sources=[],
        retrieval_strategy="dense",
        retrieval_latency_ms=1.0,
        generation_latency_ms=10.0,
        model_load_latency_ms=0.0,
        total_latency_ms=11.0,
        prompt_tokens=100,
        completion_tokens=1024,
        model_name="qwen3:4b",
        done_reason="length",
        is_truncated=True,
    )
    claims = extractor.extract_claims(result)
    assert len(claims) == 0


def test_grounded_result_normal_generation(extractor: ClaimExtractor) -> None:
    ref = SourceReference(
        source_id="S1",
        chunk_id="c1",
        filename="faiss.pdf",
        page_number=1,
        text_snippet="FAISS performs inner product",
        score=0.9,
    )
    result = GroundedGenerationResult(
        query="Explain IndexFlatIP",
        answer="FAISS IndexFlatIP performs exact inner product search [S1].",
        sources=[ref],
        retrieval_strategy="dense",
        retrieval_latency_ms=1.0,
        generation_latency_ms=10.0,
        model_load_latency_ms=0.0,
        total_latency_ms=11.0,
        prompt_tokens=100,
        completion_tokens=25,
        model_name="qwen3:4b",
        done_reason="stop",
        is_truncated=False,
    )
    claims = extractor.extract_claims(result)

    assert len(claims) == 1
    assert claims[0].text == "FAISS IndexFlatIP performs exact inner product search."
    assert claims[0].source_citations == ["S1"]


# ---------------------------------------------------------------------------
# 8. Verifiability Classification & Meta-Discourse Filtering
# ---------------------------------------------------------------------------


def test_conversational_meta_discourse_classified_as_non_verifiable(extractor: ClaimExtractor) -> None:
    text = (
        "Based on the provided evidence:\n"
        "FAISS performs similarity search [S1]."
    )
    claims = extractor.extract_claims(text)

    assert len(claims) >= 1
    # Check that factual claim is verifiable
    factual_claims = [c for c in claims if c.is_verifiable]
    assert len(factual_claims) == 1
    assert "FAISS performs similarity search" in factual_claims[0].text


def test_canonical_refusal_classified_as_non_verifiable(extractor: ClaimExtractor) -> None:
    text = "The provided evidence does not contain sufficient information to answer this question."
    claims = extractor.extract_claims(text)

    assert len(claims) == 1
    assert claims[0].is_verifiable is False


def test_question_classified_as_non_verifiable(extractor: ClaimExtractor) -> None:
    text = "Does FAISS support approximate nearest neighbor search?"
    claims = extractor.extract_claims(text)

    assert len(claims) == 1
    assert claims[0].is_verifiable is False


# ---------------------------------------------------------------------------
# 9. Edge Cases, Empty Input, Invalid Input, & Determinism
# ---------------------------------------------------------------------------


def test_empty_and_whitespace_input(extractor: ClaimExtractor) -> None:
    assert extractor.extract_claims("") == []
    assert extractor.extract_claims("   \n\t  ") == []


def test_invalid_input_types(extractor: ClaimExtractor) -> None:
    with pytest.raises(TypeError, match="Expected str or GroundedGenerationResult"):
        extractor.extract_claims(None)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="Expected str or GroundedGenerationResult"):
        extractor.extract_claims(12345)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="Expected str or GroundedGenerationResult"):
        extractor.extract_claims(["Sentence 1", "Sentence 2"])  # type: ignore[arg-type]


def test_deterministic_output(extractor: ClaimExtractor) -> None:
    text = (
        "FAISS IndexFlatIP performs exact brute-force search [S1], "
        "and Apple Silicon MPS accelerates tensor calculations [S2]."
    )
    run1 = extractor.extract_claims(text)
    run2 = extractor.extract_claims(text)
    run3 = extractor.extract_claims(text)

    assert [c.to_dict() for c in run1] == [c.to_dict() for c in run2] == [c.to_dict() for c in run3]


def test_to_dict_serialization(extractor: ClaimExtractor) -> None:
    text = "BGE embeddings produce dense vectors [S1]."
    claims = extractor.extract_claims(text)
    d = claims[0].to_dict()

    assert isinstance(d, dict)
    assert d["claim_id"] == "claim_0_0"
    assert d["text"] == "BGE embeddings produce dense vectors."
    assert d["source_citations"] == ["S1"]
    assert d["sentence_index"] == 0
    assert d["claim_index"] == 0
    assert d["is_verifiable"] is True
    assert d["extraction_method"] == "atomic_sentence"
    assert d["original_sentence"] == text
    assert d["is_from_truncated"] is False


def test_conjunction_clause_subject_augmentation(extractor: ClaimExtractor) -> None:
    text = "FAISS builds dense inverted indices [S1], and accelerates nearest neighbor queries [S1]."
    claims = extractor.extract_claims(text)

    assert len(claims) == 2
    assert claims[0].text == "FAISS builds dense inverted indices."
    assert claims[1].extraction_method == "conjunction_clause_augmented"
    assert claims[1].text.startswith("FAISS accelerates nearest neighbor queries.")


def test_split_compound_sentences_disabled() -> None:
    extractor_no_split = ClaimExtractor(split_compound_sentences=False)
    text = "FAISS builds dense indices [S1], and it accelerates queries [S2]."
    claims = extractor_no_split.extract_claims(text)

    assert len(claims) == 1
    assert claims[0].extraction_method == "atomic_sentence"
    assert "FAISS builds dense indices" in claims[0].text
    assert "it accelerates queries" in claims[0].text


def test_short_clauses_filtered() -> None:
    extractor = ClaimExtractor(min_words_for_claim=5)
    text = "Short clause. A much longer sentence asserting factual information about FAISS IndexFlatIP [S1]."
    claims = extractor.extract_claims(text)

    assert len(claims) == 1
    assert "A much longer sentence" in claims[0].text


def test_es_suffix_verb_indicator(extractor: ClaimExtractor) -> None:
    text = "The engine indexes all dense vectors [S1]."
    claims = extractor.extract_claims(text)

    assert len(claims) == 1
    assert claims[0].is_verifiable is True


def test_grounded_result_truncated_think_only_returns_empty(extractor: ClaimExtractor) -> None:
    result = GroundedGenerationResult(
        query="Test query",
        answer="<think>deliberating without emitting answer</think>",
        sources=[],
        retrieval_strategy="dense",
        retrieval_latency_ms=1.0,
        generation_latency_ms=10.0,
        model_load_latency_ms=0.0,
        total_latency_ms=11.0,
        prompt_tokens=100,
        completion_tokens=1024,
        model_name="qwen3:4b",
        done_reason="length",
        is_truncated=True,
    )
    claims = extractor.extract_claims(result)
    assert len(claims) == 0


def test_string_think_only_returns_empty(extractor: ClaimExtractor) -> None:
    claims = extractor.extract_claims("<think>deliberating without emitting answer</think>")
    assert len(claims) == 0


def test_explicit_is_truncated_argument(extractor: ClaimExtractor) -> None:
    text = "FAISS provides dense search [S1]. BM25 uses sparse"
    claims = extractor.extract_claims(text, is_truncated=True)
    assert len(claims) == 1
    assert claims[0].text == "FAISS provides dense search."
    assert claims[0].is_from_truncated is True


def test_has_terminal_boundary_edge_cases(extractor: ClaimExtractor) -> None:
    assert extractor._has_terminal_boundary("") is False
    assert extractor._has_terminal_boundary("   ") is False
    assert extractor._has_terminal_boundary("FAISS is fast [S1]") is False
    assert extractor._has_terminal_boundary("FAISS is fast. [S1]") is True
    assert extractor._has_terminal_boundary("FAISS is fast.") is True
    assert extractor._has_terminal_boundary("FAISS is fast!") is True
    assert extractor._has_terminal_boundary("Is FAISS fast?") is True
    assert extractor._has_terminal_boundary("FAISS is fast, e.g.") is False


def test_adverb_preceding_verb_subject_augmentation(extractor: ClaimExtractor) -> None:
    text = "FAISS builds dense inverted indices [S1], and also accelerates nearest neighbor queries."
    claims = extractor.extract_claims(text)

    assert len(claims) == 2
    assert claims[0].text == "FAISS builds dense inverted indices."
    assert claims[1].extraction_method == "conjunction_clause_augmented"
    assert "FAISS also accelerates" in claims[1].text
    assert claims[1].source_citations == []


def test_starts_with_noun_or_pronoun_helper(extractor: ClaimExtractor) -> None:
    assert extractor._starts_with_noun_or_pronoun("it accelerates") is True
    assert extractor._starts_with_noun_or_pronoun("the engine indexes") is True
    assert extractor._starts_with_noun_or_pronoun("accelerates") is False


def test_refusal_phrase_verifiability(extractor: ClaimExtractor) -> None:
    assert extractor._is_verifiable_claim("The provided evidence does not contain sufficient information.") is False


# ---------------------------------------------------------------------------
# 10. Step 4 Regression Tests: Predicates, Fragments, & Outcome Eligibility
# ---------------------------------------------------------------------------


def test_historical_exp04_hash_properties_sentence_is_verifiable(extractor: ClaimExtractor) -> None:
    """Exact EXP-04 cryptographic hash properties answer must be extracted as a verifiable claim."""
    exp04_answer = (
        "The essential functional and security properties of a cryptographic hash function "
        "include deterministic output [S1], fixed-length digest [S1], fast computation [S1], "
        "pre-image resistance [S1], second pre-image resistance [S1], and collision resistance [S1]."
    )
    claims = extractor.extract_claims(exp04_answer)

    assert len(claims) == 1
    assert claims[0].is_verifiable is True
    assert claims[0].source_citations == ["S1"]
    assert "include deterministic output" in claims[0].text
    assert "collision resistance" in claims[0].text
    assert extractor.classify_exclusion_reason(claims[0]) is None


def test_include_includes_and_academic_predicates_verifiable(extractor: ClaimExtractor) -> None:
    """Representative include/includes and academic predicates classify as verifiable claims."""
    sentences = [
        "Key consensus properties include safety and liveness under partial synchrony [S1].",
        "The hybrid retriever includes BM25 lexical matching and FAISS dense search [S2].",
        "A cryptographic hash function defines a deterministic fixed-length mapping [S1].",
        "Decentralized validation enhances Byzantine fault tolerance [S1].",
        "Tokenization identifies frequent subword boundaries across training corpora [S3].",
    ]
    for s in sentences:
        claims = extractor.extract_claims(s)
        assert len(claims) == 1
        assert claims[0].is_verifiable is True


def test_nonfactual_fragments_and_questions_remain_excluded(extractor: ClaimExtractor) -> None:
    """Fragments lacking active predicates, meta lines, and questions must stay non-verifiable."""
    fragments = [
        "Deterministic output, fixed-length digest, and collision resistance.",
        "Essential functional and security properties of hash functions.",
        "Key advantages of blockchain systems [S1].",
        "In summary,",
        "Does collision resistance prevent identical hash digests?",
    ]
    for frag in fragments:
        claims = extractor.extract_claims(frag)
        assert all(c.is_verifiable is False for c in claims)


def test_ineligible_generation_outcomes_produce_empty_claims(extractor: ClaimExtractor) -> None:
    """Fatal error, reasoning-only, empty, and uncertain outcomes yield zero extracted claims."""
    from src.generation.generator import GenerationOutcome

    for bad_outcome in (
        GenerationOutcome.ERROR,
        GenerationOutcome.REASONING_ONLY,
        GenerationOutcome.EMPTY_FINAL,
        GenerationOutcome.UNCERTAIN,
    ):
        res = GroundedGenerationResult(
            query="List hash properties.",
            answer="Hash properties include collision resistance [S1].",
            sources=[],
            retrieval_strategy="hybrid",
            retrieval_latency_ms=1.0,
            generation_latency_ms=5.0,
            model_load_latency_ms=0.0,
            total_latency_ms=6.0,
            prompt_tokens=10,
            completion_tokens=10,
            model_name="qwen3:4b",
            outcome=bad_outcome,
            fatal_error="timeout" if bad_outcome == GenerationOutcome.ERROR else None,
        )
        assert extractor.extract_claims(res) == []
