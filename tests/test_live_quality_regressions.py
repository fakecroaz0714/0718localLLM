"""Regressions from live browser checks: predicates, Q&A context, citation groups."""

import pytest

from src.application.citations import normalize_citations
from src.verification.claim_extractor import ClaimExtractor
from src.verification.evidence_aligner import EvidenceAligner
from src.verification.models import EvidenceCandidate
from tests.test_evidence_localization import MockTokenizer


@pytest.mark.parametrize(
    "text",
    [
        "Miners change it to find a block hash that meets the network's difficulty target.",
        "The temperature changes rapidly during the experiment.",
        "The changes improve the network performance.",
    ],
)
def test_change_predicates_are_verifiable(text):
    claims = ClaimExtractor().extract_claims(text)
    assert claims and all(c.is_verifiable for c in claims)


@pytest.mark.parametrize(
    "text",
    [
        "A change in the network target.",
        "Several changes in network conditions.",
        "Changes in the network target.",
    ],
)
def test_change_noun_fragments_remain_excluded(text):
    assert not any(c.is_verifiable for c in ClaimExtractor().extract_claims(text))


CLAIM = "A nonce is a number changed by a miner during Proof of Work."
SOURCE = "Q24. Define a nonce. Answer: " + CLAIM + " It helps miners find a valid block hash."


def candidate(text):
    return EvidenceCandidate(chunk_id="source-24", text=text, source_id="S1", document_id="notes.pdf", page_number=2)


def test_standalone_qa_answer_localization_retains_provenance():
    aligner = EvidenceAligner(tokenizer=MockTokenizer(), prefer_self_contained_qa=True)
    localized = aligner.localize_candidate(candidate(SOURCE), CLAIM)
    assert localized.text == CLAIM
    assert localized.metadata["localization_method"] == "self_contained_qa_sentence"
    assert localized.metadata["original_chunk_text"] == SOURCE
    assert localized.chunk_id == "source-24" and localized.page_number == 2


@pytest.mark.parametrize(
    "qualification",
    [
        "This statement is false.",
        "This applies only in the simplified example.",
        "The previous answer was disproved.",
        "However, the network never uses this value.",
        "Q25. Is the preceding definition correct? It is not.",
    ],
)
def test_qualifications_are_not_discarded(qualification):
    aligner = EvidenceAligner(tokenizer=MockTokenizer(), prefer_self_contained_qa=True)
    text = SOURCE + " " + qualification
    localized = aligner.localize_candidate(candidate(text), CLAIM)
    assert localized.text == text
    assert localized.metadata["localization_method"] == "context_guard_full_chunk"


def test_unstructured_text_is_not_forced_into_exact_qa_path():
    aligner = EvidenceAligner(tokenizer=MockTokenizer(), prefer_self_contained_qa=True)
    result = aligner.localize_candidate(candidate(CLAIM + " Another observation follows."), CLAIM)
    assert result.metadata.get("localization_method") != "self_contained_qa_sentence"


def test_research_default_does_not_enable_new_profile():
    aligner = EvidenceAligner(tokenizer=MockTokenizer())
    result = aligner.localize_candidate(candidate(SOURCE), CLAIM)
    assert result.metadata.get("localization_method") != "self_contained_qa_sentence"


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Fact [S1-S3].", "Fact [S1] [S2] [S3]."),
        ("Fact [s1, S3].", "Fact [S1] [S3]."),
        ("Fact [S1-S2, S3].", "Fact [S1] [S2] [S3]."),
        ("Fact [S2].", "Fact [S2]."),
    ],
)
def test_valid_citation_groups_are_format_only(answer, expected):
    normalized, warnings = normalize_citations(answer, {"S1", "S2", "S3"})
    assert normalized == expected and not warnings


@pytest.mark.parametrize(
    "answer",
    [
        "Fact [S1-S99999999].",
        "Fact [S3-S1].",
        "Fact [S9].",
        "Fact [S1, S9].",
    ],
)
def test_invalid_citations_are_preserved_and_flagged(answer):
    normalized, warnings = normalize_citations(answer, {"S1", "S2", "S3"})
    assert normalized == answer and warnings


def test_unrelated_conditional_entry_does_not_dilute_literal_answer():
    text = SOURCE + " Q27. How are hashes combined? Answer: Hashes are combined until a root is produced."
    aligner = EvidenceAligner(tokenizer=MockTokenizer(), prefer_self_contained_qa=True)
    localized = aligner.localize_candidate(candidate(text), CLAIM)
    assert localized.text == CLAIM


def test_related_negation_in_another_entry_remains_available():
    text = SOURCE + " Q25. Is a nonce constant? Answer: A nonce never changes."
    aligner = EvidenceAligner(tokenizer=MockTokenizer(), prefer_self_contained_qa=True)
    localized = aligner.localize_candidate(candidate(text), CLAIM)
    assert "never changes" in localized.text
    assert localized.metadata["localization_method"] == "context_guard_full_chunk"


def test_pronominal_answer_does_not_use_standalone_path():
    text = "Q1. What is a nonce? Answer: It is a number changed by a miner."
    aligner = EvidenceAligner(tokenizer=MockTokenizer(), prefer_self_contained_qa=True)
    localized = aligner.localize_candidate(candidate(text), "It is a number changed by a miner.")
    assert localized.metadata.get("localization_method") != "self_contained_qa_sentence"
