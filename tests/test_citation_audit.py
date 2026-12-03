"""Citation audit must expose alternatives without rewriting evidence or verdicts."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from src.application.citation_audit import audit_citations, mapped_evidence
from src.generation.prompt_builder import SourceReference
from src.verification.claim_extractor import AtomicClaim


def fixture(cited=None, verdict="not_enough_info", sources=3):
    chunks = [SimpleNamespace(chunk_id="c" + str(i), text="support" if i == 1 else "unrelated",
                              metadata={"document_id": "a" * 64}) for i in range(sources)]
    refs = [SourceReference("S" + str(i + 1), c.chunk_id, "notes.pdf", i + 1, c.text) for i, c in enumerate(chunks)]
    claim = AtomicClaim("claim", "A nonce is changed by miners.", ["S1"] if cited is None else cited,
                        0, 0, True, "test", "A nonce is changed by miners [S1].")
    report = {"status": "needs_review", "claims": [{"claim": claim.to_dict(), "verification": {"verdict": verdict}}]}
    calls = []

    def align(claim, pool, source_references):
        calls.append((claim, pool))
        return pool[0]

    def verify(claim, alignment):
        status = "supported" if alignment.text == "support" else "not_enough_info"
        return SimpleNamespace(verdict=SimpleNamespace(value=status), confidence=0.95,
                               primary_candidate=SimpleNamespace(candidate=alignment))

    verifier = SimpleNamespace(evidence_aligner=SimpleNamespace(align_claim=align),
                               nli_verifier=SimpleNamespace(verify_claim=verify))
    return SimpleNamespace(sources=refs), report, chunks, verifier, calls


def test_alternative_support_does_not_rewrite_original():
    generation, report, chunks, verifier, calls = fixture()
    original = deepcopy(report)
    result = audit_citations(generation, report, chunks, verifier)
    record = result["claims"][0]
    assert report == original
    assert record["status"] == "possible_citation_mismatch"
    assert record["original_citations"] == ["S1"]
    assert record["original_verdict"] == "not_enough_info"
    assert record["alternatives"][0]["source_id"] == "S2"
    assert record["alternatives"][0]["passage"] == "support"
    assert all(len(pool) == 1 for _, pool in calls)


@pytest.mark.parametrize("verdict", ["contradicted", "conflicting_evidence"])
def test_alternative_does_not_erase_conflicting_sources(verdict):
    generation, report, chunks, verifier, _ = fixture(verdict=verdict)
    assert audit_citations(generation, report, chunks, verifier)["claims"][0]["status"] == \
        "alternative_support_with_conflict"


def test_missing_citation_is_separate_from_factual_support():
    generation, report, chunks, verifier, _ = fixture(cited=[], verdict="supported")
    record = audit_citations(generation, report, chunks, verifier)["claims"][0]
    assert record["status"] == "missing_citation"
    assert report["claims"][0]["verification"]["verdict"] == "supported"


def test_audit_limits_and_no_match_do_not_prove_falsehood():
    generation, report, chunks, verifier, calls = fixture(sources=8)
    result = audit_citations(generation, report, chunks, verifier, max_alternatives=1)
    assert len(calls) == 1
    assert result["claims"][0]["limited"] is True
    result = audit_citations(generation, report, chunks, verifier, max_claims=0)
    assert result["claims"][0]["status"] == "not_checked_budget"
    chunks[1].text = "unrelated"
    result = audit_citations(generation, report, chunks, verifier)
    assert result["claims"][0]["status"] == "no_alternative_support_found"
    assert "does not prove" in result["notice"]


@pytest.mark.parametrize("verdict", ["verification_error", "nli_disabled", "token_budget_exceeded"])
def test_audit_does_not_treat_infrastructure_failures_as_unsupported(verdict):
    generation, report, chunks, verifier, calls = fixture(verdict=verdict)
    assert not audit_citations(generation, report, chunks, verifier)["claims"]
    assert calls == []


def test_source_cards_follow_canonical_mapping_not_pool_order():
    generation, _, chunks, _, _ = fixture()
    mapped = mapped_evidence(list(reversed(generation.sources)), chunks)
    assert mapped[0]["source_id"] == "S3"
    assert mapped[0]["chunk_id"] == "c2"
    with pytest.raises(ValueError):
        mapped_evidence(generation.sources, chunks[:1])
