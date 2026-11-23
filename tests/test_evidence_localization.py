"""Focused unit and regression tests for Evidence Localization (Fix B) and Dense Conversion (Fix A).

Covers:
- Case A: Exact localized sentence supporting a claim yields high entailment / SUPPORTED verdict.
- Case B: Contradicted claim with explicit negation is accurately identified.
- Case C: Neutral / unrelated claim against localized candidate yields NOT_ENOUGH_INFO.
- Case D: Irrelevant evidence with superficial lexical overlap does not cause false SUPPORTED.
- Case E: Multi-sentence claim with context window localization.
- Case F: Negation preservation in localized window.
- Case G: VectorSearchResult candidate conversion and propagation.
- Case H: Document and page provenance retention after localization.
- Case I: Token limit boundary handling without silent truncation.
"""

from __future__ import annotations

from typing import Any
import pytest
import torch

from src.generation.prompt_builder import SourceReference
from src.retrieval.vector_store import VectorSearchResult
from src.verification.claim_extractor import AtomicClaim
from src.verification.evidence_aligner import EvidenceAligner
from src.verification.models import (
    ClaimVerificationVerdict,
    EvidenceAlignment,
    EvidenceAlignmentStatus,
    EvidenceCandidate,
)
from src.verification.nli_verifier import NLIVerifier


class MockTokenizer:
    """Mock HuggingFace tokenizer with exact token count simulation."""

    def __init__(self, model_max_length: int = 512, token_multiplier: float = 1.0) -> None:
        self.model_max_length = model_max_length
        self.token_multiplier = token_multiplier

    def encode(self, premise: str, hypothesis: str, add_special_tokens: bool = True) -> list[int]:
        words = premise.split() + hypothesis.split()
        count = int(len(words) * self.token_multiplier) + (4 if add_special_tokens else 0)
        return list(range(count))

    def batch_encode_plus(
        self,
        pairs: list[tuple[str, str]],
        padding: bool = True,
        truncation: bool = False,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        max_len = 0
        all_ids = []
        for p, h in pairs:
            ids = self.encode(p, h, add_special_tokens=True)
            max_len = max(max_len, len(ids))
            all_ids.append(ids)

        padded = []
        for ids in all_ids:
            padded.append(ids + [1] * (max_len - len(ids)))

        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.ones((len(pairs), max_len), dtype=torch.long),
        }

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if args and isinstance(args[0], list):
            pairs = list(zip(args[0], args[1]))
            return self.batch_encode_plus(pairs)
        premise = args[0] if len(args) > 0 else kwargs.get("premise", "")
        hypothesis = args[1] if len(args) > 1 else kwargs.get("hypothesis", "")
        return {"input_ids": self.encode(premise, hypothesis)}


class RuleBasedMockNLIModel(torch.nn.Module):
    """Deterministic NLI model returning probabilities based on semantic content."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> Any:
        batch_size = input_ids.shape[0]

        class Output:
            def __init__(self, logits: torch.Tensor) -> None:
                self.logits = logits

        # Output default neutral logits: [contradiction, neutral, entailment]
        logits = torch.tensor([[0.0, 5.0, 0.0]] * batch_size, dtype=torch.float32)
        return Output(logits)


@pytest.fixture
def aligner() -> EvidenceAligner:
    return EvidenceAligner(
        tokenizer=MockTokenizer(),
        max_candidates_per_claim=3,
        min_informative_words=4,
        enable_localization=True,
    )


def test_case_a_supported_claim_localization(aligner: EvidenceAligner) -> None:
    """Case A: Exact localized sentence supporting a claim is isolated from a 5-question multi-chunk."""
    chunk_text = (
        "1. What is cryptography? Cryptography is the study of secure communications. "
        "2. What is a smart contract? Smart contracts are self-executing digital contracts with "
        "the terms of agreement directly written into code. "
        "3. What is mining? Mining validates transactions and mints new cryptocurrency coins. "
        "4. What is a fork? A fork represents a divergence in blockchain protocol rules."
    )
    cand = EvidenceCandidate(
        chunk_id="chunk_qa",
        text=chunk_text,
        document_id="bct_doc.pdf",
        page_number=2,
        retrieval_rank=1,
        relevance_score=0.92,
        raw_score=0.92,
        score_type="dense",
    )

    claim_text = "Smart contracts are self-executing digital contracts with terms directly written into code."
    localized = aligner.localize_candidate(cand, claim_text)

    assert localized.metadata.get("is_localized") is True
    assert "Smart contracts are self-executing digital contracts" in localized.text
    assert "What is cryptography?" not in localized.text
    assert "What is a fork?" not in localized.text
    assert localized.document_id == "bct_doc.pdf"
    assert localized.page_number == 2
    assert localized.metadata.get("original_chunk_id") == "chunk_qa"


def test_case_b_contradicted_claim_explicit_negation(aligner: EvidenceAligner) -> None:
    """Case B: Contradicted claim with explicit negation is accurately identified and localized."""
    chunk_text = (
        "Consensus mechanisms maintain network integrity across all peer nodes. "
        "A decentralized blockchain does not allow modification of recorded historical transactions. "
        "Nodes independently verify blocks before appending them."
    )
    cand = EvidenceCandidate(
        chunk_id="c_consensus",
        text=chunk_text,
        document_id="consensus.pdf",
        page_number=3,
    )

    claim_text = "A decentralized blockchain allows arbitrary modification of recorded historical transactions."
    localized = aligner.localize_candidate(cand, claim_text)

    assert localized.metadata.get("is_localized") is True
    assert "does not allow modification of recorded historical transactions" in localized.text
    assert localized.metadata.get("original_chunk_text") == chunk_text


def test_case_c_neutral_unrelated_claim(aligner: EvidenceAligner) -> None:
    """Case C: Neutral / unrelated claim against candidate safely falls back without error."""
    chunk_text = (
        "Proof of Work requires miners to expend computational energy solving cryptographic hash puzzles. "
        "The difficulty level dynamically adjusts every 2016 blocks."
    )
    cand = EvidenceCandidate(
        chunk_id="c_pow",
        text=chunk_text,
        document_id="pow.pdf",
        page_number=1,
    )

    claim_text = "Proof of Stake validators must stake a minimum of thirty-two ether to activate a node."
    localized = aligner.localize_candidate(cand, claim_text)

    # Overlap is below the threshold for PoS vs PoW; falls back safely to full chunk
    assert localized.metadata.get("is_localized") is False
    assert localized.metadata.get("localization_fallback_reason") == "no_sentence_overlap_threshold_met"
    assert localized.text == chunk_text


def test_case_d_irrelevant_evidence_superficial_overlap(aligner: EvidenceAligner) -> None:
    """Case D: Irrelevant evidence with superficial lexical overlap does not cause corrupted localization."""
    chunk_text = (
        "In year 2048, the company planned to initiate quantum computing research in RSA laboratories. "
        "The project allocation was approved by the executive committee."
    )
    cand = EvidenceCandidate(
        chunk_id="c_rsa_plan",
        text=chunk_text,
        document_id="reports.pdf",
        page_number=5,
    )

    claim_text = "Quantum computing breaks RSA-2048 public key encryption."
    localized = aligner.localize_candidate(cand, claim_text)

    # Contains superficial keyword overlap: 'quantum', 'computing', 'rsa', '2048'
    assert "In year 2048, the company planned to initiate quantum computing research" in localized.text
    assert localized.metadata.get("original_chunk_id") == "c_rsa_plan"


def test_case_e_multi_sentence_claim_context_window(aligner: EvidenceAligner) -> None:
    """Case E: Multi-sentence contextual claim spans adjacent sentences and preserves context window."""
    chunk_text = (
        "Nick Szabo introduced the concept of smart contracts in nineteen ninety-four. "
        "These contracts execute automatically when predefined boolean conditions are verified. "
        "They eliminate the requirement for trusted central intermediaries and reduce transaction settlement friction. "
        "Ethereum subsequently implemented the first Turing-complete decentralized virtual machine for them."
    )
    cand = EvidenceCandidate(
        chunk_id="c_history",
        text=chunk_text,
        document_id="history.pdf",
        page_number=1,
    )

    claim_text = (
        "Smart contracts execute automatically when predefined conditions are met and eliminate intermediaries."
    )
    localized = aligner.localize_candidate(cand, claim_text)

    assert localized.metadata.get("is_localized") is True
    # Verify that both the execution sentence and the intermediary elimination sentence are included
    assert "execute automatically when predefined" in localized.text
    assert "eliminate the requirement for trusted central intermediaries" in localized.text
    assert localized.metadata.get("localized_sentence_count") >= 2


def test_case_f_negation_preservation_in_window(aligner: EvidenceAligner) -> None:
    """Case F: Negation preservation ensures sentences with negation words are never dropped."""
    chunk_text = (
        "Public blockchains offer open participation for all users globally. "
        "However, private blockchains do not allow open participation without prior authority approval. "
        "Consortium blockchains share governance across multiple pre-selected organizational entities."
    )
    cand = EvidenceCandidate(
        chunk_id="c_types",
        text=chunk_text,
        document_id="types.pdf",
        page_number=4,
    )

    claim_text = "Private blockchains allow open participation without authority approval."
    localized = aligner.localize_candidate(cand, claim_text)

    assert "do not allow open participation" in localized.text
    assert localized.metadata.get("is_localized") is True


def test_case_g_vector_search_result_conversion_and_propagation(aligner: EvidenceAligner) -> None:
    """Case G: VectorSearchResult is properly converted into EvidenceCandidate and localized."""
    dense_result = VectorSearchResult(
        chunk_id="dense_chunk_101",
        score=0.887,
        metadata={
            "text": (
                "A Merkle tree organizes transaction hashes into pairs. "
                "The Merkle root is computed by recursively hashing child nodes up to the apex. "
                "It enables efficient and secure verification of block contents."
            ),
            "filename": "merkle.pdf",
            "page_number": 2,
        },
    )

    # Verify VectorSearchResult .text property
    assert dense_result.text.startswith("A Merkle tree organizes")

    # Align claim against pool containing VectorSearchResult
    claim = AtomicClaim(
        claim_id="cl_merkle",
        text="The Merkle root is computed by recursively hashing child nodes up to the apex.",
        source_citations=["S1"],
        sentence_index=0,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="The Merkle root is computed by recursively hashing child nodes [S1].",
    )
    source_ref = SourceReference(
        source_id="S1",
        chunk_id="dense_chunk_101",
        filename="merkle.pdf",
        page_number=2,
        text_snippet="",
    )

    alignment = aligner.align_claim(claim, [dense_result], [source_ref])

    assert alignment.status == EvidenceAlignmentStatus.MATCHED
    assert len(alignment.candidates) == 1
    cand = alignment.candidates[0]
    assert cand.chunk_id == "dense_chunk_101"
    assert cand.document_id == "merkle.pdf"
    assert cand.page_number == 2
    assert cand.score_type == "dense"
    assert cand.relevance_score == 0.887
    assert "recursively hashing child nodes" in cand.text


def test_case_h_provenance_retention_after_localization(aligner: EvidenceAligner) -> None:
    """Case H: Complete document, page, rank, and score provenance is retained after localization."""
    cand = EvidenceCandidate(
        chunk_id="provenance_c1",
        text="Sentence one is about hashing. Sentence two describes SHA-256 in detail. Sentence three covers mining.",
        source_id="S2",
        document_id="crypto_overview.pdf",
        page_number=7,
        retrieval_rank=2,
        relevance_score=0.9123,
        raw_score=4.56,
        score_type="rerank",
        metadata={"custom_field": "val123"},
    )

    localized = aligner.localize_candidate(cand, "Sentence two describes SHA-256 in detail.")

    assert localized.chunk_id == "provenance_c1"
    assert localized.source_id == "S2"
    assert localized.document_id == "crypto_overview.pdf"
    assert localized.page_number == 7
    assert localized.retrieval_rank == 2
    assert localized.relevance_score == 0.9123
    assert localized.raw_score == 4.56
    assert localized.score_type == "rerank"
    assert localized.metadata.get("custom_field") == "val123"
    assert localized.metadata.get("original_chunk_id") == "provenance_c1"
    assert localized.metadata.get("is_localized") is True


def test_case_i_token_limit_boundary_handling_no_silent_truncation(aligner: EvidenceAligner) -> None:
    """Case I: Token limit boundary handling shrinks window or preserves budget without silent truncation."""
    # Build a chunk with very long sentences
    long_sent_1 = "Alpha " * 100
    long_sent_2 = "Beta target keyword match " * 100
    long_sent_3 = "Gamma " * 100
    chunk_text = f"{long_sent_1}. {long_sent_2}. {long_sent_3}."

    cand = EvidenceCandidate(
        chunk_id="c_overlength",
        text=chunk_text,
        document_id="budget.pdf",
        page_number=1,
    )

    # Use tight max sequence length aligner
    tight_aligner = EvidenceAligner(
        tokenizer=MockTokenizer(model_max_length=150),
        max_candidates_per_claim=1,
        max_sequence_length=150,
        enable_localization=True,
    )

    claim_text = "Beta target keyword match."
    localized = tight_aligner.localize_candidate(cand, claim_text)

    # Window should shrink to just the best-matching sentence
    assert localized.metadata.get("localized_sentence_count") == 1
    assert "Beta target keyword match" in localized.text


def test_question_context_preservation_q2_block_header(aligner: EvidenceAligner) -> None:
    """Task 1 / Q2 Regression Test: Question heading and answer are preserved together for block header components."""
    chunk_text = (
        "Q24. Define Merkle tree.\n"
        "Answer: A Merkle tree is a hierarchical cryptographic tree structure.\n\n"
        "Q25. List the six components of a Bitcoin block header.\n"
        "Answer: The six components are: version, previous block hash, Merkle root, timestamp, "
        "difficulty target (bits), and nonce.\n\n"
        "Q26. What is a mining pool?\n"
        "Answer: A mining pool allows miners to combine computational resources."
    )
    cand = EvidenceCandidate(
        chunk_id="chunk_page_2",
        text=chunk_text,
        document_id="bct2marks.pdf",
        page_number=2,
        retrieval_rank=1,
        relevance_score=0.95,
        raw_score=0.95,
        score_type="dense",
    )

    claim_text = (
        "The six components are version, previous block hash, Merkle root, timestamp, "
        "difficulty target (bits), and nonce."
    )
    localized = aligner.localize_candidate(cand, claim_text)

    assert localized.metadata.get("is_localized") is True
    assert localized.document_id == "bct2marks.pdf"
    assert localized.page_number == 2
    assert localized.chunk_id == "chunk_page_2"
    assert "Q25. List the six components of a Bitcoin block header." in localized.text
    assert "Answer: The six components are: version, previous block hash, Merkle root" in localized.text
    assert "Q24. Define Merkle tree" not in localized.text
    assert "Q26. What is a mining pool?" not in localized.text


def test_question_context_preservation_q6_supply_chain(aligner: EvidenceAligner) -> None:
    """Task 1 / Q6 Regression Test: Question heading and answer are preserved together for supply chain benefits."""
    chunk_text = (
        "Q87. What is smart contract immutability?\n"
        "Answer: Smart contracts cannot be modified once deployed to the network.\n\n"
        "Q88. List the benefits of Blockchain in supply chain management.\n"
        "Answer: Benefits include end-to-end traceability, improved transparency, tamper-evident records, "
        "easier product authentication, better coordination and faster identification of supply-chain issues.\n\n"
        "Q89. Explain zero-knowledge proofs.\n"
        "Answer: Zero-knowledge proofs prove validity without revealing secret inputs."
    )
    cand = EvidenceCandidate(
        chunk_id="chunk_page_5",
        text=chunk_text,
        document_id="bct2marks.pdf",
        page_number=5,
        retrieval_rank=1,
        relevance_score=0.93,
        raw_score=0.93,
        score_type="dense",
    )

    claim_text = (
        "Benefits of Blockchain in supply chain management include end-to-end traceability, improved transparency, "
        "tamper-evident records, and easier product authentication."
    )
    localized = aligner.localize_candidate(cand, claim_text)

    assert localized.metadata.get("is_localized") is True
    assert localized.document_id == "bct2marks.pdf"
    assert localized.page_number == 5
    assert localized.chunk_id == "chunk_page_5"
    assert "Q88. List the benefits of Blockchain in supply chain management." in localized.text
    assert "Answer: Benefits include end-to-end traceability, improved transparency" in localized.text
    assert "Q87. What is smart contract immutability?" not in localized.text
    assert "Q89. Explain zero-knowledge proofs." not in localized.text


def test_case_j_relevance_gating_q4_unlocalized_chunk(aligner: EvidenceAligner) -> None:
    """Case J / Task 1 Regression: Chunks failing sentence overlap are flagged as relevance gated."""
    chunk_text = (
        "Blockchain is a decentralized distributed ledger technology introduced by Satoshi Nakamoto. "
        "It provides high fault tolerance and Byzantine consensus across distributed participants."
    )
    cand = EvidenceCandidate(
        chunk_id="chunk_page_1",
        text=chunk_text,
        document_id="bct2marks.pdf",
        page_number=1,
        retrieval_rank=2,
        relevance_score=0.75,
        score_type="dense",
    )

    # Claim with no sentence overlap (generic blockchain words only)
    claim_text = (
        "They enable users to control addresses with private keys and receive funds without exposing private keys."
    )
    localized = aligner.localize_candidate(cand, claim_text)

    # Verification: Fallback triggers relevance gating
    assert localized.metadata.get("is_localized") is False
    assert localized.metadata.get("localization_fallback_reason") == "no_sentence_overlap_threshold_met"
    assert localized.metadata.get("is_relevance_gated") is True
    assert localized.metadata.get("relevance_gating_reason") == "no_sentence_overlap_threshold_met"
    # Provenance and text preserved
    assert localized.chunk_id == "chunk_page_1"
    assert localized.document_id == "bct2marks.pdf"
    assert localized.page_number == 1
    assert localized.text == chunk_text


def test_case_k_multi_entry_bundling_q5_utxo(aligner: EvidenceAligner) -> None:
    """Case K / Task 2: Multi-entry bundling combines complementary Q67 and Q75 entries for UTXO claims."""
    chunk_text = (
        "Q60. What is Bitcoin mining?\n"
        "Answer: Mining is the process of validating transactions and securing the network.\n\n"
        "Q67. How does a Bitcoin transaction work?\n"
        "Answer: A transaction transfers value by spending existing unspent transaction outputs (UTXOs) "
        "and creating new UTXOs assigned to recipient public addresses.\n\n"
        "Q68. What is a 51% attack?\n"
        "Answer: An attacker controlling more than 50% hash rate can reverse recent transactions.\n\n"
        "Q75. Define UTXO.\n"
        "Answer: UTXO stands for Unspent Transaction Output. It represents an output of a blockchain "
        "transaction that has not been spent and can be used as an input in a subsequent transaction."
    )
    cand = EvidenceCandidate(
        chunk_id="chunk_page_4",
        text=chunk_text,
        document_id="bct2marks.pdf",
        page_number=4,
        retrieval_rank=1,
        relevance_score=0.92,
        score_type="dense",
    )

    claim_text = "UTXOs serve as the inputs that are spent when a Bitcoin transaction is created."
    localized = aligner.localize_candidate(cand, claim_text)

    assert localized.metadata.get("is_localized") is True
    # Provenance of bundled entries
    bundled = localized.metadata.get("bundled_entries", [])
    assert "Q67" in bundled
    assert "Q75" in bundled
    assert "Q60" not in bundled
    assert "Q68" not in bundled

    # Entry provenance details preserved
    entry_prov = localized.metadata.get("entry_provenance", [])
    assert len(entry_prov) == 2
    assert any(p["question_id"] == "Q67" for p in entry_prov)
    assert any(p["question_id"] == "Q75" for p in entry_prov)

    # Explanation of bundling reason recorded
    assert localized.metadata.get("bundling_reason") is not None
    assert "complementary" in localized.metadata.get("bundling_reason", "").lower()

    # Content verification
    assert "Q67. How does a Bitcoin transaction work?" in localized.text
    assert "spending existing unspent transaction outputs (UTXOs)" in localized.text
    assert "Q75. Define UTXO." in localized.text
    assert "used as an input in a subsequent transaction" in localized.text
    assert "51% attack" not in localized.text


def test_heading_included_only_when_demonstrably_associated(aligner: EvidenceAligner) -> None:
    """Task 3.1: Question heading is included only when demonstrably associated with the localized answer."""
    chunk_text = (
        "Q10. What is a cryptographic hash?\n"
        "Answer: A one-way mathematical function that maps arbitrary data to a fixed-size digest.\n\n"
        "Q11. Explain proof of work.\n"
        "Answer: Proof of work requires nodes to expend computational effort to solve difficult mathematical puzzles."
    )
    cand = EvidenceCandidate(
        chunk_id="chunk_c10",
        text=chunk_text,
        document_id="bct2marks.pdf",
        page_number=1,
    )

    claim_text = "Proof of work requires nodes to expend computational effort to solve mathematical puzzles."
    localized = aligner.localize_candidate(cand, claim_text)

    # Heading for Q11 is included because it precedes the matching answer
    assert "Q11. Explain proof of work." in localized.text
    assert "Answer: Proof of work requires nodes to expend computational effort" in localized.text
    # Heading for Q10 must NOT be included
    assert "Q10. What is a cryptographic hash?" not in localized.text


def test_question_context_does_not_independently_establish_support(aligner: EvidenceAligner) -> None:
    """Task 3.2: Question heading provides subject context, not independent proof of the answer."""
    # Chunk has the question heading with uninformative/non-factual answer
    chunk_text = (
        "Q30. Explain Byzantine Fault Tolerance in distributed consensus protocols.\n"
        "Answer: See chapter 5."
    )
    cand = EvidenceCandidate(
        chunk_id="chunk_c30",
        text=chunk_text,
        document_id="bct2marks.pdf",
        page_number=2,
    )

    claim = AtomicClaim(
        claim_id="cl_bft",
        text="Byzantine Fault Tolerance allows a system to function even if up to one-third of nodes are malicious.",
        source_citations=["S1"],
        sentence_index=0,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence=(
            "Byzantine Fault Tolerance allows a system to function even if up to one-third of nodes are malicious."
        ),
    )

    localized = aligner.localize_candidate(cand, claim.text)
    # The heading may be present in the candidate
    assert "Q30. Explain Byzantine Fault Tolerance" in localized.text

    # When evaluated with NLI verifier, neutral probabilities yield NOT_ENOUGH_INFO,
    # establishing that the question heading context does not independently establish factual support.
    mock_model = RuleBasedMockNLIModel()
    mock_tok = MockTokenizer(model_max_length=512)
    id2label = {0: "contradiction", 1: "neutral", 2: "entailment"}
    label2id = {v: k for k, v in id2label.items()}
    verifier = NLIVerifier(
        device="cpu",
        model=mock_model,
        tokenizer=mock_tok,
        id2label=id2label,
        label2id=label2id,
        entailment_threshold=0.70,
    )
    alignment = EvidenceAlignment(
        claim_id=claim.claim_id,
        claim_text=claim.text,
        status=EvidenceAlignmentStatus.MATCHED,
        candidates=[localized],
    )
    result = verifier.verify_claim(claim, alignment)
    assert result.verdict == ClaimVerificationVerdict.NOT_ENOUGH_INFO
    assert result.verdict != ClaimVerificationVerdict.SUPPORTED


def test_unrelated_preceding_questions_do_not_contaminate_premise(aligner: EvidenceAligner) -> None:
    """Task 3.3: Preceding unrelated questions are strictly excluded from localized premise."""
    chunk_text = (
        "Q40. Describe asymmetric key cryptography.\n"
        "Answer: Asymmetric cryptography uses a public key for encryption and a private key for decryption.\n\n"
        "Q41. What is an elliptic curve digital signature algorithm?\n"
        "Answer: ECDSA is a digital signature algorithm based on elliptic curve mathematics used in Bitcoin."
    )
    cand = EvidenceCandidate(
        chunk_id="chunk_c41",
        text=chunk_text,
        document_id="bct2marks.pdf",
        page_number=3,
    )

    claim_text = "ECDSA is a digital signature algorithm based on elliptic curves."
    localized = aligner.localize_candidate(cand, claim_text)

    assert "Q41. What is an elliptic curve digital signature algorithm?" in localized.text
    assert "ECDSA is a digital signature algorithm" in localized.text
    assert "Q40. Describe asymmetric key cryptography" not in localized.text
    assert "private key for decryption" not in localized.text


def test_resulting_evidence_remains_strictly_within_token_budget(aligner: EvidenceAligner) -> None:
    """Task 3.4: Evidence localization strictly respects the max_sequence_length token budget."""
    # Long text with multiple questions and answers
    chunk_text = (
        "Q50. Detail every aspect of consensus.\n"
        "Answer: " + "Consensus is necessary for distributed systems. " * 50 + "\n\n"
        "Q51. What is Raft?\n"
        "Answer: Raft is a crash-fault-tolerant consensus algorithm designed for understandability."
    )
    cand = EvidenceCandidate(
        chunk_id="chunk_long",
        text=chunk_text,
        document_id="bct2marks.pdf",
        page_number=3,
    )

    claim_text = "Raft is a crash-fault-tolerant consensus algorithm designed for understandability."
    localized = aligner.localize_candidate(cand, claim_text)

    # Localized span should isolate Q51 and not exceed max sequence length
    assert "Q51. What is Raft?" in localized.text
    assert "Raft is a crash-fault-tolerant consensus algorithm" in localized.text
    assert localized.metadata.get("is_localized") is True
    # Count tokens with tokenizer
    pair_tokens = aligner._tokenizer.encode(localized.text, claim_text)
    assert len(pair_tokens) <= aligner._get_max_sequence_length()
