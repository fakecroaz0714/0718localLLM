"""Unit tests for Phase 7B.3 NLI Verifier (src/verification/nli_verifier.py).

Verifies lazy model loading, dynamic label resolution, strict 512 token budget enforcement,
softmax normalization, claim-level verdict synthesis, multi-chunk conflict detection,
and alignment short-circuiting using isolated mock models and tokenizers (zero network calls).
"""

from __future__ import annotations

import copy
import json
from typing import Any, Optional
from unittest.mock import patch
import pytest
import torch

from src.verification.claim_extractor import AtomicClaim
from src.verification.models import (
    CandidateVerificationResult,
    ClaimVerificationResult,
    ClaimVerificationVerdict,
    EvidenceAlignment,
    EvidenceAlignmentStatus,
    EvidenceCandidate,
    NLIProbabilities,
)
from src.verification.nli_verifier import (
    InferenceError,
    ModelLoadError,
    NLIVerifier,
)


# ---------------------------------------------------------------------------
# Mock Helpers for Isolated Unit Testing
# ---------------------------------------------------------------------------


class MockTokenizer:
    """Mock HuggingFace tokenizer with exact token count simulation."""

    def __init__(self, model_max_length: int = 512, token_multiplier: float = 1.0) -> None:
        self.model_max_length = model_max_length
        self.token_multiplier = token_multiplier

    def encode(self, premise: str, hypothesis: str, add_special_tokens: bool = True) -> list[int]:
        # Count words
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

        # Pad to max_len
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
        ids = self.encode(premise, hypothesis, add_special_tokens=True)
        return {"input_ids": ids}


class MockModelConfig:
    """Mock HuggingFace config with dynamic id2label mappings."""

    def __init__(self, id2label: Optional[dict[int, str]] = None) -> None:
        # Default DistilRoBERTa NLI order: 0: contradiction, 1: neutral, 2: entailment
        if id2label is None:
            self.id2label = {0: "contradiction", 1: "neutral", 2: "entailment"}
        else:
            self.id2label = id2label
        self.label2id = {v: k for k, v in self.id2label.items()}


class MockNLIModel(torch.nn.Module):
    """Mock PyTorch classification model outputting controlled logits."""

    def __init__(
        self,
        config: Optional[MockModelConfig] = None,
        default_logits: Optional[list[float]] = None,
    ) -> None:
        super().__init__()
        self.config = config or MockModelConfig()
        # Default logits: uniform
        self.default_logits = default_logits or [0.0, 0.0, 0.0]
        self._custom_logits_by_keyword: dict[str, list[float]] = {}
        self.dummy_param = torch.nn.Parameter(torch.zeros(1))

    def set_logits_for_keyword(self, keyword: str, logits: list[float]) -> None:
        self._custom_logits_by_keyword[keyword] = logits

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> Any:
        batch_size = input_ids.shape[0]
        rows = []
        for _ in range(batch_size):
            rows.append(self.default_logits)

        logits_tensor = torch.tensor(rows, dtype=torch.float32)

        class Output:
            def __init__(self, logits: torch.Tensor) -> None:
                self.logits = logits

        return Output(logits_tensor)


@pytest.fixture
def mock_tokenizer() -> MockTokenizer:
    return MockTokenizer(model_max_length=512)


@pytest.fixture
def mock_model() -> MockNLIModel:
    return MockNLIModel()


@pytest.fixture
def sample_claim() -> AtomicClaim:
    return AtomicClaim(
        claim_id="claim_01",
        text="FAISS executes exact vector search.",
        source_citations=["S1"],
        sentence_index=0,
        claim_index=0,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="FAISS executes exact vector search [S1].",
    )


@pytest.fixture
def sample_candidate() -> EvidenceCandidate:
    return EvidenceCandidate(
        chunk_id="chunk_faiss",
        text="FAISS IndexFlatIP executes brute-force exact vector similarity search.",
        source_id="S1",
        document_id="faiss.pdf",
        page_number=1,
        retrieval_rank=1,
        relevance_score=0.92,
        score_type="rerank",
    )


@pytest.fixture
def sample_alignment(sample_claim: AtomicClaim, sample_candidate: EvidenceCandidate) -> EvidenceAlignment:
    return EvidenceAlignment(
        claim_id=sample_claim.claim_id,
        claim_text=sample_claim.text,
        status=EvidenceAlignmentStatus.MATCHED,
        candidates=[sample_candidate],
        bundle=None,
        source_citations=sample_claim.source_citations,
        alignment_method="explicit_citation",
        reason="Aligned via explicit citation [S1].",
        is_nli_ready=True,
    )


# ---------------------------------------------------------------------------
# 1. Verifier Initialization, Devices & Configuration
# ---------------------------------------------------------------------------


def test_verifier_init_defaults_and_validation() -> None:
    """Verifier initializes with valid defaults and validates parameter bounds."""
    verifier = NLIVerifier(device="cpu")
    assert verifier.model_name == "cross-encoder/nli-distilroberta-base"
    assert verifier.device_name == "cpu"
    assert verifier.batch_size == 4
    assert verifier.max_sequence_length == 512
    assert verifier.entailment_threshold == 0.70
    assert verifier.contradiction_threshold == 0.70
    assert verifier.is_loaded is False

    # Validation errors
    with pytest.raises(ValueError, match="model_name must be a non-empty string"):
        NLIVerifier(model_name="")

    with pytest.raises(ValueError, match="batch_size must be an integer >= 1"):
        NLIVerifier(batch_size=0)

    with pytest.raises(ValueError, match="max_sequence_length must be an integer >= 16"):
        NLIVerifier(max_sequence_length=15)

    with pytest.raises(ValueError, match="entailment_threshold must be a float in"):
        NLIVerifier(entailment_threshold=1.5)

    with pytest.raises(ValueError, match="Unsupported device: cuda"):
        NLIVerifier(device="cuda")


def test_verifier_device_resolution_mps_and_cpu() -> None:
    """Verifier resolves CPU and MPS correctly based on availability."""
    verifier_cpu = NLIVerifier(device="cpu")
    assert verifier_cpu.device_name == "cpu"

    # Auto-resolve
    verifier_auto = NLIVerifier()
    assert verifier_auto.device_name in ("mps", "cpu")


# ---------------------------------------------------------------------------
# 2. Dynamic Label Mapping & Softmax Normalization
# ---------------------------------------------------------------------------


def test_dynamic_label_mapping_distilroberta_order(mock_tokenizer: MockTokenizer) -> None:
    """Verifier resolves DistilRoBERTa label order (0: contradiction, 1: neutral, 2: entailment)."""
    cfg = MockModelConfig(id2label={0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"})
    # Logits: strongly favor entailment (idx 2)
    model = MockNLIModel(config=cfg, default_logits=[-2.0, -1.0, 4.0])

    verifier = NLIVerifier(
        device="cpu",
        model=model,
        tokenizer=mock_tokenizer,
        id2label=cfg.id2label,
        label2id=cfg.label2id,
    )

    assert verifier.is_loaded is True
    assert verifier.label_mapping["entailment"] == 2
    assert verifier.label_mapping["contradiction"] == 0
    assert verifier.label_mapping["neutral"] == 1

    probs = verifier._infer_pairs_batch(["FAISS is fast."], ["FAISS is quick."])
    assert len(probs) == 1
    assert probs[0].entailment > 0.90
    assert probs[0].predicted_label == "entailment"


def test_dynamic_label_mapping_deberta_order(mock_tokenizer: MockTokenizer) -> None:
    """Verifier dynamically adapts to DeBERTa label order (0: contradiction, 1: entailment, 2: neutral)."""
    cfg = MockModelConfig(id2label={0: "contradiction", 1: "entailment", 2: "neutral"})
    # Logits: strongly favor entailment (idx 1 in DeBERTa!)
    model = MockNLIModel(config=cfg, default_logits=[-3.0, 5.0, -2.0])

    verifier = NLIVerifier(
        device="cpu",
        model=model,
        tokenizer=mock_tokenizer,
        id2label=cfg.id2label,
        label2id=cfg.label2id,
    )

    assert verifier.label_mapping["entailment"] == 1
    assert verifier.label_mapping["contradiction"] == 0
    assert verifier.label_mapping["neutral"] == 2

    probs = verifier._infer_pairs_batch(["BM25 text."], ["BM25 text."])
    assert len(probs) == 1
    assert probs[0].entailment > 0.95
    assert probs[0].predicted_label == "entailment"


def test_dynamic_label_mapping_missing_required_label_raises(mock_tokenizer: MockTokenizer) -> None:
    """Missing any of the 3 required NLI labels raises ModelLoadError."""
    # Config missing 'contradiction'
    cfg = MockModelConfig(id2label={0: "positive", 1: "entailment", 2: "neutral"})
    model = MockNLIModel(config=cfg)

    with pytest.raises(ModelLoadError, match="missing required labels"):
        NLIVerifier(
            device="cpu",
            model=model,
            tokenizer=mock_tokenizer,
            id2label=cfg.id2label,
            label2id=cfg.label2id,
        )


def test_softmax_probability_normalization(mock_tokenizer: MockTokenizer) -> None:
    """Softmax probabilities are non-negative and sum strictly to 1.0."""
    cfg = MockModelConfig()
    model = MockNLIModel(config=cfg, default_logits=[1.5, 2.5, -0.5])

    verifier = NLIVerifier(
        device="cpu",
        model=model,
        tokenizer=mock_tokenizer,
        id2label=cfg.id2label,
        label2id=cfg.label2id,
    )

    probs = verifier._infer_pairs_batch(["premise"], ["hypothesis"])[0]
    total = probs.entailment + probs.neutral + probs.contradiction
    assert abs(total - 1.0) < 1e-4
    assert 0.0 <= probs.entailment <= 1.0
    assert 0.0 <= probs.neutral <= 1.0
    assert 0.0 <= probs.contradiction <= 1.0


# ---------------------------------------------------------------------------
# 3. Model Lifecycle & Lazy Loading
# ---------------------------------------------------------------------------


def test_lazy_loading_and_unload_lifecycle() -> None:
    """Verifier stays unloaded until explicitly requested, and releases resources on unload."""
    verifier = NLIVerifier(device="cpu")
    assert verifier.is_loaded is False

    # Mock injected model lifecycle
    verifier._model = MockNLIModel()
    verifier._tokenizer = MockTokenizer()
    verifier._label2id = {"entailment": 2, "neutral": 1, "contradiction": 0}
    verifier._is_injected = False  # Allow unload
    assert verifier.is_loaded is True

    verifier.unload_model()
    assert verifier.is_loaded is False
    assert verifier._model is None
    assert verifier._tokenizer is None


# ---------------------------------------------------------------------------
# 4. Strict 512 Token Budget Enforcement
# ---------------------------------------------------------------------------


def test_token_budget_boundary_512_passes_513_fails(mock_tokenizer: MockTokenizer) -> None:
    """512 tokens exactly is within budget; 513 tokens exceeds budget without truncation."""
    verifier = NLIVerifier(
        device="cpu",
        max_sequence_length=512,
        tokenizer=mock_tokenizer,
        model=MockNLIModel(),
        id2label={0: "contradiction", 1: "neutral", 2: "entailment"},
        label2id={"contradiction": 0, "neutral": 1, "entailment": 2},
    )

    # MockTokenizer adds 4 special tokens, so 508 words -> 512 tokens
    premise_508 = "word " * 507
    hypo_1 = "word"
    valid_512, count_512 = verifier._verify_pair_tokens(premise_508, hypo_1)
    assert valid_512 is True
    assert count_512 == 512

    # 509 words -> 513 tokens
    premise_509 = "word " * 508
    valid_513, count_513 = verifier._verify_pair_tokens(premise_509, hypo_1)
    assert valid_513 is False
    assert count_513 == 513


def test_overlength_pair_not_submitted_to_model(
    sample_claim: AtomicClaim,
    mock_tokenizer: MockTokenizer,
) -> None:
    """Overlength candidate is not passed to neural model; returns TOKEN_BUDGET_EXCEEDED verdict."""
    # Candidate with 600 words -> exceeds 512
    long_cand = EvidenceCandidate(
        chunk_id="chunk_overlength",
        text="information " * 600,
        source_id="S1",
    )
    alignment = EvidenceAlignment(
        claim_id=sample_claim.claim_id,
        claim_text=sample_claim.text,
        status=EvidenceAlignmentStatus.MATCHED,
        candidates=[long_cand],
    )

    verifier = NLIVerifier(
        device="cpu",
        max_sequence_length=512,
        tokenizer=mock_tokenizer,
        model=MockNLIModel(),
        id2label={0: "contradiction", 1: "neutral", 2: "entailment"},
        label2id={"contradiction": 0, "neutral": 1, "entailment": 2},
    )

    result = verifier.verify_claim(sample_claim, alignment)

    # Distinct typed verdict separating token-budget rejection from inference error
    assert result.verdict == ClaimVerificationVerdict.TOKEN_BUDGET_EXCEEDED
    assert result.is_short_circuited is False
    assert "exceeded the maximum token budget (512 tokens)" in result.reason
    assert result.claim_text == sample_claim.text
    assert result.primary_candidate is not None
    assert result.primary_candidate.candidate.text == long_cand.text
    assert result.primary_candidate.is_overlength is True
    assert result.primary_candidate.probabilities is None
    assert result.primary_candidate.pair_token_count is not None
    assert result.primary_candidate.pair_token_count > 512
    assert result.metadata.get("token_budget_exceeded") is True
    assert result.metadata.get("max_sequence_length") == 512
    assert result.metadata.get("pair_token_count") == result.primary_candidate.pair_token_count
    assert result.metadata.get("excess_tokens") == result.primary_candidate.pair_token_count - 512

    # Verify downstream serialization preserves the typed distinction
    d = result.to_dict()
    assert d["verdict"] == "token_budget_exceeded"
    assert d["evaluated_candidates"][0]["is_overlength"] is True
    assert d["evaluated_candidates"][0]["pair_token_count"] == result.primary_candidate.pair_token_count
    assert json.dumps(d) is not None


# ---------------------------------------------------------------------------
# 5. Alignment Short-Circuit States
# ---------------------------------------------------------------------------


def test_short_circuit_non_verifiable_claim(sample_alignment: EvidenceAlignment) -> None:
    """Non-verifiable claim (conversational/question/refusal) short-circuits to UNVERIFIABLE."""
    claim = AtomicClaim(
        claim_id="meta_0",
        text="I am happy to assist you with this question.",
        source_citations=[],
        sentence_index=0,
        claim_index=0,
        is_verifiable=False,
        extraction_method="conversational_meta_discourse",
        original_sentence="I am happy to assist you with this question.",
    )

    verifier = NLIVerifier(device="cpu")
    result = verifier.verify_claim(claim, sample_alignment)

    assert result.verdict == ClaimVerificationVerdict.UNVERIFIABLE
    assert result.is_short_circuited is True
    assert "conversational_meta_discourse" in result.reason
    assert result.confidence == 1.0


def test_short_circuit_no_relevant_evidence(sample_claim: AtomicClaim) -> None:
    """NO_RELEVANT_EVIDENCE alignment short-circuits to NOT_ENOUGH_INFO preserving local scope."""
    alignment = EvidenceAlignment(
        claim_id=sample_claim.claim_id,
        claim_text=sample_claim.text,
        status=EvidenceAlignmentStatus.NO_RELEVANT_EVIDENCE,
        candidates=[],
        reason="No evidence chunks were supplied in the local retrieval pool.",
    )

    verifier = NLIVerifier(device="cpu")
    result = verifier.verify_claim(sample_claim, alignment)

    assert result.verdict == ClaimVerificationVerdict.NOT_ENOUGH_INFO
    assert result.is_short_circuited is True
    assert "No evidence chunks were supplied in the local retrieval pool" in result.reason
    assert result.confidence == 0.0


def test_short_circuit_uncertain_alignment(sample_claim: AtomicClaim) -> None:
    """UNCERTAIN_ALIGNMENT short-circuits preserving uncertainty diagnostics."""
    alignment = EvidenceAlignment(
        claim_id=sample_claim.claim_id,
        claim_text=sample_claim.text,
        status=EvidenceAlignmentStatus.UNCERTAIN_ALIGNMENT,
        candidates=[],
        reason="No lexical overlap and no semantic retrieval scores available in supplied pool.",
    )

    verifier = NLIVerifier(device="cpu")
    result = verifier.verify_claim(sample_claim, alignment)

    assert result.verdict == ClaimVerificationVerdict.NOT_ENOUGH_INFO
    assert result.is_short_circuited is True
    assert "No lexical overlap and no semantic retrieval scores" in result.reason


def test_short_circuit_insufficient_context(sample_claim: AtomicClaim) -> None:
    """INSUFFICIENT_CONTEXT short-circuits without model execution."""
    cand = EvidenceCandidate(chunk_id="c_short", text="Short context.")
    alignment = EvidenceAlignment(
        claim_id=sample_claim.claim_id,
        claim_text=sample_claim.text,
        status=EvidenceAlignmentStatus.INSUFFICIENT_CONTEXT,
        candidates=[cand],
        reason="Evidence candidate text is below informative threshold.",
    )

    verifier = NLIVerifier(device="cpu")
    result = verifier.verify_claim(sample_claim, alignment)

    assert result.verdict == ClaimVerificationVerdict.NOT_ENOUGH_INFO
    assert result.is_short_circuited is True
    assert "below informative threshold" in result.reason


def test_short_circuit_empty_candidates(sample_claim: AtomicClaim) -> None:
    """Alignment with empty candidates list short-circuits safely."""
    alignment = EvidenceAlignment(
        claim_id=sample_claim.claim_id,
        claim_text=sample_claim.text,
        status=EvidenceAlignmentStatus.MATCHED,
        candidates=[],
    )
    verifier = NLIVerifier(device="cpu")
    result = verifier.verify_claim(sample_claim, alignment)
    assert result.verdict == ClaimVerificationVerdict.NOT_ENOUGH_INFO
    assert result.is_short_circuited is True


# ---------------------------------------------------------------------------
# 6. Single-Chunk Verdicts (SUPPORTED, CONTRADICTED, NOT_ENOUGH_INFO)
# ---------------------------------------------------------------------------


def test_single_chunk_verdict_supported(
    sample_claim: AtomicClaim,
    sample_alignment: EvidenceAlignment,
    mock_tokenizer: MockTokenizer,
) -> None:
    """High entailment probability yields SUPPORTED verdict."""
    cfg = MockModelConfig()
    # Entailment probability = 0.95 (idx 2)
    model = MockNLIModel(config=cfg, default_logits=[-3.0, -2.0, 4.0])

    verifier = NLIVerifier(
        device="cpu",
        model=model,
        tokenizer=mock_tokenizer,
        id2label=cfg.id2label,
        label2id=cfg.label2id,
        entailment_threshold=0.70,
    )

    result = verifier.verify_claim(sample_claim, sample_alignment)

    assert result.verdict == ClaimVerificationVerdict.SUPPORTED
    assert result.confidence >= 0.70
    assert result.is_short_circuited is False
    assert result.primary_candidate is not None
    assert result.primary_candidate.candidate.chunk_id == "chunk_faiss"
    assert "Claim is entailed by evidence chunk 'chunk_faiss'" in result.reason


def test_single_chunk_verdict_contradicted(
    sample_claim: AtomicClaim,
    sample_alignment: EvidenceAlignment,
    mock_tokenizer: MockTokenizer,
) -> None:
    """High contradiction probability yields CONTRADICTED verdict."""
    cfg = MockModelConfig()
    # Contradiction probability = 0.95 (idx 0)
    model = MockNLIModel(config=cfg, default_logits=[4.0, -2.0, -3.0])

    verifier = NLIVerifier(
        device="cpu",
        model=model,
        tokenizer=mock_tokenizer,
        id2label=cfg.id2label,
        label2id=cfg.label2id,
        contradiction_threshold=0.70,
    )

    result = verifier.verify_claim(sample_claim, sample_alignment)

    assert result.verdict == ClaimVerificationVerdict.CONTRADICTED
    assert result.confidence >= 0.70
    assert result.is_short_circuited is False
    assert "Claim is refuted by evidence chunk 'chunk_faiss'" in result.reason


def test_single_chunk_verdict_not_enough_info(
    sample_claim: AtomicClaim,
    sample_alignment: EvidenceAlignment,
    mock_tokenizer: MockTokenizer,
) -> None:
    """Diffuse or neutral probabilities yield NOT_ENOUGH_INFO verdict."""
    cfg = MockModelConfig()
    # Neutral probability = 0.75 (idx 1), entailment = 0.15, contradiction = 0.10
    model = MockNLIModel(config=cfg, default_logits=[-1.0, 2.5, -0.5])

    verifier = NLIVerifier(
        device="cpu",
        model=model,
        tokenizer=mock_tokenizer,
        id2label=cfg.id2label,
        label2id=cfg.label2id,
        entailment_threshold=0.70,
        contradiction_threshold=0.70,
    )

    result = verifier.verify_claim(sample_claim, sample_alignment)

    assert result.verdict == ClaimVerificationVerdict.NOT_ENOUGH_INFO
    assert result.is_short_circuited is False
    assert "is neutral or insufficient" in result.reason


# ---------------------------------------------------------------------------
# 7. Multi-Chunk Evaluation & Conflict Resolution
# ---------------------------------------------------------------------------


def test_multi_chunk_conflicting_evidence_entailment_does_not_override_contradiction(
    sample_claim: AtomicClaim,
    mock_tokenizer: MockTokenizer,
) -> None:
    """CRITICAL: One chunk entails and another contradicts -> CONFLICTING_EVIDENCE!

    Maximum entailment MUST NOT override contradictory evidence.
    """
    cand_entail = EvidenceCandidate(
        chunk_id="c_entail",
        text="FAISS executes exact brute-force vector search.",
        retrieval_rank=1,
    )
    cand_contra = EvidenceCandidate(
        chunk_id="c_contra",
        text="FAISS cannot perform exact search and only supports approximate clustering.",
        retrieval_rank=2,
    )
    alignment = EvidenceAlignment(
        claim_id=sample_claim.claim_id,
        claim_text=sample_claim.text,
        status=EvidenceAlignmentStatus.MATCHED,
        candidates=[cand_entail, cand_contra],
    )

    # Subclass mock to return entailment for cand 1 and contradiction for cand 2
    cfg = MockModelConfig()

    class DualOutcomeModel(MockNLIModel):
        def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> Any:
            # First row: entailment [contra=-3.0, neutral=-1.0, entail=4.0]
            # Second row: contradiction [contra=4.0, neutral=-1.0, entail=-3.0]
            logits = torch.tensor([
                [-3.0, -1.0, 4.0],
                [4.0, -1.0, -3.0],
            ], dtype=torch.float32)

            class Output:
                def __init__(self, lg: torch.Tensor) -> None:
                    self.logits = lg
            return Output(logits)

    verifier = NLIVerifier(
        device="cpu",
        model=DualOutcomeModel(config=cfg),
        tokenizer=mock_tokenizer,
        id2label=cfg.id2label,
        label2id=cfg.label2id,
        conflict_entailment_threshold=0.65,
        conflict_contradiction_threshold=0.65,
    )

    result = verifier.verify_claim(sample_claim, alignment)

    # Must detect conflict!
    assert result.verdict == ClaimVerificationVerdict.CONFLICTING_EVIDENCE
    assert "Conflicting evidence detected across retrieved chunks" in result.reason
    assert "Entailment does NOT override contradiction" in result.reason
    assert result.metadata.get("conflict_detected") is True
    assert "c_entail" in result.metadata.get("entailing_chunks", [])
    assert "c_contra" in result.metadata.get("contradicting_chunks", [])


def test_multi_chunk_entailment_corroboration(
    sample_claim: AtomicClaim,
    mock_tokenizer: MockTokenizer,
) -> None:
    """Multiple entailing chunks corroborate claim as SUPPORTED."""
    c1 = EvidenceCandidate(chunk_id="c1", text="FAISS vector search is exact.")
    c2 = EvidenceCandidate(chunk_id="c2", text="Exact similarity search is provided by FAISS.")
    alignment = EvidenceAlignment(
        claim_id=sample_claim.claim_id,
        claim_text=sample_claim.text,
        status=EvidenceAlignmentStatus.MATCHED,
        candidates=[c1, c2],
    )

    cfg = MockModelConfig()
    model = MockNLIModel(config=cfg, default_logits=[-3.0, -1.0, 4.0])

    verifier = NLIVerifier(
        device="cpu",
        model=model,
        tokenizer=mock_tokenizer,
        id2label=cfg.id2label,
        label2id=cfg.label2id,
    )

    result = verifier.verify_claim(sample_claim, alignment)
    assert result.verdict == ClaimVerificationVerdict.SUPPORTED
    assert len(result.evaluated_candidates) == 2


def test_multi_chunk_duplicate_candidates_deduplicated(
    sample_claim: AtomicClaim,
    mock_tokenizer: MockTokenizer,
) -> None:
    """Duplicate candidate chunks are deduplicated to prevent spurious corroboration."""
    c1 = EvidenceCandidate(chunk_id="c_same", text="Exact duplicate passage.")
    # Attempting to pass duplicate chunk_id in alignment raises ValueError per Phase 7B.2 invariant
    with pytest.raises(ValueError, match="Duplicate chunk_id 'c_same' found in alignment candidates"):
        EvidenceAlignment(
            claim_id=sample_claim.claim_id,
            claim_text=sample_claim.text,
            status=EvidenceAlignmentStatus.MATCHED,
            candidates=[c1, c1],
        )


def test_duplicate_chunks_cannot_establish_conflict_with_themselves(
    sample_claim: AtomicClaim,
    mock_tokenizer: MockTokenizer,
) -> None:
    """Duplicate candidate records with the same chunk_id cannot establish conflict with themselves."""
    c_same = EvidenceCandidate(chunk_id="chunk_same", text="Passage text.")
    cand_eval_1 = CandidateVerificationResult(
        candidate=c_same,
        probabilities=NLIProbabilities(entailment=0.90, neutral=0.05, contradiction=0.05),
        pair_token_count=30,
    )
    cand_eval_2 = CandidateVerificationResult(
        candidate=c_same,
        probabilities=NLIProbabilities(entailment=0.05, neutral=0.05, contradiction=0.90),
        pair_token_count=30,
    )

    verifier = NLIVerifier(device="cpu")
    alignment = EvidenceAlignment(
        claim_id=sample_claim.claim_id,
        claim_text=sample_claim.text,
        status=EvidenceAlignmentStatus.MATCHED,
        candidates=[c_same],
    )

    # Calling synthesis with duplicate candidates of the same chunk_id
    result = verifier._synthesize_claim_verdict(
        claim=sample_claim,
        alignment=alignment,
        evaluated_candidates=[cand_eval_1, cand_eval_2],
        latency_ms=1.0,
    )

    # Conflict requires genuinely distinct chunk_ids; duplicate chunk cannot conflict with itself
    assert result.verdict != ClaimVerificationVerdict.CONFLICTING_EVIDENCE
    assert result.metadata.get("conflict_detected") is not True


def test_distinct_chunks_conflicting_evidence_synthesis(
    sample_claim: AtomicClaim,
    mock_tokenizer: MockTokenizer,
) -> None:
    """Two genuinely distinct chunks, one strongly entailing and one contradicting, yield CONFLICTING_EVIDENCE."""
    c1 = EvidenceCandidate(chunk_id="chunk_alpha", text="FAISS runs on CPU with AVX2.")
    c2 = EvidenceCandidate(chunk_id="chunk_beta", text="FAISS requires NVIDIA CUDA GPU and cannot run on CPU.")

    eval_1 = CandidateVerificationResult(
        candidate=c1,
        probabilities=NLIProbabilities(entailment=0.91, neutral=0.05, contradiction=0.04),
        pair_token_count=35,
    )
    eval_2 = CandidateVerificationResult(
        candidate=c2,
        probabilities=NLIProbabilities(entailment=0.03, neutral=0.04, contradiction=0.93),
        pair_token_count=38,
    )

    verifier = NLIVerifier(device="cpu")
    alignment = EvidenceAlignment(
        claim_id=sample_claim.claim_id,
        claim_text=sample_claim.text,
        status=EvidenceAlignmentStatus.MATCHED,
        candidates=[c1, c2],
    )

    result = verifier._synthesize_claim_verdict(
        claim=sample_claim,
        alignment=alignment,
        evaluated_candidates=[eval_1, eval_2],
        latency_ms=2.5,
    )

    assert result.verdict == ClaimVerificationVerdict.CONFLICTING_EVIDENCE
    assert result.metadata["conflict_detected"] is True
    assert "chunk_alpha" in result.metadata["entailing_chunks"]
    assert "chunk_beta" in result.metadata["contradicting_chunks"]
    assert result.primary_candidate.candidate.chunk_id == "chunk_beta"  # Higher confidence (0.93 > 0.91)


def test_strong_entailment_and_neutral_does_not_produce_conflict(
    sample_claim: AtomicClaim,
    mock_tokenizer: MockTokenizer,
) -> None:
    """One strong entailment and neutral evidence do not produce CONFLICTING_EVIDENCE; yields SUPPORTED."""
    c1 = EvidenceCandidate(chunk_id="chunk_entail", text="FAISS supports IndexFlatIP search.")
    c2 = EvidenceCandidate(chunk_id="chunk_neutral", text="The weather was sunny in Cupertino today.")

    eval_1 = CandidateVerificationResult(
        candidate=c1,
        probabilities=NLIProbabilities(entailment=0.94, neutral=0.03, contradiction=0.03),
        pair_token_count=30,
    )
    eval_2 = CandidateVerificationResult(
        candidate=c2,
        probabilities=NLIProbabilities(entailment=0.04, neutral=0.91, contradiction=0.05),
        pair_token_count=32,
    )

    verifier = NLIVerifier(device="cpu")
    alignment = EvidenceAlignment(
        claim_id=sample_claim.claim_id,
        claim_text=sample_claim.text,
        status=EvidenceAlignmentStatus.MATCHED,
        candidates=[c1, c2],
    )

    result = verifier._synthesize_claim_verdict(
        claim=sample_claim,
        alignment=alignment,
        evaluated_candidates=[eval_1, eval_2],
        latency_ms=2.0,
    )

    assert result.verdict == ClaimVerificationVerdict.SUPPORTED
    assert result.primary_candidate.candidate.chunk_id == "chunk_entail"
    assert result.confidence == 0.94
    assert result.metadata.get("conflict_detected") is None


def test_strong_contradiction_and_neutral_does_not_produce_conflict(
    sample_claim: AtomicClaim,
    mock_tokenizer: MockTokenizer,
) -> None:
    """One strong contradiction and neutral evidence do not produce CONFLICTING_EVIDENCE; yields CONTRADICTED."""
    c1 = EvidenceCandidate(chunk_id="chunk_contra", text="FAISS is written in Cobol.")
    c2 = EvidenceCandidate(chunk_id="chunk_neutral", text="The library was developed by engineers.")

    eval_1 = CandidateVerificationResult(
        candidate=c1,
        probabilities=NLIProbabilities(entailment=0.02, neutral=0.03, contradiction=0.95),
        pair_token_count=28,
    )
    eval_2 = CandidateVerificationResult(
        candidate=c2,
        probabilities=NLIProbabilities(entailment=0.06, neutral=0.88, contradiction=0.06),
        pair_token_count=30,
    )

    verifier = NLIVerifier(device="cpu")
    alignment = EvidenceAlignment(
        claim_id=sample_claim.claim_id,
        claim_text=sample_claim.text,
        status=EvidenceAlignmentStatus.MATCHED,
        candidates=[c1, c2],
    )

    result = verifier._synthesize_claim_verdict(
        claim=sample_claim,
        alignment=alignment,
        evaluated_candidates=[eval_1, eval_2],
        latency_ms=2.0,
    )

    assert result.verdict == ClaimVerificationVerdict.CONTRADICTED
    assert result.primary_candidate.candidate.chunk_id == "chunk_contra"
    assert result.confidence == 0.95
    assert result.metadata.get("conflict_detected") is None


# ---------------------------------------------------------------------------
# 8. Provenance, Serialization & Batch Verification
# ---------------------------------------------------------------------------


def test_provenance_and_metadata_preservation(
    sample_claim: AtomicClaim,
    sample_alignment: EvidenceAlignment,
    mock_tokenizer: MockTokenizer,
) -> None:
    """Result preserves source citations, candidate provenance, and serializes cleanly."""
    cfg = MockModelConfig()
    model = MockNLIModel(config=cfg, default_logits=[-3.0, -1.0, 4.0])

    verifier = NLIVerifier(
        device="cpu",
        model=model,
        tokenizer=mock_tokenizer,
        id2label=cfg.id2label,
        label2id=cfg.label2id,
    )

    result = verifier.verify_claim(sample_claim, sample_alignment)

    assert result.source_citations == ("S1",)
    assert result.primary_candidate is not None
    assert result.primary_candidate.candidate.document_id == "faiss.pdf"

    # Serialization test
    d = result.to_dict()
    assert isinstance(d, dict)
    assert d["verdict"] == "supported"
    assert json.dumps(d) is not None

    # Deepcopy test
    res_copy = copy.deepcopy(result)
    assert res_copy.claim_id == result.claim_id
    assert res_copy.verdict == result.verdict


def test_batch_verification_verify_all_ordering_and_determinism(
    mock_tokenizer: MockTokenizer,
) -> None:
    """Batch verification preserves 1:1 order correspondence with input claims."""
    claim1 = AtomicClaim(
        claim_id="c1",
        text="FAISS search.",
        source_citations=[],
        sentence_index=0,
        claim_index=0,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="FAISS search.",
    )
    claim2 = AtomicClaim(
        claim_id="c2",
        text="BM25 search.",
        source_citations=[],
        sentence_index=1,
        claim_index=1,
        is_verifiable=True,
        extraction_method="atomic_sentence",
        original_sentence="BM25 search.",
    )

    cand1 = EvidenceCandidate(chunk_id="chk1", text="FAISS vector search passage.")
    cand2 = EvidenceCandidate(chunk_id="chk2", text="BM25 lexical search passage.")

    align1 = EvidenceAlignment(
        claim_id="c1",
        claim_text=claim1.text,
        status=EvidenceAlignmentStatus.MATCHED,
        candidates=[cand1],
    )
    align2 = EvidenceAlignment(
        claim_id="c2",
        claim_text=claim2.text,
        status=EvidenceAlignmentStatus.MATCHED,
        candidates=[cand2],
    )

    cfg = MockModelConfig()
    model = MockNLIModel(config=cfg, default_logits=[-2.0, -1.0, 3.0])

    verifier = NLIVerifier(
        device="cpu",
        model=model,
        tokenizer=mock_tokenizer,
        id2label=cfg.id2label,
        label2id=cfg.label2id,
    )

    results = verifier.verify_all([(claim1, align1), (claim2, align2)])

    assert len(results) == 2
    assert results[0].claim_id == "c1"
    assert results[1].claim_id == "c2"
    assert results[0].verdict == ClaimVerificationVerdict.SUPPORTED
    assert results[1].verdict == ClaimVerificationVerdict.SUPPORTED


def test_neural_inference_device_error_handling(
    sample_claim: AtomicClaim,
    sample_alignment: EvidenceAlignment,
    mock_tokenizer: MockTokenizer,
) -> None:
    """Neural inference exceptions are captured cleanly as VERIFICATION_ERROR without crashing."""
    cfg = MockModelConfig()

    class CrashingModel(MockNLIModel):
        def forward(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("MPS out of memory crash simulation.")

    # raise_on_error = False (default) returns VERIFICATION_ERROR
    verifier = NLIVerifier(
        device="cpu",
        model=CrashingModel(config=cfg),
        tokenizer=mock_tokenizer,
        id2label=cfg.id2label,
        label2id=cfg.label2id,
        raise_on_error=False,
    )

    result = verifier.verify_claim(sample_claim, sample_alignment)
    assert result.verdict == ClaimVerificationVerdict.VERIFICATION_ERROR
    assert "Neural inference error" in result.reason
    assert result.metadata.get("error_type") == "InferenceError"

    # raise_on_error = True raises typed InferenceError
    verifier_raise = NLIVerifier(
        device="cpu",
        model=CrashingModel(config=cfg),
        tokenizer=mock_tokenizer,
        id2label=cfg.id2label,
        label2id=cfg.label2id,
        raise_on_error=True,
    )
    with pytest.raises(InferenceError, match="Neural inference failed on device"):
        verifier_raise.verify_claim(sample_claim, sample_alignment)


def test_multi_chunk_neutral_only_evidence(
    sample_claim: AtomicClaim,
    mock_tokenizer: MockTokenizer,
) -> None:
    """Multi-chunk evidence that is purely neutral yields NOT_ENOUGH_INFO."""
    c1 = EvidenceCandidate(chunk_id="c1", text="Neutral statement 1 about database storage.")
    c2 = EvidenceCandidate(chunk_id="c2", text="Neutral statement 2 about indexing trees.")
    alignment = EvidenceAlignment(
        claim_id=sample_claim.claim_id,
        claim_text=sample_claim.text,
        status=EvidenceAlignmentStatus.MATCHED,
        candidates=[c1, c2],
    )

    cfg = MockModelConfig()
    # High neutral probability (idx 1), low entailment & contradiction
    model = MockNLIModel(config=cfg, default_logits=[-2.0, 3.5, -2.0])

    verifier = NLIVerifier(
        device="cpu",
        model=model,
        tokenizer=mock_tokenizer,
        id2label=cfg.id2label,
        label2id=cfg.label2id,
    )

    result = verifier.verify_claim(sample_claim, alignment)
    assert result.verdict == ClaimVerificationVerdict.NOT_ENOUGH_INFO
    assert len(result.evaluated_candidates) == 2
    assert "is neutral or insufficient" in result.reason


def test_model_load_failure_exception_handling(
    sample_claim: AtomicClaim,
    sample_alignment: EvidenceAlignment,
) -> None:
    """Non-existent model name raises ModelLoadError or returns VERIFICATION_ERROR."""
    with patch("transformers.AutoTokenizer.from_pretrained", side_effect=OSError("Local model files not found")):
        verifier_raise = NLIVerifier(
            model_name="non_existent/fake_model_path_12345",
            device="cpu",
            raise_on_error=True,
        )
        with pytest.raises(ModelLoadError, match="Failed to load NLI model"):
            verifier_raise.ensure_loaded()

        verifier_catch = NLIVerifier(
            model_name="non_existent/fake_model_path_12345",
            device="cpu",
            raise_on_error=False,
        )
        result = verifier_catch.verify_claim(sample_claim, sample_alignment)
        assert result.verdict == ClaimVerificationVerdict.VERIFICATION_ERROR
        assert "Verification failed due to model load error" in result.reason


def test_nli_probabilities_validation_bounds() -> None:
    """NLIProbabilities validates that values are in [0, 1] and sum approximately to 1.0."""
    valid = NLIProbabilities(entailment=0.8, neutral=0.15, contradiction=0.05)
    assert valid.predicted_label == "entailment"
    assert valid.to_dict()["predicted_label"] == "entailment"

    # Negative probability
    with pytest.raises(ValueError, match="must be in"):
        NLIProbabilities(entailment=-0.1, neutral=0.6, contradiction=0.5)

    # Exceeds 1.0
    with pytest.raises(ValueError, match="must be in"):
        NLIProbabilities(entailment=1.2, neutral=0.0, contradiction=0.0)

    # Sum != 1.0
    with pytest.raises(ValueError, match="must sum to approximately 1.0"):
        NLIProbabilities(entailment=0.2, neutral=0.2, contradiction=0.2)


def test_candidate_verification_result_validation(sample_candidate: EvidenceCandidate) -> None:
    """CandidateVerificationResult validates candidate and pair token types."""
    probs = NLIProbabilities(entailment=0.9, neutral=0.05, contradiction=0.05)
    valid = CandidateVerificationResult(
        candidate=sample_candidate,
        probabilities=probs,
        pair_token_count=50,
    )
    assert valid.pair_token_count == 50
    assert valid.to_dict()["chunk_id"] == "chunk_faiss"

    with pytest.raises(TypeError, match="candidate must be an EvidenceCandidate"):
        CandidateVerificationResult(candidate="invalid")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="probabilities must be NLIProbabilities"):
        CandidateVerificationResult(candidate=sample_candidate, probabilities="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="pair_token_count must be an integer >= 0"):
        CandidateVerificationResult(candidate=sample_candidate, pair_token_count=-5)


def test_claim_verification_result_validation(
    sample_candidate: EvidenceCandidate,
) -> None:
    """ClaimVerificationResult validates fields, immutability, and serialization."""
    probs = NLIProbabilities(entailment=0.9, neutral=0.05, contradiction=0.05)
    cand_res = CandidateVerificationResult(candidate=sample_candidate, probabilities=probs)

    valid = ClaimVerificationResult(
        claim_id="clm1",
        claim_text="Text",
        verdict=ClaimVerificationVerdict.SUPPORTED,
        confidence=0.9,
        alignment_status=EvidenceAlignmentStatus.MATCHED,
        evaluated_candidates=[cand_res],
        metadata={"diag": "value"},
    )
    assert valid.confidence == 0.9

    # Immutability
    with pytest.raises(TypeError):
        valid.metadata["diag"] = "mutated"  # type: ignore[index]

    with pytest.raises(ValueError, match="claim_id must be a non-empty string"):
        ClaimVerificationResult(
            claim_id="",
            claim_text="Text",
            verdict=ClaimVerificationVerdict.SUPPORTED,
            confidence=0.9,
            alignment_status=EvidenceAlignmentStatus.MATCHED,
        )

    with pytest.raises(TypeError, match="verdict must be a ClaimVerificationVerdict"):
        ClaimVerificationResult(
            claim_id="c1",
            claim_text="Text",
            verdict="supported",  # type: ignore[arg-type]
            confidence=0.9,
            alignment_status=EvidenceAlignmentStatus.MATCHED,
        )


def test_verify_claim_type_errors(
    sample_claim: AtomicClaim,
    sample_alignment: EvidenceAlignment,
) -> None:
    """verify_claim and verify_all validate input argument types."""
    verifier = NLIVerifier(device="cpu")
    with pytest.raises(TypeError, match="claim must be an AtomicClaim"):
        verifier.verify_claim("not_a_claim", sample_alignment)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="alignment must be an EvidenceAlignment"):
        verifier.verify_claim(sample_claim, "not_an_alignment")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="claim_alignment_pairs must be a list"):
        verifier.verify_all("not_a_list")  # type: ignore[arg-type]


def test_verify_pair_tokens_without_tokenizer() -> None:
    """Tokenizer-free token estimation fallback functions properly."""
    verifier = NLIVerifier(device="cpu")
    is_valid, count = verifier._verify_pair_tokens("Short premise text.", "Short hypothesis text.")
    assert is_valid is True
    assert count > 0


# ---------------------------------------------------------------------------
# 11. Phase 7B.5.5 Relevance Gating and Multi-Entry Unit Tests
# ---------------------------------------------------------------------------


def test_relevance_gated_candidate_excluded_from_conflict_synthesis(
    sample_claim: AtomicClaim,
) -> None:
    """An unlocalized relevance-gated candidate cannot trigger false CONFLICTING_EVIDENCE."""
    c_entail = EvidenceCandidate(
        chunk_id="chunk_supported",
        text="A decentralized blockchain ensures immutability of transaction logs.",
        document_id="doc.pdf",
        page_number=3,
        metadata={"is_localized": True},
    )
    c_gated = EvidenceCandidate(
        chunk_id="chunk_irrelevant",
        text="Arbitrary unrelated text about network socket programming.",
        document_id="doc.pdf",
        page_number=1,
        metadata={
            "is_localized": False,
            "localization_fallback_reason": "no_sentence_overlap_threshold_met",
            "is_relevance_gated": True,
        },
    )

    eval_entail = CandidateVerificationResult(
        candidate=c_entail,
        probabilities=NLIProbabilities(entailment=0.92, neutral=0.05, contradiction=0.03),
        pair_token_count=30,
    )
    # Even if NLI misclassified the unlocalized text as contradiction
    eval_gated = CandidateVerificationResult(
        candidate=c_gated,
        probabilities=NLIProbabilities(entailment=0.05, neutral=0.05, contradiction=0.90),
        pair_token_count=30,
    )

    verifier = NLIVerifier(device="cpu", entailment_threshold=0.70, contradiction_threshold=0.70)
    alignment = EvidenceAlignment(
        claim_id=sample_claim.claim_id,
        claim_text=sample_claim.text,
        status=EvidenceAlignmentStatus.MATCHED,
        candidates=[c_entail, c_gated],
    )

    result = verifier._synthesize_claim_verdict(
        claim=sample_claim,
        alignment=alignment,
        evaluated_candidates=[eval_entail, eval_gated],
        latency_ms=1.5,
    )

    assert result.verdict == ClaimVerificationVerdict.SUPPORTED
    assert result.confidence == 0.92
    assert result.primary_candidate is not None
    assert result.primary_candidate.candidate.chunk_id == "chunk_supported"
    assert result.metadata.get("relevance_gated_count") == 1
    gated_info = result.metadata.get("relevance_gated_candidates", [])
    assert len(gated_info) == 1
    assert gated_info[0]["chunk_id"] == "chunk_irrelevant"
    assert gated_info[0]["exclusion_reason"] == "no_sentence_overlap_threshold_met"


def test_all_relevance_gated_candidates_yield_not_enough_info(
    sample_claim: AtomicClaim,
) -> None:
    """When all candidates are relevance-gated, verdict is NOT_ENOUGH_INFO, never CONTRADICTED."""
    c_gated1 = EvidenceCandidate(
        chunk_id="chunk_irr1",
        text="Text A",
        document_id="doc.pdf",
        page_number=1,
        metadata={
            "is_localized": False,
            "localization_fallback_reason": "no_sentence_overlap_threshold_met",
            "is_relevance_gated": True,
        },
    )
    c_gated2 = EvidenceCandidate(
        chunk_id="chunk_irr2",
        text="Text B",
        document_id="doc.pdf",
        page_number=2,
        metadata={
            "is_localized": False,
            "localization_fallback_reason": "no_sentence_overlap_threshold_met",
            "is_relevance_gated": True,
        },
    )

    eval_1 = CandidateVerificationResult(
        candidate=c_gated1,
        probabilities=NLIProbabilities(entailment=0.05, neutral=0.05, contradiction=0.90),
        pair_token_count=20,
    )
    eval_2 = CandidateVerificationResult(
        candidate=c_gated2,
        probabilities=NLIProbabilities(entailment=0.10, neutral=0.80, contradiction=0.10),
        pair_token_count=20,
    )

    verifier = NLIVerifier(device="cpu")
    alignment = EvidenceAlignment(
        claim_id=sample_claim.claim_id,
        claim_text=sample_claim.text,
        status=EvidenceAlignmentStatus.MATCHED,
        candidates=[c_gated1, c_gated2],
    )

    result = verifier._synthesize_claim_verdict(
        claim=sample_claim,
        alignment=alignment,
        evaluated_candidates=[eval_1, eval_2],
        latency_ms=1.0,
    )

    assert result.verdict == ClaimVerificationVerdict.NOT_ENOUGH_INFO
    assert "Absence of relevant evidence is classified as NOT_ENOUGH_INFO, not contradiction" in result.reason
    assert result.metadata.get("gating_policy") == "absence_of_relevant_evidence_is_not_contradiction"
    assert result.metadata.get("relevance_gated_count") == 2
