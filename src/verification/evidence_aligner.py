"""Evidence alignment engine for AEG-RAG.

Maps AtomicClaim objects from Phase 7A to candidate evidence chunks from the retrieval
pool, evaluates token-bounded multi-chunk context bundles for cross-encoder/nli-distilroberta-base,
and preserves complete document and chunk provenance without hallucinating corpus-wide coverage.
"""

from __future__ import annotations

from dataclasses import replace

import logging
import math
import re
from typing import Any, Optional, Union

from src.generation.prompt_builder import SourceReference
from src.retrieval.bm25_store import BM25SearchResult
from src.retrieval.hybrid_retriever import HybridSearchResult
from src.retrieval.reranker import RerankedResult
from src.retrieval.router import RoutedRetrievalResult
from src.retrieval.vector_store import VectorSearchResult
from src.verification.claim_extractor import AtomicClaim
from src.verification.models import (
    EvidenceAlignment,
    EvidenceAlignmentStatus,
    EvidenceBundle,
    EvidenceCandidate,
)

logger = logging.getLogger(__name__)

# Common English stopwords to ignore during lexical overlap alignment
STOPWORDS: frozenset[str] = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does",
    "doesn't", "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had",
    "hadn't", "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her",
    "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd",
    "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself",
    "let's", "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of", "off",
    "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own",
    "same", "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then", "there",
    "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we", "we'd",
    "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "when's", "where",
    "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with", "won't",
    "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves",
})

# Negation terms that must be preserved during evidence localization
NEGATION_WORDS: frozenset[str] = frozenset({
    "not", "no", "never", "cannot", "neither", "nor", "none", "without", "n't", "barely", "hardly", "scarcely",
})

# Common English and academic abbreviations that should not trigger sentence boundaries
ABBREVIATIONS: frozenset[str] = frozenset({
    "e.g.", "i.e.", "et al.", "al.", "vs.", "etc.", "fig.", "figs.", "tab.",
    "tabs.", "sec.", "secs.", "ref.", "refs.", "dr.", "prof.", "mr.", "ms.",
    "mrs.", "inc.", "ltd.", "corp.", "no.", "nos.", "vol.", "vols.", "p.", "pp.",
    "approx.", "dept.", "univ.",
})

# Verified usable maximum sequence length for cross-encoder/nli-distilroberta-base.
# Although config.json reports max_position_embeddings: 514, RoBERTa architectures reserve position 0
# for the padding token offset, meaning positions range from 2 to 513. Sequences of 513 or more tokens
# attempt to index position 514 and raise IndexError/RuntimeError in PyTorch.
# CrossEncoder.max_seq_length and AutoTokenizer.model_max_length are both exactly 512.
DISTILROBERTA_USABLE_MAX_LENGTH: int = 512

# Score type priority for cross-strategy ranking and deduplication.
# Lower integer represents higher confidence / precision stage in AEG-RAG.
SCORE_TYPE_PRIORITY: dict[str, int] = {
    "cross_encoder": 1,
    "rerank": 1,
    "rrf": 2,
    "cosine": 3,
    "dense": 3,
    "bm25": 4,
    "sparse": 4,
    "lexical_overlap": 5,
    "raw": 6,
}


class EvidenceAligner:
    """Deterministic evidence alignment engine associating claims with retrieved evidence chunks."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-distilroberta-base",
        max_candidates_per_claim: int = 3,
        max_sequence_length: Optional[int] = None,
        min_informative_words: int = 4,
        tokenizer: Optional[Any] = None,
        enable_localization: bool = True,
        enable_multi_entry_bundling: bool = True,
        prefer_self_contained_qa: bool = False,
    ) -> None:
        """Initialize the EvidenceAligner with configuration.

        Args:
            model_name: Target NLI model name for tokenizer lazy-loading.
            max_candidates_per_claim: Maximum candidate chunks to align with a single claim.
            max_sequence_length: Optional sequence token ceiling (defaults to model's verified usable max 512).
            min_informative_words: Minimum word threshold to distinguish sufficient from insufficient context.
            tokenizer: Optional injected tokenizer (used for testing without downloading weights).
            enable_localization: Whether to localize multi-sentence evidence chunks to relevant sentence windows.
            enable_multi_entry_bundling: Whether to combine complementary Q&A entries across chunks.
            prefer_self_contained_qa: Opt-in guarded literal Q&A answer localization.

        Raises:
            ValueError: If parameters are invalid.
        """
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if not isinstance(max_candidates_per_claim, int) or max_candidates_per_claim < 1:
            raise ValueError(f"max_candidates_per_claim must be >= 1, got {max_candidates_per_claim}")
        if max_sequence_length is not None and (
            not isinstance(max_sequence_length, int) or max_sequence_length < 16
        ):
            raise ValueError(f"max_sequence_length must be an integer >= 16, got {max_sequence_length}")
        if not isinstance(min_informative_words, int) or min_informative_words < 1:
            raise ValueError(f"min_informative_words must be >= 1, got {min_informative_words}")

        self.model_name = model_name.strip()
        self.max_candidates = max_candidates_per_claim
        self.min_words = min_informative_words
        self._custom_max_seq = max_sequence_length
        self.enable_localization = bool(enable_localization)
        self.enable_multi_entry_bundling = bool(enable_multi_entry_bundling)
        self.prefer_self_contained_qa = bool(prefer_self_contained_qa)

        self._tokenizer: Optional[Any] = tokenizer
        self._tokenizer_status = "initialized" if tokenizer is not None else "unattempted"
        self._resolved_max_length: Optional[int] = max_sequence_length

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def is_tokenizer_available(self) -> bool:
        """Check whether a valid tokenizer is currently loaded and operational."""
        tok = self._get_tokenizer()
        return tok is not None

    def set_tokenizer(self, tokenizer: Optional[Any]) -> None:
        """Inject or replace the active tokenizer instance."""
        self._tokenizer = tokenizer
        self._tokenizer_status = "available" if tokenizer is not None else "unavailable"

    @staticmethod
    def split_sentences(text: str) -> list[str]:
        """Split text into constituent sentences while protecting decimals, abbreviations, and list numbers."""
        if not text or not text.strip():
            return []

        # Step 0: Normalize soft single newlines within paragraphs while preserving double newlines
        protected = re.sub(r"(?<!\n)\n(?!\n)", " ", text)

        # Step 1: Protect decimal numbers (e.g. 3.14 -> 3__DEC__14)
        protected = re.sub(r"(\d+)\.(\d+)", r"\1__DEC__\2", protected)

        # Step 2: Protect code backticks
        backtick_map: dict[str, str] = {}

        def _save_backticks(match: re.Match) -> str:
            placeholder = f"__CODE_{len(backtick_map)}__"
            backtick_map[placeholder] = match.group(0)
            return placeholder

        protected = re.sub(r"`[^`]+`", _save_backticks, protected)

        # Step 3: Protect known abbreviations
        def _protect_abbr(match: re.Match) -> str:
            return match.group(0).replace(".", "__DOT__")

        for abbr in ABBREVIATIONS:
            pattern = re.compile(r"\b" + re.escape(abbr), re.IGNORECASE)
            protected = pattern.sub(_protect_abbr, protected)

        # Step 4: Protect alphanumeric dot patterns (e.g. v2.1, sec.2)
        protected = re.sub(r"\b([a-zA-Z]+)\.(\d+)", r"\1__DOT__\2", protected)

        # Step 5: Protect question labels (e.g. "Q1. ", "Q25. ", "Q88. ")
        protected = re.sub(r"\b(Q\d+)\.\s+", r"__QLBL_\1__ ", protected)

        # Step 6: Protect numbered list markers (e.g. "1. " or "\n2. ")
        protected = re.sub(r"(?:^|\n)\s*(\d+)\.\s+", r"\n__NUM_\1__ ", protected)
        protected = re.sub(r"(?<=\s)(\d+)\.\s+", r"__NUM_\1__ ", protected)

        # Step 7: Split on sentence terminal punctuation followed by space or newline
        sentence_splits = re.split(r"(?<=[.!?])\s+|\n+", protected)

        restored_sentences: list[str] = []
        for s in sentence_splits:
            s_clean = s.strip()
            if not s_clean:
                continue
            s_clean = s_clean.replace("__DEC__", ".")
            s_clean = s_clean.replace("__DOT__", ".")
            s_clean = re.sub(r"__QLBL_(Q\d+)__", r"\1.", s_clean)
            s_clean = re.sub(r"__NUM_(\d+)__", r"\1.", s_clean)
            for placeholder, original in backtick_map.items():
                s_clean = s_clean.replace(placeholder, original)
            if s_clean:
                restored_sentences.append(s_clean)

        return restored_sentences

    @staticmethod
    def _stem_tokens(tokens: set[str]) -> set[str]:
        """Perform conservative morphological normalization (plural/tense suffixes)."""
        res = set(tokens)
        for t in tokens:
            if t.endswith("s") and len(t) > 3:
                res.add(t[:-1])
            if t.endswith("es") and len(t) > 4:
                res.add(t[:-2])
            if t.endswith("ing") and len(t) > 5:
                res.add(t[:-3])
            if t.endswith("ed") and len(t) > 4:
                res.add(t[:-2])
        return res

    @staticmethod
    def _segment_qa_entries(sentences: list[str]) -> list[dict[str, Any]]:
        """Segment constituent sentences into distinct Q&A entries if structured."""
        entries: list[dict[str, Any]] = []
        cur_lbl: str = "preamble"
        cur_idxs: list[int] = []

        for idx, s in enumerate(sentences):
            m = re.match(r"^(?:(Q\d+)[\.:]|Question\s*(\d*)[\.:])", s.strip(), re.IGNORECASE)
            if m:
                if cur_idxs:
                    entries.append({"label": cur_lbl, "indices": cur_idxs})
                cur_lbl = (m.group(1) or f"Q{m.group(2)}").upper()
                cur_idxs = [idx]
            else:
                cur_idxs.append(idx)

        if cur_idxs:
            entries.append({"label": cur_lbl, "indices": cur_idxs})

        return entries

    def _exact_qa_answer(
        self, candidate: EvidenceCandidate, claim_text: str, sentences: list[str]
    ) -> Optional[EvidenceCandidate]:
        """Narrow literal Q&A answers without discarding relevant qualifications.

        NLI still decides the verdict. The original full chunk is retained when
        the matching entry is qualified, a correction refers back to it, or a
        related entry contains negation/conditions.
        """

        def normalize(value):
            return re.sub(r"\s+", " ", value).strip().rstrip(".!?").casefold()

        target = normalize(claim_text)
        risky = re.compile(
            r"\b(?:not|no|never|false|incorrect|wrong|untrue|myth|disproved|rejected|"
            r"disputed|alleged|claimed|claims|believe|hypothetical|suppose|assume|"
            r"however|but|except|only|unless|if|provided|limited|without|"
            r"unreliable|misleading|outdated|formerly|previously|until)\b",
            re.IGNORECASE,
        )
        correction = re.compile(
            r"\b(?:false|incorrect|wrong|untrue|myth|disproved|rejected|disputed)\b|"
            r"\b(?:preceding|previous|earlier)\s+(?:answer|definition|statement|claim)\b",
            re.IGNORECASE,
        )
        coreference = re.compile(r"^(?:it|its|they|their|this|these|those|such|he|she)\b", re.IGNORECASE)
        entries = self._segment_qa_entries(sentences)
        claim_tokens = self._stem_tokens(self._extract_claim_tokens(claim_text)[0])

        def protected(context):
            metadata = dict(candidate.metadata)
            metadata.update(
                is_localized=False,
                localization_method="context_guard_full_chunk",
                context_guard="negation_reporting_or_qualification",
                context_guard_terms=sorted(set(risky.findall(context))),
                original_chunk_text=candidate.text,
                original_chunk_id=candidate.chunk_id,
            )
            return replace(candidate, metadata=metadata)

        for entry in entries:
            if entry["label"] == "preamble":
                continue
            for idx in entry["indices"]:
                sentence = re.sub(r"^(?:answer|ans)\s*:\s*", "", sentences[idx], flags=re.IGNORECASE)
                if normalize(sentence) != target or coreference.search(sentence):
                    continue
                context = " ".join(sentences[i] for i in entry["indices"])
                if risky.search(context):
                    return protected(context)
                if correction.search(candidate.text):
                    return protected(candidate.text)
                for other in entries:
                    if other is entry:
                        continue
                    other_text = " ".join(sentences[i] for i in other["indices"])
                    other_tokens = self._stem_tokens(self._extract_claim_tokens(other_text)[0])
                    if risky.search(other_text) and len(claim_tokens.intersection(other_tokens)) >= 2:
                        return protected(other_text)
                count, verified = self._count_pair_tokens(sentence, claim_text)
                if count > self._get_max_sequence_length():
                    continue
                metadata = dict(candidate.metadata)
                metadata.update(
                    is_localized=True,
                    localization_method="self_contained_qa_sentence",
                    original_chunk_id=candidate.chunk_id,
                    original_chunk_text=candidate.text,
                    qa_entry=entry["label"],
                    localized_start_sentence=idx,
                    localized_end_sentence=idx,
                    context_guard="unqualified_answer_with_related_context_checked",
                )
                return replace(
                    candidate,
                    text=sentence,
                    token_count=count if verified else None,
                    is_token_verified=verified,
                    metadata=metadata,
                )
        return None

    def localize_candidate(
        self,
        candidate: EvidenceCandidate,
        claim_text: str,
    ) -> EvidenceCandidate:
        """Localize candidate evidence chunk to the most relevant sentence window for the claim.

        Prevents cross-encoder attention dilution on multi-claim/multi-question ~400-token chunks
        while strictly preserving provenance, sequence budget limits, and explicit negation.
        """
        if not isinstance(candidate, EvidenceCandidate):
            raise TypeError(f"candidate must be an EvidenceCandidate, got {type(candidate).__name__}")
        if not isinstance(claim_text, str):
            raise TypeError(f"claim_text must be a str, got {type(claim_text).__name__}")

        # If localization is disabled or candidate already localized, return as-is
        if not self.enable_localization:
            return candidate
        if candidate.metadata.get("is_localized") is True:
            return candidate

        sentences = self.split_sentences(candidate.text)
        total_sentences = len(sentences)
        if self.prefer_self_contained_qa:
            exact = self._exact_qa_answer(candidate, claim_text, sentences)
            if exact is not None:
                return exact

        if total_sentences <= 1:
            # Single-sentence chunk: no localization needed
            meta = dict(candidate.metadata)
            meta["is_localized"] = False
            meta["localization_fallback_reason"] = "single_sentence_chunk"
            meta["original_chunk_id"] = candidate.chunk_id
            meta["original_chunk_text"] = candidate.text
            meta["total_chunk_sentences"] = total_sentences
            return EvidenceCandidate(
                chunk_id=candidate.chunk_id,
                text=candidate.text,
                source_id=candidate.source_id,
                document_id=candidate.document_id,
                page_number=candidate.page_number,
                retrieval_rank=candidate.retrieval_rank,
                relevance_score=candidate.relevance_score,
                raw_score=candidate.raw_score,
                score_type=candidate.score_type,
                token_count=candidate.token_count,
                is_token_verified=candidate.is_token_verified,
                metadata=meta,
            )

        claim_content, claim_salient = self._extract_claim_tokens(claim_text)
        if not claim_content:
            meta = dict(candidate.metadata)
            meta["is_localized"] = False
            meta["localization_fallback_reason"] = "no_claim_content_words"
            meta["original_chunk_id"] = candidate.chunk_id
            meta["original_chunk_text"] = candidate.text
            meta["total_chunk_sentences"] = total_sentences
            return EvidenceCandidate(
                chunk_id=candidate.chunk_id,
                text=candidate.text,
                source_id=candidate.source_id,
                document_id=candidate.document_id,
                page_number=candidate.page_number,
                retrieval_rank=candidate.retrieval_rank,
                relevance_score=candidate.relevance_score,
                raw_score=candidate.raw_score,
                score_type=candidate.score_type,
                token_count=candidate.token_count,
                is_token_verified=candidate.is_token_verified,
                metadata=meta,
            )

        # Score each sentence for content overlap, salient tokens, and negation
        sentence_scores: list[float] = []
        matching_indices: list[int] = []
        negation_indices: list[int] = []

        for idx, sent in enumerate(sentences):
            s_content, s_salient = self._extract_claim_tokens(sent)
            intersection = claim_content.intersection(s_content)
            salient_int = claim_salient.intersection(s_salient)
            overlap_ratio = len(intersection) / len(claim_content)

            # Check for negation words in sentence
            sent_words = re.findall(r"\b[a-zA-Z0-9_\-\.']+\b", sent.lower())
            has_negation = any(w in NEGATION_WORDS or w.endswith("n't") for w in sent_words)
            if has_negation and (len(intersection) >= 1 or len(salient_int) >= 1):
                negation_indices.append(idx)

            # Match criteria: either salient match, >= 2 shared content tokens, or >= 20% overlap
            is_match = False
            if len(claim_content) <= 2:
                if len(salient_int) >= 1 or overlap_ratio >= 0.50:
                    is_match = True
            else:
                if len(salient_int) >= 1 or (len(intersection) >= 2 and overlap_ratio >= 0.20):
                    is_match = True

            # If negation is present and related, ensure it is marked as matching
            if has_negation and (len(intersection) >= 1 or len(salient_int) >= 1):
                is_match = True

            score = (
                len(intersection) * 1.0
                + len(salient_int) * 2.0
                + overlap_ratio * 3.0
                + (5.0 if has_negation and is_match else 0.0)
            )
            sentence_scores.append(score)
            if is_match:
                matching_indices.append(idx)

        # Fallback if no sentences matched
        if not matching_indices:
            meta = dict(candidate.metadata)
            meta["is_localized"] = False
            meta["localization_fallback_reason"] = "no_sentence_overlap_threshold_met"
            meta["is_relevance_gated"] = True
            meta["relevance_gating_reason"] = "no_sentence_overlap_threshold_met"
            meta["original_chunk_id"] = candidate.chunk_id
            meta["original_chunk_text"] = candidate.text
            meta["total_chunk_sentences"] = total_sentences
            return EvidenceCandidate(
                chunk_id=candidate.chunk_id,
                text=candidate.text,
                source_id=candidate.source_id,
                document_id=candidate.document_id,
                page_number=candidate.page_number,
                retrieval_rank=candidate.retrieval_rank,
                relevance_score=candidate.relevance_score,
                raw_score=candidate.raw_score,
                score_type=candidate.score_type,
                token_count=candidate.token_count,
                is_token_verified=candidate.is_token_verified,
                metadata=meta,
            )

        # Identify primary match index
        best_idx = max(matching_indices, key=lambda i: sentence_scores[i])

        # Multi-entry Q&A bundling: check if candidate contains structured Q&A entries
        # that provide complementary evidence for a multi-aspect claim
        qa_entries = self._segment_qa_entries(sentences)
        distinct_qa = [e for e in qa_entries if e["label"] not in ("preamble", "chunk")]

        if len(distinct_qa) >= 2:
            c_stemmed = self._stem_tokens(claim_content)
            matching_qa_entries: list[dict[str, Any]] = []

            for entry in distinct_qa:
                entry_matching = [i for i in entry["indices"] if i in matching_indices]
                if not entry_matching:
                    continue

                entry_sentences = [sentences[i] for i in entry["indices"]]
                entry_text = " ".join(entry_sentences)
                e_content, e_salient = self._extract_claim_tokens(entry_text)
                e_stemmed = self._stem_tokens(e_content)

                shared_stemmed = c_stemmed.intersection(e_stemmed)
                shared_salient = claim_salient.intersection(e_salient)

                if len(shared_stemmed) >= 2 or len(shared_salient) >= 1:
                    entry_score = sum(sentence_scores[i] for i in entry_matching)
                    has_core_salient = bool(shared_salient or any(len(t) > 3 for t in shared_stemmed))
                    matching_qa_entries.append({
                        "label": entry["label"],
                        "indices": entry["indices"],
                        "score": entry_score,
                        "shared_count": len(shared_stemmed) + len(shared_salient) * 2,
                        "has_core_salient": has_core_salient,
                        "text": entry_text,
                    })

            if len(matching_qa_entries) >= 2:
                matching_qa_entries.sort(
                    key=lambda e: (e["has_core_salient"], e["score"], e["shared_count"]),
                    reverse=True,
                )
                top_entry = matching_qa_entries[0]
                second_entry = matching_qa_entries[1]

                # Check if entries are genuinely complementary:
                # 1. Top entry does not already cover all stemmed claim tokens
                # 2. Second entry adds missing claim tokens that top entry lacks
                # 3. Second entry score is at least 30% of top entry score
                top_stemmed = self._stem_tokens(self._extract_claim_tokens(top_entry["text"])[0])
                second_stemmed = self._stem_tokens(self._extract_claim_tokens(second_entry["text"])[0])
                top_missing = c_stemmed - top_stemmed
                second_adds = second_stemmed.intersection(top_missing)

                is_complementary = (
                    len(second_adds) >= 1
                    and len(top_missing) >= 1
                    and second_entry["score"] >= (0.30 * top_entry["score"])
                )

                if self.enable_multi_entry_bundling and is_complementary:
                    selected_entries = sorted([top_entry, second_entry], key=lambda e: e["indices"][0])
                    bundled_blocks = [e["text"] for e in selected_entries]
                    bundled_text = " ".join(bundled_blocks).strip()

                    max_seq_len = self._get_max_sequence_length()
                    pair_tokens, is_tok_verified = self._count_pair_tokens(bundled_text, claim_text)

                    if pair_tokens <= max_seq_len:
                        meta = dict(candidate.metadata)
                        meta["is_localized"] = True
                        meta["is_multi_entry_bundle"] = True
                        meta["bundled_entries"] = [e["label"] for e in selected_entries]
                        meta["bundled_entry_count"] = len(selected_entries)
                        meta["bundling_reason"] = (
                            f"Combined complementary Q&A entries "
                            f"{[e['label'] for e in selected_entries]} to verify multi-aspect claim."
                        )
                        meta["entry_provenance"] = [
                            {
                                "entry_id": e["label"],
                                "question_id": e["label"],
                                "chunk_id": candidate.chunk_id,
                                "document_id": candidate.document_id,
                                "page_number": candidate.page_number,
                            }
                            for e in selected_entries
                        ]
                        meta["original_chunk_id"] = candidate.chunk_id
                        meta["original_chunk_text"] = candidate.text
                        meta["total_chunk_sentences"] = total_sentences
                        meta["localization_method"] = "multi_entry_bundle"

                        return EvidenceCandidate(
                            chunk_id=candidate.chunk_id,
                            text=bundled_text,
                            source_id=candidate.source_id,
                            document_id=candidate.document_id,
                            page_number=candidate.page_number,
                            retrieval_rank=candidate.retrieval_rank,
                            relevance_score=candidate.relevance_score,
                            raw_score=candidate.raw_score,
                            score_type=candidate.score_type,
                            token_count=pair_tokens if is_tok_verified else None,
                            is_token_verified=is_tok_verified,
                            metadata=meta,
                        )

        # Words indicating dependent context or coreference requiring preceding sentence
        coreference_starters = frozenset({
            "it", "its", "they", "their", "them", "these", "this", "those", "such",
            "he", "she", "his", "her",
        })

        min_match = min(matching_indices)
        max_match = max(matching_indices)

        if max_match - min_match <= 2:
            start_idx = min_match
            end_idx = max_match
        else:
            # Matches are spread far apart; anchor on highest-scoring sentence
            start_idx = best_idx
            end_idx = best_idx

        # Coreference expansion: if the starting sentence opens with a dependent pronoun, include previous sentence
        first_sent_words = re.findall(r"\b[a-zA-Z]+\b", sentences[start_idx].lower())
        if first_sent_words and first_sent_words[0] in coreference_starters and start_idx > 0:
            start_idx -= 1

        # Question-context expansion: if previous sentence is an introductory question/heading sharing claim concepts
        if start_idx > 0:
            prev_s = sentences[start_idx - 1].strip()
            curr_s = sentences[start_idx].strip()
            is_prev_question = (
                prev_s.endswith("?")
                or bool(re.match(r"^(?:Q\d+[\.:]?|Question\s*\d*[\.:]?|\(?\d+\)[\.:]?)", prev_s, re.IGNORECASE))
                or any(prev_s.lower().startswith(w) for w in [
                    "what", "how", "why", "which", "where", "when", "who",
                    "list", "define", "explain", "state", "differentiate", "describe", "name"
                ])
            )
            has_answer_prefix = bool(re.match(r"^(?:answer|ans)\s*:\s*", curr_s, re.IGNORECASE))
            if is_prev_question or has_answer_prefix:
                q_content, q_salient = self._extract_claim_tokens(prev_s)
                if claim_content.intersection(q_content) or claim_salient.intersection(q_salient):
                    start_idx -= 1

        # Forward continuation expansion: include immediate explanatory continuation sharing claim tokens
        if end_idx < total_sentences - 1:
            next_s = sentences[end_idx + 1].strip()
            next_words = re.findall(r"\b[a-zA-Z]+\b", next_s.lower())
            if next_words:
                has_next_coref = next_words[0] in coreference_starters
                n_content, n_salient = self._extract_claim_tokens(next_s)
                has_n_overlap = bool(
                    len(claim_salient.intersection(n_salient)) >= 1
                    or len(claim_content.intersection(n_content)) >= 2
                )
                is_next_new_q = bool(
                    re.match(r"^(?:Q\d+[\.:]?|Question\s*\d*[\.:]?|\(?\d+\)[\.:]?)", next_s, re.IGNORECASE)
                )
                if (has_next_coref or has_n_overlap) and not is_next_new_q:
                    end_idx += 1

        # Negation preservation: if a related negation sentence is adjacent, expand window to include it
        for neg_idx in negation_indices:
            if neg_idx == start_idx - 1:
                start_idx = max(0, start_idx - 1)
            elif neg_idx == end_idx + 1:
                end_idx = min(total_sentences - 1, end_idx + 1)

        # Build localized candidate text
        selected_sentences = sentences[start_idx: end_idx + 1]
        localized_text = " ".join(selected_sentences).strip()

        # Token sequence ceiling check (512 tokens)
        max_seq_len = self._get_max_sequence_length()
        pair_tokens, is_tok_verified = self._count_pair_tokens(localized_text, claim_text)

        if pair_tokens > max_seq_len:
            # Shrink window to just the primary best-scoring sentence
            localized_text = sentences[best_idx].strip()
            start_idx = best_idx
            end_idx = best_idx
            pair_tokens, is_tok_verified = self._count_pair_tokens(localized_text, claim_text)

        # If localized span covers all sentences, it's identical to the full chunk
        is_localized = (len(selected_sentences) < total_sentences) and (localized_text != candidate.text.strip())

        meta = dict(candidate.metadata)
        meta["is_localized"] = is_localized
        meta["original_chunk_id"] = candidate.chunk_id
        meta["original_chunk_text"] = candidate.text
        meta["localized_start_sentence"] = start_idx
        meta["localized_end_sentence"] = end_idx
        meta["localized_sentence_count"] = end_idx - start_idx + 1
        meta["total_chunk_sentences"] = total_sentences
        meta["localization_method"] = "sentence_window" if is_localized else "full_chunk_fallback"

        return EvidenceCandidate(
            chunk_id=candidate.chunk_id,
            text=localized_text,
            source_id=candidate.source_id,
            document_id=candidate.document_id,
            page_number=candidate.page_number,
            retrieval_rank=candidate.retrieval_rank,
            relevance_score=candidate.relevance_score,
            raw_score=candidate.raw_score,
            score_type=candidate.score_type,
            token_count=pair_tokens if is_tok_verified else None,
            is_token_verified=is_tok_verified,
            metadata=meta,
        )

    def align_claim(
        self,
        claim: AtomicClaim,
        evidence_pool: Union[list[Any], RoutedRetrievalResult],
        source_references: Optional[list[SourceReference]] = None,
    ) -> EvidenceAlignment:
        """Align an individual atomic claim against candidate evidence chunks.

        Args:
            claim: Target AtomicClaim object from Phase 7A.
            evidence_pool: Collection of retrieved chunks (RoutedRetrievalResult or list of chunk objects).
            source_references: Optional list of SourceReference objects from generation prompt.

        Returns:
            EvidenceAlignment with status, ranked candidates, and optional multi-chunk bundle.

        Raises:
            TypeError: If claim is not an AtomicClaim.
        """
        if not isinstance(claim, AtomicClaim):
            raise TypeError(f"claim must be an AtomicClaim, got {type(claim).__name__}")

        standardized_pool = self._standardize_evidence_pool(evidence_pool, source_references)

        if not standardized_pool:
            return EvidenceAlignment(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                status=EvidenceAlignmentStatus.NO_RELEVANT_EVIDENCE,
                candidates=[],
                bundle=None,
                source_citations=claim.source_citations,
                alignment_method="unaligned",
                reason=(
                    "No evidence chunks were supplied in the local retrieval pool "
                    "(corpus-wide evidence absence is not inferred)."
                ),
                is_nli_ready=False,
                metadata={"token_verification_status": "no_candidates", "pool_size": 0},
            )

        # Build citation map for direct lookup (e.g. 'S1' -> candidate)
        citation_map = {c.source_id.upper(): c for c in standardized_pool.values() if c.source_id}

        # Step 1: Check for explicit citations
        if claim.source_citations:
            aligned_cands: list[EvidenceCandidate] = []
            missing_citations: list[str] = []

            for cit in claim.source_citations:
                cit_upper = cit.strip().upper()
                if cit_upper in citation_map:
                    cand = citation_map[cit_upper]
                    if cand not in aligned_cands:
                        aligned_cands.append(cand)
                else:
                    missing_citations.append(cit)

            if aligned_cands:
                # Rank candidates by retrieval rank and score priority while preserving deterministic tie-breaking
                aligned_cands = self._rank_candidates(aligned_cands)
                final_cands = aligned_cands[: self.max_candidates]

                # Sentence-level evidence localization before NLI inference
                if self.enable_localization:
                    final_cands = [self.localize_candidate(c, claim.text) for c in final_cands]

                # Check for context sufficiency
                context_status, context_reason = self._check_context_sufficiency(final_cands)
                if context_status == EvidenceAlignmentStatus.INSUFFICIENT_CONTEXT:
                    return EvidenceAlignment(
                        claim_id=claim.claim_id,
                        claim_text=claim.text,
                        status=EvidenceAlignmentStatus.INSUFFICIENT_CONTEXT,
                        candidates=final_cands,
                        bundle=None,
                        source_citations=claim.source_citations,
                        alignment_method="explicit_citation",
                        reason=context_reason,
                        is_nli_ready=False,
                        metadata={"context_sufficiency": "insufficient"},
                    )

                # Token validation and bundle assembly
                bundle, is_nli_ready, token_meta = self._evaluate_and_bundle(claim, final_cands)

                method = "explicit_citation" if not missing_citations else "explicit_citation_partial"
                reason_parts = [f"Aligned via explicit citations: {claim.source_citations}"]
                if missing_citations:
                    reason_parts.append(f"(citations {missing_citations} not found in supplied pool)")
                reason_parts.append(f"against supplied pool of {len(standardized_pool)} chunks.")

                metadata: dict[str, Any] = {
                    "token_verification_status": token_meta.get("token_verification_status", "unknown"),
                    "missing_citations": missing_citations,
                }
                metadata.update(token_meta)
                gated_ids = [
                    c.chunk_id for c in final_cands
                    if (
                        c.metadata.get("is_localized") is False
                        and c.metadata.get("localization_fallback_reason") == "no_sentence_overlap_threshold_met"
                    ) or c.metadata.get("is_relevance_gated")
                ]
                if gated_ids:
                    metadata["relevance_gated_candidate_ids"] = gated_ids

                return EvidenceAlignment(
                    claim_id=claim.claim_id,
                    claim_text=claim.text,
                    status=EvidenceAlignmentStatus.MATCHED,
                    candidates=final_cands,
                    bundle=bundle,
                    source_citations=claim.source_citations,
                    alignment_method=method,
                    reason=" ".join(reason_parts),
                    is_nli_ready=is_nli_ready,
                    metadata=metadata,
                )

            # All explicit citations were missing from the pool; fall back to lexical search
            fallback_alignment = self._lexical_alignment(claim, standardized_pool)
            reason = (
                f"Explicit citations {claim.source_citations} not found in pool; "
                f"{fallback_alignment.reason}"
            )
            meta = dict(fallback_alignment.metadata)
            meta["missing_citations"] = claim.source_citations

            return EvidenceAlignment(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                status=fallback_alignment.status,
                candidates=fallback_alignment.candidates,
                bundle=fallback_alignment.bundle,
                source_citations=claim.source_citations,
                alignment_method="lexical_fallback",
                reason=reason,
                is_nli_ready=fallback_alignment.is_nli_ready,
                metadata=meta,
            )

        # Step 2: Uncited claim: perform deterministic lexical alignment across evidence pool
        return self._lexical_alignment(claim, standardized_pool)

    def align_all(
        self,
        claims: list[AtomicClaim],
        evidence_pool: Union[list[Any], RoutedRetrievalResult],
        source_references: Optional[list[SourceReference]] = None,
    ) -> list[EvidenceAlignment]:
        """Align a collection of claims against the supplied evidence pool.

        Args:
            claims: List of AtomicClaim objects from Phase 7A.
            evidence_pool: Complete evidence collection available from retrieval/generation.
            source_references: Optional list of SourceReference objects from generation.

        Returns:
            List of EvidenceAlignment objects in correspondence with input claims.
        """
        if not isinstance(claims, list):
            raise TypeError(f"claims must be a list, got {type(claims).__name__}")

        standardized_pool = self._standardize_evidence_pool(evidence_pool, source_references)
        return [self.align_claim(c, standardized_pool, source_references) for c in claims]

    def candidate_ranking_key(
        self,
        candidate: EvidenceCandidate,
    ) -> tuple[int, tuple[int, int], tuple[int, float], str]:
        """Compute the deterministic ranking key for candidate ordering and duplicate resolution.

        Unified precedence policy:
        1. score_type_priority: model precision hierarchy
           (cross-encoder/rerank=1 > rrf=2 > cosine/dense=3 > bm25/sparse=4 > lexical_overlap=5 > raw/unknown=6).
        2. retrieval_rank: position in upstream retrieval within the same stage (rank 1 < rank 2).
           Explicit positive ranks come before missing/unspecified ranks:
           - Known rank: (0, retrieval_rank)
           - Missing rank (None or <= 0): (1, 0)
        3. relevance_score / effective score: within-stage score (higher is better).
           Never compare raw scores across different stages (stage priority is compared in step 1).
           Handles legitimate negative cross-encoder logits correctly without sign distortion.
           Known scores come before missing scores:
           - Known score: (0, -float(effective_score))
           - Missing score: (1, 0.0)
        4. chunk_id: deterministic string tie-breaker for strict reproducible order.

        Returns:
            A tuple that can be directly compared with `<` or used as `sorted(..., key=aligner.candidate_ranking_key)`.
            Smaller tuple values indicate higher precedence / winning candidates.
        """
        score_type = candidate.score_type or "raw"
        prio = SCORE_TYPE_PRIORITY.get(score_type, 6)

        rank = candidate.retrieval_rank
        if rank is not None and rank > 0:
            rank_key = (0, int(rank))
        else:
            rank_key = (1, 0)

        effective_score = (
            candidate.relevance_score
            if candidate.relevance_score is not None
            else candidate.raw_score
        )
        if effective_score is not None and not math.isnan(effective_score):
            score_key = (0, -float(effective_score))
        else:
            score_key = (1, 0.0)

        cid_key = str(candidate.chunk_id)

        return (prio, rank_key, score_key, cid_key)

    # -------------------------------------------------------------------------
    # Internal Evidence Pool Standardization & Deduplication
    # -------------------------------------------------------------------------

    def _standardize_evidence_pool(
        self,
        evidence_pool: Union[list[Any], RoutedRetrievalResult, dict[str, EvidenceCandidate]],
        source_references: Optional[list[SourceReference]] = None,
    ) -> dict[str, EvidenceCandidate]:
        """Normalize disparate retrieval outputs into deduplicated EvidenceCandidate objects.

        Unified deduplication rule:
        If duplicate chunk_id instances occur, resolve using candidate_ranking_key.
        The candidate with the smaller ranking key wins.
        """
        if isinstance(evidence_pool, dict) and all(isinstance(v, EvidenceCandidate) for v in evidence_pool.values()):
            return evidence_pool

        raw_items: list[Any] = []
        is_routed = isinstance(evidence_pool, RoutedRetrievalResult)
        if is_routed:
            raw_items = evidence_pool.results
        elif isinstance(evidence_pool, list):
            raw_items = evidence_pool
        else:
            raise TypeError(
                f"evidence_pool must be list or RoutedRetrievalResult, got {type(evidence_pool).__name__}"
            )

        # Build lookup from source_references (chunk_id -> SourceReference)
        source_ref_by_cid: dict[str, SourceReference] = {}
        if source_references:
            for sref in source_references:
                if isinstance(sref, SourceReference):
                    source_ref_by_cid[sref.chunk_id] = sref

        candidates_by_id: dict[str, EvidenceCandidate] = {}

        for idx, item in enumerate(raw_items, start=1):
            cand = self._convert_to_candidate(item, idx, source_ref_by_cid, is_routed=is_routed)
            if cand is None:
                continue

            cid = cand.chunk_id
            if cid in candidates_by_id:
                existing = candidates_by_id[cid]
                # Unified duplicate resolution: candidate with smaller ranking key wins
                if self.candidate_ranking_key(cand) < self.candidate_ranking_key(existing):
                    candidates_by_id[cid] = cand
            else:
                candidates_by_id[cid] = cand

        return candidates_by_id

    def _convert_to_candidate(
        self,
        item: Any,
        index: int,
        source_refs: dict[str, SourceReference],
        is_routed: bool = False,
    ) -> Optional[EvidenceCandidate]:
        """Convert an individual raw item into a validated EvidenceCandidate."""
        if isinstance(item, EvidenceCandidate):
            return item

        chunk_id = getattr(item, "chunk_id", None)
        text = getattr(item, "text", None)
        metadata = getattr(item, "metadata", None)
        score = getattr(item, "score", None)

        if isinstance(item, dict):
            chunk_id = item.get("chunk_id", chunk_id)
            text = item.get("text", text)
            metadata = item.get("metadata", metadata)
            score = item.get("score", score)

        meta = dict(metadata or {}) if isinstance(metadata, dict) else {}

        # Fallback for text extraction: check metadata and common content keys
        if not text:
            text = (
                meta.get("text")
                or meta.get("content")
                or meta.get("chunk_text")
                or meta.get("page_content")
            )
            if isinstance(item, dict) and not text:
                text = item.get("content") or item.get("chunk_text") or item.get("page_content")

        cid_str = str(chunk_id or f"chunk_{index}").strip()
        text_str = str(text or "").strip()
        if not text_str:
            return None
        filename = str(meta.get("filename") or meta.get("source") or meta.get("doc") or "unknown_document")
        page_val = meta.get("page_number", meta.get("page", 1))
        try:
            page_int = max(1, int(page_val))
        except (ValueError, TypeError):
            page_int = 1

        # Check if mapped to a source reference (e.g. S1)
        source_id: Optional[str] = None
        if cid_str in source_refs:
            sref = source_refs[cid_str]
            source_id = sref.source_id
            filename = sref.filename or filename
            page_int = sref.page_number or page_int

        # Resolve explicit retrieval rank if specified; RoutedRetrievalResult items inherit index rank
        rank_val = getattr(item, "retrieval_rank", None)
        if isinstance(item, dict):
            rank_val = item.get("retrieval_rank", rank_val)
        if rank_val is not None:
            try:
                rank_int = int(rank_val)
                if rank_int < 1:
                    rank_int = None
            except (ValueError, TypeError):
                rank_int = None
        elif is_routed:
            rank_int = index
        else:
            rank_int = None

        # Extract and preserve provenance fields: dense_rank, dense_score, bm25_rank, bm25_score
        dense_rank = getattr(item, "dense_rank", None)
        bm25_rank = getattr(item, "bm25_rank", getattr(item, "sparse_rank", None))
        dense_score = getattr(item, "dense_score", None)
        bm25_score = getattr(item, "bm25_score", getattr(item, "sparse_score", None))

        if isinstance(item, dict):
            dense_rank = item.get("dense_rank", dense_rank)
            bm25_rank = item.get("bm25_rank", item.get("sparse_rank", bm25_rank))
            dense_score = item.get("dense_score", dense_score)
            bm25_score = item.get("bm25_score", item.get("sparse_score", bm25_score))

        if dense_rank is not None and "dense_rank" not in meta:
            meta["dense_rank"] = dense_rank
        if dense_score is not None and "dense_score" not in meta:
            meta["dense_score"] = dense_score
        if bm25_rank is not None and "bm25_rank" not in meta:
            meta["bm25_rank"] = bm25_rank
        if bm25_score is not None and "bm25_score" not in meta:
            meta["bm25_score"] = bm25_score

        # Determine score type and normalized score
        raw_score = float(score) if score is not None else None
        score_type, norm_score = self._normalize_score(item, raw_score)

        try:
            return EvidenceCandidate(
                chunk_id=cid_str,
                text=text_str,
                source_id=source_id,
                document_id=filename,
                page_number=page_int,
                retrieval_rank=rank_int,
                relevance_score=norm_score,
                raw_score=raw_score,
                score_type=score_type,
                token_count=None,
                is_token_verified=False,
                metadata=meta,
            )
        except (ValueError, TypeError) as exc:
            logger.debug(f"Skipping malformed evidence candidate item: {exc}")
            return None

    def _normalize_score(
        self,
        item: Any,
        raw_score: Optional[float],
    ) -> tuple[Optional[str], Optional[float]]:
        """Normalize heterogeneous retrieval scores into [0.0, 1.0] without conflating scales."""
        score_type_hint = getattr(item, "score_type", None)
        if isinstance(item, dict):
            score_type_hint = item.get("score_type", score_type_hint)

        if (
            isinstance(item, RerankedResult)
            or (isinstance(item, dict) and "rerank_score" in item)
            or score_type_hint in ("rerank", "cross_encoder")
        ):
            rscore = getattr(item, "rerank_score", None)
            if rscore is None and isinstance(item, dict):
                rscore = item.get("rerank_score", raw_score)
            if rscore is None:
                rscore = raw_score
            if rscore is not None:
                norm = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(rscore)))))
                return "rerank", round(norm, 4)

        if (
            isinstance(item, HybridSearchResult)
            or (isinstance(item, dict) and "rrf_score" in item)
            or score_type_hint == "rrf"
        ):
            rrf = getattr(item, "score", None)
            if rrf is None and isinstance(item, dict):
                rrf = item.get("rrf_score", raw_score)
            if rrf is None:
                rrf = raw_score
            if rrf is not None:
                norm = min(1.0, float(rrf) * 30.5)
                return "rrf", round(norm, 4)

        if (
            isinstance(item, VectorSearchResult)
            or score_type_hint in ("dense", "cosine")
        ):
            if raw_score is not None:
                norm = max(0.0, min(1.0, float(raw_score)))
                return "dense", round(norm, 4)
            return "dense", None

        if (
            isinstance(item, BM25SearchResult)
            or score_type_hint in ("bm25", "sparse")
        ):
            if raw_score is not None:
                norm = max(0.0, float(raw_score)) / (max(0.0, float(raw_score)) + 10.0)
                return "bm25", round(norm, 4)
            return "bm25", None

        if raw_score is None:
            return None, None

        if 0.0 <= raw_score <= 1.0:
            return "cosine", round(raw_score, 4)

        if raw_score > 1.0:
            norm = raw_score / (raw_score + 10.0)
            return "bm25", round(norm, 4)

        return "raw", None

    def _rank_candidates(self, candidates: list[EvidenceCandidate]) -> list[EvidenceCandidate]:
        """Deterministically rank candidates using the unified candidate ranking key helper."""
        return sorted(candidates, key=self.candidate_ranking_key)

    @staticmethod
    def _has_semantic_contribution(candidate: EvidenceCandidate) -> bool:
        """Determine whether a candidate has verified semantic retrieval contribution.

        Eligibility rule:
        1. Reranker / Cross-Encoder ('rerank', 'cross_encoder'):
           Always eligible. Deep cross-attention neural models directly evaluate semantics.
        2. Dense / Cosine ('dense', 'cosine'):
           Always eligible. Represents dense vector embedding space similarity (e.g. FAISS).
        3. Reciprocal Rank Fusion ('rrf'):
           Eligible ONLY if proven that dense retrieval contributed to this result.
           Verified by checking:
           - metadata contains 'dense_rank' with a positive integer value (dense_rank >= 1), OR
           - metadata contains 'dense_score' with a valid float value, OR
           - candidate object has explicit dense_rank or dense_score attributes.
           If neither is present, the candidate may be an exclusively sparse/BM25 hit fused into RRF,
           or provenance is missing. Dense contribution is NEVER inferred merely from the 'rrf' label.
        4. BM25 / Sparse ('bm25', 'sparse', 'lexical_overlap', 'raw'):
           Never eligible. Purely lexical keyword matching provides no semantic evidence.

        Returns:
            True if candidate has verified semantic retrieval contribution, False otherwise.
        """
        stype = (candidate.score_type or "").lower()

        # 1. Reranker / cross-encoder
        if stype in ("rerank", "cross_encoder"):
            return True
        if "rerank_score" in candidate.metadata:
            return True

        # 2. Dense / cosine vector retrieval
        if stype in ("dense", "cosine"):
            return True
        if "dense_score" in candidate.metadata and stype not in ("bm25", "sparse"):
            return True

        # 3. Reciprocal Rank Fusion (RRF)
        if stype == "rrf":
            dense_rank = candidate.metadata.get("dense_rank")
            dense_score = candidate.metadata.get("dense_score")

            has_valid_dense_rank = isinstance(dense_rank, int) and dense_rank > 0
            has_valid_dense_score = isinstance(dense_score, (int, float)) and not math.isnan(dense_score)

            if has_valid_dense_rank or has_valid_dense_score:
                return True

            attr_rank = getattr(candidate, "dense_rank", None)
            attr_score = getattr(candidate, "dense_score", None)
            if (isinstance(attr_rank, int) and attr_rank > 0) or (
                isinstance(attr_score, (int, float)) and not math.isnan(attr_score)
            ):
                return True

            return False

        # 4. Sparse, lexical overlap, raw, or unknown
        return False

    # -------------------------------------------------------------------------
    # Lexical Alignment for Uncited Claims
    # -------------------------------------------------------------------------

    def _lexical_alignment(
        self,
        claim: AtomicClaim,
        pool: dict[str, EvidenceCandidate],
    ) -> EvidenceAlignment:
        """Deterministically search supplied pool for candidate evidence using content term overlap.

        Conservative threshold policy:
        1. Very short claims (<= 2 content words):
           Require either a high-salience identifier match (acronym, technical term, number)
           or 100% content word overlap.
        2. Longer claims (>= 3 content words):
           Require at least 2 content word matches AND >= 20% overlap ratio.
        3. Negation: Words like 'not' / 'no' are retained in candidate retrieval because
           aligning the opposing premise is essential for the downstream NLI verifier
           to establish contradiction. Lexical alignment is candidate evidence retrieval,
           NOT semantic verification.
        4. Paraphrasing fallback: Pure semantic paraphrases with 0 vocabulary overlap
           fall back to existing semantic retrieval candidates (reranker/hybrid/dense) in the pool.
           If no semantic scores exist in the pool, the alignment is classified as UNCERTAIN_ALIGNMENT
           to prevent false unsupported verdicts.
        """
        claim_content, claim_salient = self._extract_claim_tokens(claim.text)
        if not claim_content:
            status = (
                EvidenceAlignmentStatus.UNCERTAIN_ALIGNMENT
                if len(pool) > 0
                else EvidenceAlignmentStatus.NO_RELEVANT_EVIDENCE
            )
            return EvidenceAlignment(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                status=status,
                candidates=[],
                bundle=None,
                source_citations=claim.source_citations,
                alignment_method="lexical_retrieval",
                reason="Claim contains no substantive content words for lexical alignment.",
                is_nli_ready=False,
                metadata={"lexical_status": "no_content_words"},
            )

        scored_candidates: list[tuple[int, float, int, int, float, str, EvidenceCandidate]] = []

        for candidate in pool.values():
            cand_content, cand_salient = self._extract_claim_tokens(candidate.text)
            if not cand_content:
                continue

            intersection = claim_content.intersection(cand_content)
            salient_intersection = claim_salient.intersection(cand_salient)
            overlap_ratio = len(intersection) / len(claim_content)

            # Conservative gating conditions
            passes_cutoff = False
            if len(claim_content) <= 2:
                # Short claim: require high-salience token match OR complete content overlap
                if len(salient_intersection) >= 1 or overlap_ratio >= 1.0:
                    passes_cutoff = True
            else:
                # Longer claim: require >= 2 shared content tokens AND >= 20% overlap
                if len(intersection) >= 2 and overlap_ratio >= 0.20:
                    passes_cutoff = True

            if passes_cutoff:
                has_salient_int = 1 if salient_intersection else 0
                prio_val = SCORE_TYPE_PRIORITY.get(candidate.score_type or "raw", 6)
                rel_val = candidate.relevance_score or 0.0

                # Deterministic sort tuple:
                # (-has_salient, -round(overlap_ratio, 4), -len(intersection), prio_val, -rel_val, chunk_id)
                scored_candidates.append((
                    -has_salient_int,
                    -round(overlap_ratio, 4),
                    -len(intersection),
                    prio_val,
                    -rel_val,
                    candidate.chunk_id,
                    candidate,
                ))

        if not scored_candidates:
            # Check if candidates with verified semantic retrieval contribution exist in the pool
            semantic_candidates = [
                c for c in pool.values()
                if self._has_semantic_contribution(c)
            ]

            if semantic_candidates:
                # Rank semantic candidates according to model stage and retrieval rank
                ranked_semantic = self._rank_candidates(semantic_candidates)
                top_semantic = ranked_semantic[: self.max_candidates]

                if self.enable_localization:
                    top_semantic = [self.localize_candidate(c, claim.text) for c in top_semantic]

                context_status, context_reason = self._check_context_sufficiency(top_semantic)
                if context_status == EvidenceAlignmentStatus.INSUFFICIENT_CONTEXT:
                    return EvidenceAlignment(
                        claim_id=claim.claim_id,
                        claim_text=claim.text,
                        status=EvidenceAlignmentStatus.INSUFFICIENT_CONTEXT,
                        candidates=top_semantic,
                        bundle=None,
                        source_citations=claim.source_citations,
                        alignment_method="semantic_fallback",
                        reason=context_reason,
                        is_nli_ready=False,
                        metadata={"context_sufficiency": "insufficient"},
                    )

                bundle, is_nli_ready, token_meta = self._evaluate_and_bundle(claim, top_semantic)
                metadata = {
                    "lexical_status": "threshold_not_met",
                    "alignment_fallback": "semantic_discovery",
                    "top_semantic_score_type": top_semantic[0].score_type,
                    "token_verification_status": token_meta.get("token_verification_status", "unknown"),
                }
                metadata.update(token_meta)

                return EvidenceAlignment(
                    claim_id=claim.claim_id,
                    claim_text=claim.text,
                    status=EvidenceAlignmentStatus.MATCHED,
                    candidates=top_semantic,
                    bundle=bundle,
                    source_citations=claim.source_citations,
                    alignment_method="semantic_fallback",
                    reason=(
                        f"Lexical overlap found no direct term matches; aligned top "
                        f"{len(top_semantic)} candidate(s) via semantic retrieval ranking fallback "
                        f"({top_semantic[0].score_type}) for downstream NLI evaluation."
                    ),
                    is_nli_ready=is_nli_ready,
                    metadata=metadata,
                )

            # No semantic retrieval candidates in pool and lexical search found nothing.
            # Distinguish localized alignment failure from proof of corpus-wide absence.
            if len(pool) > 0:
                return EvidenceAlignment(
                    claim_id=claim.claim_id,
                    claim_text=claim.text,
                    status=EvidenceAlignmentStatus.UNCERTAIN_ALIGNMENT,
                    candidates=[],
                    bundle=None,
                    source_citations=claim.source_citations,
                    alignment_method="none",
                    reason=(
                        f"No lexical overlap found and no semantic retrieval scores available in supplied pool "
                        f"of {len(pool)} chunks; alignment is uncertain without inferring corpus-wide evidence absence."
                    ),
                    is_nli_ready=False,
                    metadata={"lexical_status": "threshold_not_met", "semantic_scores_available": False},
                )
            else:
                return EvidenceAlignment(
                    claim_id=claim.claim_id,
                    claim_text=claim.text,
                    status=EvidenceAlignmentStatus.NO_RELEVANT_EVIDENCE,
                    candidates=[],
                    bundle=None,
                    source_citations=claim.source_citations,
                    alignment_method="unaligned",
                    reason=(
                        "No evidence chunks were supplied in the local retrieval pool "
                        "(corpus-wide evidence absence is not inferred)."
                    ),
                    is_nli_ready=False,
                    metadata={"lexical_status": "empty_pool", "pool_size": 0},
                )

        # Deterministic sort
        scored_candidates.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4], x[5]))
        matched_candidates = [c for _, _, _, _, _, _, c in scored_candidates[: self.max_candidates]]

        if self.enable_localization:
            matched_candidates = [self.localize_candidate(c, claim.text) for c in matched_candidates]

        # Check context sufficiency
        context_status, context_reason = self._check_context_sufficiency(matched_candidates)
        if context_status == EvidenceAlignmentStatus.INSUFFICIENT_CONTEXT:
            return EvidenceAlignment(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                status=EvidenceAlignmentStatus.INSUFFICIENT_CONTEXT,
                candidates=matched_candidates,
                bundle=None,
                source_citations=claim.source_citations,
                alignment_method="lexical_retrieval",
                reason=context_reason,
                is_nli_ready=False,
                metadata={"context_sufficiency": "insufficient"},
            )

        bundle, is_nli_ready, token_meta = self._evaluate_and_bundle(claim, matched_candidates)

        metadata = {
            "lexical_status": "matched",
            "token_verification_status": token_meta.get("token_verification_status", "unknown"),
        }
        metadata.update(token_meta)
        gated_ids = [
            c.chunk_id for c in matched_candidates
            if (
                c.metadata.get("is_localized") is False
                and c.metadata.get("localization_fallback_reason") == "no_sentence_overlap_threshold_met"
            ) or c.metadata.get("is_relevance_gated")
        ]
        if gated_ids:
            metadata["relevance_gated_candidate_ids"] = gated_ids

        return EvidenceAlignment(
            claim_id=claim.claim_id,
            claim_text=claim.text,
            status=EvidenceAlignmentStatus.MATCHED,
            candidates=matched_candidates,
            bundle=bundle,
            source_citations=claim.source_citations,
            alignment_method="lexical_retrieval",
            reason=(
                f"Aligned top {len(matched_candidates)} candidate(s) by lexical overlap "
                f"against supplied pool of {len(pool)} chunks."
            ),
            is_nli_ready=is_nli_ready,
            metadata=metadata,
        )

    def _extract_claim_tokens(self, text: str) -> tuple[set[str], set[str]]:
        """Extract content tokens and high-salience technical/numerical tokens."""
        raw_tokens = re.findall(r"\b[a-zA-Z0-9_\-\.]+\b", text)
        content_tokens: set[str] = set()
        salient_tokens: set[str] = set()

        for t in raw_tokens:
            t_low = t.lower()
            if len(t_low) < 2 or t_low in STOPWORDS:
                continue

            content_tokens.add(t_low)

            # High-salience criteria: contains digits (e.g. 'm4', '4096'), hyphens, dots, or is uppercase
            if any(ch.isdigit() for ch in t) or "-" in t or "." in t or t.isupper():
                salient_tokens.add(t_low)

        return content_tokens, salient_tokens

    # -------------------------------------------------------------------------
    # Context Sufficiency & Multi-Chunk Bundle Construction
    # -------------------------------------------------------------------------

    def _check_context_sufficiency(
        self,
        candidates: list[EvidenceCandidate],
    ) -> tuple[EvidenceAlignmentStatus, str]:
        """Verify that candidate chunks contain substantive factual information."""
        total_words = sum(len(c.text.split()) for c in candidates)
        if total_words < self.min_words:
            return (
                EvidenceAlignmentStatus.INSUFFICIENT_CONTEXT,
                f"Aligned candidate chunks contain only {total_words} words "
                f"(minimum informative threshold: {self.min_words}).",
            )
        return EvidenceAlignmentStatus.MATCHED, "Context is sufficient."

    def _evaluate_and_bundle(
        self,
        claim: AtomicClaim,
        candidates: list[EvidenceCandidate],
    ) -> tuple[Optional[EvidenceBundle], bool, dict[str, Any]]:
        """Evaluate token lengths, build bounded bundle, and certify NLI readiness."""
        max_seq_len = self._get_max_sequence_length()
        diagnostics: dict[str, Any] = {}

        if len(candidates) == 0:
            return None, False, {"token_verification_status": "no_candidates"}

        if len(candidates) == 1:
            # Single candidate evaluation
            cand = candidates[0]
            tokens, is_verified = self._count_pair_tokens(cand.text, claim.text)

            if not is_verified:
                diagnostics["token_verification_status"] = "unavailable"
                diagnostics["estimated_tokens"] = tokens
                return None, False, diagnostics

            diagnostics["token_verification_status"] = "verified"
            diagnostics["pair_token_count"] = tokens

            if tokens <= max_seq_len:
                return None, True, diagnostics
            else:
                diagnostics["single_chunk_exceeds_budget"] = True
                return None, False, diagnostics

        # Multi-candidate bundling: filter out relevance-gated candidates first
        eligible_for_bundle = [
            c for c in candidates
            if not (
                c.metadata.get("is_localized") is False
                and c.metadata.get("localization_fallback_reason") == "no_sentence_overlap_threshold_met"
            ) and not c.metadata.get("is_relevance_gated")
        ]

        if len(eligible_for_bundle) < 2:
            if len(eligible_for_bundle) == 1:
                cand = eligible_for_bundle[0]
                tokens, is_verified = self._count_pair_tokens(cand.text, claim.text)
                diagnostics["pair_token_count"] = tokens
                diagnostics["token_verification_status"] = "verified" if is_verified else "unavailable"
                return None, is_verified and (tokens <= max_seq_len), diagnostics
            return None, False, {"token_verification_status": "no_eligible_candidates"}

        bundled_candidates: list[EvidenceCandidate] = []
        combined_blocks: list[str] = []
        is_truncated: bool = False
        last_valid_tokens: int = 0
        overall_verified: bool = True

        for idx, cand in enumerate(eligible_for_bundle, start=1):
            tag = cand.source_id or f"Chunk {idx}"
            block = f"Evidence [{tag}]: {cand.text}"
            trial_blocks = combined_blocks + [block]
            trial_premise = "\n\n".join(trial_blocks)

            tokens, is_verified = self._count_pair_tokens(trial_premise, claim.text)
            if not is_verified:
                overall_verified = False

            if tokens <= max_seq_len:
                bundled_candidates.append(cand)
                combined_blocks.append(block)
                last_valid_tokens = tokens
            else:
                is_truncated = True
                break

        if not overall_verified:
            diagnostics["token_verification_status"] = "unavailable"
            diagnostics["estimated_tokens"] = last_valid_tokens
            if len(bundled_candidates) >= 2:
                bundle = EvidenceBundle(
                    bundle_id=f"bundle_{claim.claim_id}",
                    candidates=bundled_candidates,
                    combined_text="\n\n".join(combined_blocks),
                    total_tokens=last_valid_tokens,
                    pair_token_count=None,
                    estimated_tokens=last_valid_tokens,
                    is_token_verified=False,
                    is_nli_ready=False,
                    is_truncated=is_truncated,
                )
                return bundle, False, diagnostics
            return None, False, diagnostics

        diagnostics["token_verification_status"] = "verified"
        diagnostics["pair_token_count"] = last_valid_tokens
        diagnostics["is_truncated"] = is_truncated

        if len(bundled_candidates) >= 2:
            bundle = EvidenceBundle(
                bundle_id=f"bundle_{claim.claim_id}",
                candidates=bundled_candidates,
                combined_text="\n\n".join(combined_blocks),
                total_tokens=last_valid_tokens,
                pair_token_count=last_valid_tokens,
                estimated_tokens=None,
                is_token_verified=True,
                is_nli_ready=True,
                is_truncated=is_truncated,
            )
            return bundle, True, diagnostics

        # Less than 2 candidates fit within the sequence ceiling
        diagnostics["multi_chunk_bundle_failed"] = "candidates_exceed_limit"
        return None, False, diagnostics

    # -------------------------------------------------------------------------
    # Token Counting & Tokenizer Lifecycle
    # -------------------------------------------------------------------------

    def _get_tokenizer(self) -> Any:
        """Lazily load the Hugging Face tokenizer instance."""
        if self._tokenizer is None and self._tokenizer_status != "unavailable":
            try:
                from transformers import AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._tokenizer_status = "available"
            except Exception as exc:
                logger.warning(
                    f"Could not load tokenizer for '{self.model_name}' ({exc}); token budget validation unavailable."
                )
                self._tokenizer = None
                self._tokenizer_status = "unavailable"
        return self._tokenizer

    def _get_max_sequence_length(self) -> int:
        """Resolve actual maximum sequence capacity from tokenizer config or constant."""
        if self._resolved_max_length is not None:
            return self._resolved_max_length

        tokenizer = self._get_tokenizer()
        if tokenizer is not None and hasattr(tokenizer, "model_max_length"):
            mml = tokenizer.model_max_length
            if isinstance(mml, int) and 16 < mml <= 1024:
                self._resolved_max_length = mml
                return mml

        self._resolved_max_length = DISTILROBERTA_USABLE_MAX_LENGTH
        return self._resolved_max_length

    def _count_pair_tokens(self, premise: str, hypothesis: str) -> tuple[int, bool]:
        """Count exact tokens for (Premise, Hypothesis) sequence pair including boundary tokens.

        Returns:
            Tuple of (token_count, is_verified).
            If tokenizer is available, is_verified is True.
            If fallback heuristic is used, is_verified is False.
        """
        tokenizer = self._get_tokenizer()
        if tokenizer is not None:
            try:
                # Fast encoded token length of the pair (premise, hypothesis) with special tokens
                encoded = tokenizer(premise, hypothesis, add_special_tokens=True)
                if isinstance(encoded, dict) and "input_ids" in encoded:
                    return len(encoded["input_ids"]), True
                elif isinstance(encoded, list):
                    return len(encoded), True
            except Exception as exc:
                logger.debug(f"Tokenizer encoding failed ({exc}); falling back to estimation.")

        # Fallback estimation: 1.33 tokens per word + 4 special boundary tokens (<s> premise </s></s> hypothesis </s>)
        premise_words = len(premise.split())
        hypo_words = len(hypothesis.split())
        estimated = int((premise_words + hypo_words) * 1.33) + 4
        return estimated, False
