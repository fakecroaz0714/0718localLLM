"""Atomic claim extraction module for AEG-RAG.

Decomposes generated answers into individually verifiable atomic propositions,
preserves citation provenance ([S1], [S2]), safely handles abbreviations,
decimal numbers, and technical identifiers, and filters unclosed reasoning blocks
without requiring external LLM or neural model dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
import re
from typing import Any, Final, Optional, Union

from src.generation.generator import GenerationOutcome, GroundedGenerationResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data Structure
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AtomicClaim:
    """Represents an extracted, independently verifiable factual claim.

    Attributes:
        claim_id: Unique deterministic claim identifier (e.g. 'claim_0_0').
        text: Normalized text of the factual claim.
        source_citations: List of associated citation keys (e.g. ['S1', 'S2']).
        sentence_index: 0-based index of the parent sentence in the answer.
        claim_index: 0-based sequential index across all claims in the document.
        is_verifiable: True if the statement asserts an empirical fact;
                       False if conversational meta-text, question, or refusal.
        extraction_method: Technique used to extract the claim.
        original_sentence: Complete source sentence containing this claim.
        is_from_truncated: True if this claim was extracted from a truncated generation.
    """

    claim_id: str
    text: str
    source_citations: list[str]
    sentence_index: int
    claim_index: int
    is_verifiable: bool
    extraction_method: str
    original_sentence: str
    is_from_truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize atomic claim to a dictionary."""
        return asdict(self)


# ---------------------------------------------------------------------------
# Constants & Regex Patterns
# ---------------------------------------------------------------------------

# Common English and academic abbreviations that should not trigger sentence boundaries
ABBREVIATIONS: Final[set[str]] = {
    "e.g.",
    "i.e.",
    "et al.",
    "al.",
    "vs.",
    "etc.",
    "fig.",
    "figs.",
    "tab.",
    "tabs.",
    "sec.",
    "secs.",
    "ref.",
    "refs.",
    "dr.",
    "prof.",
    "mr.",
    "ms.",
    "mrs.",
    "inc.",
    "ltd.",
    "corp.",
    "no.",
    "nos.",
    "vol.",
    "vols.",
    "p.",
    "pp.",
    "approx.",
    "dept.",
    "univ.",
}

# Citation pattern matching [S1], [S2], [S1, S2], [S1,S2]
CITATION_PATTERN: Final[re.Pattern] = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]", re.IGNORECASE)

# Markdown structural elements to ignore
HEADING_PATTERN: Final[re.Pattern] = re.compile(r"^\s*#{1,6}\s+.*$", re.MULTILINE)
DIVIDER_PATTERN: Final[re.Pattern] = re.compile(r"^\s*([-*_]){3,}\s*$", re.MULTILINE)

# List prefixes: "- ", "* ", "• ", "+ ", "1. ", "1) ", "(1) "
LIST_PREFIX_PATTERN: Final[re.Pattern] = re.compile(
    r"^\s*(?:[-*•+]\s+|\(?\d+[.)]\s+)", re.MULTILINE
)

# Common meta-discourse / filler / refusal phrases that are not verifiable claims
META_DISCOURSE_PATTERNS: Final[list[re.Pattern]] = [
    re.compile(r"^(?:in summary|in conclusion|to summarize|overall),?$", re.IGNORECASE),
    re.compile(
        r"^(?:here is|below is|the following is) (?:the|a) (?:summary|breakdown|answer|response):?$",
        re.IGNORECASE,
    ),
    re.compile(r"^based on the (?:provided )?(?:evidence|documents|sources|context):?$", re.IGNORECASE),
    re.compile(r"^according to the (?:provided )?(?:evidence|documents|sources|context):?$", re.IGNORECASE),
    re.compile(r"^as stated in the (?:provided )?(?:evidence|documents|sources):?$", re.IGNORECASE),
    re.compile(r"^i hope this (?:helps|answers your question)\.?$", re.IGNORECASE),
    re.compile(r"^the provided evidence does not contain sufficient information.*$", re.IGNORECASE),
    re.compile(r"^there is (?:insufficient|no) evidence (?:provided|available).*$", re.IGNORECASE),
]

# Coordinating and subordinating conjunctions for compound sentence splitting
COORDINATING_CLAUSE_SPLIT = re.compile(
    r"\s*,\s+(?:and|but|while|whereas|although|moreover|furthermore|however)\s+",
    re.IGNORECASE,
)

SEMICOLON_SPLIT = re.compile(r"\s*;\s*")

# Simple POS heuristics: minimal tokens indicating presence of an English verbal predicate
VERB_INDICATORS: Final[set[str]] = {
    "is", "are", "was", "were", "be", "been", "being",
    "has", "have", "had", "having",
    "do", "does", "did",
    "can", "could", "may", "might", "must", "shall", "should", "will", "would",
    "provides", "provide", "provided", "providing",
    "changes", "change", "changed", "changing",
    "performs", "perform", "performed", "performing",
    "computes", "compute", "computed", "computing",
    "calculates", "calculate", "calculated", "calculating",
    "executes", "execute", "executed", "executing",
    "supports", "support", "supported", "supporting",
    "uses", "use", "used", "using",
    "utilizes", "utilize", "utilized", "utilizing",
    "accelerates", "accelerate", "accelerated", "accelerating",
    "allows", "allow", "allowed", "allowing",
    "enables", "enable", "enabled", "enabling",
    "contains", "contain", "contained", "containing",
    "includes", "include", "included", "including",
    "comprises", "comprise", "comprised", "comprising",
    "defines", "define", "defined", "defining",
    "describes", "describe", "described", "describing",
    "ensures", "ensure", "ensured", "ensuring",
    "demonstrates", "demonstrate", "demonstrated", "demonstrating",
    "indicates", "indicate", "indicated", "indicating",
    "involves", "involve", "involved", "involving",
    "represents", "represent", "represented", "representing",
    "determines", "determine", "determined", "determining",
    "establishes", "establish", "established", "establishing",
    "facilitates", "facilitate", "facilitated", "facilitating",
    "identifies", "identify", "identified", "identifying",
    "specifies", "specify", "specified", "specifying",
    "clarifies", "clarify", "clarified", "clarifying",
    "satisfies", "satisfy", "satisfied", "satisfying",
    "occurs", "occur", "occurred", "occurring",
    "depends", "depend", "depended", "depending",
    "prevents", "prevent", "prevented", "preventing",
    "enhances", "enhance", "enhanced", "enhancing",
    "combines", "combine", "combined", "combining",
    "converts", "convert", "converted", "converting",
    "refers", "refer", "referred", "referring",
    "possesses", "possess", "possessed", "possessing",
    "exhibits", "exhibit", "exhibited", "exhibiting",
    "enforces", "enforce", "enforced", "enforcing",
    "preserves", "preserve", "preserved", "preserving",
    "maintains", "maintain", "maintained", "maintaining",
    "lacks", "lack", "lacked", "lacking",
    "corresponds", "correspond", "corresponded", "corresponding",
    "differs", "differ", "differed", "differing",
    "derives", "derive", "derived", "deriving",
    "encodes", "encode", "encoded", "encoding",
    "decodes", "decode", "decoded", "decoding",
    "compresses", "compress", "compressed", "compressing",
    "partitions", "partition", "partitioned", "partitioning",
    "emits", "emit", "emitted", "emitting",
    "protects", "protect", "protected", "protecting",
    "mitigates", "mitigate", "mitigated", "mitigating",
    "avoids", "avoid", "avoided", "avoiding",
    "introduces", "introduce", "introduced", "introducing",
    "benefits", "benefit", "benefited", "benefiting",
    "operates", "operate", "operated", "operating",
    "stores", "store", "stored", "storing",
    "retrieves", "retrieve", "retrieved", "retrieving",
    "embeds", "embed", "embedded", "embedding",
    "generates", "generate", "generated", "generating",
    "evaluates", "evaluate", "evaluated", "evaluating",
    "matches", "match", "matched", "matching",
    "scales", "scale", "scaled", "scaling",
    "reduces", "reduce", "reduced", "reducing",
    "increases", "increase", "increased", "increasing",
    "shows", "show", "showed", "shown", "showing",
    "requires", "require", "required", "requiring",
    "produces", "produce", "produced", "producing",
    "extracts", "extract", "extracted", "extracting",
    "measures", "measure", "measured", "measuring",
    "benchmarks", "benchmark", "benchmarked", "benchmarking",
    "indexes", "index", "indexed", "indexing",
    "ranks", "rank", "ranked", "ranking",
    "maps", "map", "mapped", "mapping",
    "applies", "apply", "applied", "applying",
    "yields", "yield", "yielded", "yielding",
    "consists", "consist", "consisted", "consisting",
    "outperforms", "outperform", "outperformed", "outperforming",
    "runs", "run", "running",
    "achieves", "achieve", "achieved", "achieving",
    "exceeds", "exceed", "exceeded", "exceeding",
    "improves", "improve", "improved", "improving",
    "chunks", "chunk", "chunked", "chunking",
    "verifies", "verify", "verified", "verifying",
    "validates", "validate", "validated", "validating",
    "relies", "rely", "relied", "relying",
    "builds", "build", "built", "building",
}


# ---------------------------------------------------------------------------
# Claim Extractor Implementation
# ---------------------------------------------------------------------------


class ClaimExtractor:
    """Deterministic, lightweight atomic claim extraction engine for AEG-RAG."""

    def __init__(
        self,
        min_words_for_claim: int = 3,
        split_compound_sentences: bool = True,
    ) -> None:
        """Initialize ClaimExtractor with configurable extraction thresholds.

        Args:
            min_words_for_claim: Minimum token count required for an independent claim.
            split_compound_sentences: Whether to split compound sentences into clauses.
        """
        self.min_words = min_words_for_claim
        self.split_compound = split_compound_sentences

    def extract_claims(
        self,
        text_or_result: Union[str, GroundedGenerationResult],
        is_truncated: Optional[bool] = None,
    ) -> list[AtomicClaim]:
        """Extract atomic claims from raw text or a GroundedGenerationResult.

        Args:
            text_or_result: Generated answer string or structured GroundedGenerationResult.
            is_truncated: Optional boolean explicitly marking whether the input is truncated.
                          If None, inferred automatically from GroundedGenerationResult or text headers.

        Returns:
            List of AtomicClaim objects ordered by sentence and clause occurrence.

        Raises:
            TypeError: If text_or_result is not str or GroundedGenerationResult.
        """
        raw_text, detected_truncation = self._validate_and_extract_text(text_or_result, is_truncated)
        if not raw_text or not raw_text.strip():
            return []

        cleaned_text = self._sanitize_text(raw_text)
        if not cleaned_text:
            return []

        raw_sentences = self._split_sentences(cleaned_text)
        if not raw_sentences:
            return []

        # If generation was truncated, conservatively reject any incomplete trailing fragment
        # lacking a reliable terminal boundary
        if detected_truncation:
            valid_sentences: list[str] = []
            for s in raw_sentences:
                if self._has_terminal_boundary(s):
                    valid_sentences.append(s)
                else:
                    logger.warning(
                        "Discarding incomplete/ambiguous sentence fragment from truncated generation: %r",
                        s,
                    )
            raw_sentences = valid_sentences

        if not raw_sentences:
            return []

        claims: list[AtomicClaim] = []
        global_claim_idx = 0

        for sentence_idx, raw_sentence in enumerate(raw_sentences):
            sentence = raw_sentence.strip()
            if not sentence:
                continue

            # Extract citations present in this sentence
            sentence_citations = self._extract_citations(sentence)

            # Check if entire sentence is purely structural or conversational meta-text
            is_meta = self._is_meta_discourse(sentence)
            if is_meta:
                clean_text = self._clean_claim_text(sentence)
                if len(clean_text.split()) >= self.min_words:
                    claims.append(
                        AtomicClaim(
                            claim_id=f"claim_{sentence_idx}_{global_claim_idx}",
                            text=clean_text,
                            source_citations=sentence_citations,
                            sentence_index=sentence_idx,
                            claim_index=global_claim_idx,
                            is_verifiable=False,
                            extraction_method="meta_sentence",
                            original_sentence=sentence,
                            is_from_truncated=detected_truncation,
                        )
                    )
                    global_claim_idx += 1
                continue

            # Decompose sentence into atomic clauses if enabled
            clauses = (
                self._decompose_sentence(sentence)
                if self.split_compound
                else [(sentence, "atomic_sentence")]
            )

            is_split = len(clauses) > 1

            for clause_text, method in clauses:
                clean_clause = self._clean_claim_text(clause_text)
                clause_words = clean_clause.split()

                if len(clause_words) < self.min_words:
                    continue

                # When a sentence is decomposed into multiple clauses, each clause receives ONLY
                # its own explicit citations. Never fall back to sentence-level citations across clauses.
                clause_citations = self._extract_citations(clause_text)
                if is_split:
                    claim_citations = clause_citations
                else:
                    claim_citations = sentence_citations

                # Determine whether this clause asserts an empirical fact
                verifiable = self._is_verifiable_claim(clean_clause)

                claims.append(
                    AtomicClaim(
                        claim_id=f"claim_{sentence_idx}_{global_claim_idx}",
                        text=clean_clause,
                        source_citations=claim_citations,
                        sentence_index=sentence_idx,
                        claim_index=global_claim_idx,
                        is_verifiable=verifiable,
                        extraction_method=method,
                        original_sentence=sentence,
                        is_from_truncated=detected_truncation,
                    )
                )
                global_claim_idx += 1

        return claims

    # -------------------------------------------------------------------------
    # Internal Validation & Sanitization
    # -------------------------------------------------------------------------

    def _validate_and_extract_text(
        self,
        target: Union[str, GroundedGenerationResult],
        is_truncated: Optional[bool] = None,
    ) -> tuple[str, bool]:
        """Validate input type, extract answer text, and determine truncation status.

        Returns:
            Tuple of (extracted_text, is_truncated).

        Raises:
            TypeError: If target is not str or GroundedGenerationResult.
        """
        if isinstance(target, GroundedGenerationResult):
            # Enforce outcome eligibility contract: fatal errors, empty outputs,
            # reasoning-only deliberation, and uncertain classifications never yield claims.
            outcome = getattr(target, "outcome", GenerationOutcome.SUCCESS)
            is_fatal = bool(getattr(target, "is_fatal_error", False))
            if is_fatal or outcome not in {GenerationOutcome.SUCCESS, GenerationOutcome.PARTIAL_FINAL}:
                logger.warning(
                    "Generation outcome '%s' is not eligible for claim extraction; returning empty claims.",
                    getattr(outcome, "value", outcome),
                )
                return "", False

            # If the result was truncated during deliberation before producing an answer,
            # never treat unclosed scratchpad debate as a complete answer.
            if target.is_truncated and target.answer.strip().startswith("[Truncated Deliberation:"):
                logger.warning("Generation was truncated during internal reasoning; returning empty claims.")
                return "", False

            # Check if answer contains only deliberation without answer
            sanitized_delib_check = re.sub(r"<think>[\s\S]*?</think>", "", target.answer, flags=re.IGNORECASE)
            sanitized_delib_check = re.sub(
                r"<think>[\s\S]*$", "", sanitized_delib_check, flags=re.IGNORECASE
            ).strip()
            if target.is_truncated and not sanitized_delib_check:
                logger.warning("Generation was truncated during internal reasoning; returning empty claims.")
                return "", False

            trunc = target.is_truncated if is_truncated is None else bool(is_truncated)
            return target.answer, trunc

        if isinstance(target, str):
            stripped = target.strip()
            if stripped.startswith(("[Truncated Deliberation:", "[Deliberation Only:", "[Uncertain Output:")):
                logger.warning("Input wrapper marks non-verifiable output; returning empty claims.")
                return "", False

            # If string starts with <think> and has no closing </think>, it is unclosed deliberation
            if re.search(r"^\s*<think>", stripped, re.IGNORECASE) and not re.search(
                r"</think>", stripped, re.IGNORECASE
            ):
                logger.warning("Input is an unclosed deliberation block; returning empty claims.")
                return "", False

            # Check if after stripping thinking blocks there is nothing left
            sanitized_think = re.sub(r"<think>[\s\S]*?</think>", "", stripped, flags=re.IGNORECASE)
            sanitized_think = re.sub(r"<think>[\s\S]*$", "", sanitized_think, flags=re.IGNORECASE).strip()
            if not sanitized_think and "<think>" in stripped.lower():
                logger.warning("Input contains only thinking blocks without answer; returning empty claims.")
                return "", False

            if is_truncated is not None:
                trunc = bool(is_truncated)
            else:
                trunc = stripped.startswith("[Truncated Answer:")

            return target, trunc

        raise TypeError(
            f"Expected str or GroundedGenerationResult, got {type(target).__name__}"
        )

    def _sanitize_text(self, text: str) -> str:
        """Strip thinking blocks, markdown headers, and structural lines."""
        # 1. Handle complete thinking blocks: <think>...</think>
        sanitized = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE)

        # 2. Handle unclosed thinking blocks: <think>... (to end of string)
        sanitized = re.sub(r"<think>[\s\S]*$", "", sanitized, flags=re.IGNORECASE)

        # 3. Strip truncation markers if present
        sanitized = re.sub(
            r"^\[Truncated (?:Deliberation|Answer)[^\]]*\]\s*",
            "",
            sanitized,
            flags=re.IGNORECASE | re.MULTILINE,
        )

        # 4. Remove markdown headings and divider lines
        sanitized = HEADING_PATTERN.sub("", sanitized)
        sanitized = DIVIDER_PATTERN.sub("", sanitized)

        # 5. Clean leading list prefixes on lines while keeping text
        lines = []
        for line in sanitized.splitlines():
            line_str = line.strip()
            if not line_str:
                continue
            # Strip bullet prefixes (- , * , 1. )
            cleaned_line = LIST_PREFIX_PATTERN.sub("", line_str).strip()
            if cleaned_line:
                lines.append(cleaned_line)

        return "\n".join(lines)

    # -------------------------------------------------------------------------
    # Abbreviation- and Decimal-Safe Sentence Segmentation
    # -------------------------------------------------------------------------

    def _has_terminal_boundary(self, text: str) -> bool:
        """Check if a candidate sentence string has a genuine, reliable terminal punctuation boundary.

        A reliable terminal boundary must:
        1. End with terminal punctuation (. ! ?), allowing for trailing citations,
           closing quotation marks, or closing brackets/parentheses.
        2. NOT terminate on an abbreviation (e.g., 'e.g.', 'i.e.', 'et al.', 'etc.') which
           represents an abbreviation dot rather than a genuine sentence boundary.
        """
        s = text.strip()
        if not s:
            return False

        # 1. Strip trailing citation blocks like [S1], [S1, S2], [S1][S2]
        while True:
            m = re.search(r"\s*\[S\d+(?:\s*,\s*S\d+)*\]\s*$", s, re.IGNORECASE)
            if m:
                s = s[:m.start()].strip()
            else:
                break

        # 2. Strip trailing quotes, parentheses, brackets
        s = re.sub(r"[\"'\)\]]+$", "", s).strip()
        if not s:
            return False

        # 3. Check if final character is valid terminal punctuation (. ! ?)
        if s[-1] not in ".!?":
            return False

        # 4. Check if the terminal punctuation is merely an abbreviation dot
        s_lower = s.lower()
        for abbr in ABBREVIATIONS:
            if s_lower.endswith(abbr):
                return False

        return True

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences while protecting decimals, abbreviations, and identifiers."""
        # Step 1: Protect decimal numbers (e.g. 3.14 -> 3__DEC__14)
        protected = re.sub(r"(\d+)\.(\d+)", r"\1__DEC__\2", text)

        # Step 2: Protect code backticks
        backtick_map: dict[str, str] = {}

        def _save_backticks(match: re.Match) -> str:
            placeholder = f"__CODE_{len(backtick_map)}__"
            backtick_map[placeholder] = match.group(0)
            return placeholder

        protected = re.sub(r"`[^`]+`", _save_backticks, protected)

        # Step 3: Protect known abbreviations while preserving exact casing
        def _protect_abbr(match: re.Match) -> str:
            return match.group(0).replace(".", "__DOT__")

        for abbr in ABBREVIATIONS:
            pattern = re.compile(re.escape(abbr), re.IGNORECASE)
            protected = pattern.sub(_protect_abbr, protected)

        # Step 4: Protect version strings and technical identifiers (e.g. v2.1, Python 3.11)
        protected = re.sub(r"\b([a-zA-Z]+)\.(\d+)", r"\1__DOT__\2", protected)

        # Step 5: Split on sentence boundaries: period, exclamation, question mark, or double newline
        # followed by whitespace or end of string
        sentence_splits = re.split(r"(?<=[.!?])\s+|\n+", protected)

        restored_sentences: list[str] = []
        for s in sentence_splits:
            s_clean = s.strip()
            if not s_clean:
                continue
            # Restore decimal points and dots
            s_clean = s_clean.replace("__DEC__", ".")
            s_clean = s_clean.replace("__DOT__", ".")
            for placeholder, original in backtick_map.items():
                s_clean = s_clean.replace(placeholder, original)

            restored_sentences.append(s_clean)

        return restored_sentences

    # -------------------------------------------------------------------------
    # Citation Parsing & Management
    # -------------------------------------------------------------------------

    def _extract_citations(self, text: str) -> list[str]:
        """Extract and normalize citation keys like ['S1', 'S2'] from text."""
        citations: list[str] = []
        for match in CITATION_PATTERN.finditer(text):
            inner = match.group(1)
            parts = [p.strip().upper() for p in inner.split(",") if p.strip()]
            for p in parts:
                if p not in citations:
                    citations.append(p)

        # Natural sort by numeric chunk id: S1, S2, S10
        def _sort_key(cit: str) -> int:
            num = re.findall(r"\d+", cit)
            return int(num[0]) if num else 0

        return sorted(citations, key=_sort_key)

    # -------------------------------------------------------------------------
    # Compound Sentence Decomposition
    # -------------------------------------------------------------------------

    def _decompose_sentence(self, sentence: str) -> list[tuple[str, str]]:
        """Decompose a compound sentence into atomic propositions.

        Returns:
            List of (clause_text, extraction_method) tuples.
        """
        # Strip trailing citation brackets temporarily for clause analysis
        working_sentence = sentence.strip()

        # 1. Check for semicolon splits first: "Clause A; Clause B"
        if ";" in working_sentence:
            semi_parts = SEMICOLON_SPLIT.split(working_sentence)
            if len(semi_parts) > 1 and all(len(p.split()) >= self.min_words for p in semi_parts):
                return [(p.strip(), "semicolon_clause") for p in semi_parts]

        # 2. Check for coordinating and contrastive conjunction splits: ", and", ", while", ", but"
        conjunction_parts = COORDINATING_CLAUSE_SPLIT.split(working_sentence)
        if len(conjunction_parts) > 1:
            clauses: list[tuple[str, str]] = []
            extracted_subject: Optional[str] = None

            for i, part in enumerate(conjunction_parts):
                part_clean = part.strip()
                if not part_clean:
                    continue

                words = part_clean.split()
                if len(words) < self.min_words:
                    continue

                # Check if this part has an identifiable verbal predicate
                has_verb = self._has_verb(part_clean)

                if i == 0:
                    # First clause: extract leading subject candidate (first 1-4 words)
                    extracted_subject = self._extract_subject_candidate(part_clean)
                    clauses.append((part_clean, "conjunction_clause"))
                else:
                    # Subsequent clause: if it lacks an explicit subject but has a verb,
                    # propagate the subject from the first clause
                    if has_verb:
                        if not self._has_explicit_subject(part_clean) and extracted_subject:
                            augmented_clause = f"{extracted_subject} {part_clean}"
                            clauses.append((augmented_clause, "conjunction_clause_augmented"))
                        else:
                            clauses.append((part_clean, "conjunction_clause"))

            if len(clauses) > 1:
                return clauses

        # Default fallback: single atomic sentence
        return [(working_sentence, "atomic_sentence")]

    def _is_verb_token(self, token: str) -> bool:
        """Check whether an individual token matches a known verb indicator."""
        clean_tok = token.lower().strip(".,;:?!'\"")
        if not clean_tok:
            return False
        if clean_tok in VERB_INDICATORS:
            return True
        if clean_tok.endswith("ed") or clean_tok.endswith("ing"):
            return True
        if clean_tok.endswith("s") and len(clean_tok) > 3:
            if clean_tok[:-1] in VERB_INDICATORS:
                return True
            if clean_tok.endswith("es") and clean_tok[:-2] in VERB_INDICATORS:
                return True
            if clean_tok.endswith("ies") and len(clean_tok) > 4 and (clean_tok[:-3] + "y") in VERB_INDICATORS:
                return True
        return False

    def _is_predicate_at(self, tokens: list[str], index: int) -> bool:
        """Avoid treating determiner-led 'a change' noun phrases as predicates."""
        token = tokens[index].lower().strip(".,;:?!'\"")
        if token in {"change", "changes"} and not index:
            return False
        if token in {"change", "changes"} and index:
            previous = tokens[index - 1].lower().strip(".,;:?!'\"")
            if previous in {"a", "an", "the", "this", "that", "these", "those", "no", "any", "some", "many", "several"}:
                return False
        return self._is_verb_token(tokens[index])

    def _has_verb(self, text: str) -> bool:
        """Check whether text likely contains an active verb predicate."""
        tokens = text.split()
        for idx, token in enumerate(tokens):
            if self._is_predicate_at(tokens, idx):
                return True
        return False

    def _extract_subject_candidate(self, text: str) -> Optional[str]:
        """Extract leading subject phrase candidate from the first clause."""
        clean = CITATION_PATTERN.sub("", text).strip()
        tokens = clean.split()
        candidate_words: list[str] = []
        for idx, token in enumerate(tokens[:5]):
            if self._is_predicate_at(tokens, idx):
                break
            candidate_words.append(token)
        if candidate_words:
            return " ".join(candidate_words).strip()
        return None

    def _has_explicit_subject(self, text: str) -> bool:
        """Check if a clause already contains its own explicit subject preceding the verb."""
        adverbs = {"also", "often", "further", "subsequently", "then", "thereby", "thus", "directly", "greatly"}
        clean = CITATION_PATTERN.sub("", text).strip()
        tokens = clean.split()
        for idx, token in enumerate(tokens):
            if self._is_predicate_at(tokens, idx):
                if idx == 0:
                    return False
                pre_tokens = [t.lower().strip(".,;:'\"") for t in tokens[:idx]]
                if all(t in adverbs or t.endswith("ly") for t in pre_tokens):
                    return False
                return True
        return False

    def _starts_with_noun_or_pronoun(self, text: str) -> bool:
        """Check if clause starts with a typical subject pronoun or noun indicator."""
        first_word = text.split()[0].lower().strip(".,;:")
        pronouns = {"it", "they", "this", "these", "that", "those", "he", "she", "we"}
        determiners = {"the", "a", "an", "each", "both"}
        return first_word in pronouns or first_word in determiners

    # -------------------------------------------------------------------------
    # Text Cleaning & Verifiability Classification
    # -------------------------------------------------------------------------

    def _clean_claim_text(self, text: str) -> str:
        """Clean and normalize individual claim text."""
        # 1. Remove bracketed citations from text (they are preserved in source_citations)
        cleaned = CITATION_PATTERN.sub("", text)

        # 2. Clean spaces before punctuation like " ." or " ,"
        cleaned = re.sub(r"\s+([.,;:?!])", r"\1", cleaned)

        # 3. Strip stray leading punctuation if any (like leading commas or semicolons)
        cleaned = re.sub(r"^[,\s;:–—-]+", "", cleaned)

        # 4. Normalize whitespace
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        # 5. Ensure clean terminal punctuation
        if cleaned and cleaned[-1] not in ".!?":
            cleaned += "."

        return cleaned

    def _is_meta_discourse(self, text: str) -> bool:
        """Detect conversational filler, meta-framing, or refusal notices."""
        stripped = text.strip()
        for pattern in META_DISCOURSE_PATTERNS:
            if pattern.search(stripped):
                return True
        return False

    def _is_verifiable_claim(self, text: str) -> bool:
        """Determine whether an extracted claim asserts a verifiable factual proposition."""
        stripped = text.strip()

        # Questions are not verifiable claims
        if stripped.endswith("?"):
            return False

        # Must meet minimum token threshold
        tokens = [w for w in stripped.split() if len(w) > 1]
        if len(tokens) < self.min_words:
            return False

        # Refusal phrases are epistemic statements, not verifiable claims against evidence
        if "does not contain sufficient information" in stripped.lower():
            return False

        # Check for presence of an action or state predicate
        return self._has_verb(stripped)

    def classify_exclusion_reason(self, claim: AtomicClaim) -> Optional[str]:
        """Return a structured reason when a candidate claim is non-verifiable, else None."""
        if claim.is_verifiable:
            return None
        stripped = claim.text.strip()
        if claim.extraction_method == "meta_sentence" or self._is_meta_discourse(stripped):
            return "meta_discourse_or_abstention"
        if "does not contain sufficient information" in stripped.lower():
            return "meta_discourse_or_abstention"
        if stripped.endswith("?"):
            return "interrogative_question"
        tokens = [w for w in stripped.split() if len(w) > 1]
        if len(tokens) < self.min_words:
            return "insufficient_tokens"
        return "missing_verbal_predicate_or_fragment"
