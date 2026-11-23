"""Text cleaning and normalization module for AEG-RAG.

Performs Unicode NFC normalization, repairs line-break hyphenation while
preserving legitimate compound hyphens and ambiguous technical compounds,
normalizes horizontal whitespace and tabs, collapses excessive blank lines
while preserving paragraph boundaries, and ensures safe handling of mathematical
notation, non-English scripts, and punctuation.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Final

logger = logging.getLogger(__name__)

# Common prefixes and compounds that should maintain their hyphens when
# split across line boundaries in extracted PDF text.
KNOWN_HYPHEN_PREFIXES: Final[set[str]] = {
    "resource",
    "state",
    "fine",
    "cross",
    "multi",
    "self",
    "pre",
    "post",
    "non",
    "all",
    "re",
    "co",
    "well",
    "user",
    "real",
    "high",
    "low",
    "end",
    "zero",
    "few",
    "large",
    "small",
    "time",
    "domain",
    "task",
    "semi",
    "meta",
    "open",
    "closed",
    "full",
    "part",
    "deep",
    "out",
    "in",
    "off",
    "on",
    "up",
    "down",
}

# Recognized bound grammatical suffixes and non-standalone syllables that
# indicate a word was split across a line break rather than being a compound.
COMMON_BOUND_SUFFIXES: Final[set[str]] = {
    # 2-letter suffixes
    "al", "ly", "ed", "er", "es", "en", "ty", "cy", "ry", "ic",
    # 3-letter suffixes
    "ing", "ive", "ity", "ous", "ful", "ism", "ist", "ize", "ise",
    "ble", "est", "ent", "ant", "ary", "ory", "ian", "ure",
    # 4-letter suffixes
    "tion", "sion", "ment", "ness", "ship", "hood",
    "ular", "ance", "ence", "ical", "ally",
    # 5+ letter suffixes
    "ation", "ition", "ution", "tious", "cious", "istic", "ously",
    "ability", "ibility", "formance",
    # Common syllabic breakdown fragments in technical publications
    "tions", "sions", "ting", "tings", "tive", "tives",
    "ring", "ling", "ning", "ping", "ding", "sing", "zing",
    "ted", "ded", "ned", "red", "med", "sed", "ved",
    "cal", "cally", "tic", "tical", "tically",
    "rithm", "rithms",
}

# Incomplete word roots/stems that are not standalone English words and
# frequently appear before a line-break hyphen in academic literature.
KNOWN_INCOMPLETE_STEMS: Final[set[str]] = {
    "retriev", "receiv", "achiev", "deciev", "deriv", "reliev", "believ",
    "improv", "remov", "resolv", "involv", "evolv", "reserv", "preserv",
    "docu", "experi", "signifi", "informa", "classifi", "charac", "contri",
    "distri", "approxi", "comput", "evalu", "optimi", "algo", "imple",
    "architec", "probabili", "differen", "repre", "accu", "configu",
    "generaliza", "quantiza", "normaliza", "tokeniza", "synchroni",
    "transla", "communi", "multiplica", "specifi",
}

VOWELS: Final[set[str]] = set("aeiouyAEIOUY")

# Regex to match words broken across line breaks with a standard hyphen or soft hyphen (\u00ad)
HYPHENATED_LINE_BREAK_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"([^\W\d_]+)[-\u00ad]\s*\n\s*([^\W\d_]+)",
    re.UNICODE,
)

# Regex matching various non-standard Unicode space characters
UNICODE_SPACES_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]",
)

# Regex matching invisible formatting and zero-width artifacts
INVISIBLE_CHARS_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"[\u200b\u200c\u200d\ufeff]",
)


def _is_confident_split_word(prefix: str, suffix: str) -> bool:
    """Determine whether prefix-suffix split across a newline is a single word.

    Uses conservative linguistic indicators: merges only when confident that the
    split is not a compound word; preserves ambiguous or unknown technical compounds.

    Args:
        prefix: Left token before the hyphen.
        suffix: Right token after the newline.

    Returns:
        True if the tokens should be merged as a single word; False to keep hyphen.
    """
    p1_lower = prefix.lower()
    p2_lower = suffix.lower()

    # Rule 1: Known compound prefixes should always keep their hyphen
    if p1_lower in KNOWN_HYPHEN_PREFIXES:
        return False

    # Rule 2: Incomplete stems that cannot stand alone as English words
    if p1_lower in KNOWN_INCOMPLETE_STEMS:
        return True

    # Rule 3: Native English words do not end in bare 'v' (retriev-, receiv-)
    if p1_lower.endswith("v") and len(p1_lower) > 3 and p1_lower not in {"slav", "kiev"}:
        return True

    # Rule 4: Tokens lacking vowels cannot be standalone words
    if not any(c in VOWELS for c in p1_lower) or not any(c in VOWELS for c in p2_lower):
        return True

    # Rule 5: Suffix is a recognized bound grammatical morpheme
    if p2_lower in COMMON_BOUND_SUFFIXES:
        return True

    # Conservative default: Preserve unknown or ambiguous hyphenated compounds
    # (e.g. 'tensor-\nnetwork' -> 'tensor-network')
    return False


def _repair_hyphenation(text: str) -> str:
    """Repair words split across lines while preserving compound terms.

    Example:
        'retriev-\\nal' -> 'retrieval'
        'resource-\\naware' -> 'resource-aware'
        'tensor-\\nnetwork' -> 'tensor-network'
        'resource-aware' -> 'resource-aware' (unchanged)

    Args:
        text: Text containing potentially broken hyphenated words.

    Returns:
        Text with hyphenated line breaks resolved.
    """

    def _replace_hyphen(match: re.Match[str]) -> str:
        prefix = match.group(1)
        suffix = match.group(2)
        if _is_confident_split_word(prefix, suffix):
            return f"{prefix}{suffix}"
        return f"{prefix}-{suffix}"

    # Replace hyphenated breaks
    text = HYPHENATED_LINE_BREAK_PATTERN.sub(_replace_hyphen, text)
    # Strip any stray soft hyphens embedded inside words
    return text.replace("\u00ad", "")


def _normalize_whitespace(text: str) -> str:
    """Normalize horizontal spaces, tabs, and line breaks.

    Collapses 3 or more consecutive newlines into 2 (preserving paragraph breaks),
    removes repeated spaces and tabs on each line, and strips leading and trailing
    whitespace.

    Args:
        text: Raw text string.

    Returns:
        Whitespace-normalized text.
    """
    # 1. Normalize line break endings to standard \n
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 2. Replace non-standard Unicode spaces with standard ASCII space
    text = UNICODE_SPACES_PATTERN.sub(" ", text)

    # 3. Remove zero-width formatting artifacts
    text = INVISIBLE_CHARS_PATTERN.sub("", text)

    # 4. Normalize line-by-line: collapse repeated horizontal spaces and tabs, strip line ends
    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(cleaned_lines)

    # 5. Collapse 3 or more newlines into 2 (preserves standard paragraph breaks)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def clean_text(text: str) -> str:
    """Clean and normalize extracted document text for downstream RAG processing.

    Applies Unicode NFC normalization, repairs line-break hyphenation while
    retaining legitimate compound hyphens and preserving unknown technical compounds,
    normalizes spaces and tabs, preserves paragraph breaks (\\n\\n), and safeguards
    mathematical notation, punctuation, and multilingual scripts.

    Args:
        text: The input text to clean.

    Returns:
        The cleaned, normalized string.

    Raises:
        TypeError: If the input is not a string.
    """
    if not isinstance(text, str):
        logger.error(f"clean_text expected string input, received: {type(text).__name__}")
        raise TypeError(f"Input text must be a string, got {type(text).__name__}")

    if not text or not text.strip():
        return ""

    logger.debug(f"Cleaning text input of length {len(text)} characters.")

    # Step 1: Unicode NFC normalization (composes combining characters)
    normalized = unicodedata.normalize("NFC", text)

    # Step 2: Repair hyphenated line-breaks with conservative compound preservation
    repaired = _repair_hyphenation(normalized)

    # Step 3: Normalize whitespace and preserve paragraph boundaries
    cleaned = _normalize_whitespace(repaired)

    logger.debug(f"Text cleaning finished. Output length: {len(cleaned)} characters.")
    return cleaned
