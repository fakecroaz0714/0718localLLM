"""BM25 sparse lexical retrieval module for AEG-RAG.

Implements tokenized lexical search using rank-bm25 (BM25Okapi) with a specialized
technical tokenizer designed to preserve technical acronyms, model names, CamelCase
identifiers, version numbers, programming languages, and hyphenated terms.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from rank_bm25 import BM25Okapi

from src.ingestion.chunker import TextChunk

logger = logging.getLogger(__name__)


def split_camel_case(s: str) -> list[str]:
    """Split camelCase and PascalCase identifiers into constituent subwords.

    Example:
        'IndexFlatIP' -> ['index', 'flat', 'ip']
        'chunkDocument' -> ['chunk', 'document']

    Args:
        s: Raw string identifier.

    Returns:
        List of lowercased subword components.
    """
    parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b|\d)|[0-9]+", s)
    return [p.lower() for p in parts if p]


def technical_tokenize(text: str) -> list[str]:
    """Tokenize technical and academic text for high-fidelity lexical retrieval.

    Normalization Rules:
    1. Case-Insensitive: Converts all tokens to lowercase.
    2. Programming Languages: Preserves 'c++' and 'c#' as discrete single tokens.
    3. Compound Terms: Emits the complete compound token (e.g., 'bge-small-en-v1.5',
       'pdf_loader.py') AND decomposes it into constituent sub-tokens ('bge', 'small',
       'v1', '5', 'pdf', 'loader').
    4. CamelCase & PascalCase: Emits the joined identifier (e.g. 'indexflatip') AND
       emits constituent parts ('index', 'flat', 'ip').
    5. Version Numbers & Alphanumerics: Preserves '3.11', 'm4', '16gb', '256gb'.
    6. Hyphenated Phrases: Preserves 'retrieval-augmented' AND emits 'retrieval', 'augmented'.

    Args:
        text: Input string to tokenize.

    Returns:
        List of normalized string tokens.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    tokens: list[str] = []
    # Match C++, C#, compound terms with internal hyphens, dots, underscores, or alphanumeric words
    pattern = re.compile(r"(?i)\b[a-z]\+\+|\b[a-z]#|[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*")

    for raw in pattern.findall(text):
        raw_clean = raw.strip(".,;:!?()[]{}\"'`").lower()
        if not raw_clean:
            continue
        tokens.append(raw_clean)

        # Decompose hyphen/underscore/dot separated compounds
        if any(sep in raw_clean for sep in ("-", "_", ".")):
            parts = re.split(r"[-_.]+", raw_clean)
            for part in parts:
                if part and part != raw_clean and part not in tokens[-5:]:
                    tokens.append(part)

        # Decompose CamelCase / PascalCase identifiers
        stripped_raw = raw.strip(".,;:!?()[]{}\"'`")
        if any(c.isupper() for c in stripped_raw) and any(c.islower() for c in stripped_raw):
            camel_parts = split_camel_case(stripped_raw)
            if len(camel_parts) > 1:
                for cp in camel_parts:
                    if cp and cp != raw_clean and cp not in tokens[-5:]:
                        tokens.append(cp)

    return tokens


@dataclass(frozen=True)
class BM25SearchResult:
    """Represents a single lexical retrieval result.

    Attributes:
        chunk_id: Unique identifier of the matched document chunk.
        score: BM25 relevance score.
        text: Original text content of the retrieved chunk.
        metadata: Associated chunk metadata dictionary.
    """

    chunk_id: str
    score: float
    text: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert result object to dictionary."""
        return asdict(self)


class BM25Store:
    """Sparse lexical document store powered by BM25Okapi.

    Maintains tokenized inverted indices for exact term matching, acronyms,
    and code tokens, with safe JSON persistence and deterministic index rebuilding.
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ) -> None:
        """Initialize the BM25Store.

        Args:
            k1: Term frequency saturation parameter (default: 1.5).
            b: Document length normalization parameter (default: 0.75).
            epsilon: Floor for negative IDFs for common terms (default: 0.25).
        """
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon

        self._bm25: Optional[BM25Okapi] = None
        self._corpus: list[list[str]] = []
        self._chunk_ids: list[str] = []
        self._texts: dict[str, str] = {}
        self._docstore: dict[str, dict[str, Any]] = {}
        self._chunk_id_set: set[str] = set()

    @property
    def size(self) -> int:
        """Return the number of document chunks indexed in the store."""
        return len(self._chunk_ids)

    def _rebuild_index(self) -> None:
        """Rebuild the BM25Okapi index over the current tokenized corpus.

        Applies a positive floor to non-positive IDF values to ensure valid matches
        in small corpora (e.g. N <= 2) produce positive BM25 scores.
        """
        if len(self._corpus) > 0:
            self._bm25 = BM25Okapi(
                self._corpus,
                k1=self.k1,
                b=self.b,
                epsilon=self.epsilon,
            )
            floor_val = max(self.epsilon, 1e-4)
            for word, idf_val in self._bm25.idf.items():
                if idf_val <= 0.0:
                    self._bm25.idf[word] = floor_val
        else:
            self._bm25 = None

    def add(
        self,
        chunk_ids: list[str],
        texts: list[str],
        metadata: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        """Add a batch of document chunks to the BM25 store and update the index.

        Args:
            chunk_ids: List of unique chunk identifier strings.
            texts: List of corresponding text strings.
            metadata: Optional list of metadata dictionaries.

        Raises:
            TypeError: If arguments have invalid types.
            ValueError: If lengths mismatch or duplicate chunk IDs are supplied.
        """
        if not isinstance(chunk_ids, list):
            raise TypeError(f"chunk_ids must be a list of strings, got {type(chunk_ids).__name__}")
        if not isinstance(texts, list):
            raise TypeError(f"texts must be a list of strings, got {type(texts).__name__}")
        if len(chunk_ids) != len(texts):
            raise ValueError(f"Count mismatch: received {len(chunk_ids)} chunk_ids but {len(texts)} texts.")

        if metadata is not None:
            if not isinstance(metadata, list):
                raise TypeError(f"metadata must be a list of dicts, got {type(metadata).__name__}")
            if len(metadata) != len(texts):
                raise ValueError(f"Count mismatch: received {len(texts)} texts but {len(metadata)} metadata items.")

        # Duplicate check within batch and against existing store
        batch_ids_set = set()
        for idx, cid in enumerate(chunk_ids):
            if not isinstance(cid, str):
                raise TypeError(f"chunk_id at index {idx} must be a string, got {type(cid).__name__}")
            if not isinstance(texts[idx], str):
                raise TypeError(f"text at index {idx} must be a string, got {type(texts[idx]).__name__}")
            if cid in batch_ids_set:
                raise ValueError(f"Duplicate chunk ID found within input batch: '{cid}'")
            if cid in self._chunk_id_set:
                raise ValueError(f"Chunk ID '{cid}' already exists in the BM25 store.")
            batch_ids_set.add(cid)

        # Tokenize and append
        for idx, cid in enumerate(chunk_ids):
            txt = texts[idx]
            meta = metadata[idx] if metadata is not None else {}

            tokens = technical_tokenize(txt)
            self._corpus.append(tokens)
            self._chunk_ids.append(cid)
            self._texts[cid] = txt
            self._docstore[cid] = dict(meta)
            self._chunk_id_set.add(cid)

        # Rebuild BM25 index over updated corpus
        self._rebuild_index()
        logger.info(f"Added {len(chunk_ids)} documents to BM25 store. Total size: {self.size}.")

    def add_single(
        self,
        chunk_id: str,
        text: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        """Add a single document chunk to the BM25 store."""
        meta_list = [metadata] if metadata is not None else None
        self.add(chunk_ids=[chunk_id], texts=[text], metadata=meta_list)

    def add_chunks(self, chunks: list[TextChunk]) -> None:
        """Convenience helper to index a collection of TextChunk instances.

        Args:
            chunks: List of TextChunk objects from chunker module.

        Raises:
            TypeError: If chunks is not a list or contains non-TextChunk objects.
        """
        if not isinstance(chunks, list):
            raise TypeError(f"chunks must be a list of TextChunk objects, got {type(chunks).__name__}")

        chunk_ids: list[str] = []
        texts: list[str] = []
        metadata: list[dict[str, Any]] = []

        for idx, c in enumerate(chunks):
            if not isinstance(c, TextChunk):
                raise TypeError(f"Element at index {idx} is not a TextChunk instance: {type(c).__name__}")
            chunk_ids.append(c.chunk_id)
            texts.append(c.text)
            metadata.append(
                {
                    "doc_hash": c.doc_hash,
                    "filename": c.filename,
                    "page_number": c.page_number,
                    "chunk_index": c.chunk_index,
                    "token_count": c.token_count,
                    "total_pages": c.total_pages,
                }
            )

        self.add(chunk_ids=chunk_ids, texts=texts, metadata=metadata)

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_zero_scores: bool = True,
    ) -> list[BM25SearchResult]:
        """Perform BM25 lexical search for a text query.

        Args:
            query: User search query string.
            top_k: Maximum number of ranked results to return (default: 5).
            filter_zero_scores: If True, only returns chunks with BM25 score > 0.0.

        Returns:
            List of BM25SearchResult objects sorted by descending BM25 score.

        Raises:
            TypeError: If query is not a string.
            ValueError: If top_k <= 0.
        """
        if not isinstance(query, str):
            raise TypeError(f"Expected query to be a string, got {type(query).__name__}")
        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}")

        if self.size == 0 or self._bm25 is None:
            logger.debug("BM25 search called on empty store; returning empty list.")
            return []

        query_tokens = technical_tokenize(query)
        if not query_tokens:
            logger.debug("Query yielded zero tokens after normalization; returning empty list.")
            return []

        raw_scores = self._bm25.get_scores(query_tokens)
        scores = np.asarray(raw_scores, dtype=np.float32)

        ranked_indices = np.argsort(scores)[::-1]

        results: list[BM25SearchResult] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if filter_zero_scores and score <= 0.0:
                continue

            cid = self._chunk_ids[idx]
            results.append(
                BM25SearchResult(
                    chunk_id=cid,
                    score=score,
                    text=self._texts[cid],
                    metadata=self._docstore[cid],
                )
            )

            if len(results) >= top_k:
                break

        return results

    def delete(self, chunk_ids: Union[str, list[str]]) -> int:
        """Delete document chunks by ID using a safe index rebuild strategy.

        Args:
            chunk_ids: Single chunk ID or list of chunk IDs to delete.

        Returns:
            Count of successfully deleted chunks.
        """
        target_ids = {chunk_ids} if isinstance(chunk_ids, str) else set(chunk_ids)
        existing_targets = target_ids.intersection(self._chunk_id_set)

        if not existing_targets:
            logger.warning("None of the specified chunk IDs exist in BM25 store for deletion.")
            return 0

        # Filter corpus, chunk_ids, texts, and docstore
        new_corpus: list[list[str]] = []
        new_chunk_ids: list[str] = []

        for idx, cid in enumerate(self._chunk_ids):
            if cid not in existing_targets:
                new_corpus.append(self._corpus[idx])
                new_chunk_ids.append(cid)
            else:
                self._texts.pop(cid, None)
                self._docstore.pop(cid, None)
                self._chunk_id_set.discard(cid)

        self._corpus = new_corpus
        self._chunk_ids = new_chunk_ids
        self._rebuild_index()

        logger.info(f"Deleted {len(existing_targets)} documents from BM25 store. Remaining size: {self.size}.")
        return len(existing_targets)

    def get_metadata(self, chunk_id: str) -> Optional[dict[str, Any]]:
        """Retrieve stored metadata for a given chunk ID."""
        return self._docstore.get(chunk_id)

    def get_text(self, chunk_id: str) -> Optional[str]:
        """Retrieve stored original text for a given chunk ID."""
        return self._texts.get(chunk_id)

    def save(
        self,
        directory: Union[str, Path],
        filename: str = "bm25_store.json",
    ) -> None:
        """Safely serialize BM25 corpus and metadata into a validated JSON file.

        Args:
            directory: Directory path (e.g. 'data/indices/').
            filename: JSON filename (default: 'bm25_store.json').
        """
        dir_path = Path(directory).resolve()
        dir_path.mkdir(parents=True, exist_ok=True)
        file_path = dir_path / filename

        logger.info(f"Serializing BM25 store ({self.size} documents) to '{file_path}'...")

        payload = {
            "version": "1.0",
            "size": self.size,
            "k1": self.k1,
            "b": self.b,
            "epsilon": self.epsilon,
            "chunk_ids": self._chunk_ids,
            "corpus": self._corpus,
            "texts": self._texts,
            "docstore": self._docstore,
        }

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        logger.info(f"Successfully saved BM25 store to '{file_path}'.")

    @classmethod
    def load(
        cls,
        directory: Union[str, Path],
        filename: str = "bm25_store.json",
    ) -> BM25Store:
        """Load corpus and metadata from JSON and reconstruct the BM25Okapi index.

        Args:
            directory: Directory containing the JSON file.
            filename: JSON filename (default: 'bm25_store.json').

        Returns:
            Reconstituted BM25Store instance.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If JSON data is corrupted or fails consistency validation.
        """
        file_path = Path(directory).resolve() / filename
        if not file_path.exists():
            raise FileNotFoundError(f"BM25 store file not found at: {file_path}")

        logger.info(f"Loading BM25 store from '{file_path}'...")

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            raise ValueError(f"Corrupted or invalid JSON in BM25 store file '{file_path}': {exc}") from exc

        chunk_ids: list[str] = payload.get("chunk_ids", [])
        corpus: list[list[str]] = payload.get("corpus", [])
        texts: dict[str, str] = payload.get("texts", {})
        docstore: dict[str, dict[str, Any]] = payload.get("docstore", {})
        size = payload.get("size", len(chunk_ids))

        # Consistency validation
        if not (len(chunk_ids) == len(corpus) == len(texts) == len(docstore) == size):
            raise ValueError(
                f"Consistency error in BM25 store file: chunk_ids={len(chunk_ids)}, "
                f"corpus={len(corpus)}, texts={len(texts)}, docstore={len(docstore)}, size={size}."
            )

        k1 = float(payload.get("k1", 1.5))
        b = float(payload.get("b", 0.75))
        epsilon = float(payload.get("epsilon", 0.25))

        store = cls(k1=k1, b=b, epsilon=epsilon)
        store._chunk_ids = chunk_ids
        store._corpus = corpus
        store._texts = texts
        store._docstore = docstore
        store._chunk_id_set = set(chunk_ids)

        store._rebuild_index()
        logger.info(f"Successfully loaded and rebuilt BM25 store with {store.size} documents from '{file_path}'.")
        return store
