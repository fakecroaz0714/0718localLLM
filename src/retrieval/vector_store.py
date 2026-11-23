"""FAISS-based dense vector store module for AEG-RAG.

Implements fast inner-product (cosine similarity on L2-normalized embeddings)
vector retrieval using faiss-cpu (IndexFlatIP) on Apple Silicon, with strict
metadata tracking, safe persistence, and deterministic index rebuilds on deletion.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Union

import faiss
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VectorSearchResult:
    """Represents a single dense retrieval result.

    Attributes:
        chunk_id: Unique identifier of the retrieved chunk.
        score: Cosine similarity score (inner product between L2-normalized vectors).
        metadata: Associated metadata dictionary (page number, filename, text, etc.).
    """

    chunk_id: str
    score: float
    metadata: dict[str, Any]

    @property
    def text(self) -> str:
        """Convenience property to access chunk text stored in metadata dictionary."""
        if isinstance(self.metadata, dict):
            return str(self.metadata.get("text", "") or "")
        return ""

    def to_dict(self) -> dict[str, Any]:
        """Convert search result to a dictionary representation."""
        return asdict(self)


class FAISSVectorStore:
    """Production-grade FAISS vector store using IndexFlatIP for dense retrieval.

    Maintains 1:1 positional alignment between the FAISS C++ index and document
    metadata, supports persistent serialization to disk under data/indices/,
    and implements a safe index rebuild strategy for vector deletions.
    """

    def __init__(self, dimension: int = 384) -> None:
        """Initialize the FAISS vector store.

        Args:
            dimension: Dimensionality of embedding vectors (default: 384 for BGE-small).

        Raises:
            ValueError: If dimension is not a positive integer.
        """
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError(f"Embedding dimension must be a positive integer, got {dimension}")

        self.dimension = dimension
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(dimension)

        # Mapping: position in FAISS (0..ntotal-1) -> chunk_id
        self._position_to_chunk_id: list[str] = []
        # Mapping: chunk_id -> metadata dictionary
        self._docstore: dict[str, dict[str, Any]] = {}
        # Set of chunk IDs for fast duplicate checks
        self._chunk_ids: set[str] = set()

    @property
    def size(self) -> int:
        """Return the number of vectors stored in the index."""
        return self.index.ntotal

    def _validate_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Validate shape, dimensionality, and finiteness of embedding arrays.

        Args:
            embeddings: Input NumPy array.

        Returns:
            Contiguous float32 array.

        Raises:
            TypeError: If input is not a NumPy array.
            ValueError: If array contains NaN/Inf or has incorrect dimension.
        """
        if not isinstance(embeddings, np.ndarray):
            raise TypeError(f"Expected embeddings to be a numpy.ndarray, got {type(embeddings).__name__}")

        if not np.all(np.isfinite(embeddings)):
            raise ValueError("Embeddings contain NaN or infinite values.")

        if embeddings.ndim == 1:
            if embeddings.shape[0] != self.dimension:
                raise ValueError(
                    f"Embedding dimension mismatch: expected {self.dimension}, got {embeddings.shape[0]}"
                )
            arr = embeddings.reshape(1, -1)
        elif embeddings.ndim == 2:
            if embeddings.shape[1] != self.dimension:
                raise ValueError(
                    f"Embedding dimension mismatch: expected {self.dimension}, got {embeddings.shape[1]}"
                )
            arr = embeddings
        else:
            raise ValueError(f"Embeddings array must be 1D or 2D, got shape {embeddings.shape}")

        return np.ascontiguousarray(arr, dtype=np.float32)

    def add(
        self,
        embeddings: np.ndarray,
        chunk_ids: list[str],
        metadata: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        """Add a batch of embeddings with associated chunk IDs and metadata.

        Args:
            embeddings: 2D NumPy array of shape (N, dimension) with float32 vectors.
            chunk_ids: List of unique chunk IDs of length N.
            metadata: Optional list of metadata dictionaries of length N.

        Raises:
            ValueError: If lengths do not match or duplicate chunk IDs are detected.
            TypeError: If inputs have invalid types.
        """
        arr = self._validate_embeddings(embeddings)
        n_vectors = arr.shape[0]

        if not isinstance(chunk_ids, list):
            raise TypeError(f"chunk_ids must be a list of strings, got {type(chunk_ids).__name__}")

        if len(chunk_ids) != n_vectors:
            raise ValueError(f"Count mismatch: received {n_vectors} embeddings but {len(chunk_ids)} chunk_ids.")

        if metadata is not None:
            if not isinstance(metadata, list):
                raise TypeError(f"metadata must be a list of dicts, got {type(metadata).__name__}")
            if len(metadata) != n_vectors:
                raise ValueError(f"Count mismatch: received {n_vectors} embeddings but {len(metadata)} metadata items.")

        # Check for duplicates within the batch and against existing store
        batch_ids_set = set()
        for cid in chunk_ids:
            if not isinstance(cid, str):
                raise TypeError(f"chunk_id must be a string, got {type(cid).__name__}")
            if cid in batch_ids_set:
                raise ValueError(f"Duplicate chunk ID found within input batch: '{cid}'")
            if cid in self._chunk_ids:
                raise ValueError(f"Chunk ID '{cid}' already exists in the vector store.")
            batch_ids_set.add(cid)

        # Add vectors to FAISS index
        self.index.add(arr)

        # Update metadata mappings
        for idx, cid in enumerate(chunk_ids):
            meta = metadata[idx] if metadata is not None else {}
            self._position_to_chunk_id.append(cid)
            self._docstore[cid] = dict(meta)
            self._chunk_ids.add(cid)

        logger.info(f"Added {n_vectors} vectors to FAISS index. Total index size: {self.size}.")

    def add_single(
        self,
        embedding: np.ndarray,
        chunk_id: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        """Add a single embedding vector to the store.

        Args:
            embedding: 1D NumPy array of shape (dimension,).
            chunk_id: Unique string identifier.
            metadata: Optional metadata dictionary.
        """
        meta_list = [metadata] if metadata is not None else None
        self.add(embeddings=embedding, chunk_ids=[chunk_id], metadata=meta_list)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[VectorSearchResult]:
        """Search for the top_k most similar vectors using inner product.

        Args:
            query_embedding: 1D or 2D array representing the query vector.
            top_k: Number of nearest neighbors to return.

        Returns:
            List of VectorSearchResult objects ordered by descending similarity score.

        Raises:
            ValueError: If top_k <= 0 or query embedding has invalid dimensions.
        """
        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}")

        if self.size == 0:
            logger.debug("Search called on empty vector store; returning empty result list.")
            return []

        query_arr = self._validate_embeddings(query_embedding)
        k = min(top_k, self.size)

        distances, indices = self.index.search(query_arr, k)

        results: list[VectorSearchResult] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            chunk_id = self._position_to_chunk_id[idx]
            meta = self._docstore.get(chunk_id, {})
            results.append(
                VectorSearchResult(
                    chunk_id=chunk_id,
                    score=float(dist),
                    metadata=meta,
                )
            )

        return results

    def delete(self, chunk_ids: Union[str, list[str]]) -> int:
        """Delete vectors by chunk ID using a safe index rebuild strategy.

        Args:
            chunk_ids: Single chunk ID or list of chunk IDs to remove.

        Returns:
            Number of vectors successfully deleted.
        """
        target_ids = {chunk_ids} if isinstance(chunk_ids, str) else set(chunk_ids)
        existing_targets = target_ids.intersection(self._chunk_ids)

        if not existing_targets:
            logger.warning("None of the specified chunk IDs exist in the vector store for deletion.")
            return 0

        # Determine remaining positions and reconstruct remaining vectors
        remaining_positions = [
            i for i, cid in enumerate(self._position_to_chunk_id) if cid not in existing_targets
        ]

        new_index = faiss.IndexFlatIP(self.dimension)
        new_position_to_chunk_id: list[str] = []

        if remaining_positions:
            remaining_vectors = np.array(
                [self.index.reconstruct(i) for i in remaining_positions],
                dtype=np.float32,
            )
            new_index.add(remaining_vectors)
            new_position_to_chunk_id = [self._position_to_chunk_id[i] for i in remaining_positions]

        # Update docstore and set
        for cid in existing_targets:
            self._docstore.pop(cid, None)
            self._chunk_ids.discard(cid)

        self.index = new_index
        self._position_to_chunk_id = new_position_to_chunk_id

        logger.info(f"Deleted {len(existing_targets)} vectors. Remaining index size: {self.size}.")
        return len(existing_targets)

    def get_metadata(self, chunk_id: str) -> Optional[dict[str, Any]]:
        """Retrieve metadata for a specific chunk ID."""
        return self._docstore.get(chunk_id)

    def save(
        self,
        directory: Union[str, Path],
        index_filename: str = "faiss_index.bin",
        metadata_filename: str = "docstore.json",
    ) -> None:
        """Save FAISS index binary and metadata JSON to disk under directory.

        Args:
            directory: Directory path (e.g., 'data/indices/').
            index_filename: Name of the binary FAISS index file.
            metadata_filename: Name of the JSON metadata file.

        Raises:
            IOError: If directory cannot be created or files cannot be written.
        """
        dir_path = Path(directory).resolve()
        dir_path.mkdir(parents=True, exist_ok=True)

        index_file = dir_path / index_filename
        meta_file = dir_path / metadata_filename

        logger.info(f"Saving FAISS vector store to '{dir_path}'...")

        # 1. Write FAISS index
        faiss.write_index(self.index, str(index_file))

        # 2. Write metadata JSON structure
        payload = {
            "version": "1.0",
            "dimension": self.dimension,
            "size": self.size,
            "position_to_chunk_id": self._position_to_chunk_id,
            "docstore": self._docstore,
        }

        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        logger.info(f"Successfully serialized FAISS index ({self.size} vectors) to '{dir_path}'.")

    @classmethod
    def load(
        cls,
        directory: Union[str, Path],
        index_filename: str = "faiss_index.bin",
        metadata_filename: str = "docstore.json",
    ) -> FAISSVectorStore:
        """Load and reconstruct a FAISSVectorStore from serialized disk files.

        Args:
            directory: Directory containing index and metadata files.
            index_filename: Name of the binary FAISS index file.
            metadata_filename: Name of the metadata JSON file.

        Returns:
            Reconstituted FAISSVectorStore instance.

        Raises:
            FileNotFoundError: If index or metadata files do not exist.
            ValueError: If index and metadata are corrupted or inconsistent.
        """
        dir_path = Path(directory).resolve()
        index_file = dir_path / index_filename
        meta_file = dir_path / metadata_filename

        if not index_file.exists():
            raise FileNotFoundError(f"FAISS index file not found at: {index_file}")

        if not meta_file.exists():
            raise FileNotFoundError(f"Metadata file not found at: {meta_file}")

        logger.info(f"Loading FAISS vector store from '{dir_path}'...")

        # Load metadata JSON
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            raise ValueError(f"Corrupted metadata file '{meta_file}': {exc}") from exc

        dimension = payload.get("dimension")
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError(f"Invalid dimension in metadata file: {dimension}")

        # Load FAISS index
        try:
            index = faiss.read_index(str(index_file))
        except Exception as exc:
            raise ValueError(f"Failed to read FAISS index binary '{index_file}': {exc}") from exc

        # Strict consistency validation
        if index.d != dimension:
            raise ValueError(
                f"Dimension mismatch between index ({index.d}) and metadata ({dimension})."
            )

        pos_to_id: list[str] = payload.get("position_to_chunk_id", [])
        docstore: dict[str, dict[str, Any]] = payload.get("docstore", {})

        if index.ntotal != len(pos_to_id):
            raise ValueError(
                f"Consistency error: FAISS index has {index.ntotal} vectors, "
                f"but metadata lists {len(pos_to_id)} positions."
            )

        if index.ntotal != len(docstore):
            raise ValueError(
                f"Consistency error: FAISS index has {index.ntotal} vectors, "
                f"but docstore lists {len(docstore)} chunk entries."
            )

        # Construct and populate instance
        store = cls(dimension=dimension)
        store.index = index
        store._position_to_chunk_id = pos_to_id
        store._docstore = docstore
        store._chunk_ids = set(pos_to_id)

        logger.info(f"Successfully loaded vector store with {store.size} vectors from '{dir_path}'.")
        return store
