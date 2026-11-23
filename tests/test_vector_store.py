"""Unit tests for the FAISS dense vector store."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.retrieval.vector_store import FAISSVectorStore, VectorSearchResult


def _create_unit_vector(dimension: int, seed: int) -> np.ndarray:
    """Helper generating a deterministic L2-normalized float32 vector."""
    rng = np.random.RandomState(seed)
    raw = rng.randn(dimension).astype(np.float32)
    norm = np.linalg.norm(raw)
    return raw / (norm + 1e-12)


class TestVectorStoreInitialization:
    """Tests for vector store creation and dimension validation."""

    def test_default_initialization(self) -> None:
        """Verify default dimension is 384 and index starts empty."""
        store = FAISSVectorStore()
        assert store.dimension == 384
        assert store.size == 0
        assert store.index.d == 384
        assert store.index.ntotal == 0

    def test_custom_dimension_initialization(self) -> None:
        """Verify custom dimension is respected."""
        store = FAISSVectorStore(dimension=128)
        assert store.dimension == 128
        assert store.size == 0
        assert store.index.d == 128

    def test_invalid_dimension_raises_value_error(self) -> None:
        """Verify non-positive dimensions raise ValueError."""
        with pytest.raises(ValueError, match="Embedding dimension must be a positive integer"):
            FAISSVectorStore(dimension=0)
        with pytest.raises(ValueError, match="Embedding dimension must be a positive integer"):
            FAISSVectorStore(dimension=-50)


class TestAddingVectors:
    """Tests for adding single and batched vectors to the index."""

    def test_add_single_vector(self) -> None:
        """Verify adding a single 1D vector."""
        store = FAISSVectorStore(dimension=64)
        vec = _create_unit_vector(64, seed=42)
        store.add_single(vec, chunk_id="chunk_1", metadata={"page": 1, "text": "Page one text."})

        assert store.size == 1
        meta = store.get_metadata("chunk_1")
        assert meta is not None
        assert meta["page"] == 1
        assert meta["text"] == "Page one text."

    def test_add_multiple_vectors_batch(self) -> None:
        """Verify adding a batch of vectors with IDs and metadata."""
        store = FAISSVectorStore(dimension=64)
        vecs = np.array([_create_unit_vector(64, seed=i) for i in range(5)], dtype=np.float32)
        chunk_ids = [f"doc_{i}" for i in range(5)]
        metadata = [{"index": i} for i in range(5)]

        store.add(vecs, chunk_ids=chunk_ids, metadata=metadata)
        assert store.size == 5

        for i in range(5):
            meta = store.get_metadata(f"doc_{i}")
            assert meta is not None
            assert meta["index"] == i

    def test_duplicate_chunk_id_within_batch_rejected(self) -> None:
        """Verify duplicate IDs in the same batch raise ValueError."""
        store = FAISSVectorStore(dimension=32)
        vecs = np.random.randn(2, 32).astype(np.float32)
        with pytest.raises(ValueError, match="Duplicate chunk ID found within input batch"):
            store.add(vecs, chunk_ids=["dup_id", "dup_id"])

    def test_duplicate_chunk_id_against_existing_store_rejected(self) -> None:
        """Verify adding an already existing chunk ID raises ValueError."""
        store = FAISSVectorStore(dimension=32)
        vec1 = np.random.randn(1, 32).astype(np.float32)
        vec2 = np.random.randn(1, 32).astype(np.float32)

        store.add(vec1, chunk_ids=["unique_1"])
        with pytest.raises(ValueError, match="Chunk ID 'unique_1' already exists"):
            store.add(vec2, chunk_ids=["unique_1"])

    def test_add_validation_type_and_length_checks(self) -> None:
        """Verify validation of chunk_ids and metadata lists."""
        store = FAISSVectorStore(dimension=16)
        vecs = np.ones((2, 16), dtype=np.float32)

        with pytest.raises(TypeError, match="chunk_ids must be a list"):
            store.add(vecs, chunk_ids="not_a_list")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="Count mismatch: received 2 embeddings but 1 chunk_ids"):
            store.add(vecs, chunk_ids=["only_one"])

        with pytest.raises(TypeError, match="metadata must be a list of dicts"):
            store.add(vecs, chunk_ids=["c1", "c2"], metadata="not_a_list")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="Count mismatch: received 2 embeddings but 1 metadata"):
            store.add(vecs, chunk_ids=["c1", "c2"], metadata=[{}])

        with pytest.raises(TypeError, match="chunk_id must be a string"):
            store.add(vecs, chunk_ids=["valid", 123])  # type: ignore[list-item]


class TestSearchAndSimilarity:
    """Tests for top-k retrieval, inner product scores, and metadata mapping."""

    def test_empty_index_search_returns_empty_list(self) -> None:
        """Verify querying an empty vector store returns an empty list."""
        store = FAISSVectorStore(dimension=32)
        query = _create_unit_vector(32, seed=1)
        results = store.search(query, top_k=5)
        assert results == []

    def test_exact_match_retrieval_and_score(self) -> None:
        """Verify that searching with an identical normalized vector returns score 1.0."""
        store = FAISSVectorStore(dimension=64)
        vec_target = _create_unit_vector(64, seed=100)
        vec_other = _create_unit_vector(64, seed=200)

        store.add_single(vec_target, chunk_id="target", metadata={"label": "target"})
        store.add_single(vec_other, chunk_id="other", metadata={"label": "other"})

        results = store.search(vec_target, top_k=2)
        assert len(results) == 2

        top = results[0]
        assert isinstance(top, VectorSearchResult)
        assert top.chunk_id == "target"
        assert top.metadata["label"] == "target"
        assert top.score == pytest.approx(1.0, rel=1e-5)
        assert top.to_dict()["chunk_id"] == "target"

    def test_top_k_ordering_descending(self) -> None:
        """Verify search results are sorted in descending order of similarity score."""
        store = FAISSVectorStore(dimension=16)
        query = _create_unit_vector(16, seed=1)

        vecs = np.array([_create_unit_vector(16, seed=i + 10) for i in range(10)], dtype=np.float32)
        chunk_ids = [f"c_{i}" for i in range(10)]
        store.add(vecs, chunk_ids=chunk_ids)

        results = store.search(query, top_k=5)
        assert len(results) == 5

        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_search_top_k_larger_than_index_size(self) -> None:
        """Verify top_k > size returns all available items without error."""
        store = FAISSVectorStore(dimension=16)
        vecs = np.array([_create_unit_vector(16, seed=i) for i in range(3)], dtype=np.float32)
        store.add(vecs, chunk_ids=["c1", "c2", "c3"])

        results = store.search(vecs[0], top_k=10)
        assert len(results) == 3


class TestInputValidationAndErrorHandling:
    """Tests rejecting invalid dimensions, NaN, Inf, and incorrect types."""

    def test_non_numpy_input_rejected(self) -> None:
        """Verify passing non-NumPy object raises TypeError."""
        store = FAISSVectorStore(dimension=16)
        with pytest.raises(TypeError, match="Expected embeddings to be a numpy.ndarray"):
            store.add([[1.0] * 16], chunk_ids=["c1"])  # type: ignore[arg-type]

    def test_3d_numpy_input_rejected(self) -> None:
        """Verify passing 3D array raises ValueError."""
        store = FAISSVectorStore(dimension=16)
        arr_3d = np.ones((2, 2, 16), dtype=np.float32)
        with pytest.raises(ValueError, match="Embeddings array must be 1D or 2D"):
            store.add(arr_3d, chunk_ids=["c1", "c2"])

    def test_nan_values_rejected(self) -> None:
        """Verify vector containing NaN raises ValueError."""
        store = FAISSVectorStore(dimension=16)
        bad_vec = np.ones((1, 16), dtype=np.float32)
        bad_vec[0, 5] = np.nan
        with pytest.raises(ValueError, match="Embeddings contain NaN or infinite values"):
            store.add(bad_vec, chunk_ids=["bad"])

    def test_inf_values_rejected(self) -> None:
        """Verify vector containing infinity raises ValueError."""
        store = FAISSVectorStore(dimension=16)
        bad_vec = np.ones((1, 16), dtype=np.float32)
        bad_vec[0, 3] = np.inf
        with pytest.raises(ValueError, match="Embeddings contain NaN or infinite values"):
            store.add(bad_vec, chunk_ids=["bad"])

    def test_invalid_dimension_on_add_rejected(self) -> None:
        """Verify mismatch between index dimension and vector dimension raises ValueError."""
        store = FAISSVectorStore(dimension=384)
        wrong_dim = np.zeros((1, 128), dtype=np.float32)
        with pytest.raises(ValueError, match="Embedding dimension mismatch: expected 384, got 128"):
            store.add(wrong_dim, chunk_ids=["wrong"])

    def test_invalid_dimension_on_search_rejected(self) -> None:
        """Verify query vector with wrong dimension raises ValueError."""
        store = FAISSVectorStore(dimension=384)
        store.add_single(_create_unit_vector(384, seed=1), chunk_id="c1")
        wrong_query = np.zeros(64, dtype=np.float32)
        with pytest.raises(ValueError, match="Embedding dimension mismatch: expected 384, got 64"):
            store.search(wrong_query, top_k=1)

    def test_invalid_top_k_raises_value_error(self) -> None:
        """Verify top_k <= 0 raises ValueError."""
        store = FAISSVectorStore(dimension=16)
        vec = _create_unit_vector(16, seed=1)
        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            store.search(vec, top_k=0)
        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            store.search(vec, top_k=-3)


class TestDeletionAndRebuilding:
    """Tests for vector deletion and safe index rebuilding."""

    def test_delete_single_chunk(self) -> None:
        """Verify deleting a chunk removes it from the index and docstore."""
        store = FAISSVectorStore(dimension=32)
        v1 = _create_unit_vector(32, seed=1)
        v2 = _create_unit_vector(32, seed=2)
        v3 = _create_unit_vector(32, seed=3)

        store.add(np.array([v1, v2, v3]), chunk_ids=["c1", "c2", "c3"])
        assert store.size == 3

        deleted = store.delete("c2")
        assert deleted == 1
        assert store.size == 2
        assert store.get_metadata("c2") is None

        # Searching for v2 should not return c2
        results = store.search(v2, top_k=2)
        result_ids = [r.chunk_id for r in results]
        assert "c2" not in result_ids
        assert set(result_ids) == {"c1", "c3"}

    def test_delete_non_existent_chunk_returns_zero(self) -> None:
        """Verify deleting an ID not in store returns 0 without crashing."""
        store = FAISSVectorStore(dimension=16)
        store.add_single(_create_unit_vector(16, seed=1), chunk_id="exist")
        deleted = store.delete("non_existent")
        assert deleted == 0
        assert store.size == 1

    def test_delete_all_chunks(self) -> None:
        """Verify deleting all chunks results in an empty valid index."""
        store = FAISSVectorStore(dimension=16)
        vecs = np.array([_create_unit_vector(16, seed=i) for i in range(3)], dtype=np.float32)
        store.add(vecs, chunk_ids=["c1", "c2", "c3"])

        deleted = store.delete(["c1", "c2", "c3"])
        assert deleted == 3
        assert store.size == 0
        assert store.search(_create_unit_vector(16, seed=1)) == []


class TestPersistenceSaveAndLoad:
    """Tests for saving to disk and reconstructing the FAISSVectorStore."""

    def test_save_and_load_roundtrip(self, tmp_path: Path) -> None:
        """Verify full round-trip index serialization and metadata recovery."""
        dim = 64
        store = FAISSVectorStore(dimension=dim)
        vecs = np.array([_create_unit_vector(dim, seed=i) for i in range(4)], dtype=np.float32)
        chunk_ids = [f"chunk_{i}" for i in range(4)]
        metadata = [{"doc_id": "test_pdf", "page": i + 1} for i in range(4)]

        store.add(vecs, chunk_ids=chunk_ids, metadata=metadata)
        store.save(tmp_path)

        assert (tmp_path / "faiss_index.bin").exists()
        assert (tmp_path / "docstore.json").exists()

        loaded = FAISSVectorStore.load(tmp_path)
        assert loaded.dimension == dim
        assert loaded.size == 4

        for cid in chunk_ids:
            meta = loaded.get_metadata(cid)
            assert meta is not None
            assert meta["doc_id"] == "test_pdf"

        query = vecs[2]
        res_original = store.search(query, top_k=2)
        res_loaded = loaded.search(query, top_k=2)

        assert len(res_loaded) == 2
        assert res_loaded[0].chunk_id == res_original[0].chunk_id
        assert res_loaded[0].score == pytest.approx(res_original[0].score, rel=1e-5)

    def test_load_missing_files_raises_file_not_found(self, tmp_path: Path) -> None:
        """Verify loading from an empty or non-existent path raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="FAISS index file not found"):
            FAISSVectorStore.load(tmp_path / "empty_dir")

    def test_load_missing_metadata_file_raises(self, tmp_path: Path) -> None:
        """Verify missing docstore.json raises FileNotFoundError."""
        store = FAISSVectorStore(dimension=16)
        store.add_single(_create_unit_vector(16, seed=1), chunk_id="c1")
        store.save(tmp_path)
        (tmp_path / "docstore.json").unlink()

        with pytest.raises(FileNotFoundError, match="Metadata file not found"):
            FAISSVectorStore.load(tmp_path)

    def test_load_corrupted_metadata_raises_value_error(self, tmp_path: Path) -> None:
        """Verify corrupted JSON metadata raises ValueError."""
        store = FAISSVectorStore(dimension=32)
        store.add_single(_create_unit_vector(32, seed=1), chunk_id="c1")
        store.save(tmp_path)

        meta_file = tmp_path / "docstore.json"
        meta_file.write_text("CORRUPTED_NON_JSON")

        with pytest.raises(ValueError, match="Corrupted metadata file"):
            FAISSVectorStore.load(tmp_path)

    def test_load_corrupted_index_binary_raises_value_error(self, tmp_path: Path) -> None:
        """Verify corrupted binary index raises ValueError."""
        store = FAISSVectorStore(dimension=32)
        store.add_single(_create_unit_vector(32, seed=1), chunk_id="c1")
        store.save(tmp_path)

        index_file = tmp_path / "faiss_index.bin"
        index_file.write_bytes(b"CORRUPTED_INDEX_BINARY")

        with pytest.raises(ValueError, match="Failed to read FAISS index binary"):
            FAISSVectorStore.load(tmp_path)

    def test_load_invalid_dimension_raises_value_error(self, tmp_path: Path) -> None:
        """Verify invalid dimension in metadata raises ValueError."""
        store = FAISSVectorStore(dimension=32)
        store.add_single(_create_unit_vector(32, seed=1), chunk_id="c1")
        store.save(tmp_path)

        meta_file = tmp_path / "docstore.json"
        with open(meta_file, "r") as f:
            data = json.load(f)
        data["dimension"] = -5
        with open(meta_file, "w") as f:
            json.dump(data, f)

        with pytest.raises(ValueError, match="Invalid dimension in metadata file"):
            FAISSVectorStore.load(tmp_path)

    def test_load_dimension_mismatch_raises_value_error(self, tmp_path: Path) -> None:
        """Verify dimension mismatch between metadata and index raises ValueError."""
        store = FAISSVectorStore(dimension=32)
        store.add_single(_create_unit_vector(32, seed=1), chunk_id="c1")
        store.save(tmp_path)

        meta_file = tmp_path / "docstore.json"
        with open(meta_file, "r") as f:
            data = json.load(f)
        data["dimension"] = 64
        with open(meta_file, "w") as f:
            json.dump(data, f)

        with pytest.raises(ValueError, match="Dimension mismatch between index"):
            FAISSVectorStore.load(tmp_path)

    def test_load_size_mismatch_raises_value_error(self, tmp_path: Path) -> None:
        """Verify mismatch between index vector count and metadata lists raises ValueError."""
        store = FAISSVectorStore(dimension=32)
        store.add_single(_create_unit_vector(32, seed=1), chunk_id="c1")
        store.save(tmp_path)

        meta_file = tmp_path / "docstore.json"
        with open(meta_file, "r") as f:
            data = json.load(f)
        data["position_to_chunk_id"] = ["c1", "c2"]
        with open(meta_file, "w") as f:
            json.dump(data, f)

        with pytest.raises(ValueError, match="Consistency error: FAISS index has 1 vectors, but metadata lists 2"):
            FAISSVectorStore.load(tmp_path)

        data["position_to_chunk_id"] = ["c1"]
        data["docstore"] = {"c1": {}, "c2": {}}
        with open(meta_file, "w") as f:
            json.dump(data, f)

        with pytest.raises(ValueError, match="Consistency error: FAISS index has 1 vectors, but docstore lists 2"):
            FAISSVectorStore.load(tmp_path)
