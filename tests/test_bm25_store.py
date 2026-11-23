"""Unit tests for BM25 sparse lexical retrieval."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.ingestion.chunker import TextChunk
from src.retrieval.bm25_store import (
    BM25SearchResult,
    BM25Store,
    split_camel_case,
    technical_tokenize,
)


class TestBM25StoreInitialization:
    """Tests for BM25Store instance creation and defaults."""

    def test_default_initialization(self) -> None:
        """Verify default hyperparameter values and empty state."""
        store = BM25Store()
        assert store.k1 == 1.5
        assert store.b == 0.75
        assert store.epsilon == 0.25
        assert store.size == 0
        assert store._bm25 is None

    def test_custom_parameters_initialization(self) -> None:
        """Verify user-provided hyperparameters are retained."""
        store = BM25Store(k1=1.2, b=0.8, epsilon=0.1)
        assert store.k1 == 1.2
        assert store.b == 0.8
        assert store.epsilon == 0.1
        assert store.size == 0


class TestTechnicalTokenizer:
    """Tests for technical tokenization preserving acronyms, versions, and code tokens."""

    def test_empty_and_non_string_inputs(self) -> None:
        """Verify empty strings or non-string inputs return empty list."""
        assert technical_tokenize("") == []
        assert technical_tokenize("   \n\t  ") == []
        assert technical_tokenize(None) == []  # type: ignore[arg-type]
        assert technical_tokenize(123) == []  # type: ignore[arg-type]

    def test_acronym_preservation(self) -> None:
        """Verify acronyms are lowercased and retained."""
        tokens = technical_tokenize("FAISS and MPS accelerate RAG and NLI on Apple Silicon.")
        assert "faiss" in tokens
        assert "mps" in tokens
        assert "rag" in tokens
        assert "nli" in tokens

    def test_version_numbers_and_hardware_tokens(self) -> None:
        """Verify Python versions, hardware names, and memory quantities are preserved."""
        tokens = technical_tokenize("Python 3.11.18 on MacBook Air M4 with 16GB RAM and 256GB SSD.")
        assert "3.11.18" in tokens
        assert "3.11" in tokens or "18" in tokens
        assert "m4" in tokens
        assert "16gb" in tokens
        assert "256gb" in tokens

    def test_programming_identifiers_and_extensions(self) -> None:
        """Verify C++, C#, filenames, and CamelCase are handled."""
        tokens = technical_tokenize("Implemented in C++ and C# inside src/ingestion/pdf_loader.py.")
        assert "c++" in tokens
        assert "c#" in tokens
        assert "pdf_loader.py" in tokens
        assert "pdf" in tokens
        assert "loader" in tokens
        assert "py" in tokens

    def test_camel_case_splitting(self) -> None:
        """Verify CamelCase and PascalCase decompose properly."""
        assert split_camel_case("IndexFlatIP") == ["index", "flat", "ip"]
        assert split_camel_case("chunkDocument") == ["chunk", "document"]
        assert split_camel_case("BM25Store") == ["bm", "25", "store"]

        tokens = technical_tokenize("Using IndexFlatIP for vector search.")
        assert "indexflatip" in tokens
        assert "index" in tokens
        assert "flat" in tokens
        assert "ip" in tokens

    def test_hyphenated_compound_phrases(self) -> None:
        """Verify compound model names and hyphenated phrases are preserved and decomposed."""
        tokens = technical_tokenize("Evaluating BAAI/bge-small-en-v1.5 and retrieval-augmented systems.")
        assert "bge-small-en-v1.5" in tokens
        assert "bge" in tokens
        assert "retrieval-augmented" in tokens
        assert "retrieval" in tokens
        assert "augmented" in tokens


class TestAddingDocuments:
    """Tests for adding chunks to BM25Store."""

    def test_add_single_document(self) -> None:
        """Verify adding a single document chunk."""
        store = BM25Store()
        store.add_single("chunk_1", "Dense retrieval uses vector embeddings.", {"source": "p1"})
        assert store.size == 1
        assert store.get_text("chunk_1") == "Dense retrieval uses vector embeddings."
        assert store.get_metadata("chunk_1") == {"source": "p1"}
        assert store._bm25 is not None

    def test_add_single_without_metadata(self) -> None:
        """Verify adding a single document chunk without metadata."""
        store = BM25Store()
        store.add_single("chunk_1", "Sparse retrieval uses lexical indices.")
        assert store.size == 1
        assert store.get_metadata("chunk_1") == {}

    def test_add_batch_documents(self) -> None:
        """Verify adding a batch of documents with metadata."""
        store = BM25Store()
        ids = ["c1", "c2", "c3"]
        texts = [
            "Apple Silicon M4 has 16GB unified memory.",
            "FAISS provides IndexFlatIP for cosine similarity.",
            "BM25Okapi implements lexical scoring.",
        ]
        meta = [{"doc": "spec"}, {"doc": "faiss"}, {"doc": "bm25"}]
        store.add(ids, texts, meta)
        assert store.size == 3
        assert store.get_text("c2") == texts[1]
        assert store.get_metadata("c3") == {"doc": "bm25"}

    def test_add_chunks_dataclass(self) -> None:
        """Verify adding TextChunk instances from the ingestion chunker."""
        store = BM25Store()
        chunks = [
            TextChunk(
                chunk_id="doc1_p1_c0",
                doc_hash="a" * 64,
                filename="paper.pdf",
                page_number=1,
                chunk_index=0,
                text="Claim verification validates factual accuracy using NLI models.",
                token_count=10,
                total_pages=5,
            ),
            TextChunk(
                chunk_id="doc1_p1_c1",
                doc_hash="a" * 64,
                filename="paper.pdf",
                page_number=1,
                chunk_index=1,
                text="Adaptive routing selects dense, sparse, or hybrid retrieval.",
                token_count=10,
                total_pages=5,
            ),
        ]
        store.add_chunks(chunks)
        assert store.size == 2
        meta = store.get_metadata("doc1_p1_c0")
        assert meta is not None
        assert meta["filename"] == "paper.pdf"
        assert meta["page_number"] == 1
        assert meta["doc_hash"] == "a" * 64

    def test_incremental_additions(self) -> None:
        """Verify adding documents incrementally across multiple calls."""
        store = BM25Store()
        store.add(["c1"], ["First document"])
        assert store.size == 1
        store.add(["c2", "c3"], ["Second document", "Third document"])
        assert store.size == 3

    def test_type_error_validations(self) -> None:
        """Verify TypeError on invalid argument types."""
        store = BM25Store()
        with pytest.raises(TypeError, match="chunk_ids must be a list"):
            store.add("not_a_list", ["text"])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="texts must be a list"):
            store.add(["c1"], "not_a_list")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="metadata must be a list"):
            store.add(["c1"], ["text"], metadata="not_a_list")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="chunk_id at index 0 must be a string"):
            store.add([123], ["text"])  # type: ignore[list-item]
        with pytest.raises(TypeError, match="text at index 0 must be a string"):
            store.add(["c1"], [123])  # type: ignore[list-item]
        with pytest.raises(TypeError, match="chunks must be a list"):
            store.add_chunks("not_a_list")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="not a TextChunk instance"):
            store.add_chunks(["not_a_chunk"])  # type: ignore[list-item]

    def test_count_mismatch_raises_value_error(self) -> None:
        """Verify ValueError when chunk_ids, texts, or metadata lengths differ."""
        store = BM25Store()
        with pytest.raises(ValueError, match="Count mismatch"):
            store.add(["c1", "c2"], ["only one text"])
        with pytest.raises(ValueError, match="Count mismatch"):
            store.add(["c1"], ["one text"], metadata=[{}, {}])

    def test_duplicate_chunk_id_rejection(self) -> None:
        """Verify duplicate chunk IDs raise ValueError."""
        store = BM25Store()
        with pytest.raises(ValueError, match="Duplicate chunk ID found within input batch"):
            store.add(["c1", "c1"], ["text a", "text b"])

        store.add(["c1"], ["initial text"])
        with pytest.raises(ValueError, match="already exists in the BM25 store"):
            store.add(["c1"], ["duplicate text"])


class TestBM25Search:
    """Tests for BM25 query retrieval, scoring, ranking, and edge cases."""

    @pytest.fixture
    def populated_store(self) -> BM25Store:
        """Fixture returning a BM25Store pre-populated with technical documents."""
        store = BM25Store()
        ids = ["doc_faiss", "doc_mps", "doc_nli", "doc_general"]
        texts = [
            "FAISS provides IndexFlatIP for efficient similarity search over dense vectors.",
            "Apple Silicon Metal Performance Shaders MPS can accelerate ML inference on M4.",
            "Natural Language Inference NLI classifies claim premise relations as entailment.",
            "Retrieval-augmented generation combines document retrieval with language models.",
        ]
        meta = [
            {"domain": "retrieval", "lib": "faiss"},
            {"domain": "hardware", "chip": "m4"},
            {"domain": "verification", "task": "nli"},
            {"domain": "rag", "technique": "hybrid"},
        ]
        store.add(ids, texts, meta)
        return store

    def test_exact_keyword_retrieval(self, populated_store: BM25Store) -> None:
        """Verify exact keyword search retrieves the correct top chunk."""
        results = populated_store.search("similarity search", top_k=2)
        assert len(results) > 0
        assert results[0].chunk_id == "doc_faiss"
        assert results[0].score > 0.0

    def test_acronym_search(self, populated_store: BM25Store) -> None:
        """Verify searching by acronym retrieves relevant document."""
        results = populated_store.search("MPS", top_k=1)
        assert len(results) == 1
        assert results[0].chunk_id == "doc_mps"

        nli_results = populated_store.search("NLI", top_k=1)
        assert len(nli_results) == 1
        assert nli_results[0].chunk_id == "doc_nli"

    def test_code_and_hardware_token_search(self, populated_store: BM25Store) -> None:
        """Verify searching by CamelCase or hardware identifiers."""
        results = populated_store.search("IndexFlatIP", top_k=1)
        assert len(results) == 1
        assert results[0].chunk_id == "doc_faiss"

        m4_results = populated_store.search("M4", top_k=1)
        assert len(m4_results) == 1
        assert m4_results[0].chunk_id == "doc_mps"

    def test_result_ordering_descending(self, populated_store: BM25Store) -> None:
        """Verify search results are sorted in descending score order."""
        results = populated_store.search("retrieval document", top_k=4)
        for i in range(len(results) - 1):
            assert results[i].score >= results[i + 1].score

    def test_top_k_limiting(self, populated_store: BM25Store) -> None:
        """Verify top_k parameter strictly limits result count."""
        results = populated_store.search("generation retrieval models", top_k=2)
        assert len(results) <= 2

    def test_filter_zero_scores(self, populated_store: BM25Store) -> None:
        """Verify filter_zero_scores removes non-matching documents."""
        # Unrelated term
        results = populated_store.search("quantum superconductor", filter_zero_scores=True)
        assert len(results) == 0

        # With filter_zero_scores=False, non-matching documents may have score 0.0
        results_all = populated_store.search("quantum superconductor", filter_zero_scores=False)
        assert len(results_all) > 0
        assert all(r.score == 0.0 for r in results_all)

    def test_empty_query_returns_empty_list(self, populated_store: BM25Store) -> None:
        """Verify empty or whitespace-only query returns empty list."""
        assert populated_store.search("") == []
        assert populated_store.search("    ") == []
        assert populated_store.search("---") == []

    def test_search_empty_store_returns_empty_list(self) -> None:
        """Verify searching an empty BM25Store returns empty list without error."""
        empty_store = BM25Store()
        assert empty_store.search("anything") == []

    def test_invalid_search_arguments_raise_errors(self, populated_store: BM25Store) -> None:
        """Verify invalid query types or top_k values raise appropriate exceptions."""
        with pytest.raises(TypeError, match="Expected query to be a string"):
            populated_store.search(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            populated_store.search("query", top_k=0)
        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            populated_store.search("query", top_k=-3)

    def test_result_to_dict(self, populated_store: BM25Store) -> None:
        """Verify BM25SearchResult instance and to_dict conversion."""
        results = populated_store.search("FAISS", top_k=1)
        assert len(results) == 1
        assert isinstance(results[0], BM25SearchResult)
        d = results[0].to_dict()
        assert d["chunk_id"] == "doc_faiss"
        assert d["score"] > 0.0
        assert "metadata" in d
        assert "text" in d


class TestDocumentDeletion:
    """Tests for safe deletion and index rebuilding."""

    def test_delete_single_chunk(self) -> None:
        """Verify deleting a single chunk updates size and search index."""
        store = BM25Store()
        store.add(["c1", "c2"], ["PyTorch MPS acceleration", "TensorFlow GPU acceleration"])
        assert store.size == 2

        deleted = store.delete("c1")
        assert deleted == 1
        assert store.size == 1
        assert store.get_text("c1") is None
        assert store.get_metadata("c1") is None

        # Search should no longer return c1
        results = store.search("PyTorch")
        assert len(results) == 0

        # c2 should still be searchable
        results = store.search("TensorFlow")
        assert len(results) == 1
        assert results[0].chunk_id == "c2"

    def test_delete_multiple_chunks(self) -> None:
        """Verify deleting multiple chunk IDs in one call."""
        store = BM25Store()
        store.add(["c1", "c2", "c3"], ["one apple", "two bananas", "three oranges"])
        deleted = store.delete(["c1", "c3"])
        assert deleted == 2
        assert store.size == 1
        assert store.get_text("c2") == "two bananas"

    def test_delete_non_existent_chunk(self) -> None:
        """Verify deleting a non-existent ID returns 0 and leaves store intact."""
        store = BM25Store()
        store.add(["c1"], ["test text"])
        deleted = store.delete("non_existent")
        assert deleted == 0
        assert store.size == 1

    def test_delete_all_chunks(self) -> None:
        """Verify deleting all chunks resets index cleanly."""
        store = BM25Store()
        store.add(["c1"], ["lonely chunk"])
        store.delete("c1")
        assert store.size == 0
        assert store._bm25 is None
        assert store.search("lonely") == []


class TestPersistence:
    """Tests for JSON serialization, deserialization, and corrupted state handling."""

    def test_save_and_load_roundtrip(self, tmp_path: Path) -> None:
        """Verify saving and reloading preserves all data and search behavior."""
        original = BM25Store(k1=1.6, b=0.7, epsilon=0.3)
        original.add(
            ["chunk_a", "chunk_b"],
            [
                "MacBook Air M4 delivers fast local RAG inference.",
                "BM25 Okapi provides term frequency saturation.",
            ],
            [{"source": "benchmarks"}, {"source": "ir_book"}],
        )

        original.save(tmp_path, "test_bm25.json")
        saved_file = tmp_path / "test_bm25.json"
        assert saved_file.exists()

        loaded = BM25Store.load(tmp_path, "test_bm25.json")
        assert loaded.size == 2
        assert loaded.k1 == 1.6
        assert loaded.b == 0.7
        assert loaded.epsilon == 0.3
        assert loaded.get_text("chunk_a") == "MacBook Air M4 delivers fast local RAG inference."
        assert loaded.get_metadata("chunk_b") == {"source": "ir_book"}

        # Verify search works identically on loaded store
        orig_res = original.search("MacBook M4", top_k=1)
        loaded_res = loaded.search("MacBook M4", top_k=1)
        assert len(orig_res) == 1
        assert len(loaded_res) == 1
        assert orig_res[0].chunk_id == loaded_res[0].chunk_id
        assert pytest.approx(orig_res[0].score, rel=1e-5) == loaded_res[0].score

    def test_load_non_existent_file_raises_error(self, tmp_path: Path) -> None:
        """Verify FileNotFoundError when target file does not exist."""
        with pytest.raises(FileNotFoundError, match="BM25 store file not found"):
            BM25Store.load(tmp_path, "missing.json")

    def test_load_corrupted_json_raises_error(self, tmp_path: Path) -> None:
        """Verify ValueError on syntactically invalid JSON."""
        corrupt_file = tmp_path / "corrupt.json"
        corrupt_file.write_text("{invalid json here", encoding="utf-8")

        with pytest.raises(ValueError, match="Corrupted or invalid JSON"):
            BM25Store.load(tmp_path, "corrupt.json")

    def test_load_inconsistent_payload_raises_error(self, tmp_path: Path) -> None:
        """Verify ValueError when internal array sizes mismatch."""
        inconsistent_payload = {
            "version": "1.0",
            "size": 2,
            "chunk_ids": ["c1", "c2"],
            "corpus": [["token"]],  # Length 1 instead of 2
            "texts": {"c1": "t1", "c2": "t2"},
            "docstore": {"c1": {}, "c2": {}},
        }
        file_path = tmp_path / "inconsistent.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(inconsistent_payload, f)

        with pytest.raises(ValueError, match="Consistency error in BM25 store file"):
            BM25Store.load(tmp_path, "inconsistent.json")

    def test_get_metadata_and_text_missing_id(self) -> None:
        """Verify get_metadata and get_text return None for unknown chunk ID."""
        store = BM25Store()
        assert store.get_metadata("missing") is None
        assert store.get_text("missing") is None
