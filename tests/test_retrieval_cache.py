"""Cache correctness with real FAISS/BM25 and deterministic embeddings."""
import io
import json

import numpy as np
import pytest

from src.application.service import AppError, Workspace


@pytest.fixture
def workspace(tmp_path):
    workspace = Workspace(tmp_path)

    class Embedder:
        def embed_text(self, text):
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    workspace.embedder = Embedder()
    for doc in ("a", "b"):
        buffer = io.BytesIO()
        np.save(buffer, np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
        chunks = [{"chunk_id": "1", "text": "Miners change the nonce to satisfy a difficulty target.",
                   "filename": doc + ".pdf", "page_number": 1}]
        with workspace.connect() as conn:
            conn.execute("INSERT INTO documents VALUES (?,?,?,?,?)",
                         (doc, doc + ".pdf", 1, json.dumps(chunks), buffer.getvalue()))
    return workspace


def snapshot(results):
    return [(r.chunk_id, r.text, r.score, dict(r.metadata)) for r in results]


def test_cached_and_uncached_rankings_match_and_build_once(workspace, monkeypatch):
    original = workspace._build_hybrid
    builds = []

    def build(ids):
        builds.append(ids)
        return original(ids)

    monkeypatch.setattr(workspace, "_build_hybrid", build)
    first, _ = workspace._retrieve("nonce", ["a", "b"], "hybrid")
    assert workspace._last_retrieval_stats["index_cache_hit"] is False
    second, _ = workspace._retrieve("nonce", ["a", "b"], "hybrid")
    assert workspace._last_retrieval_stats["index_cache_hit"] is True
    assert snapshot(first) == snapshot(second)
    assert builds == [("a", "b")]
    workspace._retrieve("nonce", ["b", "a"], "hybrid")
    assert builds[-1] == ("b", "a")
    assert len(builds) == 2


def test_external_change_rebuilds_and_does_not_reuse_deleted_document(workspace):
    workspace._retrieve("nonce", ["a"], "hybrid")
    with workspace.connect() as conn:
        conn.execute("DELETE FROM documents WHERE id='a'")
    with pytest.raises(AppError, match="no longer exists"):
        workspace._retrieve("nonce", ["a"], "hybrid")
    assert workspace._index_cache is None


def test_app_delete_invalidates_cached_corpus(workspace):
    workspace._retrieve("nonce", ["a"], "hybrid")
    workspace.delete("a")
    assert workspace._index_cache is None
    with pytest.raises(AppError):
        workspace._retrieve("nonce", ["a"], "hybrid")


def test_large_corpus_not_retained(workspace, monkeypatch):
    hybrid, _ = workspace._build_hybrid(["a"])
    monkeypatch.setattr(workspace, "_build_hybrid", lambda ids: (hybrid, 3001))
    workspace._retrieve("nonce", ["a"], "hybrid")
    assert workspace._index_cache is None


def test_saving_generated_output_does_not_invalidate_corpus(workspace):
    workspace._retrieve("nonce", ["a"], "hybrid")
    workspace.artifacts.save("Revision notes", "A nonce is changed by miners.")
    workspace._retrieve("nonce", ["a"], "hybrid")
    assert workspace._last_retrieval_stats["index_cache_hit"] is True
