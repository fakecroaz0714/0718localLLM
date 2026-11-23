"""Evaluation script comparing standard BM25Okapi vs modified BM25Okapi across corpus sizes."""

from __future__ import annotations

import math
from rank_bm25 import BM25Okapi


def run_experiment(corpus_size: int, corpus: list[list[str]], test_queries: list[str]) -> None:
    print(f"\n{'='*75}")
    print(f"CORPUS SIZE N = {corpus_size}")
    print(f"{'='*75}")

    # 1. Standard BM25Okapi (unmodified rank-bm25)
    bm25_std = BM25Okapi(corpus, k1=1.5, b=0.75, epsilon=0.25)

    # 2. Modified BM25Okapi (_rebuild_index implementation)
    bm25_mod = BM25Okapi(corpus, k1=1.5, b=0.75, epsilon=0.25)
    floor_val = max(0.25, 1e-4)
    for w, val in bm25_mod.idf.items():
        if val <= 0.0:
            bm25_mod.idf[w] = floor_val

    # Print IDF comparison
    header_col1 = "Term"
    header_col2 = "DocFreq"
    header_col3 = "DocFreq%"
    header_col4 = "Std IDF"
    header_col5 = "Mod IDF"
    header_col6 = "Lucene IDF"
    fmt_hdr = (
        f"{header_col1:<20} | {header_col2:<7} | {header_col3:<8} | "
        f"{header_col4:<10} | {header_col5:<10} | {header_col6:<10}"
    )
    print(fmt_hdr)
    print("-" * 75)

    for term in test_queries:
        sub_tokens = term.split()
        for tok in sub_tokens:
            freq = sum(1 for doc in corpus if tok in doc)
            std_idf = bm25_std.idf.get(tok, 0.0)
            mod_idf = bm25_mod.idf.get(tok, 0.0)
            luc_idf = math.log(1.0 + (corpus_size - freq + 0.5) / (freq + 0.5)) if freq > 0 else 0.0
            pct = f"{freq / corpus_size * 100:.1f}%"
            print(f"{tok:<20} | {freq:<7} | {pct:<8} | {std_idf:<10.4f} | {mod_idf:<10.4f} | {luc_idf:<10.4f}")

    # Evaluate queries
    print("\n--- QUERY RANKING & SCORING ---")
    for q in test_queries:
        tokens = q.split()
        scores_std = bm25_std.get_scores(tokens)
        scores_mod = bm25_mod.get_scores(tokens)

        print(f"\nQuery: '{q}' (tokens: {tokens})")
        # Find docs containing at least one term
        matching_docs = [idx for idx in range(corpus_size) if any(t in corpus[idx] for t in tokens)]
        print(f"  Total matching documents: {len(matching_docs)}")

        # Print scores for first 3 matching docs and first 2 non-matching docs
        printed_matching = 0
        for idx in range(corpus_size):
            has_tokens = [t for t in tokens if t in corpus[idx]]
            if has_tokens and printed_matching < 4:
                print(f"  [Match] Doc {idx:3d} (matched: {has_tokens}, len={len(corpus[idx])}): "
                      f"Std Score = {scores_std[idx]:.4f}, Mod Score = {scores_mod[idx]:.4f}")
                printed_matching += 1

        printed_non_match = 0
        for idx in range(corpus_size):
            has_tokens = [t for t in tokens if t in corpus[idx]]
            if not has_tokens and printed_non_match < 2:
                print(f"  [No-Match] Doc {idx:3d} (len={len(corpus[idx])}): "
                      f"Std Score = {scores_std[idx]:.4f}, Mod Score = {scores_mod[idx]:.4f}")
                printed_non_match += 1


def main() -> None:
    # -------------------------------------------------------------
    # 1. Corpus Size N = 1
    # -------------------------------------------------------------
    corpus_1 = [
        ["m4", "apple", "silicon", "retrieval", "augmented", "generation", "faiss"]
    ]
    run_experiment(1, corpus_1, ["m4", "faiss", "missing_word"])

    # -------------------------------------------------------------
    # 2. Corpus Size N = 2
    # -------------------------------------------------------------
    corpus_2 = [
        ["m4", "apple", "silicon", "document", "retrieval"],
        ["faiss", "vector", "search", "document", "retrieval"],
    ]
    # m4 is rare (Doc 0 only, freq=1)
    # faiss is rare (Doc 1 only, freq=1)
    # document, retrieval appear in both docs (freq=2, 100%)
    run_experiment(2, corpus_2, ["m4", "document", "m4 document"])

    # -------------------------------------------------------------
    # 3. Corpus Size N = 5
    # -------------------------------------------------------------
    corpus_5 = [
        ["m4", "hardware", "apple", "silicon", "research", "paper"],
        ["faiss", "indexflatip", "dense", "similarity", "research", "paper"],
        ["bm25", "okapi", "lexical", "search", "research", "paper"],
        ["deberta", "nli", "verification", "claims", "research", "paper"],
        ["qwen", "generation", "ollama", "local", "research", "paper"],
    ]
    # m4: rare (1 doc)
    # hardware: rare (1 doc)
    # research, paper: ubiquitous (5 docs, 100%)
    run_experiment(5, corpus_5, ["m4", "hardware", "research", "m4 research"])

    # -------------------------------------------------------------
    # 4. Corpus Size N = 100
    # -------------------------------------------------------------
    corpus_100 = []
    for i in range(100):
        doc = ["research", "paper", f"section_{i // 10}"]  # research, paper in 100%
        # add a common word to 60 docs
        if i < 60:
            doc.append("framework")
        # add a moderate word to 20 docs
        if i < 20:
            doc.append("benchmark")
        # add rare technical terms to specific docs
        if i == 0:
            doc.extend(["m4", "apple", "silicon", "aeg_rag"])
        if i == 1:
            doc.extend(["faiss", "indexflatip"])
        if i == 2:
            doc.extend(["bm25okapi", "lexical"])
        corpus_100.append(doc)

    run_experiment(100, corpus_100, [
        "aeg_rag",        # rare (1 doc, 1%)
        "benchmark",      # moderate (20 docs, 20%)
        "framework",      # common >50% (60 docs, 60%)
        "research",       # ubiquitous (100 docs, 100%)
        "aeg_rag framework",
        "aeg_rag research",
    ])


if __name__ == "__main__":
    main()
