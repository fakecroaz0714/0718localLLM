# AEG-RAG: Resource-Aware Adaptive Retrieval-Augmented Generation with Claim-Level Evidence Verification on Apple Silicon

[![Python 3.11](https://img.shields.io/badge/python-3.11.18-blue.svg)](https://www.python.org/downloads/release/python-31118/)
[![Platform](https://img.shields.io/badge/platform-Apple%20Silicon%20M4-black.svg)]()
[![Hardware](https://img.shields.io/badge/memory-16GB%20Unified-green.svg)]()
[![Architecture](https://img.shields.io/badge/architecture-Adaptive%20RAG%20%2B%20NLI-purple.svg)]()

Final-year individual research project focused on building a resource-efficient, hallucination-resistant document question-answering architecture optimized for Apple Silicon (M4 / 16 GB unified memory).

---

## 🎯 Research Objectives

Standard Retrieval-Augmented Generation (RAG) suffers from two major limitations:
1. **Static, Uncalibrated Retrieval:** Inefficient one-size-fits-all retrieval that wastes compute on simple queries and fails on complex multi-hop queries.
2. **Hallucination & Parametric Drift:** Generation of plausible-sounding factual assertions that lack grounded evidence in retrieved documents.

**AEG-RAG** addresses these challenges through:
- **Heuristic & Resource-Aware Adaptive Routing:** Dynamically selecting between BM25 sparse search, BGE-small dense search, and Hybrid RRF + MiniLM reranking based on query complexity and system memory pressure.
- **Atomic Claim Extraction:** Deconstructing generated responses into discrete factual claims.
- **Multi-Chunk NLI Evidence Verification:** Verifying each claim against retrieved evidence chunks using a lightweight Natural Language Inference model (`cross-encoder/nli-deberta-v3-small` / DistilRoBERTa).
- **Calibrated Self-Correction & Abstention:** Correcting unsupported claims when possible or explicitly abstaining when retrieved evidence is insufficient.
- **Empirical Hardware Benchmarking:** Tracking real-time Unified Memory usage (via `psutil` / Metal APIs), latency breakdown, and faithfulness on Apple Silicon.

---

## 🖥️ System & Hardware Context

- **Host Machine:** MacBook Air M4 (macOS)
- **Memory:** 16 GB Unified Memory (UMA)
- **Disk:** 256 GB SSD (strict storage budget < 6 GB total AI models)
- **Runtime:** Python 3.11.18 (`.venv`)
- **Acceleration:** PyTorch Metal Performance Shaders (`mps`) & Ollama Apple Metal backend

---

## 🏗️ Project Architecture & Layout

```
final-year-AEG-RAG-project/
├── .venv/                   # Python 3.11 virtual environment
├── configs/                 # YAML configuration files (models, thresholds, routing rules)
├── data/
│   ├── raw_documents/       # Source PDF files
│   ├── processed/           # Extracted chunks and clean text
│   ├── indices/             # Serialized FAISS and BM25 indices
│   └── evaluation/          # Benchmark queries and evaluation ground truth
├── experiments/             # Experimental logs, ablation results, and notebooks
├── src/
│   ├── core/                # Config validator, hardware telemetry, and common types
│   ├── ingestion/           # PDF extraction, text normalization, and chunking
│   ├── retrieval/           # BGE-small FAISS, BM25, hybrid fusion, reranker, and router
│   ├── generation/          # Ollama Qwen3-4B client and grounded prompt templates
│   ├── verification/        # Claim extraction, NLI verifier, and multi-chunk alignment
│   ├── pipeline/            # Baseline RAG, Hybrid RAG, and AEG-RAG orchestrators
│   ├── storage/             # SQLite database and query/audit logging repository
│   └── evaluation/          # Faithfulness, latency, memory profiling, and ablation suite
├── ui/
│   ├── app.py               # Streamlit application entry point
│   ├── components/          # Reusable UI widgets and interactive citation badges
│   └── pages/               # Multi-page dashboard (Documents, Evals, Telemetry)
├── tests/                   # Automated unit and integration test suite
├── scripts/                 # CLI utilities for indexing and batch evaluation
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation
```

---

## 📅 8-Week Development Roadmap

- [x] **Week 1 (Phase 1): Project Foundation & Modular Architecture**
  - [x] Architecture specification and design review.
  - [x] Modular directory skeleton and configuration setup.
  - [ ] Implement `pdf_loader.py` and `chunker.py` with metadata preservation.
- [ ] **Week 2: Dual Indexing (FAISS + BM25)**
- [ ] **Week 3: Adaptive Query Router & MiniLM Reranker**
- [ ] **Week 4: Ollama Local LLM Integration (Qwen3 4B Quantized)**
- [ ] **Week 5: Multi-Chunk Claim Extraction & NLI Verification Engine**
- [ ] **Week 6: Self-Correction & Calibrated Abstention Mechanism**
- [ ] **Week 7: Streamlit UI & SQLite Telemetry Dashboard**
- [ ] **Week 8: Empirical Evaluation, Ablation Studies & Thesis Benchmark Generation**

---

## 🚀 Getting Started

1. **Activate Virtual Environment:**
   ```bash
   source .venv/bin/activate
   ```
2. **Review Initial Dependencies (Do not install until Phase 1 next steps are approved):**
   ```bash
   cat requirements.txt
   ```
