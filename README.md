# AEG-RAG: Resource-Aware Adaptive Retrieval-Augmented Generation with Claim-Level Evidence Verification on Apple Silicon

[![Python 3.11](https://img.shields.io/badge/python-3.11.18-blue.svg)](https://www.python.org/downloads/release/python-31118/)
[![Platform](https://img.shields.io/badge/platform-Apple%20Silicon%20M4-black.svg)]()
[![Hardware](https://img.shields.io/badge/memory-16GB%20Unified%20RAM-green.svg)]()
[![Tests](https://img.shields.io/badge/tests-497%20passed-brightgreen.svg)]()
[![LLM](https://img.shields.io/badge/LLM-Qwen3--4B%20(Ollama%20Metal)-orange.svg)]()
[![NLI](https://img.shields.io/badge/NLI-DistilRoBERTa--base%20(MPS)-purple.svg)]()

**AEG-RAG** is a resource-aware, hallucination-resistant document question-answering architecture optimized for Apple Silicon (MacBook Air M4 / 16 GB unified memory). It dynamically balances retrieval complexity against system memory pressure, extracts generated claims into atomic propositions, and verifies them against retrieved multi-chunk evidence using local neural Natural Language Inference (NLI).

---

## 🎯 Key Innovations & Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ 1. Adaptive Retrieval Router                                │
│    - Feature Analysis: Query length, lexical density        │
│    - Telemetry Check: System available RAM & process RSS   │
│    - Routing Policies:                                      │
│      ├── Dense Semantic Search (FAISS + BGE-small-en-v1.5)  │
│      ├── Sparse Lexical Search (Rank-BM25)                  │
│      └── Hybrid Search (Dense + BM25 RRF, k=60)             │
│          └── Conditional Reranking (MiniLM-L6 CrossEncoder) │
└──────────────────────────────┬──────────────────────────────┘
                               │ Top-K Candidates (K=5)
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. Grounded Answer Generation                               │
│    - Local LLM: Qwen/Qwen3-4B via Ollama Apple Metal daemon │
│    - Grounded Prompt Template with Strict Citation Linking  │
│    - Calibrated Abstention Directives for Insufficient Info │
└──────────────────────────────┬──────────────────────────────┘
                               │ Generated Answer + Sources ([S1], [S2]...)
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. Claim-Level Evidence Verification Pipeline               │
│    - Atomic Claim Extractor (sentence & sub-claim parser)   │
│    - Evidence Aligner (Citation-mapped & Multi-Entry Bundler)│
│    - NLI Inference Engine (cross-encoder/nli-distilroberta) │
│      Verdicts: SUPPORTED | CONTRADICTED | NOT_ENOUGH_INFO   │
│    - Verification Coverage & Latency Profiling              │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
            Verified Output + Claim Evidence Audit
```

1. **Resource-Aware Adaptive Routing:** Avoids costly cross-encoder reranking on simple lookup queries while dynamically dispatching multi-hop queries to hybrid retrieval and cross-attention reranking.
2. **Grounded Local Generation:** Employs quantized `Qwen3-4B` through the local Ollama Metal backend to enforce citation grounding (`[S1]`, `[S2]`) without cloud API dependency.
3. **Claim-Level Evidence Alignment & Bundling:** Resolves cited and uncited claims, bundles complementary adjacent chunks to synthesize multi-passage evidence, and prevents truncation errors.
4. **Neural Entailment Verification:** Evaluates premise-hypothesis textual entailment on Apple Silicon Metal Performance Shaders (`mps`), producing fine-grained claim verdicts (`SUPPORTED`, `CONTRADICTED`, `NOT_ENOUGH_INFO`, `UNVERIFIABLE`).
5. **Apple Silicon Hardware Optimization:** Enforces strict memory budgets, unified memory RSS tracking via `psutil`, device-synchronized stage timing (`torch.mps.synchronize()`), and automatic accelerator cache reclamation (`torch.mps.empty_cache()`).

---

## 🔬 Seven Experimental Configurations (Phase 7B.6B)

The evaluation runner compares the system across seven reproducible configurations:

| ID | Configuration Name | Retrieval Policy | Reranker (CrossEncoder) | Verification (NLI) | Evidence Bundling |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **C1** | `dense_baseline` | Dense FAISS (BGE-small) | Disabled | Disabled | N/A |
| **C2** | `hybrid_rag` | Dense + BM25 (RRF fusion) | Disabled | Disabled | N/A |
| **C3** | `full_aeg_rag` | Adaptive Routing | Conditional ($K_{\text{cand}}=10 \rightarrow 5$) | Enabled (`mps`) | Multi-Entry |
| **C4** | `ablation_no_routing` | Fixed Hybrid | Unconditional ($K_{\text{cand}}=10 \rightarrow 5$) | Enabled (`mps`) | Multi-Entry |
| **C5** | `ablation_no_reranking`| Adaptive Routing | Disabled | Enabled (`mps`) | Multi-Entry |
| **C6** | `ablation_no_nli` | Adaptive Routing | Conditional ($K_{\text{cand}}=10 \rightarrow 5$) | Align Only (NLI $0\,\text{ms}$) | Multi-Entry |
| **C7** | `ablation_no_evidence_bundling` | Adaptive Routing | Conditional ($K_{\text{cand}}=10 \rightarrow 5$) | Enabled (`mps`) | Single-Entry |

---

## 📂 Multi-Domain Evaluation Benchmark

The benchmark dataset (`data/evaluation/phase7b6_dataset_v2.json`, SHA-256: `1b725051038723289c4fa96eb6432553133a1c1b9a29623886e8b7ba055250e9`) consists of **49 manually curated, source-grounded questions** and **84 factual atoms** across three academic corpora:

- **Blockchain Systems (`bct2marks.pdf`):** 24 questions, 33 factual atoms.
- **English Fluency & Pedagogy (`keerthiEnglishclass.pdf`):** 10 questions, 25 factual atoms.
- **Large Language Models (`llm book.pdf`):** 15 questions, 26 factual atoms (299 pages, 531 chunks).

### Answerability Taxonomy
- `answerable`: 34 questions
- `partially_answerable`: 5 questions
- `unsupported_by_document`: 5 questions
- `temporal_unanswerable`: 2 questions
- `out_of_scope_unanswerable`: 3 questions
- `conflicting_evidence`: 0 questions

---

## 🏗️ Repository Layout

```
.
├── configs/                     # System configuration YAML files
│   ├── generation_config.yaml   # LLM parameters, temperature, token limits
│   ├── router_config.yaml       # Query feature thresholds & routing policies
│   └── verification_config.yaml # Entailment thresholds & NLI configuration
├── data/
│   ├── raw_documents/           # Ground truth corpus PDFs (bct2marks, keerthi, llm book)
│   ├── indices/                 # Serialized FAISS indices & BM25 docstores
│   └── evaluation/              # Frozen ground truth datasets & document inventories
│       ├── phase7b6_dataset_v2.json  # Frozen 49-question benchmark dataset
│       └── phase7b6b/           # Benchmark execution outputs & synthesis reports
├── src/
│   ├── ingestion/               # Document loading, chunking & normalization
│   │   ├── pdf_loader.py        # PyMuPDF-based document parser with page mapping
│   │   ├── chunker.py           # Overlapping token-bounded chunker with SHA-256 IDs
│   │   └── text_cleaner.py      # Unicode normalization & whitespace filtering
│   ├── retrieval/               # Dual dense-sparse retrieval & cross-attention reranking
│   │   ├── embeddings.py        # BAAI/bge-small-en-v1.5 MPS embedder
│   │   ├── vector_store.py      # FAISS IndexFlatIP dense store
│   │   ├── bm25_store.py        # Rank-BM25 sparse store
│   │   ├── hybrid_retriever.py  # Reciprocal Rank Fusion retriever (RRF k=60)
│   │   ├── reranker.py          # Cross-encoder (ms-marco-MiniLM-L-6-v2) on MPS
│   │   └── router.py            # Latency/resource-aware adaptive query router
│   ├── generation/              # Local LLM generation & citation grounding
│   │   ├── llm_client.py        # Robust Ollama HTTP client with Metal keep-alive
│   │   ├── prompt_builder.py    # Strict citation-linking prompt builder
│   │   └── generator.py         # Grounded generator with latency/token tracking
│   ├── verification/            # Claim extraction & NLI evidence verification
│   │   ├── claim_extractor.py   # Atomic claim tokenizer & citation mapper
│   │   ├── evidence_aligner.py  # Single & multi-entry complementary evidence bundler
│   │   ├── nli_verifier.py      # Cross-encoder NLI engine (DistilRoBERTa on MPS)
│   │   └── pipeline.py          # End-to-end verification coordinator
│   └── evaluation/              # Reproducible benchmark runner & metric calculators
│       ├── configurations.py    # 7-configuration registry & ablation definitions
│       ├── metrics.py           # Micro, question-macro, and domain-macro aggregators
│       ├── runner.py            # Synchronized benchmark runner & artifact streamer
│       └── master_report.py     # 12-section cross-configuration synthesis reporter
├── tests/                       # Comprehensive unit and regression test suite (497 tests)
├── scripts/                     # Operational CLI entry points & validation tools
│   ├── run_phase7b6b_benchmark.py # Main benchmark execution CLI
│   └── patch_openmp.py          # Clean OpenMP duplicate library handling
├── requirements.txt             # Pinned project dependencies
└── README.md                    # Project documentation
```

---

## ⚡ Quickstart & Usage

### 1. Environment Setup

Prerequisites: macOS with Apple Silicon (M1/M2/M3/M4), Python 3.11, and [Ollama](https://ollama.ai/).

```bash
# Clone the repository
git clone https://github.com/fakecroaz0714/0718localLLM.git
cd 0718localLLM

# Create and activate Python 3.11 virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Launch Local LLM (Ollama)

Ensure Ollama is running and pull the `qwen3:4b` model:

```bash
ollama serve
# In another terminal:
ollama pull qwen3:4b
```

### 3. Run the Automated Test Suite

Run all 497 automated unit and regression tests:

```bash
pytest tests/
```

### 4. Execute Benchmark Runner

#### Synthetic Dry-Run (Smoke Test)
Execute an instant mock smoke test across all seven configurations without downloading weights:

```bash
python scripts/run_phase7b6b_benchmark.py --config all --dry-run --limit 2
```

#### Controlled Live Benchmark Execution
Execute the production benchmark across all 49 questions and 7 configurations:

```bash
python scripts/run_phase7b6b_benchmark.py --config all --run-id phase7b6b_real_20261121_001
```

Each completed configuration preserves:
- `report.md`: Markdown summary with metric tables.
- `metadata.json`: Hardware, platform, and model residency metadata.
- `results.jsonl`: Streaming raw per-question JSON records.
- `summary_metrics.json`: Aggregated micro, question-macro, and domain-macro statistics.
- `top_level_experiment_summary.json` & `report.md`: Consolidated cross-configuration report.

---

## 📊 Evaluation Metrics Semantics

- **Micro-Averages (Pooled):** Pools raw numerators and denominators across all evaluable observations prior to division (e.g., citation precision, recall, claim rates).
- **Question-Macro Averages:** Arithmetic mean across evaluable questions ($\frac{1}{N}\sum m_i$).
- **Domain-Macro Averages (Unweighted):** Computes pooled ratios within each domain, then computes the unweighted arithmetic mean across evaluable domains.
- **MRR@5:** Evaluated as a question-macro query-level mean ($\frac{1}{N}\sum \frac{1}{\text{rank}_i}$), not a pooled micro ratio.
- **Zero-Denominator Handling:** Returns `None` (excluded from macro means) rather than distorting arithmetic with `0.0`.

---

## 🛡️ License & Academic Integrity

Developed as part of a final-year research project on resource-efficient RAG architectures on Apple Silicon. Code released under the MIT License.
