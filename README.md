# AEG-RAG: Resource-Aware Adaptive Retrieval-Augmented Generation with Claim-Level Evidence Verification on Apple Silicon

## Local application

The repository now includes a loopback-only, single-user document workspace.
It serves the frontend and backend together; Node.js and Streamlit are not required.

### Start on macOS

Double-click **Launch.command**, or run from the project root:

```bash
.venv/bin/python -m src.application.server --port 8765
```

Open http://127.0.0.1:8765. Keep the terminal running.
Start Ollama separately with `ollama serve` if using the Python command.
The launcher starts Ollama when the CLI is installed and the daemon is offline.

Upload a text PDF (maximum 20 MB / 3,000 extracted chunks), select its checkbox,
choose a locally installed model, and ask a question. Sources expose page numbers,
extracted passages, and links to the original PDF. Optional NLI checks display
individual claim verdicts; no overall correctness guarantee is implied.
The interface supports removing documents, downloading an answer as plain text,
and choosing hybrid or adaptive retrieval. Conversation messages last for the
current page session; document storage persists in `.aeg_workspace/`.

### Models and resource behavior

`qwen3:4b` on the development Mac resolves to Thinking-2507, not the original
hybrid-thinking Qwen3 release. An API `think: false` request does not establish that
reasoning is disabled. The local app uses an explicit 3,072-token generation budget,
8,192-token context, and 180-second request timeout so this model has room to finish.
These application settings do not alter historical benchmark settings.
The interface shows the actual selected model; generation may take a few minutes.

Application version 0.2.0 adds guarded sentence localization for literal Q&A answers,
finite change/change(s) predicate recognition, and source-bounded citation-group
normalization. Original answer text is retained in API raw_answer; invalid citation
references are flagged, not silently repaired. The localization profile remains
opt-in outside the app, and NLI thresholds are unchanged.

For an explicitly non-thinking candidate, install separately:

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

This downloads approximately 2.5 GB. Refresh the model list after installation.
The app prefers that exact tag if available; it remains a candidate requiring quality
validation, not a proven improvement. An explicit `AEG_MODEL` environment variable
selects the default, and `AEG_OLLAMA_URL` changes the local Ollama endpoint.

The embedding, reranking, and NLI weights must be cached or downloadable on first use.
Scanned PDFs require external OCR. The application queues at most four tasks and
runs ML work sequentially to limit memory contention. Adaptive mode retains the
existing no-cold-start reranker policy; it may skip reranking.

### Verification and known limits

HTTP-handler, queue, persistence, invalid-upload, and pipeline-contract tests live
in `tests/test_application.py`. They exercise HTTP parsing in memory without
opening a listener. They do not replace a real browser-to-server check.
A real PDF was parsed, embedded, and persisted during development.
The Mac-launched application has now passed live browser checks for PDF upload,
duplicate detection, grounded answers, abstention, source-PDF links, and answer
download, with no browser console errors observed. Shell access to live loopback
services remains restricted. See VALIDATION.md for measured timings and observed
NLI, extraction, and citation-format limitations.

This is a local research application, not a multi-user Internet deployment.
It binds to 127.0.0.1, checks Host/Origin, limits request sizes, escapes displayed
content with DOM text nodes, and stores documents under content-hash identifiers.
Claim verdicts, citations, and lexical metrics remain fallible model/proxy outputs.



[![Python 3.11](https://img.shields.io/badge/python-3.11.18-blue.svg)](https://www.python.org/downloads/release/python-31118/)
[![Platform](https://img.shields.io/badge/platform-Apple%20Silicon%20M4-black.svg)]()
[![Hardware](https://img.shields.io/badge/memory-16GB%20Unified%20RAM-green.svg)]()
[![Tests](https://img.shields.io/badge/tests-574%20passed-brightgreen.svg)]()
[![LLM](https://img.shields.io/badge/LLM-Qwen3--4B%20(Ollama%20Metal)-orange.svg)]()
[![NLI](https://img.shields.io/badge/NLI-DistilRoBERTa--base%20(MPS)-purple.svg)]()

**AEG-RAG** is a resource-aware, evidence-verifying document question-answering architecture optimized for Apple Silicon (MacBook Air M4 / 16 GB unified memory). It dynamically balances retrieval complexity against system memory pressure, extracts generated claims into atomic propositions, and verifies them against retrieved multi-chunk evidence using local neural Natural Language Inference (NLI).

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
3. **Claim-Level Evidence Alignment & Bundling:** Resolves cited and uncited claims, bundles complementary adjacent chunks to synthesize multi-passage evidence, and applies explicit evidence token limits. Generation truncation is reported separately.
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
├── tests/                       # Comprehensive unit and regression test suite (574 tests)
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

Run all 574 automated unit and regression tests:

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

### Two-model workflows

After restarting the application, choose Single model, Automatic routing, Draft and
review, or Compare answers in Research settings. Select a primary 4B model and a
different installed 8B model as the advanced model. Install the latter on the Mac
with `ollama pull qwen3:8b` (about 5.2 GB), then refresh the model list. Model roles
are user-selected; the app validates installation and distinct names, not parameter counts.

Automatic routing uses an initial transparent heuristic: multiple selected documents,
more than 45 question words, or analysis/comparison keywords select the advanced model.
It has not been calibrated as a difficulty predictor. A missing advanced model causes
an actionable error when needed, rather than an undisclosed fallback.

All workflows retrieve evidence once and run inference sequentially. The previous
workflow model is unloaded before switching. Comparison retains two independent
answers; review displays both the original draft and an evidence-based revision.
The draft is untrusted input, and claim verification applies independently when enabled.
If the second generation fails, the first answer is retained with a visible error.
Model review does not establish factual correctness or improve accuracy by itself.
8B memory use, latency and answer quality still require a live pilot on the target Mac.

### Automatic routing policy v2

Automatic mode also routes explicit multipart tasks, multiple question marks, numbered
requests and current-information requests to the advanced model. Current-information
routing does not provide web access: unsupported facts must still be declined.
Simple definition-and-purpose questions can stay on the primary model.

If the primary answer has actual NLI counts for insufficient support, contradiction,
or conflicting evidence, automatic mode attempts one advanced review using the same
retrieved evidence. Both answers and independent verification results remain visible.
A failed advanced review retains the original; an unavailable advanced model produces
a warning. Verification errors alone, no-claim refusals and disabled verification do
not trigger review. This policy adds latency when it escalates and is not a correctness guarantee.

Run `.venv/bin/python -m scripts.evaluate_app_routing` to inspect 18 authored policy
cases across blockchain, English and grammar. These are regression examples, not
held-out factual-answer accuracy measurements. Restart the server and reload the UI
to activate these changes.

### Retrieval index reuse

The application retains at most one ordered document selection's FAISS/BM25 retriever,
only when it contains at most 3,000 chunks. Different questions reuse indexes, not
answers or evidence results. Larger selections still work without index retention.
Uploads/deletions clear the cache; SQLite database/WAL file signatures also detect
external writes. Document order is preserved to avoid changes in tied rankings.
The sequential application worker owns this cache.

Answer panels expose index setup and total retrieval times with a cache-hit indicator.
The health endpoint now reports application_build, routing_policy and prompt_profile
so restart verification does not depend only on visible controls. These are runtime
code identifiers, not a claim that all model answers are supported.

### Task workspace

The Task selector supports document Q&A, exam-style answers, revision notes, practice
quizzes, question selection, document comparison and code drafting. Detect study task
uses explicit wording rules; select a task manually when detection is ambiguous.
Document comparison requires at least two PDFs. Other study tasks require selected
PDFs and use the existing retrieval/model routing/verification pipeline. Summaries
cover retrieved excerpts rather than claiming exhaustive coverage of whole PDFs.
Quizzes are generated practice material, and question priority is not an exam prediction.

Task outputs are saved in a separate local artifacts SQLite database, preserving index
cache reuse. Each draft, review or comparison output is saved independently. Saved
outputs support text/PDF downloads, editing, revision browsing (latest 100 revisions
in the UI), and optimistic revision checks. Editing removes the prior verification
verdict from the new revision; it does not make edited text verified. Originals remain
available. PDF export includes source references, claim status, warnings and page
numbers; source passages remain inspectable in the answer interface.

Code drafting uses the selected model without document retrieval or two-model review.
Python fenced code receives syntax parsing only, not execution or correctness proof.
The editor's Run calculation button evaluates a limited language of numeric/text
constants, arithmetic, variable assignments and print. It does not run Python through
eval/exec, start subprocesses, read files, use the network, import modules or run loops.
General Python/shell execution and desktop application control are not connected.
Those categories need a tested isolation mechanism and specific application/action
integrations; this release must not be described as a general computer-control agent.
No model training or fine-tuning was performed.

New endpoints: GET /api/tasks (capabilities), POST /api/tasks (queued generation),
GET/POST /api/artifacts (saved text), GET /api/artifacts/{id}?revision=N,
GET /api/artifacts/{id}/pdf or /text, and POST /api/calculate (bounded calculation).
The existing /api/chat endpoint remains compatible. New controls require restarting
the server before refreshing the browser.

AI-assisted file revision is also available: load a saved output, select Revise selected
saved file, and describe the change in the question box. The model sees only that
saved text and the edit request. A new revision is saved only after complete generation;
old revisions remain available. AI editing has a conservative prompt-size bound; larger
files can be edited manually or split. Edited material is explicitly not reverified.

### Personal app handoffs

App connections recognizes WhatsApp, Safari, Google Chrome, Calculator, Claude,
ChatGPT and Antigravity IDE at known macOS application locations, checking their
bundle identifiers. Installed/launch available is not a logged-in API connection.
The panel cannot read app chats, contacts, browser tabs, IDE files or screen contents.

App handoff tasks accept explicit commands such as Open Safari, Open Calculator,
or Open Chrome https://example.com. They prepare a button; clicking it asks macOS
to open that fixed application. Only Safari/Chrome accept user-entered HTTP/HTTPS
URLs. Arbitrary app paths, shell arguments, custom protocols, file URLs and URLs
with embedded credentials are rejected. No language-model text can execute these actions.

Personal WhatsApp uses the official wa.me draft format. Enter a full international
recipient number and exact message, inspect the preview, then open the prepared link.
Opening the link shares those entered fields with WhatsApp. Verify the recipient
and press Send inside WhatsApp yourself. AEG-RAG cannot look up contact names,
send automatically or confirm message delivery. Changing draft fields clears the
old link. Numbers/messages are not written to a contact store or persisted by this feature.

GET /api/connections reports capabilities; POST /api/connections/launch opens a
supported app; POST /api/connections/whatsapp/draft prepares a link without sending.
These endpoints use the same loopback Host/Origin checks as the rest of the app.
Full internal app control, account/API access and general code execution remain unavailable.
Restart the server and reload before trying the new panel.

### Citation audit and development evaluation

Application answers use `concise_grounded_v3_citation_check`, which explicitly asks
for source identifiers from the supporting block and preserves negation/conditions.
The verifier's original verdicts and thresholds remain unchanged. A separate audit
checks at most three flagged/uncited claims against at most three alternative
retrieved passages per claim. It shows possible citation mismatches, missing citations
or conflicting support without editing the answer or declaring it corrected.
No alternative found means only that the bounded checks found none, not that the
claim is false or absent from the whole document. Infrastructure failures are
reported separately. Source cards use the generator's canonical source map.
Saved artifacts retain the audit; PDF exports warn when citation inspection is
needed. Editing an output clears its old verification and audit results.

`evaluation/app_quality_v1.json` contains 12 source-checked cases and 16 required-fact
rubrics across blockchain, English and grammar. Human review is still pending.
The excerpts deliberately put supporting passages at different source positions.
This is a development set, not held-out evidence of general model accuracy.

Run `Evaluate Grounding.command` in Terminal for 48 trials (two models, two repeats,
12 cases), using identical prompts/evidence and baseline/advanced/advanced/baseline
blocks. Each block explicitly unloads the models then warms the selected one;
warm-ups and load timings are retained. Avoid simultaneous chatbot requests.
The runner evaluates fixed excerpts, not retrieval, and uses CPU NLI for diagnostics.
It saves model metadata, dataset/prompt hashes, answers, errors, citation audits,
and ungraded review fields under `.aeg_workspace/quality_evaluations/`.

Inspect `review.md`, source quotes in `manifest.json`, and detailed `results.jsonl`.
After a person reviews each answer, fill `human_review.json` with a reviewer name
and pass/fail/not_applicable for factual completeness, citation matching, missing
information handling, and unsupported additions. Run:

```bash
.venv/bin/python -m scripts.run_app_quality --summarize /absolute/path/to/run
```

Unreviewed entries remain pending and never count as correct. Complete generation,
valid citation syntax and NLI entailment are not human accuracy grades. Restart the
application to activate the new answer prompt and citation-audit interface.

The completed 48-trial development run and known limitations are documented in
`evaluation/latest_run_summary.md`. All factual/citation grades remain pending
human review; the audit cannot detect claims missed by the extractor.
