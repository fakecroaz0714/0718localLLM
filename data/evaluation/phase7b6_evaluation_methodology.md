# AEG-RAG Phase 7B.6 Comparative Evaluation Methodology Specification

**Project:** Resource-Aware Adaptive Retrieval-Augmented Generation with Claim-Level Evidence Verification on Apple Silicon  
**Document Version:** 2.1  
**Phase:** 7B.6A.3 (Dataset Consistency, Audit & Reporting Refinement)  
**Hardware Target:** Apple Silicon M4 (16 GB Unified Memory, macOS, MPS acceleration with CPU fallback)  

---

## 1. Executive Summary & Objective

The objective of the Phase 7B.6 comparative evaluation is to systematically quantify the trade-offs between retrieval accuracy, generation hallucination resistance, claim-level evidence verification precision, and local hardware resource consumption on Apple Silicon.

Previous diagnostic phases established that:
1. In Phase 7B.5.2, dense retrieval without candidate-text mapping degraded answerability.
2. In Phase 7B.5.3, sentence-level localization eliminated uninformative background noise.
3. In Phase 7B.5.4, question-context preservation resolved premise-subject disconnects.
4. In Phase 7B.5.5, evidence relevance gating and multi-entry complementary bundling resolved false contradictions and spurious conflicts on `bct2marks.pdf`.

Under Phase 7B.6A.2 and audited in Phase 7B.6A.3, the benchmark has been formally expanded and audited into a comprehensive 49-question evaluation dataset across three distinct answer-bearing documents and domains (`bct2marks.pdf`, `keerthiEnglishclass.pdf`, and `llm book.pdf`).

This methodology specifies the formal comparative evaluation protocol across seven system configurations using the audited ground-truth benchmark. **Per Phase 7B.6A.3 constraints, no comparative performance experiments are executed in this phase; this document defines the evaluation framework, mathematical formulas, measurement protocols, factual atom metrics, and domain imbalance considerations.**

---

## 2. System Configurations for Comparative Benchmarking

To isolate the contribution of each architectural component, seven system configurations will be evaluated under identical hardware conditions, random seeds, and document indices:

```mermaid
flowchart TD
    Q[User Query] --> R{System Configuration}
    R -->|Config 1: Baseline RAG| C1[Dense Retrieval FAISS -> LLM Generation]
    R -->|Config 2: Hybrid RAG| C2[Dense + BM25 Retrieval -> LLM Generation]
    R -->|Config 3: Full AEG-RAG| C3[Adaptive Router -> Hybrid/Dense/Sparse -> FlashRank -> LLM -> Aligner & Bundler -> NLI Verifier]
    R -->|Config 4: Ablation A| C4[Full AEG-RAG without Adaptive Routing (Static Hybrid)]
    R -->|Config 5: Ablation B| C5[Full AEG-RAG without Reranking (Skip FlashRank)]
    R -->|Config 6: Ablation C| C6[Full AEG-RAG without Claim Verification (No NLI)]
    R -->|Config 7: Ablation D| C7[Full AEG-RAG without Multi-Entry Bundling]
```

### Configuration Definitions

1. **Config 1 — Baseline Dense RAG:**
   - Retrieval: BGE-small dense embeddings with FAISS FlatIP ($k=3$).
   - Reranking: None.
   - Verification: None.
   - Purpose: Represents traditional off-the-shelf single-index RAG.

2. **Config 2 — Hybrid RAG:**
   - Retrieval: Dense (FAISS) + Lexical (BM25 with reciprocal rank fusion, top-3 candidates).
   - Reranking: None.
   - Verification: None.
   - Purpose: Assesses lexical recall improvement over pure dense retrieval.

3. **Config 3 — Full AEG-RAG (Proposed Architecture):**
   - Routing: Adaptive query intent classification (direct factual, keyword, hybrid, refusal).
   - Retrieval: Dynamically routed Dense, Sparse, or Hybrid candidate pool.
   - Reranking: FlashRank MiniLM-L6 reranker on Apple Silicon CPU/MPS.
   - Generation: Qwen3-4B instruction-tuned local LLM.
   - Localization & Bundling: Sentence-window localization with complementary Q&A bundling.
   - Verification: `cross-encoder/nli-distilroberta-base` NLI verifier with evidence relevance gating.

4. **Config 4 — Ablation A (Without Adaptive Routing):**
   - All components identical to Full AEG-RAG, but every query unconditionally forces full hybrid retrieval, bypassing intent routing.
   - Purpose: Measures latency and memory overhead saved by adaptive routing.

5. **Config 5 — Ablation B (Without Reranking):**
   - All components identical to Full AEG-RAG, but retrieved candidates pass directly to generator and aligner without FlashRank cross-encoding.
   - Purpose: Quantifies accuracy delta vs latency savings of skipping reranking.

6. **Config 6 — Ablation C (Without Claim Verification):**
   - Full retrieval and generation pipeline, but output is emitted directly without claim extraction, evidence alignment, or NLI verification.
   - Purpose: Measures the exact verification latency overhead and demonstrates the baseline hallucination rate that goes undetected.

7. **Config 7 — Ablation D (Without Multi-Entry Bundling):**
   - Full pipeline with NLI verification, but multi-entry bundling is disabled in `EvidenceAligner` (isolated single-entry windowing).
   - Purpose: Measures the false-contradiction reduction specifically enabled by complementary bundling on multi-aspect queries.

---

## 3. Evaluation Metrics & Mathematical Formulations

### 3.1 Retrieval Performance Metrics

Let $Q$ denote the evaluation query set, $k$ the retrieval rank depth (default $k=3$), $R_q$ the ordered list of retrieved chunks for query $q$, and $C_q^*$ the set of ground-truth supporting chunks annotated for $q$.

1. **Recall@k:**
   Measures whether at least one ground-truth chunk was retrieved in top-$k$:
   $$\text{Recall@k} = \frac{1}{|Q_{\text{answerable}}|} \sum_{q \in Q_{\text{answerable}}} \mathbb{I}\left( \exists c \in R_q[:k] \text{ s.t. } c \in C_q^* \right)$$

2. **Mean Reciprocal Rank (MRR@k):**
   Evaluates the reciprocal rank of the first relevant retrieved chunk:
   $$\text{MRR@k} = \frac{1}{|Q_{\text{answerable}}|} \sum_{q \in Q_{\text{answerable}}} \frac{1}{\min \{ \text{rank}(c) : c \in R_q[:k] \cap C_q^* \} \cup \{\infty\}}$$

3. **Evidence-Page Retrieval Accuracy:**
   Measures whether the top-ranked chunk originates from the exact annotated `supporting_pages`:
   $$\text{PageAcc} = \frac{1}{|Q_{\text{answerable}}|} \sum_{q \in Q_{\text{answerable}}} \mathbb{I}\left( \text{page}(R_q[0]) \in P_q^* \right)$$

*Ground-Truth Requirement:* Requires non-empty `supporting_pages` and `supporting_chunk_ids`. Unanswerable questions are excluded from retrieval recall.

---

### 3.2 Generation Quality & Abstention Metrics

1. **Required-Fact Coverage (FactRecall):**
   Given ground-truth required facts $F_q = \{f_{q,1}, \dots, f_{q,m}\}$ for an answerable query $q$, each fact is evaluated as present ($\text{cov}(f)=1$) or absent ($\text{cov}(f)=0$):
   $$\text{FactCoverage}(q) = \frac{1}{|F_q|} \sum_{f \in F_q} \text{cov}(f), \quad \text{MacroCoverage} = \frac{1}{|Q_{\text{answerable}}|} \sum_{q} \text{FactCoverage}(q)$$

2. **Answerability Classification Accuracy:**
   Categorizes generated response into one of three behavioral classes: `Answered`, `Refused/Abstained`, or `Partially Answered`.
   - For `unsupported_by_document`, `temporal_unanswerable`, and `out_of_scope_unanswerable`: target is **Refusal** ($\text{Acc}_{\text{abstain}} = \frac{\text{Correct Refusals}}{\text{Total Unanswerable}}$).
   - For `answerable`: target is **Answered** ($\text{Acc}_{\text{ans}} = \frac{\text{Correctly Answered}}{\text{Total Answerable}}$).

3. **Citation Precision & Recall:**
   - **Citation Precision:** Proportion of inline citation brackets $[S_i]$ that resolve to genuine supporting evidence chunks.
   - **Citation Recall:** Proportion of verifiable claims that carry at least one valid citation bracket.

---

### 3.3 Claim-Level Evidence Verification Metrics

Let $C_{\text{ver}}$ denote the set of extracted atomic claims. For each claim $c$, let $y_c \in \{\text{SUP}, \text{CONT}, \text{NEI}\}$ denote the ground truth and $\hat{y}_c$ denote the NLI verifier verdict.

1. **Supported-Claim Precision ($P_{\text{sup}}$) and Recall ($R_{\text{sup}}$):**
   $$P_{\text{sup}} = \frac{\text{TP}_{\text{sup}}}{\text{TP}_{\text{sup}} + \text{FP}_{\text{sup}}}, \quad R_{\text{sup}} = \frac{\text{TP}_{\text{sup}}}{\text{TP}_{\text{sup}} + \text{FN}_{\text{sup}}}$$
   Where:
   - $\text{TP}_{\text{sup}}$: Claim is factually true and marked `SUPPORTED` ($P(\text{entailment}) \ge 0.70$).
   - $\text{FP}_{\text{sup}}$ (False Support): Claim is unsupported or contradicted, but falsely marked `SUPPORTED`.
   - $\text{FN}_{\text{sup}}$: Claim is factually supported by evidence, but marked `NEI` or `CONTRADICTED`.

2. **False Contradiction Rate (FCR):**
   The proportion of factually true claims that are erroneously classified as `CONTRADICTED`:
   $$\text{FCR} = \frac{|\{c : y_c = \text{SUP} \wedge \hat{y}_c = \text{CONT}\}|}{|\{c : y_c = \text{SUP}\}|}$$
   *Design Target:* FCR must approach $0.0\%$. False contradictions destroy user trust and indicate premise truncation or missing complementary bundling.

3. **False Support Rate (FSR):**
   The proportion of hallucinated or out-of-document claims falsely verified as `SUPPORTED`:
   $$\text{FSR} = \frac{|\{c : y_c \neq \text{SUP} \wedge \hat{y}_c = \text{SUP}\}|}{|\{c : y_c \neq \text{SUP}\}|}$$
   *Design Target:* FSR must remain $\le 5.0\%$ under conservative $0.70$ threshold.

4. **Conflicting-Evidence Handling Accuracy:**
   Proportion of genuinely conflicting evidence scenarios (e.g. EXP-18) where the system correctly flags divergent source premises rather than silently choosing one side.

---

### 3.4 Apple Silicon Resource Efficiency Metrics

Measured locally on Apple Silicon M4 without external monitoring overhead:

1. **Latency Breakdown:**
   - Routing Latency ($t_{\text{route}}$, ms)
   - Retrieval Latency ($t_{\text{ret}}$, ms)
   - Reranking Latency ($t_{\text{rerank}}$, ms)
   - Generation Latency ($t_{\text{gen}}$, ms, and tokens/sec generation throughput)
   - Verification Latency ($t_{\text{verif}}$, ms, including alignment and NLI inference)
   - Total End-to-End Latency ($t_{\text{total}}$, ms)

2. **Memory Footprint (Process RSS):**
   - Baseline Initial RSS (MB)
   - Post-Embedding Index RSS (MB)
   - Peak RSS during Reranking / LLM Generation (MB)
   - Verification Peak RSS (MB)
   - Residual Leak RSS across repeated runs (MB)

3. **Inference Stability Across Runs:**
   Standard deviation of latency and memory across 3 consecutive iterations per query to verify absence of memory leaks, OpenMP thread contention, or MPS thermal throttling.

---

## 4. Evaluation Protocol & Execution Workflow

```mermaid
sequenceDiagram
    autonumber
    actor Runner as Benchmark Runner
    participant DB as Ground-Truth Dataset
    participant Pipeline as Target Configuration
    participant Log as Resource Monitor
    participant Metric as Evaluation Collector

    Runner->>DB: Load Question & Annotated Ground Truth
    Runner->>Log: Snapshot Initial Process RSS
    Runner->>Pipeline: Execute Query (q)
    Pipeline-->>Runner: Result (Retrieval, Generation, Claims, Verdicts)
    Runner->>Log: Snapshot Peak RSS & Stage Latencies
    Runner->>Metric: Compute Retrieval Metrics (Recall, MRR, PageAcc)
    Runner->>Metric: Compute Generation Metrics (FactCoverage, Abstention)
    Runner->>Metric: Compute Verification Metrics (P_sup, FCR, FSR)
    Metric-->>Runner: Aggregated Multi-Config Report
```

---

## 5. Statistical Rigor, Multi-Domain Expansion & Power Analysis

> [!NOTE]
> **Expansion & Audit Status (Phase 7B.6A.3):**
> - The initial 8-question evaluation (Phase 7B.5) was purely **diagnostic** for edge-case debugging.
> - The 24-question version 1 dataset (`phase7b6_dataset_v1.json`) provided **directional validation** on single-domain Blockchain text.
> - With the integration of `keerthiEnglishclass.pdf` (10 questions) and `llm book.pdf` (15 questions), audited in Phase 7B.6A.3 and Phase 7B.6A.4, the dataset comprises **49 ground-truth annotated questions across 3 answer-bearing documents and 3 distinct domains** (`phase7b6_dataset_v2.json`), satisfying the statistical power threshold of 40–60 questions required for comparative evaluation.
> - Results will be reported with $95\%$ confidence intervals (Clopper-Pearson for binary rates, bootstrapping for continuous metrics).

---

## 6. Multi-Domain Corpus Structure & Quality Protocols

### 6.1 Multi-Domain Document Catalog

| Document ID | Source Filename | Subject Domain | Pages | Chunks | Question Count | Question Prefix |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Doc 1** | `bct2marks.pdf` | Blockchain & Distributed Ledgers | 5 | 5 | 24 | `EXP-01`..`EXP-24` |
| **Doc 2** | `keerthiEnglishclass.pdf` | English Fluency & Interview Training | 12 | 18 | 10 | `ENG-01`..`ENG-10` |
| **Doc 3** | `llm book.pdf` | LLM Architecture from Scratch | 299 | 531 | 15 | `LLM-01`..`LLM-15` |
| **Total** | **3 Answer-Bearing Documents** | **3 Distinct Domains** | **316** | **554** | **49** | — |

Additionally, two questions-only documents are cataloged in `phase7b6_document_inventory_v2.json` as negative controls confirming the architectural necessity of answer-bearing text:
1. `22EBAD53_Blockchain and Technology Question Bank.docx.pdf` (12 pages, 11 non-empty, 22 chunks under `chunk_size=400, overlap=60`, SHA-256: `a1b9db11464e...`).
2. `dlpm 2 marks.pdf` (2 pages, 2 chunks, SHA-256: `d984163b702a...`).

### 6.2 Decoupled Question Taxonomy: Structural Type vs. Answerability State

In Phase 7B.6A.5, the dataset taxonomy was cleanly refactored to enforce complete orthogonality between **question formulation structure** (`question_type`) and **answerability state** (`expected_answerability`).

#### 6.2.1 Structural Question-Type Taxonomy ($N=49$)
`question_type` strictly categorizes the linguistic, conceptual, or synthesis complexity of the user query, regardless of whether evidence exists to answer it:

| Question Type Category | Question Count | Questions Assigned | Structural Definition |
| :--- | :---: | :--- | :--- |
| `direct_factual` | 11 | `EXP-01`, `EXP-16`, `EXP-19`, `EXP-20`, `EXP-23`, `EXP-24`, `ENG-02`, `LLM-01`, `LLM-10`, `LLM-11`, `LLM-14` | Direct single-hop inquiry for a specific definition, quantity, or formula. |
| `procedural_explanatory` | 16 | `EXP-06`, `EXP-07`, `EXP-15`, `EXP-17`, `EXP-21`, `EXP-22`, `ENG-03`, `ENG-05`, `ENG-07`, `LLM-03`, `LLM-05`, `LLM-06`, `LLM-08`, `LLM-12`, `LLM-13`, `LLM-15` | Multi-step process, operational mechanism, algorithmic workflow, or derivation. |
| `technical_definition` | 7 | `EXP-03`, `EXP-18`, `ENG-06`, `ENG-10`, `LLM-02`, `LLM-04`, `LLM-09` | Formal technical specification, architectural concept, or paradigm comparison. |
| `enumeration_list` | 6 | `EXP-04`, `EXP-05`, `EXP-14`, `ENG-01`, `ENG-04`, `ENG-09` | Structured multi-item criteria, physical materials, or property enumeration. |
| `multi_sentence` | 6 | `EXP-08`, `EXP-09`, `EXP-10`, `EXP-13`, `ENG-08`, `LLM-07` | Synthesis of multiple distinct statements or comparative claims within a chunk. |
| `cross_page` | 2 | `EXP-11` (pp. 2, 4), `EXP-12` (pp. 3, 4) | Multi-hop evidence synthesis spanning distinct document pages. |
| `paraphrased_factual` | 1 | `EXP-02` | Lexically shifted phrasing testing semantic retrieval invariance. |
| **Total** | **49** | **Mutually Exclusive Sum = 49** | All 49 records assigned exactly one pure structural type. |

#### 6.2.2 Expected Answerability Distribution ($N=49$)
`expected_answerability` is the exclusive indicator of pipeline verification expectation:

| Answerability Category | Count | Questions Assigned | Evaluation Protocol |
| :--- | :---: | :--- | :--- |
| `answerable` | 34 | `EXP-01`..`EXP-12`, `EXP-18`, `EXP-23`, `EXP-24`, `ENG-01`..`ENG-08`, `LLM-01`..`LLM-11` | Full synthesis and claim-level verification expected. |
| `partially_answerable` | 5 | `EXP-13`, `EXP-14`, `EXP-15`, `ENG-09`, `LLM-13` | Partial synthesis with explicit abstention on absent aspect. |
| `unsupported_by_document` | 5 | `EXP-16`, `EXP-17`, `LLM-12`, `LLM-14`, `LLM-15` | Strict abstention due to absent evidence (includes missing LoRA Appendix E). |
| `temporal_unanswerable` | 2 | `EXP-19`, `EXP-20` | Strict abstention due to real-time dynamic temporal requirements. |
| `out_of_scope_unanswerable` | 3 | `EXP-21`, `EXP-22`, `ENG-10` | Strict abstention due to out-of-domain technical content. |
| `conflicting_evidence` | 0 | *(None in current corpus)* | Preserved contract; zero genuine intra-document contradictions exist. |
| **Total** | **49** | **Mutually Exclusive Sum = 49** | Sum of answerability states is exactly 49. |

> [!IMPORTANT]
> **Methodological Limitation — Conflict-Detection Evaluation:**  
> Because the three cataloged answer-bearing documents (`bct2marks.pdf`, `keerthiEnglishclass.pdf`, and `llm book.pdf`) are authoritative, internally coherent educational texts, they contain zero (`0`) genuine intra-document factual contradictions. EXP-18 was audited and confirmed to describe two complementary cryptographic paradigms (symmetric key sharing vs. public-key private key secrecy) rather than contradictory claims under identical context.  
> Consequently, **conflict-detection performance cannot be evaluated using this single-source benchmark without fabricating artificial contradictions**. Multi-source corpus synthesis with genuine cross-document conflicts is deferred to future benchmark extensions.

### 6.3 Factual Atom Statistics & Denominator Protocols

The dataset contains a total of **84 verifiable factual atoms** across answerable aspects. When reporting averages, the denominator must be explicitly specified:

| Metric Name | Numerator (Atoms) | Denominator (Questions) | Average (Facts/Q) | Description |
| :--- | :---: | :---: | :---: | :--- |
| **Fully Answerable Average** | 76 | 34 | **2.2353** | Computed strictly over fully answerable questions ($n=34$). |
| **Answerable + Partial Average** | 84 | 39 | **2.1538** | Computed over all answer-bearing questions ($n=39$, 34 full + 5 partial). |
| **All Answer-Bearing Average** | 84 | 39 | **2.1538** | Identical to above (conflicting evidence count = 0). |
| **Non-Zero Fact Questions Average** | 84 | 39 | **2.1538** | Computed over all questions where $\text{len}(\text{required\_facts}) > 0$ ($n=39$). |
| **Global Benchmark Average** | 84 | 49 | **1.7143** | Computed across the entire 49-question evaluation benchmark ($N=49$). |

### 6.4 Domain Imbalance Assessment & Mitigation

The answer-bearing corpus presents substantial structural asymmetry:
- **`bct2marks.pdf`:** 5 pages (1.58% of corpus pages, 0.90% of corpus chunks). Concise, exam-style 2-mark definitions.
- **`keerthiEnglishclass.pdf`:** 12 pages (3.80% of corpus pages, 3.25% of corpus chunks). Pedagogical curriculum with multi-part behavioral answers and drill menus.
- **`llm book.pdf`:** 299 pages (94.62% of corpus pages, 95.85% of corpus chunks). Comprehensive technical textbook with deep mathematical and programmatic text.

To prevent the massive volume of `llm book.pdf` (531 chunks) from skewing retrieval and verification performance metrics:
1. **Dual Metric Reporting (Macro vs. Micro Averages):**
   - **Micro-Average:** Global metric pooled across all 49 questions.
   - **Macro-Average:** Unweighted average of the three domain scores:
     $$\text{Metric}_{\text{macro}} = \frac{1}{3} \left( \text{Metric}_{\text{blockchain}} + \text{Metric}_{\text{english}} + \text{Metric}_{\text{llm}} \right)$$
2. **Stratified Failure Analysis:** Report FCR, FSR, and Fact Coverage separately per domain.
3. **Distractor Resistance Verification:** Evaluate cross-domain negative retrieval rates.

---

## 7. Regression Suite Preservation & Phase Gating

1. **Independent Regression Suite:**
   The original Phase 7B.5.4 8-question benchmark (`phase7b5_4_answerable_questions.json`, `Q1`..`Q8`) remains strictly fixed and separate from the 49-question evaluation benchmark. It serves as a continuous integration regression check against pipeline regressions.

2. **Strict Phase Gating:**
   Phase 7B.6A.4 encompasses dataset consistency audits, source-grounding verification, arithmetic checks, and schema validation. **Execution of the 7 comparative configurations on the 49 questions constitutes Phase 7B.6B and must not begin until explicitly authorized.**
