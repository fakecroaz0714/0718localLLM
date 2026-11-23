# AEG-RAG Phase 7B.6B Evaluation Report — hybrid_rag

**Run ID:** `hybrid_rag`  
**Configuration:** `hybrid_rag`  
**Description:** BM25 + dense retrieval with RRF and local LLM generation. No reranking or NLI verification.  
**Timestamp:** 2026-11-20T19:34:20Z  
**Platform:** macOS-27.0.1-arm64-arm-64bit (arm)  
**RAM Available:** 2.54 GB / 16.0 GB  
**Dataset Hash Verified:** `1b725051038723289c4fa96eb6432553133a1c1b9a29623886e8b7ba055250e9`  
**Is Dry Run:** `False`  

---

## 1. Summary Performance Metrics

### A. Retrieval Performance (Evaluable Questions)

| Metric | Micro-Average (Pooled) | Question-Macro | Domain-Macro (Unweighted) |
| :--- | :---: | :---: | :---: |
| Recall@1 | 0.7317 | 0.7436 | 0.7000 |
| Recall@3 | 0.9024 | 0.8974 | 0.8889 |
| Recall@5 | 0.9512 | 0.9487 | 0.9444 |
| Recall@10 | 0.9512 | 0.9487 | 0.9444 |
| MRR@5 | N/A (Query Mean) | 0.8376 | 0.8117 |
| Supporting-Page Accuracy | 0.9487 | 0.9487 | 0.9444 |
| Supporting-Chunk Accuracy | 0.9487 | 0.9487 | 0.9444 |

### B. Generation & Answerability Performance

| Metric | Micro-Average (Pooled) | Question-Macro | Domain-Macro (Unweighted) |
| :--- | :---: | :---: | :---: |
| Lexical Fact Coverage (Continuous Proxy) | 0.6309 | 0.6199 | 0.6259 |
| Lexical Fact Coverage (Binary >= 0.60) | 0.6310 | 0.6368 | 0.6182 |
| Answerability Handling Accuracy | 0.9592 | 0.9592 | 0.9722 |
| Correct Abstention Rate (Unanswerable) | 1.0000 | 1.0000 | 1.0000 |
| Unsupported-Answer Rate (Unanswerable) | 0.0000 | 0.0000 | 0.0000 |
| Citation Grounding Precision (Question-Level) | 0.8384 | 0.9021 | 0.8759 |
| Citation Grounding Recall (Question-Level) | 0.7561 | 0.7692 | 0.7778 |

> [!NOTE]
> Lexical Fact Coverage is an automated surface-token proxy, not proof of semantic correctness.
> Reference facts and generated answers are preserved in results.jsonl for qualitative review.
> Citation precision returns None when zero citations exist on an answer, as precision is undefined (0/0).

### C. Claim-Level Verification Performance

| Metric | Micro-Average (Pooled) | Question-Macro | Domain-Macro (Unweighted) |
| :--- | :---: | :---: | :---: |
| Verification Coverage | N/A | N/A | N/A |
| Supported-Claim Rate (NLI Groundedness) | N/A | N/A | N/A |
| Contradicted-Claim Rate | N/A | N/A | N/A |
| Not-Enough-Info (NEI) Rate | N/A | N/A | N/A |
| Unverifiable-Claim Rate | N/A | N/A | N/A |
| Supported-Claim Rate on Unanswerable (Descriptive Conditional Rate) | N/A | N/A | N/A |
| Contradicted-Claim Rate on Answerable (Descriptive Conditional Rate) | N/A | N/A | N/A |
| Conflicting-Evidence Detection | Not Evaluated (0 conflicts) | Not Evaluated | Not Evaluated |

> [!NOTE]
> Aggregation Semantics:
> - Micro-Average (Pooled): Raw numerators and denominators are pooled across all evaluable observations.
> - Question-Macro: Arithmetic mean (1 / N_evaluable) * sum(m_i) across evaluable questions.
> - Domain-Macro (Unweighted): Mean across domains (equal 1/3 weight each), where each domain
>   ratio is pooled within that domain.
> - MRR@5 is strictly a query-level mean reciprocal rank ((1 / N) * sum(1 / rank_i)). Reported
>   under Question-Macro and Domain-Macro (N/A for pooled micro ratios).

---

## 2. Domain-Level Breakdown

| Domain | Questions | Recall@5 | MRR@5 | Lexical Coverage | Abstention Rate | Ver. Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Blockchain | 24 | 1.0000 | 0.9722 | 0.6853 | 1.0000 | N/A |
| English | 10 | 1.0000 | 0.7963 | 0.6254 | 1.0000 | N/A |
| LLM | 15 | 0.8333 | 0.6667 | 0.5670 | 1.0000 | N/A |

---

## 3. Resource and Latency Profiles (Apple Silicon M4)

| Component / Resource | Mean | Median | p95 | Min | Max |
| :--- | :---: | :---: | :---: | :---: | :---: |
| End-to-End Latency (ms) | 42449.11 | 41611.17 | 59758.8 | 19124.46 | 60251.41 |
| Retrieval Latency (ms) | 94.31 | 73.25 | 177.97 | 53.74 | 270.79 |
| Generation Latency (ms) | 42354.66 | 41548.51 | 59698.56 | 19062.45 | 60003.58 |
| Total Verification Latency (ms) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
|   - Claim Extraction Latency (ms) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
|   - Evidence Alignment/Bundling Latency (ms) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
|   - NLI Inference Latency (ms) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Process Peak RSS (MB) | 112.14 | 78.42 | 339.57 | 75.36 | 381.14 |
| Generation Throughput (tokens/s) | 19.54 | 18.88 | 26.78 | 12.15 | 30.7 |

> [!NOTE]
> Process RSS reflects total virtual-to-resident address space of the Python process 
> and does not represent direct unified GPU VRAM allocations.
