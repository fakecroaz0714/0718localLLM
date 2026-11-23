# AEG-RAG Phase 7B.6B Evaluation Report — dense_baseline

**Run ID:** `dense_baseline`  
**Configuration:** `dense_baseline`  
**Description:** Dense FAISS retrieval with local LLM generation. No hybrid fusion, reranking, or NLI verification.  
**Timestamp:** 2026-11-20T18:58:20Z  
**Platform:** macOS-27.0.1-arm64-arm-64bit (arm)  
**RAM Available:** 2.82 GB / 16.0 GB  
**Dataset Hash Verified:** `1b725051038723289c4fa96eb6432553133a1c1b9a29623886e8b7ba055250e9`  
**Is Dry Run:** `False`  

---

## 1. Summary Performance Metrics

### A. Retrieval Performance (Evaluable Questions)

| Metric | Micro-Average (Pooled) | Question-Macro | Domain-Macro (Unweighted) |
| :--- | :---: | :---: | :---: |
| Recall@1 | 0.7073 | 0.7179 | 0.6630 |
| Recall@3 | 0.8293 | 0.8333 | 0.7982 |
| Recall@5 | 0.9024 | 0.8974 | 0.8704 |
| Recall@10 | 0.9024 | 0.8974 | 0.8704 |
| MRR@5 | N/A (Query Mean) | 0.7991 | 0.7593 |
| Supporting-Page Accuracy | 0.8974 | 0.8974 | 0.8704 |
| Supporting-Chunk Accuracy | 0.8974 | 0.8974 | 0.8704 |

### B. Generation & Answerability Performance

| Metric | Micro-Average (Pooled) | Question-Macro | Domain-Macro (Unweighted) |
| :--- | :---: | :---: | :---: |
| Lexical Fact Coverage (Continuous Proxy) | 0.6522 | 0.6626 | 0.6424 |
| Lexical Fact Coverage (Binary >= 0.60) | 0.6429 | 0.6667 | 0.6262 |
| Answerability Handling Accuracy | 0.8980 | 0.8980 | 0.8833 |
| Correct Abstention Rate (Unanswerable) | 1.0000 | 1.0000 | 1.0000 |
| Unsupported-Answer Rate (Unanswerable) | 0.0000 | 0.0000 | 0.0000 |
| Citation Grounding Precision (Question-Level) | 0.8144 | 0.8836 | 0.8612 |
| Citation Grounding Recall (Question-Level) | 0.7317 | 0.7308 | 0.7315 |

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
| Blockchain | 24 | 1.0000 | 0.9630 | 0.7377 | 1.0000 | N/A |
| English | 10 | 0.7778 | 0.6481 | 0.4879 | 1.0000 | N/A |
| LLM | 15 | 0.8333 | 0.6667 | 0.7017 | 1.0000 | N/A |

---

## 3. Resource and Latency Profiles (Apple Silicon M4)

| Component / Resource | Mean | Median | p95 | Min | Max |
| :--- | :---: | :---: | :---: | :---: | :---: |
| End-to-End Latency (ms) | 43035.17 | 43399.86 | 57177.09 | 19435.31 | 60112.99 |
| Retrieval Latency (ms) | 70.2 | 57.69 | 126.11 | 11.47 | 177.14 |
| Generation Latency (ms) | 42964.84 | 43341.49 | 57106.9 | 19423.72 | 60003.54 |
| Total Verification Latency (ms) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
|   - Claim Extraction Latency (ms) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
|   - Evidence Alignment/Bundling Latency (ms) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
|   - NLI Inference Latency (ms) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Process Peak RSS (MB) | 232.28 | 135.09 | 541.86 | 130.34 | 707.23 |
| Generation Throughput (tokens/s) | 19.89 | 19.46 | 26.31 | 14.53 | 31.71 |

> [!NOTE]
> Process RSS reflects total virtual-to-resident address space of the Python process 
> and does not represent direct unified GPU VRAM allocations.
