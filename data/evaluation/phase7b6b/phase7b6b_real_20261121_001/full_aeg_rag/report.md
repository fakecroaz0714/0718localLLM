# AEG-RAG Phase 7B.6B Evaluation Report — full_aeg_rag

**Run ID:** `full_aeg_rag`  
**Configuration:** `full_aeg_rag`  
**Description:** Full adaptive routing with conditional reranking, local LLM generation, and claim-level NLI verification.  
**Timestamp:** 2026-11-20T20:21:11Z  
**Platform:** macOS-27.0.1-arm64-arm-64bit (arm)  
**RAM Available:** 2.25 GB / 16.0 GB  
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
| Lexical Fact Coverage (Continuous Proxy) | 0.5408 | 0.5320 | 0.5450 |
| Lexical Fact Coverage (Binary >= 0.60) | 0.5833 | 0.5726 | 0.5881 |
| Answerability Handling Accuracy | 0.8980 | 0.8980 | 0.8833 |
| Correct Abstention Rate (Unanswerable) | 1.0000 | 1.0000 | 1.0000 |
| Unsupported-Answer Rate (Unanswerable) | 0.0000 | 0.0000 | 0.0000 |
| Citation Grounding Precision (Question-Level) | 0.8406 | 0.9110 | 0.9083 |
| Citation Grounding Recall (Question-Level) | 0.6098 | 0.6410 | 0.6389 |

> [!NOTE]
> Lexical Fact Coverage is an automated surface-token proxy, not proof of semantic correctness.
> Reference facts and generated answers are preserved in results.jsonl for qualitative review.
> Citation precision returns None when zero citations exist on an answer, as precision is undefined (0/0).

### C. Claim-Level Verification Performance

| Metric | Micro-Average (Pooled) | Question-Macro | Domain-Macro (Unweighted) |
| :--- | :---: | :---: | :---: |
| Verification Coverage | 0.3684 | 0.2651 | 0.2784 |
| Supported-Claim Rate (NLI Groundedness) | 0.3684 | 0.2651 | 0.2784 |
| Contradicted-Claim Rate | 0.0000 | 0.0000 | 0.0000 |
| Not-Enough-Info (NEI) Rate | 0.4737 | 0.5909 | 0.4754 |
| Unverifiable-Claim Rate | 0.1316 | 0.0985 | 0.1629 |
| Supported-Claim Rate on Unanswerable (Descriptive Conditional Rate) | 0.0000 | 0.0000 | 0.0000 |
| Contradicted-Claim Rate on Answerable (Descriptive Conditional Rate) | 0.0000 | 0.0000 | 0.0000 |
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
| Blockchain | 24 | 1.0000 | 0.9630 | 0.4867 | 1.0000 | 0.3684 |
| English | 10 | 0.7778 | 0.6481 | 0.4897 | 1.0000 | 0.4667 |
| LLM | 15 | 0.8333 | 0.6667 | 0.6587 | 1.0000 | 0.0000 |

---

## 3. Resource and Latency Profiles (Apple Silicon M4)

| Component / Resource | Mean | Median | p95 | Min | Max |
| :--- | :---: | :---: | :---: | :---: | :---: |
| End-to-End Latency (ms) | 42147.77 | 42812.51 | 60427.03 | 18613.08 | 60578.63 |
| Retrieval Latency (ms) | 86.09 | 56.39 | 207.59 | 7.96 | 238.08 |
| Generation Latency (ms) | 41925.24 | 42072.05 | 60004.34 | 18420.15 | 60021.84 |
| Total Verification Latency (ms) | 135.98 | 8.98 | 383.47 | 0.24 | 1908.9 |
|   - Claim Extraction Latency (ms) | 1.72 | 0.41 | 1.74 | 0.06 | 57.9 |
|   - Evidence Alignment/Bundling Latency (ms) | 31.6 | 5.87 | 17.07 | 0.14 | 1247.88 |
|   - NLI Inference Latency (ms) | 102.6 | 0.04 | 375.13 | 0.01 | 654.87 |
| Process Peak RSS (MB) | 106.58 | 81.44 | 316.01 | 63.97 | 355.78 |
| Generation Throughput (tokens/s) | 21.33 | 21.2 | 26.7 | 10.65 | 28.79 |

> [!NOTE]
> Process RSS reflects total virtual-to-resident address space of the Python process 
> and does not represent direct unified GPU VRAM allocations.
