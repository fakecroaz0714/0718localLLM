# AEG-RAG Phase 7B.6B Evaluation Report — ablation_no_routing

**Run ID:** `ablation_no_routing`  
**Configuration:** `ablation_no_routing`  
**Description:** Fixed hybrid retrieval and cross-encoder reranking without adaptive routing (fixed_hybrid_reranked); generation and verification retained.  
**Timestamp:** 2026-11-21T02:24:41Z  
**Platform:** macOS-27.0.1-arm64-arm-64bit (arm)  
**RAM Available:** 2.66 GB / 16.0 GB  
**Dataset Hash Verified:** `1b725051038723289c4fa96eb6432553133a1c1b9a29623886e8b7ba055250e9`  
**Is Dry Run:** `False`  

---

> [!NOTE]
> This configuration compares adaptive retrieval policy selection against a fixed hybrid-plus-reranking
> policy. It does not isolate routing independently from retrieval-backend selection and conditional
> reranking. Candidate budget: K_cand=10, K_final=5.

## 1. Summary Performance Metrics

### A. Retrieval Performance (Evaluable Questions)

| Metric | Micro-Average (Pooled) | Question-Macro | Domain-Macro (Unweighted) |
| :--- | :---: | :---: | :---: |
| Recall@1 | 0.7561 | 0.7692 | 0.7352 |
| Recall@3 | 0.9512 | 0.9487 | 0.9444 |
| Recall@5 | 0.9512 | 0.9487 | 0.9444 |
| Recall@10 | 0.9512 | 0.9487 | 0.9444 |
| MRR@5 | N/A (Query Mean) | 0.8632 | 0.8472 |
| Supporting-Page Accuracy | 0.9487 | 0.9487 | 0.9444 |
| Supporting-Chunk Accuracy | 0.9487 | 0.9487 | 0.9444 |

### B. Generation & Answerability Performance

| Metric | Micro-Average (Pooled) | Question-Macro | Domain-Macro (Unweighted) |
| :--- | :---: | :---: | :---: |
| Lexical Fact Coverage (Continuous Proxy) | 0.4600 | 0.4383 | 0.4744 |
| Lexical Fact Coverage (Binary >= 0.60) | 0.4286 | 0.4060 | 0.4395 |
| Answerability Handling Accuracy | 0.8367 | 0.8367 | 0.8805 |
| Correct Abstention Rate (Unanswerable) | 0.4000 | 0.4000 | 0.6667 |
| Unsupported-Answer Rate (Unanswerable) | 0.6000 | 0.6000 | 0.3333 |
| Citation Grounding Precision (Question-Level) | 0.8387 | 0.9181 | 0.9020 |
| Citation Grounding Recall (Question-Level) | 0.5854 | 0.6154 | 0.6537 |

> [!NOTE]
> Lexical Fact Coverage is an automated surface-token proxy, not proof of semantic correctness.
> Reference facts and generated answers are preserved in results.jsonl for qualitative review.
> Citation precision returns None when zero citations exist on an answer, as precision is undefined (0/0).

### C. Claim-Level Verification Performance

| Metric | Micro-Average (Pooled) | Question-Macro | Domain-Macro (Unweighted) |
| :--- | :---: | :---: | :---: |
| Verification Coverage | 0.3542 | 0.2978 | 0.3870 |
| Supported-Claim Rate (NLI Groundedness) | 0.2917 | 0.2226 | 0.3319 |
| Contradicted-Claim Rate | 0.0625 | 0.0753 | 0.0551 |
| Not-Enough-Info (NEI) Rate | 0.6042 | 0.6806 | 0.5738 |
| Unverifiable-Claim Rate | 0.0417 | 0.0215 | 0.0392 |
| Supported-Claim Rate on Unanswerable (Descriptive Conditional Rate) | 0.0000 | 0.0000 | 0.0000 |
| Contradicted-Claim Rate on Answerable (Descriptive Conditional Rate) | 0.0541 | 0.0635 | 0.0444 |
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
| Blockchain | 24 | 1.0000 | 1.0000 | 0.3007 | 0.0000 | 0.1905 |
| English | 10 | 1.0000 | 0.9444 | 0.4659 | 1.0000 | 0.4706 |
| LLM | 15 | 0.8333 | 0.5972 | 0.6565 | 1.0000 | 0.5000 |

---

## 3. Resource and Latency Profiles (Apple Silicon M4)

| Component / Resource | Mean | Median | p95 | Min | Max |
| :--- | :---: | :---: | :---: | :---: | :---: |
| End-to-End Latency (ms) | 49700.24 | 52262.11 | 61188.61 | 19094.66 | 61429.42 |
| Retrieval Latency (ms) | 64.45 | 38.33 | 170.07 | 10.21 | 221.84 |
| Generation Latency (ms) | 49169.72 | 52063.8 | 60006.24 | 18940.96 | 60025.9 |
| Total Verification Latency (ms) | 237.48 | 144.78 | 647.2 | 0.22 | 994.31 |
|   - Claim Extraction Latency (ms) | 0.77 | 0.43 | 2.36 | 0.05 | 6.19 |
|   - Evidence Alignment/Bundling Latency (ms) | 7.63 | 7.43 | 21.76 | 0.15 | 26.75 |
|   - NLI Inference Latency (ms) | 229.01 | 136.1 | 636.6 | 0.0 | 977.11 |
| Process Peak RSS (MB) | 101.31 | 96.45 | 108.18 | 84.69 | 349.97 |
| Generation Throughput (tokens/s) | 19.14 | 19.29 | 23.45 | 13.43 | 25.72 |

> [!NOTE]
> Process RSS reflects total virtual-to-resident address space of the Python process 
> and does not represent direct unified GPU VRAM allocations.
