# Completed development evaluation

Run: 20261128T192103466035Z (29 November 2026, 00:51 IST).
Profile: concise_grounded_v3_citation_check; fixed source excerpts, 12 cases,
two repeats per model, controlled 4B/8B/8B/4B block order and separate warm-ups.
All 48 generation records, 4 warm-up records, hashes, model metadata, raw outputs,
verification reports and citation audits are preserved in the release archive under
evaluation_runs/20261128T192103466035Z/.

| Model | Complete generation | Verification exceptions | Median generation request time |
| --- | --- | --- | --- |
| qwen3:4b-instruct-2507-q4_K_M | 24/24 | 0 | 5.37 seconds |
| qwen3:8b | 24/24 | 0 | 8.95 seconds |

Timing includes the generation request, excluding subsequent CPU NLI/audit;
this is a small fixed-context run, not end-to-end app latency or model superiority.
All 48 human-review entries remain pending. Generation success, citation syntax
and automatic verifier labels are not factual accuracy grades.

Observed limitations requiring review:
- On BCT-03 both 4B repeats declined the answerable PoS explanation along with
  the unavailable current validator count; 8B supplied the explanation.
- On GRAM-01 8B cited S1, while the rubric's supporting definition is in S3.
  The claim extractor returned no_verifiable_claims, so the audit did not inspect
  that claim. Both 4B noun definitions were also missed by the extractor.
- Refusal sentences sometimes carried citations despite the prompt instruction.
- English/grammar answers frequently received needs_review. No-alternative-found
  means only that the bounded audit found no supporting alternative.

This run does not establish improvement over the previous prompt, test retrieval,
calibrate NLI, or replace independent human review. The separate synthetic audit
diagnostic detects a wrong citation, rejects a negated alternative and preserves
conflicts; it cannot guarantee that every real citation error will be detected.

Validation: full regression suite 685 passed (five existing SWIG deprecation
warnings); after adding the PDF warning assertion, task tests 30 passed.
Flake8 passed using the project's 120-character convention; frontend JavaScript
syntax passed. A citation-warning PDF was rendered and visually inspected.
Live browser verification of this update remains pending application restart.
