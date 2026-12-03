# Application validation

- Full suite: 549 passed, 5 third-party SWIG deprecation warnings.
- After the final NLI-warning fix: 14 application tests passed.
- New application modules, application tests, and the isolated OpenMP tests pass flake8 with a 120-character line limit.
- Frontend JavaScript parses and all statically referenced element IDs exist in the HTML.
- Real PDF parsing, BGE embedding, and persistent SQLite storage were exercised successfully.
- Historical dataset SHA-256 remains 1b725051038723289c4fa96eb6432553133a1c1b9a29623886e8b7ba055250e9.

## Live browser verification — 28 November 2026

After the user launched the app in the Mac terminal, the in-app browser reached http://127.0.0.1:8765 and showed Ollama connected. Verified:

- Source-grounded nonce question completed with citations in 72.82 seconds.
- Source [S1] opened the original Blockchain PDF at page 2.
- English PDF uploaded through the frontend and indexed into 18 passages.
- Re-uploading the same PDF displayed the duplicate notice and retained two documents.
- Unsupported MRI/pronunciation question returned an abstention in 26.6 seconds.
- Answer download produced AEG-RAG-answer.txt.
- Browser error/warning log was empty during these checks.

The shell remained unable to reach the live loopback services; these observations came from the browser on the Mac, not from a successful shell health probe.

## Remaining quality limits

NLI returned NOT_ENOUGH_INFO for an answer sentence directly supported by the cited passage. The claim extractor excluded a second valid sentence containing the predicate “change”. The model also emitted a citation range [S1-S5] in its abstention explanation. These are observed verification/generation-quality limitations; no error-free, universally correct, or fully calibrated system claim is made. Responsive device sizes, multiple-user operation, and exhaustive failure injection were not tested.

## Start and verify on the Mac

1. Double-click Launch.command in this editable checkout.
2. Confirm the browser reports Ollama connected. If no model is installed, pull an explicit model with Ollama.
3. Upload a text PDF, select it, ask a source-grounded question, and inspect the answer, page citations, and claim verdicts.
4. Ask an unsupported question and check that it abstains. Try a corrupt PDF and confirm an actionable error appears.
5. Reload the page and confirm the document persists.

This is a local research application, not a guarantee of error-free or factually correct answers.

## Quality refinement 0.2.0

- Full regression suite: 574 passed, 5 third-party warnings.
- Guarded Q&A localization remains disabled by default in the research aligner and enabled by the app.
- Real cached NLI reproduction changed the two source-supported nonce claims to SUPPORTED (entailment 0.9810 and 0.8757) without changing the 0.70 threshold.
- A negated nonce control retained contradiction probability 0.9239. This is a small diagnostic, not a calibrated accuracy claim.
- Added tests for qualifications, corrections across entries, unrelated Q&A context, pronominal dependence, noun/verb ambiguity, and bounded citation normalization.
- Application source version is 0.2.0; answer API results carry verification_profile=guarded_qa_v1. The health endpoint currently reports connectivity, models, and document count, not version metadata.
- After the user restarted the Mac application, the updated behavior was verified in the browser as recorded below.

## Live regression after restart — 28 November 2026

The original nonce question completed in 42.68 seconds and returned Claim checks: supported, with 2 verifiable claims and 0 excluded candidates. The visible claim probabilities were 0.9810 and 0.9440 at the unchanged 0.70 threshold. The wording of the second generated sentence differed from the earlier run; these are individual observations, not a controlled speed or accuracy comparison.

The unsupported MRI/pronunciation question completed in 26.66 seconds, abstained, and displayed individual [S1] through [S5] citation tags. Its explanatory claims remained needs_review; abstention is not a guarantee that every explanatory sentence is supported. Browser error/warning logs were empty. Three persisted documents were visible after reload, including a document uploaded by the user.

A planned health-endpoint version field did not apply and was not present live. The documentation has been corrected rather than claiming that metadata was verified. No universal error-free or factual-correctness guarantee is made.

## Controlled local model pilot

Run `/bin/zsh "Compare Models.command"` from this checkout on the Mac. It pulls
`qwen3:4b-instruct-2507-q4_K_M` (approximately 2.5 GB), retains the baseline,
and runs 16 measured generation requests in baseline/candidate/candidate/baseline
blocks with a separate warm-up per block. Avoid concurrent app requests.
Both models receive identical fixed synthetic evidence, prompts, and 3072-token /
8192-context budgets. This isolates generation; it does not measure retrieval or NLI.
Each run writes unique manifest, warm-up, result, and manual-review files under
`.aeg_workspace/model_comparisons/`. Errors remain in results; factual quality is
not automatically scored. Two trials per question/model cannot establish broad superiority.
The harness has been verified with mocked inference; live comparison is pending.
The default retains qwen3:4b when both models are installed unless AEG_MODEL is set.
Restart the application to load this selection change.

## Two-model workflows (implementation validation)

Added shared-evidence single/automatic/review/comparison orchestration and controls.
Automated checks cover routing, missing/distinct model validation, sequencing,
shared evidence identity, advanced-stage failure preservation, API parameter passing,
and XML escaping of untrusted draft content. These checks use mocked generation.
Live two-model performance, 8B memory use, and factual quality remain unverified;
the server must be restarted and the advanced model installed before live validation.
No training or fine-tuning was performed.

## Live two-model smoke checks — 28 November 2026

Browser-to-API-to-local-model checks completed using bct2marks.pdf, hybrid retrieval,
claim verification enabled, primary qwen3:4b-instruct-2507-q4_K_M and advanced qwen3:8b.

| Workflow | Observed result | Displayed duration |
| --- | --- | --- |
| Automatic, nonce definition and purpose | Selected 4B; two supported claims plus one unnecessary insufficiently supported claim; needs_review | 16.81 s stage |
| Automatic, compare PoW and PoS | Selected 8B for analysis cue; two cited supported claims | 27.84 s stage |
| Draft and review, one-sentence nonce definition | Both stages returned the same cited definition; supported verdicts | 39.86 s total |
| Comparison, exact nonce for block 840000 absent from evidence | Both declined to invent a value; 4B explanation needs_review, 8B concise abstention has no verifiable claims | 50.25 s total |

No warning/error console entries were captured. The browser was left in automatic
mode with only the blockchain document selected. These are individual smoke checks,
not a controlled speed comparison or broad quality benchmark. Stage durations exclude
retrieval/orchestration time; total durations include them. Memory pressure was not measured.
The 4B elaboration issue remains a quality limitation; no verifier thresholds were changed.

## Concise answer profile

Application generation now uses `concise_grounded_v2`: scoped definitions, no unrequested
background, requested detail retained, brief full abstention, and explicit handling
of partially supported questions. Review uses the same profile and untrusted draft
escaping. Research prompt defaults, verifier thresholds, and frozen benchmark files
remain unchanged. API responses identify the prompt profile.

`Check Answer Quality.command` runs 16 controlled warm generation requests using
the exact application prompt with 4B Instruct and 8B. Cases cover definition/purpose,
six-item completeness, missing exact values, and partial support. The script saves
model metadata, prompt hashes, outputs, errors and timing, plus a manual review rubric.
This pilot isolates generation; it does not measure retrieval or verifier accuracy.
Live quality gains from this profile are pending evaluation. Restart the app to load
the new prompt; the standalone pilot imports the updated profile without a restart.

## Routing v2 and automatic evidence review

604 tests passed; lint and JavaScript syntax checks passed. Eighteen authored routing
regressions cover blockchain, English and grammar, including simple definition-and-purpose
questions that remain on the primary model, explicit multipart requests, current-info
requests, comparison, and numbered questions. These cases describe the intended policy,
not a held-out accuracy benchmark.

Automatic primary answers with actual NOT_ENOUGH_INFO, CONTRADICTED or CONFLICTING_EVIDENCE
counts attempt one sequential advanced review on the identical evidence snapshot.
Tests verify original-answer preservation, reviewer failure, missing advanced models,
and no escalation for supported-only reports, verification errors, absent verification
or no-claim refusals. The UI labels automatic escalation and shows both stages.
Independent verdicts remain visible; there is no recursive escalation or threshold change.
Live validation of this version is pending server restart.

## Live routing v2 and index-cache implementation

A live browser request asked for Proof of Stake plus today's Ethereum validator count.
The running backend selected 8B with multipart and current-information reasons.
It declined to invent the missing count. Its PoS definition cited S3 (page 5) instead
of the relevant page-2 passage; claim verification correctly flagged insufficient
evidence. This establishes live routing v2, not general answer correctness or proof
that automatic escalation has executed in a live request. No browser console warnings
or errors were captured during this check. Stage generation/verification: 23.9 seconds.

Added a one-corpus, 3,000-chunk index cache and retrieval performance metadata/UI.
Tests exercise real FAISS/BM25 with deterministic embeddings: identical cached/uncached
rankings, order-sensitive keys, external-delete invalidation, application-delete
invalidation and oversized-corpus non-retention. Cache speedup and the new health
build marker still require checking after a server restart.

## Task workspace implementation

Added study task dispatch, code drafting, saved outputs with non-overwriting revisions,
PDF/text export, a file editor and an explicit bounded calculation tool. Tests cover
task selection, evidence preservation, separate draft/review storage, revision conflicts,
opaque-ID/path rejection, edited-verdict invalidation, HTTP task contracts, PDF source
references/warnings/page flow, actual arithmetic output, and refusal of filesystem,
network/import/loop/general-execution constructs. Saved outputs use a separate database
and do not invalidate the retrieval-index cache. Code drafting tests mock inference
and establish that generated Python is parsed but never run.

The PDF exporter uses the already installed PyMuPDF Story renderer (reportlab was not
installed). A four-page sample was rendered and the first/last pages visually checked
for layout, Unicode, source references, warnings and page numbering.
Live browser/task generation checks remain pending server restart. Existing model
quality limitations remain; format instructions do not establish factual accuracy.
General code execution and desktop control are intentionally unavailable, explicitly
reported by the capability endpoint/UI; they were not implemented as part of this release.

Model-assisted small-file editing is implemented on explicitly selected saved outputs.
Tests confirm version preservation, removal of old supported verdicts, rejection of
stale edits and no new revision on incomplete generation. This edits workspace text
only and cannot run generated code or modify source files outside the artifact store.

Final task-workspace regression run: 640 passed; five existing SWIG dependency deprecation warnings. Lint and frontend JavaScript syntax checks passed. Live task/model-output quality and browser layout remain pending server restart.

## Personal app connections

Added allowlisted macOS launch requests for WhatsApp, Safari, Google Chrome,
Calculator, Claude, ChatGPT and Antigravity IDE. Read-only checks of the actual
application Info.plist files found all seven installed with the expected identifiers.
This confirms installation only, not account login or a running app.

The Connections panel and explicit App handoff tasks prepare app-opening actions.
Only user-clicked launch controls call the fixed macOS open executable; model output
does not execute actions. Safari/Chrome support entered HTTP/HTTPS URLs. WhatsApp
uses official wa.me links with explicit international numbers and a message preview;
the user opens the link and sends inside WhatsApp. No contact lookup, automatic send,
delivery confirmation, app-chat access or IDE automation is implemented.

671 tests passed, including mocked launch boundaries, all seven command plans,
non-web/credential URL rejection, unknown/compound action rejection, no-send draft
encoding, same-origin HTTP contracts and launch-error reporting. JavaScript syntax
passed. Live launch/handoff and browser layout checks remain pending a server restart.
Reference: https://faq.whatsapp.com/425247423114725 (universal-link format).

## Citation-audit recovery and diagnostics

The workspace disconnect preserved the audit, prompt changes and source-checked
12-case evaluation set. The evaluation runner/launcher were absent and were restored.
Targeted tests verify original-answer/verdict preservation, missing citations,
conflicting evidence, infrastructure errors, canonical source-card mapping and
bounded audit scope. Runner tests retain errors and all 48 records, enforce identical
case prompts across model blocks, validate source quotes and prevent unreviewed
outputs from receiving factual grades.

Cached CPU NLI diagnostics (unchanged thresholds) found an alternative passage for
a deliberately wrong citation while preserving the original NOT_ENOUGH_INFO verdict.
A negated claim produced no supporting alternative. A contradicted original source
plus a supporting alternative was labelled conflicting support, not repaired.
The explicit-citation diagnostic identified S2 with confidence 0.9879; this is an
individual model diagnostic, not a measured citation-accuracy improvement.
PDF export includes an audit warning; edited revisions discard stale audit results.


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
