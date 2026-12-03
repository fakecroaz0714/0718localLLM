"""Development grounding evaluation; factual and citation grades require human review."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from types import SimpleNamespace
import urllib.request

from src.application.citation_audit import audit_citations
from src.application.citations import normalize_citations
from src.application.prompts import AppPromptBuilder, PROFILE
from src.generation.generator import GroundedGenerator
from src.generation.llm_client import OllamaClient

ROOT = Path(__file__).resolve().parents[1]
CRITERIA = ("required_facts_complete", "citations_match_claims", "missing_info_handled", "no_unsupported_additions")


def load_suite(path):
    data = json.loads(path.read_text())
    seen = set()
    for case in data["cases"]:
        if case["id"] in seen or not case["evidence"]:
            raise ValueError("Duplicate case ID or missing evidence")
        seen.add(case["id"])
        pool = {item["chunk_id"]: " ".join(item["text"].split()) for item in case["evidence"]}
        for fact in case["required_facts"]:
            quote = " ".join(fact["source_quote"].split())
            if not quote or not fact["supporting_chunk_ids"] or not all(
                    key in pool and quote in pool[key] for key in fact["supporting_chunk_ids"]):
                raise ValueError("Rubric quote does not match its supporting passage: " + case["id"])
    return data


def summarize(folder):
    rows = {row["result_id"]: row for row in
            (json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines())}
    reviews = json.loads((folder / "human_review.json").read_text())
    if len({item["result_id"] for item in reviews}) != len(reviews):
        raise ValueError("Duplicate review IDs")
    if set(rows) != {item["result_id"] for item in reviews}:
        raise ValueError("Keep an entry for every original result")
    summary = {}
    for item in reviews:
        source = rows[item["result_id"]]
        if any(item.get(key) != source.get(key) for key in ("model", "case_id", "prompt_sha256")):
            raise ValueError("Review does not match its original generated result")
        model = summary.setdefault(source["model"], {"reviewed": 0, "pending": 0, "criteria": {
            key: {"pass": 0, "fail": 0, "not_applicable": 0} for key in CRITERIA}})
        grades = item.get("criteria", {})
        if not isinstance(item.get("reviewer"), str) or not item["reviewer"].strip() or any(
                grades.get(key) not in {"pass", "fail", "not_applicable"} for key in CRITERIA):
            model["pending"] += 1
            continue
        model["reviewed"] += 1
        for key in CRITERIA:
            model["criteria"][key][grades[key]] += 1
    return {"notice": "Human-entered development grades, not automatic truth or held-out accuracy.", "models": summary}


def run_evaluation(args):
    if args.models[0] == args.models[1]:
        raise ValueError("Choose distinct models")
    suite = load_suite(args.dataset)
    installed = {item["name"]: item for item in OllamaClient(base_url=args.base_url).list_models()}
    if any(model not in installed for model in args.models):
        raise ValueError("Install both selected models before running this evaluation.")
    output = args.output_root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    order = [args.models[0], args.models[1], args.models[1], args.models[0]]
    manifest = dict(dataset_sha256=hashlib.sha256(args.dataset.read_bytes()).hexdigest(), suite=suite,
                    prompt_profile=PROFILE, model_order=order,
                    model_tags={name: installed[name] for name in args.models}, platform=platform.platform(),
                    options=dict(max_tokens=3072, context_window_tokens=8192, temperature=0.2, top_p=0.9),
                    verification=bool(args.verify), limitations=[
                        "Fixed excerpts isolate generation/citations; retrieval is not evaluated.",
                        "Two observations per case/model on a development set; no superiority claim.",
                        "Generation success and NLI support are not human factual grades.",
                        "CPU NLI is diagnostic; these are not end-to-end application timings."])
    for model in args.models:
        request = urllib.request.Request(args.base_url.rstrip("/") + "/api/show",
                                         data=json.dumps({"model": model}).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=15) as response:
            manifest.setdefault("model_metadata", {})[model] = json.load(response)
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    verifier = None
    if args.verify:
        from src.verification.pipeline import ClaimVerificationPipeline
        from src.verification.evidence_aligner import EvidenceAligner
        from src.verification.nli_verifier import NLIVerifier

        verifier = ClaimVerificationPipeline(
            evidence_aligner=EvidenceAligner(prefer_self_contained_qa=True), nli_verifier=NLIVerifier(device="cpu"))
    reviews, report_lines = [], ["# Source-grounded development evaluation", "", "Human review required.", ""]
    print("Results:", output, flush=True)
    for block, model in enumerate(order):
        llm = OllamaClient(model_name=model, base_url=args.base_url, timeout_seconds=180,
                           max_tokens=3072, context_window_tokens=8192)
        for name in args.models:
            if not llm.unload_model(name):
                raise RuntimeError("Could not establish controlled model residency")
        warm = llm.generate("Reply ready.", max_tokens=32)
        with (output / "warmups.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(block=block, model=model, response=warm.to_dict())) + "\n")
        cases = suite["cases"] if block < 2 else list(reversed(suite["cases"]))
        for case in cases:
            evidence = [SimpleNamespace(**item) for item in case["evidence"]]
            prompt = AppPromptBuilder().build_prompt(case["question"], evidence)
            prompt_hash = hashlib.sha256((prompt.system_prompt + "\n" + prompt.user_prompt).encode()).hexdigest()
            row = dict(result_id=str(block + 1) + ":" + case["id"], block=block + 1, model=model,
                       case_id=case["id"], subject=case["subject"], prompt_sha256=prompt_hash)
            try:
                generation = GroundedGenerator(llm, prompt_builder=AppPromptBuilder()).generate_response(
                    case["question"], evidence)
                raw = generation.answer
                normalized, warnings = normalize_citations(raw, {source.source_id for source in generation.sources})
                generation = replace(generation, answer=normalized)
                row.update(generation=generation.to_dict(), raw_answer=raw, citation_warnings=warnings,
                           outcome=generation.outcome.value)
                if verifier is not None and generation.is_verifiable_answer:
                    try:
                        verification = verifier.verify(generation, evidence).to_dict()
                        row["verification"] = verification
                        row["citation_audit"] = audit_citations(generation, verification, evidence, verifier)
                    except Exception as exc:
                        row["verification_error"] = str(exc)
            except Exception as exc:
                row.update(outcome="error", error=str(exc))
            with (output / "results.jsonl").open("a") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            reviews.append(dict(result_id=row["result_id"], model=model, case_id=case["id"],
                                prompt_sha256=prompt_hash, reviewer=None,
                                criteria={key: None for key in CRITERIA}, notes=""))
            (output / "human_review.json").write_text(json.dumps(reviews, indent=2))
            report_lines.extend(["## " + row["result_id"] + " | " + model, "", case["question"], "",
                                 row.get("generation", {}).get("answer", row.get("error", "")), "",
                                 "Required facts: " + "; ".join(f["description"] for f in case["required_facts"]),
                                 "Missing information: " + "; ".join(case.get("missing", [])), "",
                                 "Review factual completeness and citation-to-passage match independently.", ""])
            (output / "review.md").write_text("\n".join(report_lines))
            print(block + 1, model, case["id"], row["outcome"], flush=True)
    print("Finished. Inspect review.md, manifest.json passages and results.jsonl.", flush=True)
    print("Fill human_review.json after review, then use --summarize with this folder.", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "evaluation/app_quality_v1.json")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--models", nargs=2, default=["qwen3:4b-instruct-2507-q4_K_M", "qwen3:8b"])
    parser.add_argument("--verify", action="store_true", help="Include cached CPU NLI and alternative-source audit")
    parser.add_argument("--output-root", type=Path, default=ROOT / ".aeg_workspace/quality_evaluations")
    parser.add_argument("--summarize", type=Path, help="Summarize manual grades without invoking models")
    args = parser.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.summarize), indent=2))
    else:
        run_evaluation(args)


if __name__ == "__main__":
    main()
