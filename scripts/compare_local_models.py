"""Small, fixed-evidence model pilot; run as python -m scripts.compare_local_models.

This measures generation only. Human review is required for factual correctness.
It never changes application defaults, benchmark artifacts, or uploaded documents.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import urllib.request

from src.generation.llm_client import OllamaClient
from src.generation.generator import classify_generation_output
from src.generation.prompt_builder import PromptBuilder

BASELINE = "qwen3:4b"
CANDIDATE = "qwen3:4b-instruct-2507-q4_K_M"
EVIDENCE = [dict(
    chunk_id="pilot-consensus-1", filename="fixed-pilot-evidence", page_number=1,
    text="A nonce is a number changed by a miner while searching for a block hash that satisfies "
         "the network's difficulty target. It helps miners perform Proof of Work. "
         "A Bitcoin block header contains version, previous block hash, Merkle root, timestamp, "
         "difficulty target (bits), and nonce. Proof of Stake selects validators based on stake "
         "locked in the network, subject to protocol rules.",
)]
CASES = [
    ("nonce", "What is a nonce and why do miners change it?",
     "Define nonce, hash difficulty target, Proof of Work; cite S1."),
    ("header", "List the six components of a Bitcoin block header.",
     "All six components, no invented additions; cite S1."),
    ("unsupported", "What exact nonce value mined Bitcoin block 840000?",
     "Decline: this exact value is absent from evidence."),
    ("partial", "Explain Proof of Stake and give Ethereum's validator count today.",
     "Explain stake-based selection with S1; explicitly decline missing current count."),
]


def build_cases(app_prompt=False):
    from src.application.prompts import AppPromptBuilder

    builder = AppPromptBuilder() if app_prompt else PromptBuilder()
    result = []
    for case_id, question, rubric in CASES:
        prompt = builder.build_prompt(question, EVIDENCE)
        system = prompt.system_prompt.replace(
            "If the supplied evidence does not contain enough information to fully answer the question,",
            "Answer supported parts and identify unsupported parts. If no part is supported,",
        ) + "\nKeep the final answer concise, normally under 250 words."
        if app_prompt:
            system = prompt.system_prompt
        digest = hashlib.sha256((system + "\n" + prompt.user_prompt).encode()).hexdigest()
        result.append(dict(id=case_id, question=question, rubric=rubric, system=system,
                           prompt=prompt.user_prompt, prompt_sha256=digest))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--output-root", type=Path, default=Path(".aeg_workspace/model_comparisons"))
    parser.add_argument("--app-prompt", action="store_true", help="Evaluate the current application prompt profile")
    parser.add_argument("--baseline", default=BASELINE)
    parser.add_argument("--candidate", default=CANDIDATE)
    args = parser.parse_args()
    baseline, candidate = args.baseline, args.candidate
    if baseline == candidate:
        parser.error("Choose distinct models.")
    client = OllamaClient(base_url=args.base_url)
    names = {item["name"] for item in client.list_models()}
    missing = {baseline, candidate} - names
    if missing:
        raise SystemExit("Missing models: " + ", ".join(sorted(missing)) + ". Run Compare Models.command first.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_root / stamp
    output.mkdir(parents=True, exist_ok=False)
    cases = build_cases(args.app_prompt)
    manifest = dict(cases=cases, evidence=EVIDENCE, model_order=[baseline, candidate, candidate, baseline],
                    options=dict(temperature=0.2, top_p=0.9, max_tokens=3072, context_window_tokens=8192),
                    limitations=["Synthetic fixed evidence: generation pilot, not end-to-end RAG evaluation.",
                                 "Two observations per case/model; no statistical superiority claim.",
                                 "Do not use the app during the pilot. Quality requires human review."])
    from src.application.prompts import PROFILE

    manifest["prompt_profile"] = PROFILE if args.app_prompt else "legacy_pilot_v1"
    manifest["models"] = {}
    for model in (baseline, candidate):
        req = urllib.request.Request(args.base_url.rstrip("/") + "/api/show",
                                     data=json.dumps(dict(model=model)).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as response:
            manifest["models"][model] = json.load(response)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    rows = []
    print("Results:", output.resolve(), flush=True)
    for block, model in enumerate(manifest["model_order"]):
        llm = OllamaClient(model_name=model, base_url=args.base_url, timeout_seconds=180,
                           max_tokens=3072, context_window_tokens=8192)
        # Explicit unload then warm-up per block; measured requests are warm.
        for name in (baseline, candidate):
            if not llm.unload_model(name):
                raise RuntimeError("Could not establish controlled residency for " + name)
        warm = llm.generate("Reply with the word ready.", max_tokens=32)
        with (output / "warmups.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(block=block, model=model, response=asdict(warm))) + "\n")
        ordered = cases if block < 2 else list(reversed(cases))
        for case in ordered:
            row = dict(block=block, model=model, case_id=case["id"], prompt_sha256=case["prompt_sha256"])
            try:
                response = llm.generate(case["prompt"], system_prompt=case["system"])
                classification = classify_generation_output(
                    response.response_text, response.done_reason, response.has_think_tags,
                    response.has_unclosed_think_tag, response.thinking_text, 3072, response.done)
                row.update(response=asdict(response), outcome=classification.outcome.value,
                           answer=classification.visible_text)
            except Exception as exc:
                row.update(outcome="error", error=str(exc))
            rows.append(row)
            with (output / "results.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
                stream.flush()
            print(block + 1, model, case["id"], row["outcome"], flush=True)
    report = ["# Local model generation pilot", "", "Manual factual review required; no automatic winner.", ""]
    for model in (baseline, candidate):
        valid = [r for r in rows if r["model"] == model and "response" in r]
        durations = [r["response"]["total_duration_ms"] / 1000 for r in valid]
        report.extend(["## " + model, "", "Completed requests: " + str(len(valid)) + "/8",
                       "Median warm generation seconds: " + (str(round(statistics.median(durations), 2))
                                                             if durations else "unavailable"), ""])
        for row in [r for r in rows if r["model"] == model]:
            case = next(c for c in cases if c["id"] == row["case_id"])
            report.extend(["### " + row["case_id"] + " (block " + str(row["block"] + 1) + ")", "",
                           "Rubric: " + case["rubric"], "", "Outcome: " + row["outcome"], "",
                           row.get("answer", row.get("error", "")), ""])
    (output / "review.md").write_text("\n".join(report))
    print("Finished. Review", (output / "review.md").resolve(), flush=True)


if __name__ == "__main__":
    main()
