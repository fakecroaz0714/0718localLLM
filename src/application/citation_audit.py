"""Separate, bounded alternative-source checks. Never rewrite answers or original verdicts."""
from dataclasses import replace
import time

from src.verification.claim_extractor import AtomicClaim


FLAGS = {"not_enough_info", "contradicted", "conflicting_evidence"}


def mapped_evidence(sources, evidence):
    """Use the generator's canonical source map, rather than assigning a second map."""
    pool = {item.chunk_id: item for item in evidence}
    result = []
    for source in sources:
        item = pool.get(source.chunk_id)
        if item is None:
            raise ValueError("A generation source is missing from its evidence snapshot.")
        result.append(dict(source_id=source.source_id, chunk_id=source.chunk_id, text=item.text,
                           filename=source.filename, page=source.page_number,
                           document_id=item.metadata.get("document_id")))
    return result


def audit_citations(generation, report, evidence, verifier, max_claims=3, max_alternatives=3):
    start = time.perf_counter()
    source_map = {source.source_id: source for source in generation.sources}
    pool = {item.chunk_id: item for item in evidence}
    records, checked, calls = [], 0, 0
    for entry in report.get("claims", []):
        claim_data = entry.get("claim", {})
        if not claim_data.get("is_verifiable", False):
            continue
        cited = claim_data.get("source_citations", [])
        verdict = entry.get("verification", {}).get("verdict")
        if verdict not in FLAGS and cited:
            continue
        if verdict not in FLAGS | {"supported"}:
            continue  # Infrastructure failures and disabled NLI are not factual verdicts.
        record = dict(claim_id=claim_data["claim_id"], claim_text=claim_data["text"],
                      original_citations=list(cited), original_verdict=verdict,
                      status="not_checked_budget", alternatives=[], attempts=[], limited=True)
        records.append(record)
        if checked >= max_claims:
            continue
        checked += 1
        claim = AtomicClaim(**claim_data)
        alternatives = [source for key, source in source_map.items() if key not in cited]
        selected = alternatives[:max_alternatives]
        record["limited"] = len(alternatives) > len(selected)
        for source in selected:
            item = pool.get(source.chunk_id)
            if item is None:
                continue
            try:
                alternate = replace(claim, source_citations=[source.source_id])
                alignment = verifier.evidence_aligner.align_claim(
                    alternate, [item], source_references=generation.sources)
                calls += 1
                result = verifier.nli_verifier.verify_claim(alternate, alignment)
                record["attempts"].append(dict(source_id=source.source_id, verdict=result.verdict.value))
                # One source per check. Never present support from a multi-source bundle as a single citation.
                if result.verdict.value == "supported" and result.primary_candidate is not None:
                    candidate = result.primary_candidate.candidate
                    if candidate.chunk_id != source.chunk_id:
                        continue
                    record["alternatives"].append(dict(
                        source_id=source.source_id, chunk_id=source.chunk_id, filename=source.filename,
                        page=source.page_number, passage=candidate.text, confidence=round(result.confidence, 4),
                        document_id=item.metadata.get("document_id"),
                    ))
            except Exception:
                record["attempts"].append(dict(source_id=source.source_id, verdict="audit_error"))
        if record["alternatives"]:
            if verdict in {"contradicted", "conflicting_evidence"}:
                record["status"] = "alternative_support_with_conflict"
            else:
                record["status"] = "missing_citation" if not cited else "possible_citation_mismatch"
        elif any(a["verdict"] in {"audit_error", "verification_error", "token_budget_exceeded"}
                 for a in record["attempts"]):
            record["status"] = "audit_incomplete"
        else:
            record["status"] = "no_alternative_support_found"
    return dict(profile="alternative_source_audit_v1", claims=records, checked_claims=checked,
                verification_calls=calls, max_claims=max_claims, max_alternatives=max_alternatives,
                elapsed_seconds=round(time.perf_counter() - start, 4),
                notice="Alternative support is a model judgment over checked retrieved passages, not a correction. "
                       "The original answer, citations and verdicts are unchanged. "
                       "No match does not prove a claim false.")
