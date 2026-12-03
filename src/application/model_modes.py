"""Sequential, explicit multi-model orchestration on a shared evidence snapshot."""
import re
import time

MODES = {"single", "auto", "review", "compare"}


def route_question(question, document_ids):
    """Transparent initial heuristic, not a learned estimate of difficulty."""
    reasons = []
    if len(document_ids) > 1:
        reasons.append("multiple documents selected")
    if len(question.split()) > 45:
        reasons.append("long question")
    if re.search(r"\b(compare|contrast|evaluate|synthesize|analyse|analyze|trade.?offs?|critique)\b",
                 question, re.I):
        reasons.append("analysis or comparison requested")
    if re.search(r"\band\s+(?:give|provide|list|calculate|explain|describe|identify|report)\b", question, re.I):
        reasons.append("multiple answer tasks requested")
    if question.count("?") > 1 or re.search(r"(?:^|\s)[12][.)]\s", question):
        reasons.append("multiple explicit questions")
    if re.search(r"\b(today|currently|latest|up.to.date)\b", question, re.I):
        reasons.append("potentially missing current information; evidence still required")
    return bool(reasons), "; ".join(reasons) or "short question without complexity cues"


def run_mode(question, document_ids, mode, small, large, installed, retrieve, answer, release):
    from src.application.service import AppError

    start = time.perf_counter()
    if mode not in MODES:
        raise AppError("Unknown model mode.")
    if small not in installed:
        raise AppError("The primary model is not installed. Refresh the model list.")
    complex_question, reason = route_question(question, document_ids)
    needs_large = mode in {"review", "compare"} or (mode == "auto" and complex_question)
    if needs_large and (not large or large not in installed or large == small):
        raise AppError("Choose a different installed advanced model for this request. Install an 8B model first.")
    prepared = retrieve()  # Retrieve once: both models get the same ordered evidence.
    selected = large if mode == "auto" and complex_question else small
    if mode == "auto" and large and large != selected and large in installed:
        release(large)
    if selected != small:
        release(small)
    if mode in {"single", "auto"}:
        result = answer(selected, prepared)
        result["model_mode"] = mode
        result["model_routing"] = dict(selected_model=selected,
                                       reason=reason if mode == "auto" else "manual selection",
                                       policy="heuristic_v2" if mode == "auto" else "manual")
    else:
        release(large)
        first = answer(small, prepared)
        try:
            release(small)
            second = answer(large, prepared, first["answer"] if mode == "review" else None)
            second_error = None
        except Exception as exc:
            second = None
            second_error = (str(exc) if isinstance(exc, AppError)
                            else "Advanced model failed. Check the server terminal.")
        result = dict(first)
        result.update(model_mode=mode, draft=first if mode == "review" else None,
                      comparison=[first, second] if mode == "compare" else None,
                      reviewed_answer=second if mode == "review" else None,
                      advanced_error=second_error,
                      review_notice="Model review is a second opinion, not proof of factual correctness."
                      if mode == "review" else None)
    if mode == "auto" and selected == small:
        counts = (result.get("verification") or {}).get("verdict_counts", {})
        flagged = any(counts.get(key, 0) > 0 for key in
                      ("not_enough_info", "contradicted", "conflicting_evidence"))
        if flagged:
            available = bool(large and large != small and large in installed)
            result["escalation"] = dict(performed=False, reason="claim verification flagged factual support",
                                        available=available)
            if available:
                first = result
                try:
                    release(small)
                    second = answer(large, prepared, first["answer"])
                    error = None
                except Exception as exc:
                    second = None
                    error = (str(exc) if isinstance(exc, AppError)
                             else "Advanced review failed. See the server terminal.")
                result = dict(first)
                result.update(draft=first, reviewed_answer=second, advanced_error=error,
                              review_notice="Automatic evidence review; both answers retain independent claim checks.",
                              escalation=dict(performed=True, available=True,
                                              reason="claim verification flagged factual support"))
            else:
                result["escalation"]["notice"] = (
                    "Factual support needs review; no distinct advanced model is available.")
    result["total_elapsed_seconds"] = round(time.perf_counter() - start, 2)
    return result
