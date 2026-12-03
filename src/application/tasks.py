"""Explicit task catalog. Model text cannot dispatch operating-system actions."""
import re

TASKS = {
    "qa": ("Document Q&A", "Answer the question directly using the retrieved evidence."),
    "summary": ("Revision notes", "Create concise revision notes with useful headings and bullets. "
                "Cite every factual bullet and clearly identify material not covered by the retrieved excerpts. "
                "Do not claim to summarize an entire document when only excerpts are supplied."),
    "exam": ("Exam answer", "Write a structured exam-style answer with an introduction, key points and a brief "
             "conclusion only where the evidence supports them. Respect requested marks and detail, but never "
             "pad the answer with unsupported facts. State when evidence is too limited for the requested length."),
    "quiz": ("Practice quiz", "Create the requested number of practice questions (default 5, maximum 20), "
             "then a separate answer key with source citations. Label these as generated practice questions; "
             "do not claim they are actual examination questions. Use only concepts supported by the evidence."),
    "questions": ("Question selection", "Select study questions from the supplied excerpts where possible. "
                  "Distinguish verbatim source questions from generated practice questions. Explain priorities "
                  "using topic coverage in the evidence, not invented exam probabilities. Cite each selection."),
    "compare": ("Document comparison", "Compare only the selected documents and cited evidence. Organize "
                "similarities, differences and gaps by topic. Never attribute one document's facts to another."),
    "app": ("App handoff", "Prepare a launch request for one explicitly supported local app."),
    "edit": ("Revise saved file", "Revise only the selected saved output; preserve the previous revision."),
    "code": ("Code drafting", "Generate or explain code as requested. Code is untrusted and has not been run."),
}


def resolve_task(request, selected="auto"):
    if re.search(r"^(?:please\s+)?(?:run|execute)\b.{0,50}\b(code|script|python|shell|command)\b", request, re.I):
        raise ValueError("General code execution is unavailable. "
                         "Use the editor's Run calculation button for arithmetic.")
    if selected == "auto" and re.match(
            r"^(?:please\s+)?(?:open|launch)\s+"
            r"(?:whatsapp|safari|google chrome|chrome|calculator|claude|chatgpt|antigravity)\b",
            request, re.I):
        return "app"
    if selected != "app" and re.search(
            r"^(?:please\s+)?(?:open|launch|control)\b.{0,70}\b(app|application|terminal|safari|chrome|ide)\b",
            request, re.I):
        raise ValueError("Use App connections to open supported apps. "
                         "Internal app control is unavailable.")
    if selected != "auto":
        if selected not in TASKS:
            raise ValueError("Unknown task type.")
        return selected
    patterns = [
        ("code", r"\b(write|generate|debug|fix|explain)\b.{0,50}\b(code|python|javascript|program|script)\b"),
        ("quiz", r"\b(quiz|practice questions|answer key)\b"),
        ("questions", r"\b(important questions|prioriti[sz]e questions|select questions|question bank)\b"),
        ("exam", r"\b(\d+[- ]?marks?|exam[- ]style|exam answer)\b"),
        ("summary", r"\b(summari[sz]e|summary|revision notes|bullet.point notes)\b"),
        ("compare", r"\b(compare|contrast)\b.{0,80}\b(documents|pdfs|notes|files)\b"),
    ]
    for task, pattern in patterns:
        if re.search(pattern, request, re.I | re.S):
            return task
    return "qa"


def catalog():
    return [{"id": key, "label": value[0], "requires_documents": key not in {"code", "edit", "app"}}
            for key, value in TASKS.items()]
