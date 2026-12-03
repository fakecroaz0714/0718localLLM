"""Report authored routing-policy cases; this is not a model-quality benchmark."""
import json
from pathlib import Path

from src.application.model_modes import route_question


def main():
    source = Path(__file__).resolve().parents[1] / "tests/fixtures/routing_cases.json"
    data = json.loads(source.read_text())
    results = []
    for case in data["cases"]:
        advanced, reason = route_question(case["question"], list(range(case["document_count"])))
        results.append(dict(id=case["id"], subject=case["subject"], expected=case["advanced"],
                            advanced=advanced, matches=advanced == case["advanced"], reason=reason))
    print(json.dumps(dict(policy="heuristic_v2", purpose=data["purpose"], results=results), indent=2))
    if not all(row["matches"] for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
