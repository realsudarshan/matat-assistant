"""Run every question in eval/questions.json through the real service and print a score.

    python -m scripts.eval [path/to/questions.json]

Scoring per question (1 point):
  answerable questions   -> answerable == true AND expected source document is in sources
  unanswerable questions -> answerable == false
Answers are printed so you can judge correctness against expected_answer by eye.
"""
import json
import sys
import textwrap

from fastapi.testclient import TestClient

from app.config import ROOT
from app.main import app

sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "eval" / "questions.json"
    with open(path, encoding="utf-8") as f:
        questions = json.load(f)
    score = 0
    with TestClient(app) as client:
        for q in questions:
            r = client.post("/ask", json={"question": q["question"]})
            r.raise_for_status()
            body = r.json()
            docs = [s["document"] for s in body["sources"]]
            if q["answerable"]:
                ok = body["answerable"] and q["source_document"] in docs
                rank = docs.index(q["source_document"]) + 1 if q["source_document"] in docs else None
            else:
                ok, rank = (not body["answerable"]), None
            score += ok
            print(f"\n[{'PASS' if ok else 'FAIL'}] {q['id']} ({q['language']}) {q['question_in_english']}")
            print(f"  expected : {q['expected_answer']}  [{q['source_document']}]")
            print(f"  answerable={body['answerable']} sources={docs} source_rank={rank}")
            print("  answer   :", textwrap.shorten(body["answer"], 200))
    print(f"\nScore: {score}/{len(questions)}")


if __name__ == "__main__":
    main()
