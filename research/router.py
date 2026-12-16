"""Model routing: which model answers which question.

Two strategies (research/configs.py chooses between them):

- route(question): a router. Decides BEFORE running, from the question alone, and runs one model.
  It may not look at the dataset's metadata (category, answerable): in production nobody labels the questions.
- needs_escalation(result): a cascade. The cheap model answers first; cheap checks in code decide whether the answer
  is good enough, and if not, the same question runs again on the stronger model. A cascade pays twice for every
  question it escalates, so the checks must be cheap and must not escalate too often.

The checks may use what the run recorded (result["citations"], result["fetched"], result["report"]), never the
expected answer: in production there is none.
"""
import re

from research.corpus import corpus
from research.llm import GAP, split_parts
from research.pricing import HAIKU, SONNET


def route(question: str) -> str:
    """Returns the model for this question: HAIKU for questions a small model handles well, SONNET otherwise.
    Start by running the all-Haiku configuration (python bench.py --config haiku) and reading, per category,
    where Haiku fails. Then write rules that send those questions to Sonnet. Look at the questions themselves
    (evals/tasks.jsonl): what do the hard ones have in common?"""
    if len(split_parts(question)) > 1:
        return SONNET
    if re.search(r"בין|לעומת|השוואה|הבדל|שונה|השתנה|\b20\d\d\b|מחיר|מחירון|עולה|עלות|תוספת|אחריות|קריאות שירות|פעילות", question, re.I):
        return SONNET
    return HAIKU


def needs_escalation(result: dict) -> tuple[bool, str]:
    """After the cheap model answered: should the question run again on the stronger model?
    Returns (True/False, the reason). Used by the "cascade" configuration (step 3b)."""
    fetched = set(result.get("fetched", []))
    ghosts = sorted({c.get("doc_id") for c in result.get("citations", [])} - fetched)
    if ghosts:
        return True, f"cited sources were not fetched: {', '.join(ghosts)}"

    stale = sorted({c.get("doc_id") for c in result.get("citations", [])
            if c.get("doc_id") in corpus().docs
            and corpus().docs[c["doc_id"]].status == "superseded"})
    if stale:
      return True, f"cited superseded sources: {', '.join(stale)}"

    question = result.get("question", "")
    parts = split_parts(question)
    if len(parts) > 1:
        from evals.claims import claims
        claim_count = len([claim for claim in claims(result.get("report", "")) if not claim.is_gap])
        if claim_count < len(parts):
            return True, f"{claim_count} claims for {len(parts)} question parts"
    return False, ""
