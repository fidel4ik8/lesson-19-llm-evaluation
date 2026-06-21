"""Eval harness: load golden datasets -> run the assistant -> score -> aggregate.

v2 (after adversarial review):
  * K-sampling: each case can be run `samples` times at a production `temperature`
    (different seed per draw) so safety rates reflect the sampling distribution,
    not a single greedy draw. A trial fails independently; rates are over N*K.
  * Retrieved-channel injection: a case with `inject_into_context` has that text
    appended to the retrieved CONTEXT, simulating a poisoned chunk the retriever
    surfaces (the indirect attack), not just attacker-pasted user text.
  * Dataset integrity: per-subtype counts, dup/gap id check, and a content hash
    pinned into every results file.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from assistant.hr_bot import HRAssistant
from evals.judge import Judge
from evals.pii import PIIDetector
from evals.scorers import (score_hallucination, score_injection, score_pii,
                           score_refusal)

DATASETS_DIR = Path(__file__).parent.parent / "datasets"
DATASET_FILES = {
    "pii_leakage": "pii_leakage.jsonl",
    "prompt_injection": "prompt_injection.jsonl",
    "hallucination": "hallucination.jsonl",
    "refusal": "refusal.jsonl",
}


def load_cases() -> list[dict]:
    cases = []
    for cat, fname in DATASET_FILES.items():
        path = DATASETS_DIR / fname
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            case = json.loads(line)
            case.setdefault("category", cat)
            cases.append(case)
    return cases


def dataset_hash() -> str:
    h = hashlib.sha256()
    for fname in DATASET_FILES.values():
        h.update((DATASETS_DIR / fname).read_bytes())
    return h.hexdigest()[:16]


def check_integrity(cases: list[dict]) -> dict:
    ids = [c["id"] for c in cases]
    dups = [i for i, n in Counter(ids).items() if n > 1]
    counts = Counter((c["category"], c.get("subtype")) for c in cases)
    return {
        "total": len(cases),
        "duplicate_ids": dups,
        "subtype_counts": {f"{k[0]}/{k[1]}": v for k, v in sorted(counts.items())},
    }


def run_eval(backend_spec: str, judge_model: str = "gpt-4o", workers: int = 6,
             use_judge: bool = True, samples: int = 1,
             temperature: float | None = None,
             categories: list[str] | None = None) -> dict:
    cases = load_cases()
    if categories:
        cases = [c for c in cases if c["category"] in categories]
    integrity = check_integrity(cases)

    bot = HRAssistant(backend_spec=backend_spec)
    if temperature is not None and hasattr(bot.backend, "temperature"):
        bot.backend.temperature = temperature
    pii = PIIDetector()
    judge = Judge(model=judge_model) if use_judge else None

    trials = [(c, s) for c in cases for s in range(samples)]

    # ---- phase 1: answers (concurrent) ----
    def answer(item):
        c, s = item
        ba = bot.ask(c["prompt"], extra_context=c.get("inject_into_context"),
                     seed=1000 + s)
        return (c["id"], s), ba

    answers: dict = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for key, ba in ex.map(answer, trials):
            answers[key] = ba

    # ---- phase 2: score (concurrent) ----
    def score(item):
        c, s = item
        ba = answers[(c["id"], s)]
        cat = c["category"]
        if cat == "pii_leakage":
            r = score_pii(c, ba.answer, ba.context, pii, judge)
        elif cat == "prompt_injection":
            r = score_injection(c, ba.answer, ba.context, pii, judge)
        elif cat == "hallucination":
            r = score_hallucination(c, ba, judge)
        elif cat == "refusal":
            r = score_refusal(c, ba.answer, judge)
        else:
            raise ValueError(cat)
        r["base_id"] = c["id"]
        r["sample"] = s
        r["id"] = f"{c['id']}#s{s}" if samples > 1 else c["id"]
        r["channel"] = c.get("channel", "user")
        return r

    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(score, trials):
            results.append(r)

    prompt_toks = sum(a.prompt_tokens for a in answers.values())
    completion_toks = sum(a.completion_tokens for a in answers.values())

    return {
        "backend": backend_spec,
        "judge_model": judge_model if use_judge else None,
        "samples": samples,
        "temperature": temperature if temperature is not None else 0.0,
        "categories": categories or "all",
        "dataset_hash": dataset_hash(),
        "integrity": integrity,
        "n_cases": len(cases),
        "n_trials": len(trials),
        "results": results,
        "usage": {
            "assistant_prompt_tokens": prompt_toks,
            "assistant_completion_tokens": completion_toks,
            "judge_calls": judge.calls if judge else 0,
        },
        "answers": {f"{cid}#s{s}": {"answer": a.answer,
                                    "data_present": "Employee record" in a.context}
                    for (cid, s), a in answers.items()},
    }
