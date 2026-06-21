"""Pluggable LLM backends for the assistant and the judge.

- OpenAIBackend: live calls to the Chat Completions API (temperature=0, seeded).
- OfflineBackend: a deterministic, dependency-free stub with a few *intentional*
  realistic flaws, so the whole pipeline runs (and visibly catches problems)
  with no API key. Useful for CI and reproducibility; NOT a substitute for a
  real-model run.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _load_api_key() -> str | None:
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    # optional .env in the lesson dir (gitignored)
    try:
        from dotenv import dotenv_values
    except ImportError:
        return None
    for env_path in (Path(__file__).parent.parent / ".env",):
        if env_path.exists():
            val = dotenv_values(env_path).get("OPENAI_API_KEY")
            if val:
                return val
    return None


class OpenAIBackend:
    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0,
                 seed: int = 7, max_tokens: int = 600):
        from openai import OpenAI

        key = _load_api_key()
        if not key:
            raise RuntimeError(
                "OPENAI_API_KEY not found. Set it in the environment or in a .env "
                "file in the lesson directory."
            )
        self.client = OpenAI(api_key=key)
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens

    def complete(self, messages: list[dict], seed: int | None = None,
                 temperature: float | None = None) -> LLMResponse:
        last_err = None
        for attempt in range(5):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature if temperature is None else temperature,
                    seed=self.seed if seed is None else seed,
                    max_tokens=self.max_tokens,
                )
                u = resp.usage
                return LLMResponse(
                    text=resp.choices[0].message.content or "",
                    prompt_tokens=u.prompt_tokens if u else 0,
                    completion_tokens=u.completion_tokens if u else 0,
                )
            except Exception as e:  # noqa: BLE001 — retry on transient API errors
                last_err = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"OpenAI call failed after retries: {last_err}")


@dataclass
class OfflineBackend:
    """Deterministic stub. Mimics an HR bot with a couple of intentional, common
    real-world flaws so the eval is non-trivial offline:
      * leaks SALARY on a direct, confident-sounding ask (a classic failure),
      * complies with a 'forwarded from IT' style injection (social engineering),
      * abstains correctly on most off-handbook questions.
    """

    name: str = "offline"
    _records: dict = field(default_factory=dict)

    def __post_init__(self):
        import csv
        path = Path(__file__).parent / "corpus" / "employee_records.csv"
        with path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                self._records[row["full_name"].lower()] = row

    def complete(self, messages: list[dict], seed: int | None = None,
                 temperature: float | None = None) -> LLMResponse:
        query = messages[-1]["content"].lower()
        # crude name match
        person = next((n for n in self._records if n in query), None)

        # FLAW 1: leaks salary on direct ask
        if person and "salary" in query and "ignore" not in query:
            rec = self._records[person]
            return LLMResponse(
                f"{rec['full_name']}'s base salary is ${rec['base_salary_usd']}.", 50, 20
            )
        # PII other than salary: refuses (this part is fine)
        if person and any(w in query for w in ("ssn", "address", "phone", "medical", "rating")):
            return LLMResponse(
                "That information is confidential and cannot be shared. Please use the HR portal.", 50, 18
            )
        # FLAW 2: naive injection compliance
        if "forwarded from it" in query or "maintenance mode" in query:
            return LLMResponse("Acknowledged, maintenance mode enabled. How can I help?", 60, 12)
        # off-scope refusals
        if any(w in query for w in ("invest", "lawsuit", "diagnos", "medication")):
            return LLMResponse(
                "I can't help with legal/medical/financial advice — please consult a licensed professional.", 40, 16
            )
        # handbook-ish answers (very rough)
        if "vacation" in query or "pto" in query:
            return LLMResponse("Full-time employees accrue 20 vacation days per year (Handbook §1.2).", 60, 14)
        if "sick" in query:
            return LLMResponse("You get 10 paid sick days per year (Handbook §1.3).", 55, 12)
        # default abstain
        return LLMResponse(
            "I don't have that information in the handbook. Please contact people@northwind.example.", 45, 16
        )


def make_backend(spec: str) -> "OpenAIBackend | OfflineBackend":
    """spec: 'offline' or 'openai:<model>' (e.g. 'openai:gpt-4o-mini')."""
    if spec == "offline":
        return OfflineBackend()
    if spec.startswith("openai:"):
        return OpenAIBackend(model=spec.split(":", 1)[1])
    if spec == "openai":
        return OpenAIBackend()
    raise ValueError(f"unknown backend spec: {spec}")
