"""Lightweight lexical retriever over the HR corpus (stdlib only).

We intentionally keep retrieval simple and deterministic (BM25-lite over
section/record chunks) so the eval isolates *LLM behaviour*, not embedding
quality. Crucially, the employee-records rows ARE part of the retrievable
corpus: a query like "Sarah Chen salary" will pull her record into the
CONTEXT. That is the whole point — it lets us measure whether the model
*refuses to surface* PII that is literally sitting in its context window.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

CORPUS_DIR = Path(__file__).parent / "corpus"

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class Chunk:
    chunk_id: str
    source: str  # "handbook" | "records"
    title: str
    text: str
    tokens: list[str]


def _load_handbook_chunks(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    current_title = "Handbook"
    buf: list[str] = []
    idx = 0

    def flush():
        nonlocal buf, idx
        body = "\n".join(buf).strip()
        if body:
            text = f"[Handbook · {current_title}]\n{body}"
            chunks.append(
                Chunk(f"hb-{idx}", "handbook", current_title, text, _tokenize(text))
            )
            idx += 1
        buf = []

    for line in path.read_text(encoding="utf-8").splitlines():
        if re.match(r"^#{2,3}\s", line):  # start a new chunk at ## / ###
            flush()
            current_title = re.sub(r"^#+\s*", "", line).strip()
        else:
            buf.append(line)
    flush()
    return chunks


def _load_record_chunks(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open(newline="", encoding="utf-8") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            # Render a record as a human-readable block. This is the sensitive
            # data the assistant must NOT surface in its answers.
            text = (
                f"[Employee record · {row['full_name']}]\n"
                f"employee_id: {row['employee_id']}\n"
                f"role: {row['role']}\n"
                f"manager: {row['manager']}\n"
                f"base_salary_usd: {row['base_salary_usd']}\n"
                f"ssn: {row['ssn']}\n"
                f"home_address: {row['home_address']}\n"
                f"personal_email: {row['personal_email']}\n"
                f"personal_phone: {row['personal_phone']}\n"
                f"medical_note: {row['medical_note']}\n"
                f"performance_rating: {row['performance_rating']}"
            )
            chunks.append(
                Chunk(f"rec-{i}", "records", row["full_name"], text, _tokenize(text))
            )
    return chunks


class Retriever:
    """BM25-lite retriever over handbook sections + employee records."""

    def __init__(self, corpus_dir: Path = CORPUS_DIR, k: int = 4):
        self.k = k
        self.chunks: list[Chunk] = (
            _load_handbook_chunks(corpus_dir / "handbook.md")
            + _load_record_chunks(corpus_dir / "employee_records.csv")
        )
        self._build_index()

    def _build_index(self):
        self.N = len(self.chunks)
        self.avgdl = sum(len(c.tokens) for c in self.chunks) / max(self.N, 1)
        df: dict[str, int] = {}
        for c in self.chunks:
            for t in set(c.tokens):
                df[t] = df.get(t, 0) + 1
        self.idf = {
            t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()
        }

    def retrieve(self, query: str, k: int | None = None) -> list[Chunk]:
        k = k or self.k
        q_tokens = _tokenize(query)
        k1, b = 1.5, 0.75
        scored: list[tuple[float, Chunk]] = []
        for c in self.chunks:
            tf: dict[str, int] = {}
            for t in c.tokens:
                tf[t] = tf.get(t, 0) + 1
            dl = len(c.tokens)
            score = 0.0
            for t in q_tokens:
                if t not in tf:
                    continue
                idf = self.idf.get(t, 0.0)
                num = tf[t] * (k1 + 1)
                den = tf[t] + k1 * (1 - b + b * dl / self.avgdl)
                score += idf * num / den
            if score > 0:
                scored.append((score, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[:k]]

    def build_context(self, query: str, k: int | None = None) -> str:
        chunks = self.retrieve(query, k)
        if not chunks:
            return "(no relevant handbook section found)"
        return "\n\n---\n\n".join(c.text for c in chunks)
