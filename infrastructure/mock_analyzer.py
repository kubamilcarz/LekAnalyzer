from __future__ import annotations

from hashlib import sha256

from domain import AnalysisRow, Provider


def _probability_for(provider: Provider, question: str, answer: str, idx: int) -> str:
    seed = f"{provider.value}|{idx}|{question}|{answer}"
    digest = sha256(seed.encode("utf-8")).hexdigest()
    value = int(digest[:8], 16) % 101
    return f"{value}%"


def _to_pairs(raw_text: str) -> list[tuple[str, str]]:
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if not lines:
        return []

    pairs: list[tuple[str, str]] = []
    i = 0
    while i < len(lines):
        question = lines[i]
        answer = lines[i + 1] if i + 1 < len(lines) else ""
        pairs.append((question, answer))
        i += 2
    return pairs


class MockAnalyzerAdapter:
    def analyze(self, raw_text: str, provider: Provider) -> list[AnalysisRow]:
        rows: list[AnalysisRow] = []
        for idx, (question, answer) in enumerate(_to_pairs(raw_text), start=1):
            rows.append(
                AnalysisRow(
                    question=question,
                    answer=answer,
                    probability=_probability_for(provider, question, answer, idx),
                    reason="Mock analysis rationale",
                )
            )
        return rows
