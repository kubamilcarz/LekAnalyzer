from __future__ import annotations

from dataclasses import dataclass

from domain import AnalysisRow, Provider
from infrastructure import MockAnalyzerAdapter


@dataclass(frozen=True)
class ResultRow:
    question: str
    answer: str
    probability: str


_adapter = MockAnalyzerAdapter()


def analyze_raw_text(raw_text: str, provider: Provider) -> list[dict[str, str]]:
    rows = _adapter.analyze(raw_text=raw_text, provider=provider)
    return [_to_row_dict(row) for row in rows]


def _to_row_dict(row: AnalysisRow) -> dict[str, str]:
    return {
        "question": row.question,
        "answer": row.answer,
        "probability": row.probability,
    }
