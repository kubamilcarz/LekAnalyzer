from __future__ import annotations

from domain.models import AnalysisRow, ConfidenceSummary


def parse_probability(probability: str) -> float | None:
    value = probability.strip()
    if value.endswith("%"):
        value = value[:-1]
    try:
        numeric = float(value)
    except ValueError:
        return None
    if numeric < 0 or numeric > 100:
        return None
    return numeric


def summarize_confidence(rows: list[AnalysisRow]) -> ConfidenceSummary:
    numeric_probabilities = [
        p for p in (parse_probability(row.probability) for row in rows) if p is not None
    ]
    high = sum(1 for p in numeric_probabilities if p >= 70)
    medium = sum(1 for p in numeric_probabilities if 40 <= p <= 69)
    low = sum(1 for p in numeric_probabilities if p <= 39)
    unknown = len(rows) - len(numeric_probabilities)
    average = (
        f"{sum(numeric_probabilities) / len(numeric_probabilities):.1f}%"
        if numeric_probabilities
        else "n/a"
    )
    return ConfidenceSummary(
        high=high,
        medium=medium,
        low=low,
        unknown=unknown,
        average=average,
    )
