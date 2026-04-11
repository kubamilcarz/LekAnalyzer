from __future__ import annotations

from pathlib import Path

from domain import AnalysisRow, Provider
from infrastructure.csv_store import CSV_COLUMNS
from infrastructure import CsvSavedRunsRepository

_repository = CsvSavedRunsRepository()


def _from_legacy_row(row: dict[str, str]) -> AnalysisRow:
    return AnalysisRow(
        question=row.get("question", "") or "",
        answer=row.get("answer", "") or "",
        probability=row.get("probability", "") or "",
        reason=row.get("reason", "") or "",
    )


def _to_legacy_row(row: AnalysisRow) -> dict[str, str]:
    result = {
        "question": row.question,
        "answer": row.answer,
        "probability": row.probability,
    }
    if row.reason:
        result["reason"] = row.reason
    return result


def save_rows(provider: Provider, rows: list[dict[str, str]], base_dir: Path) -> Path:
    typed_rows = [_from_legacy_row(row) for row in rows]
    return _repository.save_rows(provider=provider, rows=typed_rows, base_dir=base_dir)


def preview_csv_rows(path: Path, limit: int = 3) -> list[dict[str, str]]:
    return [_to_legacy_row(row) for row in _repository.preview_rows(path=path, limit=limit)]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    return [_to_legacy_row(row) for row in _repository.read_rows(path=path)]


def list_saved_csvs(base_dir: Path) -> list[dict[str, str]]:
    saved = _repository.list_saved(base_dir=base_dir)
    return [
        {
            "provider": item.provider,
            "created_at": item.created_at,
            "row_count": str(item.row_count),
            "path": str(item.path),
        }
        for item in saved
    ]
