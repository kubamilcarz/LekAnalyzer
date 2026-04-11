from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from domain import AnalysisRow, Provider, SavedRun

CSV_COLUMNS = ["question", "answer", "probability", "reason"]
_REQUIRED_COLUMNS = ["question", "answer", "probability"]


def _provider_dir(base_dir: Path, provider: Provider) -> Path:
    return base_dir / provider.value


def _to_csv_row(row: AnalysisRow) -> dict[str, str]:
    return {
        "question": row.question,
        "answer": row.answer,
        "probability": row.probability,
        "reason": row.reason,
    }


def _from_csv_row(row: dict[str, str]) -> AnalysisRow:
    return AnalysisRow(
        question=row.get("question", "") or "",
        answer=row.get("answer", "") or "",
        probability=row.get("probability", "") or "",
        reason=row.get("reason", "") or "",
    )


class CsvSavedRunsRepository:
    def save_rows(self, provider: Provider, rows: list[AnalysisRow], base_dir: Path) -> Path:
        output_dir = _provider_dir(base_dir=base_dir, provider=provider)
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = output_dir / f"{provider.value}_{timestamp}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(_to_csv_row(row) for row in rows)
        return path

    def preview_rows(self, path: Path, limit: int = 3) -> list[AnalysisRow]:
        rows: list[AnalysisRow] = []
        try:
            with path.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                for idx, row in enumerate(reader):
                    if idx >= limit:
                        break
                    if not all(key in row and row[key] is not None for key in _REQUIRED_COLUMNS):
                        return []
                    rows.append(_from_csv_row(row))
        except (OSError, csv.Error):
            return []
        return rows

    def read_rows(self, path: Path) -> list[AnalysisRow]:
        rows: list[AnalysisRow] = []
        try:
            with path.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    if not all(key in row and row[key] is not None for key in _REQUIRED_COLUMNS):
                        return []
                    rows.append(_from_csv_row(row))
        except (OSError, csv.Error):
            return []
        return rows

    def list_saved(self, base_dir: Path) -> list[SavedRun]:
        if not base_dir.exists():
            return []

        saved: list[SavedRun] = []
        for path in sorted(
            base_dir.rglob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True
        ):
            created_at = datetime.fromtimestamp(path.stat().st_mtime).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            saved.append(
                SavedRun(
                    provider=path.parent.name,
                    created_at=created_at,
                    row_count=self._count_rows(path),
                    path=path,
                )
            )
        return saved

    def _count_rows(self, path: Path) -> int:
        try:
            with path.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                return sum(1 for _ in reader)
        except (OSError, csv.Error):
            return 0
