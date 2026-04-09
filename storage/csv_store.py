from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from services.mock_analyzer import Provider

CSV_COLUMNS = ["question", "answer", "probability"]


def _provider_dir(base_dir: Path, provider: Provider) -> Path:
    return base_dir / provider.value


def save_rows(provider: Provider, rows: list[dict[str, str]], base_dir: Path) -> Path:
    output_dir = _provider_dir(base_dir=base_dir, provider=provider)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = output_dir / f"{provider.value}_{timestamp}.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def preview_csv_rows(path: Path, limit: int = 3) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    try:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for idx, row in enumerate(reader):
                if idx >= limit:
                    break
                if not all(key in row and row[key] is not None for key in CSV_COLUMNS):
                    return []
                rows.append(
                    {
                        "question": row.get("question", "") or "",
                        "answer": row.get("answer", "") or "",
                        "probability": row.get("probability", "") or "",
                    }
                )
    except (OSError, csv.Error):
        return []
    return rows


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    try:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if not all(key in row and row[key] is not None for key in CSV_COLUMNS):
                    return []
                rows.append(
                    {
                        "question": row.get("question", "") or "",
                        "answer": row.get("answer", "") or "",
                        "probability": row.get("probability", "") or "",
                    }
                )
    except (OSError, csv.Error):
        return []
    return rows


def _count_rows(path: Path) -> int:
    try:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            return sum(1 for _ in reader)
    except (OSError, csv.Error):
        return 0


def list_saved_csvs(base_dir: Path) -> list[dict[str, str]]:
    if not base_dir.exists():
        return []

    saved: list[dict[str, str]] = []
    for path in sorted(base_dir.rglob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True):
        provider = path.parent.name
        created_at = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        saved.append(
            {
                "provider": provider,
                "created_at": created_at,
                "row_count": str(_count_rows(path)),
                "path": str(path),
            }
        )
    return saved
