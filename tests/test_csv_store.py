from pathlib import Path

from services.mock_analyzer import Provider
from storage.csv_store import list_saved_csvs, preview_csv_rows, read_csv_rows, save_rows


def test_save_rows_creates_csv_with_expected_columns(tmp_path: Path) -> None:
    rows = [{"question": "Q1", "answer": "A1", "probability": "55%"}]
    path = save_rows(provider=Provider.GPT, rows=rows, base_dir=tmp_path)
    assert path.exists()

    preview = preview_csv_rows(path=path, limit=3)
    assert preview == rows


def test_list_saved_csvs_includes_metadata_and_row_count(tmp_path: Path) -> None:
    rows = [
        {"question": "Q1", "answer": "A1", "probability": "55%"},
        {"question": "Q2", "answer": "A2", "probability": "10%"},
    ]
    path = save_rows(provider=Provider.CLAUDE, rows=rows, base_dir=tmp_path)

    saved = list_saved_csvs(base_dir=tmp_path)
    assert len(saved) == 1
    item = saved[0]
    assert item["provider"] == "claude"
    assert item["row_count"] == "2"
    assert item["path"] == str(path)


def test_preview_returns_empty_for_corrupted_csv(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text('question,answer,probability\n"unterminated', encoding="utf-8")
    assert preview_csv_rows(path=bad) == []


def test_read_csv_rows_returns_all_rows(tmp_path: Path) -> None:
    rows = [
        {"question": "Q1", "answer": "A1", "probability": "60%"},
        {"question": "Q2", "answer": "A2", "probability": "40%"},
    ]
    path = save_rows(provider=Provider.GEMINI, rows=rows, base_dir=tmp_path)
    assert read_csv_rows(path=path) == rows


def test_read_csv_rows_supports_legacy_files_without_reason_column(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy.csv"
    legacy.write_text("question,answer,probability\nQ1,A,75%\n", encoding="utf-8")

    assert read_csv_rows(path=legacy) == [{"question": "Q1", "answer": "A", "probability": "75%"}]
