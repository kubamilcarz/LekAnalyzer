from __future__ import annotations

from datetime import datetime
from pathlib import Path

from application import AnalysisRunSuccess, LekAnalyzerUseCases
from domain import Provider, SavedRun
from infrastructure import CsvSavedRunsRepository, LocalProviderInputAdapter, MockAnalyzerAdapter


class _FixedClock:
    def now(self) -> datetime:
        return datetime(2026, 4, 10, 12, 0, 0)


def _build_use_cases() -> LekAnalyzerUseCases:
    payload_adapter = LocalProviderInputAdapter()
    return LekAnalyzerUseCases(
        analyzer=MockAnalyzerAdapter(),
        payload_extractor=payload_adapter,
        upload_stager=payload_adapter,
        repository=CsvSavedRunsRepository(),
        clock=_FixedClock(),
    )


def test_filter_saved_runs_supports_today_and_provider() -> None:
    use_cases = _build_use_cases()
    runs = [
        SavedRun(
            provider="gpt",
            created_at="2026-04-10 10:00:00",
            row_count=2,
            path=Path("outputs/gpt/gpt_1.csv"),
        ),
        SavedRun(
            provider="claude",
            created_at="2026-04-09 10:00:00",
            row_count=1,
            path=Path("outputs/claude/claude_1.csv"),
        ),
    ]

    assert use_cases.filter_saved_runs(runs, "today") == [runs[0]]
    assert use_cases.filter_saved_runs(runs, "claude") == [runs[1]]


def test_run_provider_payload_builds_pdf_placeholder_when_only_pdf(tmp_path: Path) -> None:
    use_cases = _build_use_cases()
    pdf = tmp_path / "source.pdf"
    pdf.write_bytes(b"%PDF-1.4 mock")

    extraction = use_cases.extract_payload(raw_text=str(pdf), cwd=tmp_path)
    validation_error = use_cases.validate_payload_extraction(extraction)

    assert validation_error is None

    outcome = use_cases.run_provider_payload(
        provider=Provider.GPT,
        extraction=extraction,
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )

    assert isinstance(outcome, AnalysisRunSuccess)
    assert outcome.rows
    assert outcome.uploads
    assert outcome.csv_path.exists()
    assert any("PDF handling" in notice for notice in outcome.notices)


def test_validate_payload_extraction_flags_invalid_pdf_only(tmp_path: Path) -> None:
    use_cases = _build_use_cases()
    missing_pdf = tmp_path / "missing.pdf"

    extraction = use_cases.extract_payload(raw_text=str(missing_pdf), cwd=tmp_path)
    validation_error = use_cases.validate_payload_extraction(extraction)

    assert validation_error is not None
    assert validation_error.startswith("Invalid PDF reference")
