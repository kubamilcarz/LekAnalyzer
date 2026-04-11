from __future__ import annotations

from datetime import datetime
from pathlib import Path

from application import AnalysisRunError, AnalysisRunSuccess, LekAnalyzerUseCases
from domain import AIError, AIErrorKind, AIRequest, AIResponse, AIResponseRow, Provider, SavedRun
from infrastructure import CsvSavedRunsRepository, LocalProviderInputAdapter


class _FixedClock:
    def now(self) -> datetime:
        return datetime(2026, 4, 10, 12, 0, 0)


class _FakeAIClient:
    def __init__(self) -> None:
        self.last_request: AIRequest | None = None
        self.next_response_text = ""
        self.next_response_rows: list[AIResponseRow] | None = [
            AIResponseRow(
                question="Question 1",
                answer="A. Answer 1",
                probability=77.0,
                reason="Most likely based on guideline criteria.",
            )
        ]
        self.next_error: AIError | None = None

    def send_messages(self, request: AIRequest) -> tuple[AIResponse | None, AIError | None]:
        self.last_request = request
        if self.next_error is not None:
            return None, self.next_error
        return AIResponse(text=self.next_response_text, rows=self.next_response_rows), None


def _build_use_cases() -> tuple[LekAnalyzerUseCases, _FakeAIClient]:
    payload_adapter = LocalProviderInputAdapter()
    client = _FakeAIClient()
    use_cases = LekAnalyzerUseCases(
        ai_client=client,
        system_prompt="System prompt",
        attachment_prompt="Attachment prompt",
        payload_extractor=payload_adapter,
        upload_stager=payload_adapter,
        repository=CsvSavedRunsRepository(),
        clock=_FixedClock(),
    )
    return use_cases, client


def test_filter_saved_runs_supports_today_and_provider() -> None:
    use_cases, _ = _build_use_cases()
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


def test_run_provider_payload_supports_file_only_input(tmp_path: Path) -> None:
    use_cases, client = _build_use_cases()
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
    assert client.last_request is not None
    assert client.last_request.file_paths
    assert client.last_request.messages[0].text == str(pdf)
    assert "Attachment prompt" in client.last_request.system_prompt


def test_run_provider_payload_uses_strict_json_contract_without_uploads(tmp_path: Path) -> None:
    use_cases, client = _build_use_cases()

    extraction = use_cases.extract_payload(raw_text="Question?\nAnswer", cwd=tmp_path)
    outcome = use_cases.run_provider_payload(
        provider=Provider.GPT,
        extraction=extraction,
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )

    assert isinstance(outcome, AnalysisRunSuccess)
    assert client.last_request is not None
    prompt = client.last_request.system_prompt
    assert "System prompt" in prompt
    assert '"reason"' in prompt
    assert 'Top-level key must be exactly: rows.' in prompt
    assert "question must include only the question stem" in prompt
    assert "answer must be copied verbatim" in prompt
    assert "probability must be a JSON number" in prompt
    assert "Attachment prompt" not in prompt


def test_run_provider_payload_prefers_structured_rows_when_present(tmp_path: Path) -> None:
    use_cases, client = _build_use_cases()
    client.next_response_text = "not-json"
    client.next_response_rows = [
        AIResponseRow(
            question="Structured question",
            answer="B. Structured option",
            probability=87.5,
            reason="Structured rationale.",
        )
    ]

    extraction = use_cases.extract_payload(raw_text="Question?\nAnswer", cwd=tmp_path)
    outcome = use_cases.run_provider_payload(
        provider=Provider.GPT,
        extraction=extraction,
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )

    assert isinstance(outcome, AnalysisRunSuccess)
    assert outcome.rows[0].question == "Structured question"
    assert outcome.rows[0].probability == "87.5%"
    assert outcome.rows[0].reason == "Structured rationale."


def test_run_provider_payload_strips_options_from_question_field(tmp_path: Path) -> None:
    use_cases, client = _build_use_cases()
    client.next_response_rows = [
        AIResponseRow(
            question="Q?\nA. Option A\nB. Option B\nC. Option C",
            answer="B. Option B",
            probability=66.0,
            reason="Rationale",
        )
    ]

    extraction = use_cases.extract_payload(raw_text="Q?\nA. Option A\nB. Option B", cwd=tmp_path)
    outcome = use_cases.run_provider_payload(
        provider=Provider.GPT,
        extraction=extraction,
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )

    assert isinstance(outcome, AnalysisRunSuccess)
    assert outcome.rows[0].question == "Q?"


def test_run_provider_payload_rejects_missing_reason(tmp_path: Path) -> None:
    use_cases, client = _build_use_cases()
    client.next_response_rows = [
        AIResponseRow(
            question="Question 1",
            answer="A. Option A",
            probability=77.0,
            reason="",
        )
    ]

    extraction = use_cases.extract_payload(raw_text="Question?\nAnswer", cwd=tmp_path)
    outcome = use_cases.run_provider_payload(
        provider=Provider.CLAUDE,
        extraction=extraction,
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )
    assert isinstance(outcome, AnalysisRunError)
    assert outcome.message.startswith("claude response parsing failed")


def test_validate_payload_extraction_flags_invalid_pdf_only(tmp_path: Path) -> None:
    use_cases, _ = _build_use_cases()
    missing_pdf = tmp_path / "missing.pdf"

    extraction = use_cases.extract_payload(raw_text=str(missing_pdf), cwd=tmp_path)
    validation_error = use_cases.validate_payload_extraction(extraction)

    assert validation_error is not None
    assert validation_error.startswith("Invalid PDF reference")


def test_run_provider_payload_rejects_missing_structured_rows(tmp_path: Path) -> None:
    use_cases, client = _build_use_cases()
    client.next_response_text = "not-json"
    client.next_response_rows = None

    extraction = use_cases.extract_payload(raw_text="Question?\nAnswer", cwd=tmp_path)
    outcome = use_cases.run_provider_payload(
        provider=Provider.CLAUDE,
        extraction=extraction,
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )
    assert isinstance(outcome, AnalysisRunError)
    assert outcome.message == (
        "claude response parsing failed: provider did not return structured rows"
    )


def test_run_provider_payload_rejects_answer_without_letter_prefix(tmp_path: Path) -> None:
    use_cases, client = _build_use_cases()
    client.next_response_rows = [
        AIResponseRow(
            question="Question 1",
            answer="Option text only",
            probability=77.0,
            reason="Reason",
        )
    ]

    extraction = use_cases.extract_payload(raw_text="Question?\nA. Option", cwd=tmp_path)
    outcome = use_cases.run_provider_payload(
        provider=Provider.GPT,
        extraction=extraction,
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )

    assert isinstance(outcome, AnalysisRunError)
    assert (
        outcome.message
        == "gpt response parsing failed: row #1 answer must be in format 'LETTER. Answer' with a single option letter"
    )


def test_run_provider_payload_accepts_answer_with_letter_e(tmp_path: Path) -> None:
    use_cases, client = _build_use_cases()
    client.next_response_rows = [
        AIResponseRow(
            question="Question 1",
            answer="E. Option E",
            probability=77.0,
            reason="Reason",
        )
    ]

    extraction = use_cases.extract_payload(raw_text="Question?\nE. Option E", cwd=tmp_path)
    outcome = use_cases.run_provider_payload(
        provider=Provider.GPT,
        extraction=extraction,
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )

    assert isinstance(outcome, AnalysisRunSuccess)
    assert outcome.rows[0].answer == "E. Option E"


def test_run_provider_payload_surfaces_provider_error(tmp_path: Path) -> None:
    use_cases, client = _build_use_cases()
    client.next_error = AIError(kind=AIErrorKind.AUTH, message="bad key")

    extraction = use_cases.extract_payload(raw_text="Question?\nAnswer", cwd=tmp_path)
    outcome = use_cases.run_provider_payload(
        provider=Provider.GPT,
        extraction=extraction,
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )
    assert isinstance(outcome, AnalysisRunError)
    assert outcome.message == "gpt API error: bad key"
