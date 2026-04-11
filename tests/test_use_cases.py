from __future__ import annotations

from datetime import datetime
from pathlib import Path

from application import AnalysisRunError, AnalysisRunSuccess, LekAnalyzerUseCases
from domain import (
    AIError,
    AIErrorKind,
    AIRequest,
    AIResponse,
    AIResponseRow,
    PayloadExtractionResult,
    Provider,
    SavedRun,
)
from infrastructure import CsvSavedRunsRepository, LocalProviderInputAdapter


class _FixedClock:
    def now(self) -> datetime:
        return datetime(2026, 4, 10, 12, 0, 0)


class _FakeAIClient:
    def __init__(self) -> None:
        self.last_request: AIRequest | None = None
        self.requests: list[AIRequest] = []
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
        self.scripted_results: list[tuple[AIResponse | None, AIError | None]] = []

    def send_messages(self, request: AIRequest) -> tuple[AIResponse | None, AIError | None]:
        self.last_request = request
        self.requests.append(request)
        if self.scripted_results:
            return self.scripted_results.pop(0)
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
    assert client.last_request.messages == []
    assert "Attachment prompt" in client.last_request.system_prompt


def test_run_provider_payload_supports_docx_only_input(tmp_path: Path) -> None:
    use_cases, client = _build_use_cases()
    docx = tmp_path / "source.docx"
    docx.write_bytes(b"PK mock docx")

    extraction = use_cases.extract_payload(raw_text=str(docx), cwd=tmp_path)
    validation_error = use_cases.validate_payload_extraction(extraction)

    assert validation_error is None

    outcome = use_cases.run_provider_payload(
        provider=Provider.GPT,
        extraction=extraction,
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )

    assert isinstance(outcome, AnalysisRunSuccess)
    assert client.last_request is not None
    assert len(client.last_request.file_paths) == 1
    assert client.last_request.messages == []


def test_run_provider_payload_mixed_text_and_file_strips_file_line(tmp_path: Path) -> None:
    use_cases, client = _build_use_cases()
    pdf = tmp_path / "source.pdf"
    pdf.write_bytes(b"%PDF-1.4 mock")
    raw = f"{pdf}\nQuestion?\nA. Option A\nB. Option B"

    extraction = use_cases.extract_payload(raw_text=raw, cwd=tmp_path)
    outcome = use_cases.run_provider_payload(
        provider=Provider.GPT,
        extraction=extraction,
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )

    assert isinstance(outcome, AnalysisRunSuccess)
    assert client.last_request is not None
    assert client.last_request.file_paths
    assert client.last_request.messages[0].text == "Question?\nA. Option A\nB. Option B"


def test_run_provider_payload_continues_when_first_pass_has_20_rows(tmp_path: Path) -> None:
    use_cases, client = _build_use_cases()
    docx = tmp_path / "source.docx"
    docx.write_bytes(b"PK mock docx")
    first_batch = [
        AIResponseRow(
            question=f"Question {idx}",
            answer="A. Option A",
            probability=70.0,
            reason="Reason",
        )
        for idx in range(1, 21)
    ]
    second_batch = [
        AIResponseRow(
            question="Question 21",
            answer="B. Option B",
            probability=71.0,
            reason="Reason",
        )
    ]
    client.scripted_results = [
        (AIResponse(text="", rows=first_batch), None),
        (AIResponse(text="", rows=second_batch), None),
        (AIResponse(text="", rows=[]), None),
    ]

    extraction = use_cases.extract_payload(raw_text=str(docx), cwd=tmp_path)
    outcome = use_cases.run_provider_payload(
        provider=Provider.GPT,
        extraction=extraction,
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )

    assert isinstance(outcome, AnalysisRunSuccess)
    assert len(outcome.rows) == 21
    assert len(client.requests) == 3
    assert len(client.requests[1].messages) >= 1
    assert any(
        "Continuation pass" in message.text for message in client.requests[1].messages
    )


def test_run_provider_payload_reports_notice_when_continuation_errors(tmp_path: Path) -> None:
    use_cases, client = _build_use_cases()
    pdf = tmp_path / "source.pdf"
    pdf.write_bytes(b"%PDF-1.4 mock")
    first_batch = [
        AIResponseRow(
            question=f"Question {idx}",
            answer="A. Option A",
            probability=70.0,
            reason="Reason",
        )
        for idx in range(1, 21)
    ]
    client.scripted_results = [
        (AIResponse(text="", rows=first_batch), None),
        (None, AIError(kind=AIErrorKind.TRANSPORT, message="timeout")),
    ]

    extraction = use_cases.extract_payload(raw_text=str(pdf), cwd=tmp_path)
    outcome = use_cases.run_provider_payload(
        provider=Provider.CLAUDE,
        extraction=extraction,
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )

    assert isinstance(outcome, AnalysisRunSuccess)
    assert len(outcome.rows) == 20
    assert any("Continuation stopped" in notice for notice in outcome.notices)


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
    assert outcome.rows[0].probability == "87.5"
    assert outcome.rows[0].reason == "Structured rationale."


def test_run_provider_payload_preserves_question_field_as_returned(tmp_path: Path) -> None:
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
    assert outcome.rows[0].question == "Q?\nA. Option A\nB. Option B\nC. Option C"


def test_run_provider_payload_accepts_missing_reason_without_local_validation(tmp_path: Path) -> None:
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
    assert isinstance(outcome, AnalysisRunSuccess)
    assert outcome.rows[0].reason == ""


def test_validate_payload_extraction_flags_invalid_attachment_only(tmp_path: Path) -> None:
    use_cases, _ = _build_use_cases()
    missing_pdf = tmp_path / "missing.pdf"

    extraction = use_cases.extract_payload(raw_text=str(missing_pdf), cwd=tmp_path)
    validation_error = use_cases.validate_payload_extraction(extraction)

    assert validation_error is not None
    assert validation_error.startswith("Invalid attachment reference")


def test_run_provider_payload_reports_invalid_attachment_only_when_not_prevalidated(
    tmp_path: Path,
) -> None:
    use_cases, _ = _build_use_cases()
    extraction = PayloadExtractionResult(
        text_payload="",
        attachment_paths=[],
        invalid_attachment_references=["/tmp/missing.docx"],
    )

    outcome = use_cases.run_provider_payload(
        provider=Provider.GPT,
        extraction=extraction,
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )

    assert isinstance(outcome, AnalysisRunError)
    assert outcome.message.startswith("Invalid attachment reference")


def test_run_provider_payload_reports_staging_failures_when_no_text(tmp_path: Path) -> None:
    use_cases, _ = _build_use_cases()
    missing = tmp_path / "missing.docx"
    extraction = PayloadExtractionResult(
        text_payload="",
        attachment_paths=[missing],
        invalid_attachment_references=[],
    )

    outcome = use_cases.run_provider_payload(
        provider=Provider.CLAUDE,
        extraction=extraction,
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
    )

    assert isinstance(outcome, AnalysisRunError)
    assert outcome.message.startswith("No analyzable content. Failed to stage attachment(s):")
    assert "missing.docx" in outcome.message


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
    assert outcome.message == "claude returned no rows. Refine payload and retry."


def test_run_provider_payload_accepts_answer_without_letter_prefix(tmp_path: Path) -> None:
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

    assert isinstance(outcome, AnalysisRunSuccess)
    assert outcome.rows[0].answer == "Option text only"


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
