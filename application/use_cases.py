from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Union

from application.ports import (
    AIClientPort,
    ClockPort,
    PayloadExtractorPort,
    SavedRunsRepositoryPort,
    UploadStagerPort,
)
from domain import (
    AIMessage,
    AIRequest,
    AnalysisRow,
    MessageRole,
    PayloadExtractionResult,
    Provider,
    SavedRun,
    UploadedAttachment,
)

_JSON_ROWS_INSTRUCTION = """\
You must return only valid JSON.
Output schema:
{
  "rows": [
    {
      "question": "<question>",
      "answer": "<single best answer>",
      "probability": <float 0-100>,
      "reason": "<concise medical rationale>"
    }
  ]
}
Rules:
- Return a JSON object only. No markdown, no explanations.
- Top-level key must be exactly: rows.
- Each row must include exactly: question, answer, probability, reason.
- question must include only the question stem copied verbatim from input.
- Do not include answer options (A./B./C./...) in the question field.
- answer must be copied verbatim from input options and must always be in format: LETTER. Answer.
- Allowed LETTER values: any single option letter found in input (e.g. A, B, C, D, E, ...).
- If exact verbatim copy is not possible for question or answer, skip that row.
- probability must be a JSON number (float allowed) in range 0 to 100.
- reason must be a short clinical justification written in Polish.
- You must include all valid questions from the provided input, not only the first batch.
- If there are no valid rows, return {"rows":[]}.
""".strip()
_MAX_ATTACHMENT_CONTINUATION_PASSES = 6
_ATTACHMENT_CONTINUATION_TRIGGER_ROWS = 20


@dataclass(frozen=True)
class AnalysisRunSuccess:
    rows: list[AnalysisRow]
    uploads: list[UploadedAttachment]
    csv_path: Path
    timestamp: str
    requested_uploads: int
    notices: list[str]


@dataclass(frozen=True)
class AnalysisRunError:
    message: str


AnalysisRunOutcome = Union[AnalysisRunSuccess, AnalysisRunError]


class LekAnalyzerUseCases:
    def __init__(
        self,
        *,
        ai_client: AIClientPort,
        system_prompt: str,
        attachment_prompt: str = "",
        payload_extractor: PayloadExtractorPort,
        upload_stager: UploadStagerPort,
        repository: SavedRunsRepositoryPort,
        clock: ClockPort,
    ) -> None:
        self._ai_client = ai_client
        self._system_prompt = system_prompt.strip()
        self._attachment_prompt = attachment_prompt.strip()
        self._payload_extractor = payload_extractor
        self._upload_stager = upload_stager
        self._repository = repository
        self._clock = clock

    def list_saved_runs(self, base_dir: Path) -> list[SavedRun]:
        return self._repository.list_saved(base_dir)

    def read_saved_rows(self, path: Path) -> list[AnalysisRow]:
        return self._repository.read_rows(path)

    def open_latest_saved(self, base_dir: Path) -> SavedRun | None:
        saved = self.list_saved_runs(base_dir)
        return saved[0] if saved else None

    def extract_payload(self, raw_text: str, cwd: Path) -> PayloadExtractionResult:
        return self._payload_extractor.extract(raw_text=raw_text, cwd=cwd)

    def validate_payload_extraction(
        self, extraction: PayloadExtractionResult
    ) -> str | None:
        text_payload = extraction.text_payload
        attachment_paths = extraction.attachment_paths
        invalid_attachment_references = extraction.invalid_attachment_references

        has_raw_text = bool(text_payload.strip())
        if not has_raw_text and not attachment_paths and not invalid_attachment_references:
            return "Payload is empty. Paste text or attachment file path(s)."

        if invalid_attachment_references and not attachment_paths and not has_raw_text:
            return (
                "Invalid attachment reference(s): "
                + ", ".join(invalid_attachment_references[:2])
            )

        return None

    def filter_saved_runs(self, saved: list[SavedRun], filter_query: str) -> list[SavedRun]:
        query = filter_query.strip().lower()
        if not query:
            return saved

        if query == "today":
            today = self._clock.now().strftime("%Y-%m-%d")
            return [item for item in saved if item.created_at.startswith(today)]

        if query in {provider.value for provider in Provider}:
            return [item for item in saved if item.provider.lower() == query]

        filtered: list[SavedRun] = []
        for item in saved:
            haystack = " ".join(
                [
                    item.provider,
                    item.created_at,
                    item.path.name,
                    item.path.as_posix(),
                ]
            ).lower()
            if query in haystack:
                filtered.append(item)
        return filtered

    def run_provider_payload(
        self,
        *,
        provider: Provider,
        extraction: PayloadExtractionResult,
        uploads_dir: Path,
        outputs_dir: Path,
    ) -> AnalysisRunOutcome:
        text_payload = extraction.text_payload
        attachment_paths = extraction.attachment_paths
        invalid_attachment_references = extraction.invalid_attachment_references

        uploads: list[UploadedAttachment] = []
        upload_failures = []
        if attachment_paths:
            uploads, upload_failures = self._upload_stager.stage(
                attachment_paths=attachment_paths,
                provider=provider,
                base_dir=uploads_dir,
            )

        notices: list[str] = []
        if invalid_attachment_references:
            notices.append(
                "Ignored invalid attachment reference(s): "
                + ", ".join(invalid_attachment_references)
            )
        if upload_failures:
            notices.append(
                "Failed to stage attachment(s): "
                + ", ".join(failure.original_path.name for failure in upload_failures)
            )

        if not text_payload.strip() and not uploads:
            if upload_failures:
                details = ", ".join(
                    f"{failure.original_path.name}: {failure.reason}"
                    for failure in upload_failures[:2]
                )
                return AnalysisRunError(
                    message=f"No analyzable content. Failed to stage attachment(s): {details}"
                )
            if invalid_attachment_references and not attachment_paths:
                return AnalysisRunError(
                    message=(
                        "Invalid attachment reference(s): "
                        + ", ".join(invalid_attachment_references[:2])
                    )
                )
            return AnalysisRunError(
                message=(
                    "No analyzable content. Add text payload or provide at least one valid "
                    "attachment."
                )
            )

        request = _build_ai_request(
            provider=provider,
            system_prompt=self._system_prompt,
            attachment_prompt=self._attachment_prompt,
            text_payload=text_payload,
            uploads=uploads,
        )
        rows, continuation_notices, fatal_error = self._collect_rows_with_continuation(
            provider=provider,
            request=request,
            text_payload=text_payload,
            uploads=uploads,
        )
        notices.extend(continuation_notices)
        if fatal_error is not None:
            return AnalysisRunError(message=fatal_error)
        if not rows:
            return AnalysisRunError(
                message=f"{provider.value} returned no rows. Refine payload and retry."
            )

        csv_path = self._repository.save_rows(provider=provider, rows=rows, base_dir=outputs_dir)
        timestamp = self._clock.now().strftime("%Y-%m-%d %H:%M:%S")
        return AnalysisRunSuccess(
            rows=rows,
            uploads=uploads,
            csv_path=csv_path,
            timestamp=timestamp,
            requested_uploads=len(attachment_paths),
            notices=notices,
        )

    def _collect_rows_with_continuation(
        self,
        *,
        provider: Provider,
        request: AIRequest,
        text_payload: str,
        uploads: list[UploadedAttachment],
    ) -> tuple[list[AnalysisRow], list[str], str | None]:
        notices: list[str] = []
        rows = _rows_from_ai_response_rows(requested_rows=None)
        seen_keys: set[str] = set()

        response, ai_error = self._ai_client.send_messages(request)
        if ai_error is not None:
            return [], notices, f"{provider.value} API error: {ai_error.message}"
        if response is None:
            return [], notices, f"{provider.value} API returned no response."

        first_pass_rows = _rows_from_ai_response_rows(requested_rows=response.rows or [])
        _merge_new_rows(rows=rows, incoming=first_pass_rows, seen_keys=seen_keys)

        if not uploads:
            return rows, notices, None
        if len(rows) < _ATTACHMENT_CONTINUATION_TRIGGER_ROWS:
            return rows, notices, None

        for pass_index in range(2, _MAX_ATTACHMENT_CONTINUATION_PASSES + 1):
            continuation_instruction = _build_continuation_instruction(
                existing_rows=rows,
                pass_index=pass_index,
            )
            continuation_request = _build_ai_request(
                provider=provider,
                system_prompt=self._system_prompt,
                attachment_prompt=self._attachment_prompt,
                text_payload=text_payload,
                uploads=uploads,
                continuation_instruction=continuation_instruction,
            )
            continuation_response, continuation_error = self._ai_client.send_messages(
                continuation_request
            )
            if continuation_error is not None:
                notices.append(
                    f"Continuation stopped after {len(rows)} row(s): "
                    f"{provider.value} API error: {continuation_error.message}"
                )
                return rows, notices, None
            if continuation_response is None:
                notices.append(
                    f"Continuation stopped after {len(rows)} row(s): "
                    f"{provider.value} API returned no response."
                )
                return rows, notices, None

            pass_rows = _rows_from_ai_response_rows(
                requested_rows=continuation_response.rows or []
            )
            new_count = _merge_new_rows(rows=rows, incoming=pass_rows, seen_keys=seen_keys)
            if new_count == 0:
                return rows, notices, None
            if pass_index == _MAX_ATTACHMENT_CONTINUATION_PASSES:
                notices.append(
                    "Reached continuation pass cap (6). Output may be incomplete for large "
                    "attachments."
                )
                return rows, notices, None

        return rows, notices, None


def _build_ai_request(
    *,
    provider: Provider,
    system_prompt: str,
    attachment_prompt: str,
    text_payload: str,
    uploads: list[UploadedAttachment],
    continuation_instruction: str = "",
) -> AIRequest:
    attachment_context = attachment_prompt if uploads else ""
    merged_system_prompt = "\n\n".join(
        part for part in [system_prompt, _JSON_ROWS_INSTRUCTION, attachment_context] if part
    )
    user_messages: list[AIMessage] = []
    if text_payload.strip():
        user_messages.append(AIMessage(role=MessageRole.USER, text=text_payload))
    if continuation_instruction.strip():
        user_messages.append(
            AIMessage(role=MessageRole.USER, text=continuation_instruction.strip())
        )
    return AIRequest(
        provider=provider,
        system_prompt=merged_system_prompt,
        messages=user_messages,
        file_paths=[upload.staged_path for upload in uploads],
    )


def _rows_from_ai_response_rows(requested_rows) -> list[AnalysisRow]:  # type: ignore[no-untyped-def]
    rows: list[AnalysisRow] = []
    for item in requested_rows or []:
        rows.append(
            AnalysisRow(
                question=str(item.question or ""),
                answer=str(item.answer or ""),
                probability=str(item.probability),
                reason=str(item.reason or ""),
            )
        )
    return rows


def _normalize_question_key(question: str) -> str:
    return " ".join(question.casefold().split())


def _merge_new_rows(
    *, rows: list[AnalysisRow], incoming: list[AnalysisRow], seen_keys: set[str]
) -> int:
    added = 0
    for row in incoming:
        question_key = _normalize_question_key(row.question)
        if not question_key:
            question_key = "|".join(
                [
                    _normalize_question_key(row.answer),
                    _normalize_question_key(row.reason),
                    _normalize_question_key(row.probability),
                ]
            )
        if question_key in seen_keys:
            continue
        seen_keys.add(question_key)
        rows.append(row)
        added += 1
    return added


def _build_continuation_instruction(
    *, existing_rows: list[AnalysisRow], pass_index: int
) -> str:
    prior_questions = [row.question.strip() for row in existing_rows if row.question.strip()]
    preview = prior_questions[-120:]
    known_questions = "\n".join(f"- {question}" for question in preview)
    if not known_questions:
        known_questions = "- <none>"
    return (
        "Continuation pass. Return ONLY new rows not returned before.\n"
        f"Pass index: {pass_index}\n"
        f"Already returned rows: {len(existing_rows)}\n"
        "Do not repeat any of these question stems:\n"
        f"{known_questions}\n"
        'If there are no more new questions, return {"rows":[]}.'
    )


class SystemClock:
    def now(self) -> datetime:
        return datetime.now()
