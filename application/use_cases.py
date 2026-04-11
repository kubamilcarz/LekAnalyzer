from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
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
    AIResponse,
    AIResponseRow,
    AnalysisRow,
    MessageRole,
    PayloadExtractionResult,
    Provider,
    SavedRun,
    UploadedPDF,
    parse_probability,
)

_JSON_ROWS_INSTRUCTION = """\
You must return only valid JSON.
Output schema:
[
  {
    "question": "<question>",
    "answer": "<single best answer>",
    "probability": <float 0-100>,
    "reason": "<concise medical rationale>"
  }
]
Rules:
- Return a JSON array only. No markdown, no explanations.
- Each row must include exactly: question, answer, probability, reason.
- probability must be a JSON number (float allowed) in range 0 to 100.
- reason must be a short clinical justification written in Polish.
- If there are no valid rows, return [].
""".strip()


@dataclass(frozen=True)
class AnalysisRunSuccess:
    rows: list[AnalysisRow]
    uploads: list[UploadedPDF]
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
        pdf_paths = extraction.pdf_paths
        invalid_pdf_references = extraction.invalid_pdf_references

        if not text_payload and not pdf_paths and not invalid_pdf_references:
            return "Payload is empty. Paste text or PDF file path(s)."

        if invalid_pdf_references and not text_payload and not pdf_paths:
            return f"Invalid PDF reference(s): {', '.join(invalid_pdf_references[:2])}"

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
        pdf_paths = extraction.pdf_paths
        invalid_pdf_references = extraction.invalid_pdf_references

        uploads: list[UploadedPDF] = []
        upload_failures = []
        if pdf_paths:
            uploads, upload_failures = self._upload_stager.stage(
                pdf_paths=pdf_paths,
                provider=provider,
                base_dir=uploads_dir,
            )

        notices: list[str] = []
        if invalid_pdf_references:
            notices.append(
                f"Ignored invalid PDF reference(s): {', '.join(invalid_pdf_references)}"
            )
        if upload_failures:
            notices.append(
                "Failed to stage PDF(s): "
                + ", ".join(failure.original_path.name for failure in upload_failures)
            )

        if not text_payload and not uploads:
            return AnalysisRunError(
                message="No analyzable content. Add text payload or provide at least one valid PDF."
            )

        request = _build_ai_request(
            provider=provider,
            system_prompt=self._system_prompt,
            attachment_prompt=self._attachment_prompt,
            text_payload=text_payload,
            uploads=uploads,
        )
        response, ai_error = self._ai_client.send_messages(request)
        if ai_error is not None:
            return AnalysisRunError(message=f"{provider.value} API error: {ai_error.message}")
        if response is None:
            return AnalysisRunError(message=f"{provider.value} API returned no response.")

        try:
            rows = _rows_from_response(response)
        except ValueError as exc:
            return AnalysisRunError(
                message=f"{provider.value} response parsing failed: {exc}"
            )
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
            requested_uploads=len(pdf_paths),
            notices=notices,
        )


def _build_ai_request(
    *,
    provider: Provider,
    system_prompt: str,
    attachment_prompt: str,
    text_payload: str,
    uploads: list[UploadedPDF],
) -> AIRequest:
    user_text = text_payload.strip()
    if not user_text:
        user_text = (
            "Analyze attached files and output rows following the required JSON schema."
        )

    attachment_context = attachment_prompt if uploads else ""
    merged_system_prompt = "\n\n".join(
        part for part in [system_prompt, _JSON_ROWS_INSTRUCTION, attachment_context] if part
    )
    return AIRequest(
        provider=provider,
        system_prompt=merged_system_prompt,
        messages=[AIMessage(role=MessageRole.USER, text=user_text)],
        file_paths=[upload.staged_path for upload in uploads],
    )


def _rows_from_response(response: AIResponse) -> list[AnalysisRow]:
    if response.rows is not None:
        return _rows_from_structured_response(response.rows)
    return _rows_from_response_text(response.text)


def _rows_from_structured_response(rows: list[AIResponseRow]) -> list[AnalysisRow]:
    result: list[AnalysisRow] = []
    for index, item in enumerate(rows, start=1):
        question = str(item.question or "").strip()
        answer = str(item.answer or "").strip()
        reason = str(item.reason or "").strip()
        if not reason:
            raise ValueError(f"row #{index} reason is missing")
        probability = _normalize_probability(item.probability)
        if not question and not answer:
            continue
        result.append(
            AnalysisRow(
                question=question,
                answer=answer,
                probability=probability,
                reason=reason,
            )
        )
    return result


def _rows_from_response_text(text: str) -> list[AnalysisRow]:
    payload = _extract_json_payload(text)
    parsed = json.loads(payload)
    if isinstance(parsed, dict):
        rows = parsed.get("rows")
    else:
        rows = parsed
    if not isinstance(rows, list):
        raise ValueError("expected a JSON array of rows")

    result: list[AnalysisRow] = []
    for index, item in enumerate(rows, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"row #{index} must be an object")
        question = str(item.get("question", "") or "").strip()
        answer = str(item.get("answer", "") or "").strip()
        reason = str(item.get("reason", "") or "").strip()
        if not reason:
            raise ValueError(f"row #{index} reason is missing")
        probability = _normalize_probability(item.get("probability"))
        if not question and not answer:
            continue
        result.append(
            AnalysisRow(
                question=question,
                answer=answer,
                probability=probability,
                reason=reason,
            )
        )
    return result


def _extract_json_payload(raw_text: str) -> str:
    text = raw_text.strip()
    if not text:
        raise ValueError("empty response")

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    list_start = text.find("[")
    list_end = text.rfind("]")
    if list_start != -1 and list_end != -1 and list_start < list_end:
        return text[list_start : list_end + 1]

    object_start = text.find("{")
    object_end = text.rfind("}")
    if object_start != -1 and object_end != -1 and object_start < object_end:
        return text[object_start : object_end + 1]

    raise ValueError("response did not contain JSON")


def _normalize_probability(value: object) -> str:
    if isinstance(value, bool):
        raise ValueError("probability cannot be boolean")
    if isinstance(value, (int, float)):
        numeric = float(value)
        if numeric < 0 or numeric > 100:
            raise ValueError("probability must be in range 0..100")
        return _format_probability(numeric)

    text = str(value or "").strip()
    if not text:
        raise ValueError("probability is missing")
    numeric = parse_probability(text)
    if numeric is not None:
        return _format_probability(numeric)
    raise ValueError(f"invalid probability value: {text!r}")


def _format_probability(value: float) -> str:
    if value.is_integer():
        return f"{int(value)}%"
    formatted = f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{formatted}%"


class SystemClock:
    def now(self) -> datetime:
        return datetime.now()
