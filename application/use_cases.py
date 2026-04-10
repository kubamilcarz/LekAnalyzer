from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Union

from application.ports import (
    AnalyzerPort,
    ClockPort,
    PayloadExtractorPort,
    SavedRunsRepositoryPort,
    UploadStagerPort,
)
from domain import (
    AnalysisRow,
    PayloadExtractionResult,
    Provider,
    SavedRun,
    UploadedPDF,
)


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
        analyzer: AnalyzerPort,
        payload_extractor: PayloadExtractorPort,
        upload_stager: UploadStagerPort,
        repository: SavedRunsRepositoryPort,
        clock: ClockPort,
    ) -> None:
        self._analyzer = analyzer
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

        if not text_payload and uploads:
            notices.append(
                "PDF handling: staged for provider-side analysis; this mock app does not parse PDF text locally. Using filename placeholders for mock scoring."
            )
            placeholder_lines: list[str] = []
            for upload in uploads:
                placeholder_lines.extend(
                    [
                        f"PDF file: {upload.original_path.name}",
                        "staged for provider-side analysis",
                    ]
                )
            text_payload = "\n".join(placeholder_lines)

        if not text_payload:
            return AnalysisRunError(
                message="No analyzable content. Add text payload or provide at least one valid PDF."
            )

        rows = self._analyzer.analyze(raw_text=text_payload, provider=provider)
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


class SystemClock:
    def now(self) -> datetime:
        return datetime.now()
