from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Protocol

from domain import (
    AIError,
    AIRequest,
    AIResponse,
    AnalysisRow,
    PayloadExtractionResult,
    Provider,
    SavedRun,
    UploadFailure,
    UploadedAttachment,
)


class AIClientPort(Protocol):
    def send_messages(self, request: AIRequest) -> tuple[AIResponse | None, AIError | None]: ...


class PayloadExtractorPort(Protocol):
    def extract(self, raw_text: str, cwd: Path) -> PayloadExtractionResult: ...


class UploadStagerPort(Protocol):
    def stage(
        self, attachment_paths: list[Path], provider: Provider, base_dir: Path
    ) -> tuple[list[UploadedAttachment], list[UploadFailure]]: ...


class SavedRunsRepositoryPort(Protocol):
    def save_rows(self, provider: Provider, rows: list[AnalysisRow], base_dir: Path) -> Path: ...

    def read_rows(self, path: Path) -> list[AnalysisRow]: ...

    def list_saved(self, base_dir: Path) -> list[SavedRun]: ...


class ClockPort(Protocol):
    def now(self) -> datetime: ...
