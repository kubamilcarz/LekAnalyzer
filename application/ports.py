from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Protocol

from domain import AnalysisRow, PayloadExtractionResult, Provider, SavedRun, UploadFailure, UploadedPDF


class AnalyzerPort(Protocol):
    def analyze(self, raw_text: str, provider: Provider) -> list[AnalysisRow]: ...


class PayloadExtractorPort(Protocol):
    def extract(self, raw_text: str, cwd: Path) -> PayloadExtractionResult: ...


class UploadStagerPort(Protocol):
    def stage(
        self, pdf_paths: list[Path], provider: Provider, base_dir: Path
    ) -> tuple[list[UploadedPDF], list[UploadFailure]]: ...


class SavedRunsRepositoryPort(Protocol):
    def save_rows(self, provider: Provider, rows: list[AnalysisRow], base_dir: Path) -> Path: ...

    def read_rows(self, path: Path) -> list[AnalysisRow]: ...

    def list_saved(self, base_dir: Path) -> list[SavedRun]: ...


class ClockPort(Protocol):
    def now(self) -> datetime: ...
