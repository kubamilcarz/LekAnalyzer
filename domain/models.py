from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class Provider(str, Enum):
    CLAUDE = "claude"
    GPT = "gpt"
    GEMINI = "gemini"


@dataclass(frozen=True)
class AnalysisRow:
    question: str
    answer: str
    probability: str


@dataclass(frozen=True)
class UploadedPDF:
    original_path: Path
    staged_path: Path
    size_bytes: int


@dataclass(frozen=True)
class UploadFailure:
    original_path: Path
    reason: str


@dataclass(frozen=True)
class PayloadExtractionResult:
    text_payload: str
    pdf_paths: list[Path]
    invalid_pdf_references: list[str]


@dataclass(frozen=True)
class SavedRun:
    provider: str
    created_at: str
    row_count: int
    path: Path


@dataclass(frozen=True)
class ConfidenceSummary:
    high: int
    medium: int
    low: int
    unknown: int
    average: str
