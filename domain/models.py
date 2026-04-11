from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class Provider(str, Enum):
    CLAUDE = "claude"
    GPT = "gpt"
    GEMINI = "gemini"


class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class AIErrorKind(str, Enum):
    AUTH = "auth"
    RATE_LIMIT = "rate_limit"
    VALIDATION = "validation"
    TRANSPORT = "transport"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class AnalysisRow:
    question: str
    answer: str
    probability: str
    reason: str


@dataclass(frozen=True)
class UploadedAttachment:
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
    attachment_paths: list[Path]
    invalid_attachment_references: list[str]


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


@dataclass(frozen=True)
class AIMessage:
    role: MessageRole
    text: str


@dataclass(frozen=True)
class AIRequest:
    provider: Provider
    system_prompt: str
    messages: list[AIMessage]
    file_paths: list[Path]


@dataclass(frozen=True)
class AIResponseRow:
    question: str
    answer: str
    probability: float
    reason: str


@dataclass(frozen=True)
class AIResponse:
    text: str
    rows: list[AIResponseRow] | None = None


@dataclass(frozen=True)
class AIError:
    kind: AIErrorKind
    message: str
