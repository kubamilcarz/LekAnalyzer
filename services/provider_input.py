from __future__ import annotations

from pathlib import Path

from domain import (
    PayloadExtractionResult as PDFExtractionResult,
    Provider,
    UploadFailure,
    UploadedPDF,
)
from infrastructure import LocalProviderInputAdapter

_adapter = LocalProviderInputAdapter()


def extract_text_and_pdf_paths(raw_text: str, cwd: Path) -> PDFExtractionResult:
    return _adapter.extract(raw_text=raw_text, cwd=cwd)


def stage_pdf_uploads(
    pdf_paths: list[Path], provider: Provider, base_dir: Path
) -> tuple[list[UploadedPDF], list[UploadFailure]]:
    return _adapter.stage(pdf_paths=pdf_paths, provider=provider, base_dir=base_dir)
