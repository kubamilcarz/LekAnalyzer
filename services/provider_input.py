from __future__ import annotations

from pathlib import Path

from domain import (
    PayloadExtractionResult as AttachmentExtractionResult,
    Provider,
    UploadFailure,
    UploadedAttachment,
)
from infrastructure import LocalProviderInputAdapter

_adapter = LocalProviderInputAdapter()


def extract_text_and_attachment_paths(raw_text: str, cwd: Path) -> AttachmentExtractionResult:
    return _adapter.extract(raw_text=raw_text, cwd=cwd)


def stage_attachment_uploads(
    attachment_paths: list[Path], provider: Provider, base_dir: Path
) -> tuple[list[UploadedAttachment], list[UploadFailure]]:
    return _adapter.stage(
        attachment_paths=attachment_paths,
        provider=provider,
        base_dir=base_dir,
    )


# Backward-compat aliases for older imports.
extract_text_and_pdf_paths = extract_text_and_attachment_paths
stage_pdf_uploads = stage_attachment_uploads
