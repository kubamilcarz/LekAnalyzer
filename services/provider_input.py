from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import shlex
import shutil
from urllib.parse import unquote, urlparse

from services.mock_analyzer import Provider


@dataclass(frozen=True)
class UploadedPDF:
    original_path: Path
    staged_path: Path
    size_bytes: int


def _path_from_file_uri(value: str) -> Path | None:
    parsed = urlparse(value)
    if parsed.scheme != "file":
        return None
    raw_path = unquote(parsed.path or "")
    if not raw_path:
        return None
    return Path(raw_path)


def _candidate_pdf_path(line: str, cwd: Path) -> Path | None:
    value = line.strip()
    if not value:
        return None

    candidates: list[Path] = []
    uri_path = _path_from_file_uri(value)
    if uri_path is not None:
        candidates.append(uri_path)

    candidates.append(Path(value))
    candidates.append(Path(value.strip("\"'")))
    try:
        tokens = shlex.split(value)
        if len(tokens) == 1:
            candidates.append(Path(tokens[0]))
    except ValueError:
        pass

    for candidate in candidates:
        path = candidate.expanduser()
        if not path.is_absolute():
            path = cwd / path
        resolved = path.resolve(strict=False)
        if resolved.is_file() and resolved.suffix.lower() == ".pdf":
            return resolved
    return None


def extract_text_and_pdf_paths(raw_text: str, cwd: Path) -> tuple[str, list[Path]]:
    text_lines: list[str] = []
    pdf_paths: list[Path] = []
    seen: set[str] = set()

    for line in raw_text.splitlines():
        maybe_pdf = _candidate_pdf_path(line=line, cwd=cwd)
        if maybe_pdf is None:
            if line.strip():
                text_lines.append(line)
            continue

        marker = str(maybe_pdf)
        if marker not in seen:
            seen.add(marker)
            pdf_paths.append(maybe_pdf)

    return "\n".join(text_lines).strip(), pdf_paths


def stage_pdf_uploads(pdf_paths: list[Path], provider: Provider, base_dir: Path) -> list[UploadedPDF]:
    output_dir = base_dir / provider.value
    output_dir.mkdir(parents=True, exist_ok=True)

    uploaded: list[UploadedPDF] = []
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for idx, path in enumerate(pdf_paths, start=1):
        safe_name = path.name.replace("/", "_")
        staged = output_dir / f"{stamp}_{idx:02d}_{safe_name}"
        counter = 1
        while staged.exists():
            staged = output_dir / f"{stamp}_{idx:02d}_{counter}_{safe_name}"
            counter += 1
        try:
            shutil.copy2(path, staged)
        except OSError:
            continue
        uploaded.append(
            UploadedPDF(
                original_path=path,
                staged_path=staged,
                size_bytes=staged.stat().st_size,
            )
        )
    return uploaded
