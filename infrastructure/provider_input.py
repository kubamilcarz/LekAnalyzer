from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
import shlex
import shutil
from urllib.parse import unquote, urlparse

from domain import PayloadExtractionResult, Provider, UploadFailure, UploadedAttachment

_SUPPORTED_ATTACHMENT_SUFFIXES = {".pdf", ".doc", ".docx"}
_ATTACHMENT_SUFFIX_PATTERN = r"(?:pdf|docx|doc)"
_ABSOLUTE_PATH_FRAGMENT_RE = re.compile(
    rf"/[^\n\r\t\"'<>|]*?\.{_ATTACHMENT_SUFFIX_PATTERN}",
    re.IGNORECASE,
)
_FILE_URI_FRAGMENT_RE = re.compile(
    rf"file://[^\n\r\t\"'<>|]*?\.{_ATTACHMENT_SUFFIX_PATTERN}",
    re.IGNORECASE,
)


def _path_from_file_uri(value: str) -> Path | None:
    parsed = urlparse(value)
    if parsed.scheme != "file":
        return None
    raw_path = unquote(parsed.path or "")
    if not raw_path:
        return None
    return Path(raw_path)


def _is_supported_attachment_path(path: Path) -> bool:
    return path.suffix.lower() in _SUPPORTED_ATTACHMENT_SUFFIXES


def _candidate_attachment_path_strings(value: str) -> list[str]:
    candidates: list[str] = [value]
    candidates.append(value.strip("\"'"))
    candidates.extend(fragment.group(0) for fragment in _ABSOLUTE_PATH_FRAGMENT_RE.finditer(value))
    candidates.extend(fragment.group(0) for fragment in _FILE_URI_FRAGMENT_RE.finditer(value))
    try:
        tokens = shlex.split(value)
    except ValueError:
        tokens = value.split()
    candidates.extend(tokens)
    return candidates


def _normalize_candidate_path(raw: str) -> str:
    return raw.strip().strip("\"'").strip("()[]<>{},;")


def _candidate_attachment_paths(line: str, cwd: Path) -> list[Path]:
    value = line.strip()
    if not value:
        return []

    lowered = value.lower()
    if not lowered.startswith("file://") and not any(
        suffix in lowered for suffix in _SUPPORTED_ATTACHMENT_SUFFIXES
    ):
        return []

    resolved_paths: list[Path] = []
    seen: set[str] = set()
    candidates: list[Path] = []
    for raw_candidate in _candidate_attachment_path_strings(value):
        normalized = _normalize_candidate_path(raw_candidate)
        if not normalized:
            continue
        uri_path = _path_from_file_uri(normalized)
        if uri_path is not None:
            candidates.append(uri_path)
            continue
        candidates.append(Path(normalized))

    for candidate in candidates:
        try:
            path = candidate.expanduser()
            if not path.is_absolute():
                path = cwd / path
            resolved = path.resolve(strict=False)
            if resolved.is_file() and _is_supported_attachment_path(resolved):
                marker = str(resolved)
                if marker not in seen:
                    seen.add(marker)
                    resolved_paths.append(resolved)
        except OSError:
            continue
    return resolved_paths


def _looks_like_attachment_reference(line: str) -> bool:
    value = line.strip()
    if not value:
        return False

    normalized = value.strip("\"'")
    try:
        tokens = shlex.split(value)
        if len(tokens) == 1:
            normalized = tokens[0]
    except ValueError:
        pass

    lowered = normalized.lower()
    if lowered.startswith("file://"):
        parsed = urlparse(normalized)
        uri_path = unquote(parsed.path or "").lower()
        return any(uri_path.endswith(suffix) for suffix in _SUPPORTED_ATTACHMENT_SUFFIXES)
    return any(lowered.endswith(suffix) for suffix in _SUPPORTED_ATTACHMENT_SUFFIXES)


class LocalProviderInputAdapter:
    def extract(self, raw_text: str, cwd: Path) -> PayloadExtractionResult:
        attachment_paths: list[Path] = []
        invalid_attachment_references: list[str] = []
        text_lines: list[str] = []
        seen: set[str] = set()

        for line in raw_text.splitlines():
            candidates = _candidate_attachment_paths(line=line, cwd=cwd)
            if candidates:
                for candidate in candidates:
                    marker = str(candidate)
                    if marker not in seen:
                        seen.add(marker)
                        attachment_paths.append(candidate)
                continue

            if _looks_like_attachment_reference(line):
                invalid_attachment_references.append(line.strip())
                continue

            text_lines.append(line)

        return PayloadExtractionResult(
            text_payload="\n".join(text_lines),
            attachment_paths=attachment_paths,
            invalid_attachment_references=invalid_attachment_references,
        )

    def stage(
        self, attachment_paths: list[Path], provider: Provider, base_dir: Path
    ) -> tuple[list[UploadedAttachment], list[UploadFailure]]:
        output_dir = base_dir / provider.value
        output_dir.mkdir(parents=True, exist_ok=True)

        uploaded: list[UploadedAttachment] = []
        failures: list[UploadFailure] = []
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for idx, path in enumerate(attachment_paths, start=1):
            safe_name = path.name.replace("/", "_")
            staged = output_dir / f"{stamp}_{idx:02d}_{safe_name}"
            counter = 1
            while staged.exists():
                staged = output_dir / f"{stamp}_{idx:02d}_{counter}_{safe_name}"
                counter += 1
            try:
                if not _is_supported_attachment_path(path):
                    raise OSError(f"Unsupported attachment type: {path.suffix}")
                shutil.copy2(path, staged)
            except OSError as exc:
                failures.append(UploadFailure(original_path=path, reason=str(exc)))
                continue
            uploaded.append(
                UploadedAttachment(
                    original_path=path,
                    staged_path=staged,
                    size_bytes=staged.stat().st_size,
                )
            )
        return uploaded, failures
