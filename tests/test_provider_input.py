from pathlib import Path

from services.mock_analyzer import Provider
from services.provider_input import (
    extract_text_and_attachment_paths,
    stage_attachment_uploads,
)


def test_extract_text_and_attachment_paths_detects_dragged_pdf(tmp_path: Path) -> None:
    pdf = tmp_path / "case with space.pdf"
    pdf.write_bytes(b"%PDF-1.4 test")
    escaped = str(pdf).replace(" ", "\\ ")
    raw = f"{escaped}\nQuestion 1\nAnswer 1"

    result = extract_text_and_attachment_paths(raw_text=raw, cwd=tmp_path)

    assert result.text_payload == "Question 1\nAnswer 1"
    assert result.attachment_paths == [pdf.resolve()]
    assert result.invalid_attachment_references == []


def test_extract_text_and_attachment_paths_detects_docx(tmp_path: Path) -> None:
    docx = tmp_path / "lek-case.docx"
    docx.write_bytes(b"PK mock docx")

    result = extract_text_and_attachment_paths(raw_text=str(docx), cwd=tmp_path)

    assert result.text_payload == ""
    assert result.attachment_paths == [docx.resolve()]
    assert result.invalid_attachment_references == []


def test_extract_text_and_attachment_paths_accepts_single_quoted_path(tmp_path: Path) -> None:
    docx = tmp_path / "quoted.docx"
    docx.write_bytes(b"PK mock docx")

    result = extract_text_and_attachment_paths(raw_text=f"'{docx}'", cwd=tmp_path)

    assert result.text_payload == ""
    assert result.attachment_paths == [docx.resolve()]
    assert result.invalid_attachment_references == []


def test_extract_text_and_attachment_paths_detects_multiple_paths_on_one_line(
    tmp_path: Path,
) -> None:
    first = tmp_path / "a.docx"
    second = tmp_path / "b.pdf"
    first.write_bytes(b"PK mock docx")
    second.write_bytes(b"%PDF-1.4 mock")
    raw = f"{first} {second}"

    result = extract_text_and_attachment_paths(raw_text=raw, cwd=tmp_path)

    assert result.text_payload == ""
    assert result.attachment_paths == [first.resolve(), second.resolve()]
    assert result.invalid_attachment_references == []


def test_extract_text_and_attachment_paths_detects_absolute_path_inside_noise(
    tmp_path: Path,
) -> None:
    docx = tmp_path / "wiosna2026 podzial.docx"
    docx.write_bytes(b"PK mock docx")
    raw = f"pasted this full docx{docx.resolve()} from finder"

    result = extract_text_and_attachment_paths(raw_text=raw, cwd=tmp_path)

    assert result.text_payload == ""
    assert result.attachment_paths == [docx.resolve()]
    assert result.invalid_attachment_references == []


def test_extract_text_and_attachment_paths_detects_escaped_space_path_inside_noise(
    tmp_path: Path,
) -> None:
    pdf = tmp_path / "wiosna 2026.pdf"
    pdf.write_bytes(b"%PDF-1.4 mock")
    escaped = str(pdf.resolve()).replace(" ", "\\ ")
    raw = f"drop event: {escaped} processed"

    result = extract_text_and_attachment_paths(raw_text=raw, cwd=tmp_path)

    assert result.text_payload == ""
    assert result.attachment_paths == [pdf.resolve()]
    assert result.invalid_attachment_references == []


def test_extract_text_and_attachment_paths_flags_invalid_attachment_reference(
    tmp_path: Path,
) -> None:
    missing_doc = tmp_path / "missing.doc"
    raw = f"{missing_doc}\nQuestion 1\nAnswer 1"

    result = extract_text_and_attachment_paths(raw_text=raw, cwd=tmp_path)

    assert result.text_payload == "Question 1\nAnswer 1"
    assert result.attachment_paths == []
    assert result.invalid_attachment_references == [str(missing_doc)]


def test_extract_text_and_attachment_paths_keeps_long_non_attachment_lines(
    tmp_path: Path,
) -> None:
    long_line = "30. " + ("bardzo długie pytanie kliniczne " * 80)
    raw = f"{long_line}\nA. odpowiedz"

    result = extract_text_and_attachment_paths(raw_text=raw, cwd=tmp_path)

    assert result.attachment_paths == []
    assert result.invalid_attachment_references == []
    assert result.text_payload == raw


def test_extract_text_and_attachment_paths_strips_invalid_attachment_candidate(
    tmp_path: Path,
) -> None:
    too_long_docx = "a" * 300 + ".docx"

    result = extract_text_and_attachment_paths(raw_text=too_long_docx, cwd=tmp_path)

    assert result.attachment_paths == []
    assert result.invalid_attachment_references == [too_long_docx]
    assert result.text_payload == ""


def test_stage_attachment_uploads_copies_docx(tmp_path: Path) -> None:
    docx = tmp_path / "source.docx"
    payload = b"PK docx mock"
    docx.write_bytes(payload)

    uploads, failures = stage_attachment_uploads(
        attachment_paths=[docx.resolve()],
        provider=Provider.GPT,
        base_dir=tmp_path / "uploads",
    )

    assert failures == []
    assert len(uploads) == 1
    uploaded = uploads[0]
    assert uploaded.original_path == docx.resolve()
    assert uploaded.staged_path.exists()
    assert uploaded.staged_path.read_bytes() == payload
    assert uploaded.staged_path.parent.name == "gpt"


def test_stage_attachment_uploads_reports_copy_failures(tmp_path: Path) -> None:
    missing_pdf = tmp_path / "missing.pdf"
    uploads, failures = stage_attachment_uploads(
        attachment_paths=[missing_pdf],
        provider=Provider.CLAUDE,
        base_dir=tmp_path / "uploads",
    )

    assert uploads == []
    assert len(failures) == 1
    assert failures[0].original_path == missing_pdf
