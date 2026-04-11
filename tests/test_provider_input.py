from pathlib import Path

from services.mock_analyzer import Provider
from services.provider_input import extract_text_and_pdf_paths, stage_pdf_uploads


def test_extract_text_and_pdf_paths_detects_dragged_pdf(tmp_path: Path) -> None:
    pdf = tmp_path / "case with space.pdf"
    pdf.write_bytes(b"%PDF-1.4 test")
    escaped = str(pdf).replace(" ", "\\ ")
    raw = f"{escaped}\nQuestion 1\nAnswer 1"

    result = extract_text_and_pdf_paths(raw_text=raw, cwd=tmp_path)

    assert result.text_payload == raw
    assert result.pdf_paths == [pdf.resolve()]
    assert result.invalid_pdf_references == []


def test_extract_text_and_pdf_paths_flags_invalid_pdf_reference(tmp_path: Path) -> None:
    missing_pdf = tmp_path / "missing.pdf"
    raw = f"{missing_pdf}\nQuestion 1\nAnswer 1"

    result = extract_text_and_pdf_paths(raw_text=raw, cwd=tmp_path)

    assert result.text_payload == raw
    assert result.pdf_paths == []
    assert result.invalid_pdf_references == [str(missing_pdf)]


def test_extract_text_and_pdf_paths_keeps_long_non_pdf_lines_as_text(tmp_path: Path) -> None:
    long_line = "30. " + ("bardzo długie pytanie kliniczne " * 80)
    raw = f"{long_line}\nA. odpowiedz"

    result = extract_text_and_pdf_paths(raw_text=raw, cwd=tmp_path)

    assert result.pdf_paths == []
    assert result.invalid_pdf_references == []
    assert result.text_payload == raw


def test_extract_text_and_pdf_paths_handles_too_long_pdf_candidate(tmp_path: Path) -> None:
    too_long_pdf = "a" * 300 + ".pdf"

    result = extract_text_and_pdf_paths(raw_text=too_long_pdf, cwd=tmp_path)

    assert result.pdf_paths == []
    assert result.invalid_pdf_references == [too_long_pdf]
    assert result.text_payload == too_long_pdf


def test_stage_pdf_uploads_copies_pdf(tmp_path: Path) -> None:
    pdf = tmp_path / "source.pdf"
    payload = b"%PDF-1.4 mock"
    pdf.write_bytes(payload)

    uploads, failures = stage_pdf_uploads(
        pdf_paths=[pdf.resolve()],
        provider=Provider.GPT,
        base_dir=tmp_path / "uploads",
    )

    assert failures == []
    assert len(uploads) == 1
    uploaded = uploads[0]
    assert uploaded.original_path == pdf.resolve()
    assert uploaded.staged_path.exists()
    assert uploaded.staged_path.read_bytes() == payload
    assert uploaded.staged_path.parent.name == "gpt"


def test_stage_pdf_uploads_reports_copy_failures(tmp_path: Path) -> None:
    missing_pdf = tmp_path / "missing.pdf"
    uploads, failures = stage_pdf_uploads(
        pdf_paths=[missing_pdf],
        provider=Provider.CLAUDE,
        base_dir=tmp_path / "uploads",
    )

    assert uploads == []
    assert len(failures) == 1
    assert failures[0].original_path == missing_pdf
