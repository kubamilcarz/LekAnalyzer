from pathlib import Path

from services.mock_analyzer import Provider
from services.provider_input import extract_text_and_pdf_paths, stage_pdf_uploads


def test_extract_text_and_pdf_paths_detects_dragged_pdf(tmp_path: Path) -> None:
    pdf = tmp_path / "case with space.pdf"
    pdf.write_bytes(b"%PDF-1.4 test")
    escaped = str(pdf).replace(" ", "\\ ")
    raw = f"{escaped}\nQuestion 1\nAnswer 1"

    text, pdf_paths = extract_text_and_pdf_paths(raw_text=raw, cwd=tmp_path)

    assert text == "Question 1\nAnswer 1"
    assert pdf_paths == [pdf.resolve()]


def test_stage_pdf_uploads_copies_pdf(tmp_path: Path) -> None:
    pdf = tmp_path / "source.pdf"
    payload = b"%PDF-1.4 mock"
    pdf.write_bytes(payload)

    uploads = stage_pdf_uploads(
        pdf_paths=[pdf.resolve()],
        provider=Provider.GPT,
        base_dir=tmp_path / "uploads",
    )

    assert len(uploads) == 1
    uploaded = uploads[0]
    assert uploaded.original_path == pdf.resolve()
    assert uploaded.staged_path.exists()
    assert uploaded.staged_path.read_bytes() == payload
    assert uploaded.staged_path.parent.name == "gpt"
