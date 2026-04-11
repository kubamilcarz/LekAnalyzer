from __future__ import annotations

from pathlib import Path

from domain import AIMessage, AIResponseRow, MessageRole
from infrastructure.ai_clients import (
    _CLAUDE_FILES_API_BETA,
    _OPENAI_STRUCTURED_TOOL_NAME,
    _build_claude_max_tokens_retry_instruction,
    _build_claude_messages,
    _create_claude_message,
    _extract_claude_structured_rows,
    _extract_gemini_structured_rows,
    _extract_openai_tool_rows,
    _gemini_media_type_for_path,
    _gemini_uploaded_file_reference,
    _next_claude_retry_max_tokens,
    _retry_claude_on_max_tokens,
    _upload_gemini_file_references,
    _upload_claude_file_ids,
    _rows_from_payload,
)


class _Obj:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


def test_extract_openai_tool_rows_from_direct_function_call() -> None:
    response = _Obj(
        output=[
            _Obj(
                type="function_call",
                name=_OPENAI_STRUCTURED_TOOL_NAME,
                arguments='{"rows":[{"question":"Q1","answer":"A. Option A","probability":87.5,"reason":"Clinical rationale"}]}',
            )
        ]
    )

    rows = _extract_openai_tool_rows(response)

    assert rows == [
        AIResponseRow(
            question="Q1",
            answer="A. Option A",
            probability=87.5,
            reason="Clinical rationale",
        )
    ]


def test_extract_openai_tool_rows_from_nested_function_payload() -> None:
    response = _Obj(
        output=[
            _Obj(
                type="message",
                content=[
                    _Obj(
                        function=_Obj(name=_OPENAI_STRUCTURED_TOOL_NAME, arguments={
                            "rows": [
                                {
                                    "question": "Q2",
                                    "answer": "B. Option B",
                                    "probability": 55,
                                    "reason": "Short reason",
                                }
                            ]
                        }),
                    )
                ],
            )
        ]
    )

    rows = _extract_openai_tool_rows(response)

    assert rows == [
        AIResponseRow(
            question="Q2",
            answer="B. Option B",
            probability=55.0,
            reason="Short reason",
        )
    ]


def test_extract_openai_tool_rows_merges_multiple_function_calls() -> None:
    response = _Obj(
        output=[
            _Obj(
                type="function_call",
                name=_OPENAI_STRUCTURED_TOOL_NAME,
                arguments='{"rows":[{"question":"Q1","answer":"A. Option A","probability":70,"reason":"R1"}]}',
            ),
            _Obj(
                type="function_call",
                name=_OPENAI_STRUCTURED_TOOL_NAME,
                arguments='{"rows":[{"question":"Q2","answer":"B. Option B","probability":80,"reason":"R2"}]}',
            ),
        ]
    )

    rows = _extract_openai_tool_rows(response)

    assert rows == [
        AIResponseRow(question="Q1", answer="A. Option A", probability=70.0, reason="R1"),
        AIResponseRow(question="Q2", answer="B. Option B", probability=80.0, reason="R2"),
    ]


def test_extract_openai_tool_rows_returns_none_for_invalid_payload() -> None:
    response = _Obj(
        output=[
            _Obj(
                type="function_call",
                name=_OPENAI_STRUCTURED_TOOL_NAME,
                arguments='{"rows":[{"question":"Q1","answer":"A. Option A","probability":101,"reason":"oops"}]}',
            )
        ]
    )

    assert _extract_openai_tool_rows(response) is None


def test_extract_openai_tool_rows_accepts_valid_empty_rows_payload() -> None:
    response = _Obj(
        output=[
            _Obj(
                type="function_call",
                name=_OPENAI_STRUCTURED_TOOL_NAME,
                arguments='{"rows":[]}',
            )
        ]
    )

    rows = _extract_openai_tool_rows(response)

    assert rows == []


def test_rows_from_payload_supports_wrapped_rows_structure() -> None:
    payload = {
        "rows": [
            {
                "question": "Q3",
                "answer": "C. Option C",
                "probability": 42.5,
                "reason": "Reason text",
            }
        ]
    }

    rows = _rows_from_payload(payload)

    assert rows == [
        AIResponseRow(
            question="Q3",
            answer="C. Option C",
            probability=42.5,
            reason="Reason text",
        )
    ]


def test_extract_gemini_structured_rows_from_function_call_args() -> None:
    response = _Obj(
        candidates=[
            _Obj(
                content=_Obj(
                    parts=[
                        _Obj(
                            function_call=_Obj(
                                name=_OPENAI_STRUCTURED_TOOL_NAME,
                                args={
                                    "rows": [
                                        {
                                            "question": "Q4",
                                            "answer": "D. Option D",
                                            "probability": 88,
                                            "reason": "From function call",
                                        }
                                    ]
                                },
                            )
                        )
                    ]
                )
            )
        ]
    )

    rows = _extract_gemini_structured_rows(response)

    assert rows == [
        AIResponseRow(
            question="Q4",
            answer="D. Option D",
            probability=88.0,
            reason="From function call",
        )
    ]


def test_extract_gemini_structured_rows_merges_multiple_function_calls() -> None:
    response = _Obj(
        candidates=[
            _Obj(
                content=_Obj(
                    parts=[
                        _Obj(
                            function_call=_Obj(
                                name=_OPENAI_STRUCTURED_TOOL_NAME,
                                args={
                                    "rows": [
                                        {
                                            "question": "Q4A",
                                            "answer": "A. Option A",
                                            "probability": 61,
                                            "reason": "R1",
                                        }
                                    ]
                                },
                            )
                        ),
                        _Obj(
                            function_call=_Obj(
                                name=_OPENAI_STRUCTURED_TOOL_NAME,
                                args={
                                    "rows": [
                                        {
                                            "question": "Q4B",
                                            "answer": "B. Option B",
                                            "probability": 62,
                                            "reason": "R2",
                                        }
                                    ]
                                },
                            )
                        ),
                    ]
                )
            )
        ]
    )

    rows = _extract_gemini_structured_rows(response)

    assert rows == [
        AIResponseRow(question="Q4A", answer="A. Option A", probability=61.0, reason="R1"),
        AIResponseRow(question="Q4B", answer="B. Option B", probability=62.0, reason="R2"),
    ]


def test_extract_gemini_structured_rows_returns_none_without_function_call() -> None:
    response = _Obj(candidates=[_Obj(content=_Obj(parts=[_Obj(text='{"rows":[]}')]))])

    assert _extract_gemini_structured_rows(response) is None


def test_extract_gemini_structured_rows_accepts_valid_empty_rows_payload() -> None:
    response = _Obj(
        candidates=[
            _Obj(
                content=_Obj(
                    parts=[
                        _Obj(
                            function_call=_Obj(
                                name=_OPENAI_STRUCTURED_TOOL_NAME,
                                args={"rows": []},
                            )
                        )
                    ]
                )
            )
        ]
    )

    rows = _extract_gemini_structured_rows(response)

    assert rows == []


class _GeminiFilesUploadStub:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.fail_contains: str = ""

    def upload(self, **kwargs):  # type: ignore[no-untyped-def]
        self.calls.append(kwargs)
        file_value = str(kwargs.get("file") or kwargs.get("path") or "")
        if self.fail_contains and self.fail_contains in file_value:
            raise RuntimeError("upload failed")
        index = len(self.calls)
        return _Obj(uri=f"gs://bucket/file-{index}", name=f"files/{index}")


def test_gemini_media_type_for_path_supports_staged_attachment_suffixes(tmp_path: Path) -> None:
    assert _gemini_media_type_for_path(tmp_path / "sample.pdf") == "application/pdf"
    assert _gemini_media_type_for_path(tmp_path / "sample.doc") == "application/msword"
    assert _gemini_media_type_for_path(tmp_path / "sample.docx") == (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    assert _gemini_media_type_for_path(tmp_path / "sample.txt") is None


def test_gemini_uploaded_file_reference_handles_direct_and_nested_shapes() -> None:
    direct = _Obj(uri="gs://bucket/object", name="files/1")
    nested = _Obj(file=_Obj(uri="gs://bucket/nested", name="files/2"))
    invalid = _Obj(foo="bar")

    assert _gemini_uploaded_file_reference(direct) is direct
    assert _gemini_uploaded_file_reference(nested) is nested.file
    assert _gemini_uploaded_file_reference(invalid) is None


def test_upload_gemini_file_references_uploads_supported_existing_files(tmp_path: Path) -> None:
    pdf = tmp_path / "input.pdf"
    pdf.write_bytes(b"%PDF-1.4 mock")
    unsupported = tmp_path / "notes.txt"
    unsupported.write_text("ignore")
    missing = tmp_path / "missing.docx"
    files = _GeminiFilesUploadStub()
    client = _Obj(files=files)

    uploaded = _upload_gemini_file_references(
        client=client,
        file_paths=[pdf, unsupported, missing],
    )

    assert len(uploaded) == 1
    assert len(files.calls) == 1


def test_upload_gemini_file_references_continues_when_one_file_fails(tmp_path: Path) -> None:
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4 bad")
    good = tmp_path / "good.docx"
    good.write_bytes(b"PK mock")
    files = _GeminiFilesUploadStub()
    files.fail_contains = "bad.pdf"
    client = _Obj(files=files)

    uploaded = _upload_gemini_file_references(
        client=client,
        file_paths=[bad, good],
    )

    assert len(uploaded) == 1
    assert str(getattr(uploaded[0], "name", "")).startswith("files/")
    assert len(files.calls) >= 2


def test_extract_claude_structured_rows_from_tool_use_block() -> None:
    response = _Obj(
        content=[
            _Obj(
                type="tool_use",
                name=_OPENAI_STRUCTURED_TOOL_NAME,
                input={
                    "rows": [
                        {
                            "question": "Q6",
                            "answer": "B. Option B",
                            "probability": 64.5,
                            "reason": "Anthropic tool rationale",
                        }
                    ]
                },
            )
        ]
    )

    rows, error = _extract_claude_structured_rows(response)

    assert error is None
    assert rows == [
        AIResponseRow(
            question="Q6",
            answer="B. Option B",
            probability=64.5,
            reason="Anthropic tool rationale",
        )
    ]


def test_extract_claude_structured_rows_merges_multiple_tool_calls() -> None:
    response = _Obj(
        content=[
            _Obj(
                type="tool_use",
                name=_OPENAI_STRUCTURED_TOOL_NAME,
                input={
                    "rows": [
                        {
                            "question": "Q6A",
                            "answer": "A. Option A",
                            "probability": 60,
                            "reason": "R1",
                        }
                    ]
                },
            ),
            _Obj(
                type="tool_use",
                name=_OPENAI_STRUCTURED_TOOL_NAME,
                input={
                    "rows": [
                        {
                            "question": "Q6B",
                            "answer": "B. Option B",
                            "probability": 61,
                            "reason": "R2",
                        }
                    ]
                },
            ),
        ]
    )

    rows, error = _extract_claude_structured_rows(response)

    assert error is None
    assert rows == [
        AIResponseRow(question="Q6A", answer="A. Option A", probability=60.0, reason="R1"),
        AIResponseRow(question="Q6B", answer="B. Option B", probability=61.0, reason="R2"),
    ]


def test_extract_claude_structured_rows_reports_missing_tool() -> None:
    response = _Obj(content=[_Obj(type="text", text="No tool call")], stop_reason="end_turn")

    rows, error = _extract_claude_structured_rows(response)

    assert rows is None
    assert error is not None
    assert "required tool call" in error


def test_extract_claude_structured_rows_accepts_valid_empty_rows_payload() -> None:
    response = _Obj(
        content=[
            _Obj(
                type="tool_use",
                name=_OPENAI_STRUCTURED_TOOL_NAME,
                input={"rows": []},
            )
        ]
    )

    rows, error = _extract_claude_structured_rows(response)

    assert error is None
    assert rows == []


def test_extract_claude_structured_rows_reports_invalid_payload() -> None:
    response = _Obj(
        content=[
            _Obj(
                type="tool_use",
                name=_OPENAI_STRUCTURED_TOOL_NAME,
                input={"rows": [{"question": "Q", "answer": "bad", "probability": 50, "reason": "x"}]},
            )
        ]
    )

    rows, error = _extract_claude_structured_rows(response)

    assert rows is None
    assert error == "required tool call failed schema validation: row #1 answer must be in format 'LETTER. Answer'"


def test_extract_claude_structured_rows_accepts_single_row_object_payload() -> None:
    response = _Obj(
        content=[
            _Obj(
                type="tool_use",
                name=_OPENAI_STRUCTURED_TOOL_NAME,
                input={
                    "rows": {
                        "question": "Q9",
                        "answer": "A. Option A",
                        "probability": 74,
                        "reason": "Rationale",
                    }
                },
            )
        ]
    )

    rows, error = _extract_claude_structured_rows(response)

    assert error is None
    assert rows == [
        AIResponseRow(
            question="Q9",
            answer="A. Option A",
            probability=74.0,
            reason="Rationale",
        )
    ]


def test_extract_claude_structured_rows_skips_invalid_tool_block_when_later_block_is_valid() -> None:
    response = _Obj(
        content=[
            _Obj(
                type="tool_use",
                name=_OPENAI_STRUCTURED_TOOL_NAME,
                input={
                    "rows": [
                        {
                            "question": "Bad row",
                            "answer": "invalid",
                            "probability": 50,
                            "reason": "bad",
                        }
                    ]
                },
            ),
            _Obj(
                type="tool_use",
                name=_OPENAI_STRUCTURED_TOOL_NAME,
                input={
                    "rows": [
                        {
                            "question": "Q10",
                            "answer": "B. Option B",
                            "probability": 82,
                            "reason": "Rationale",
                        }
                    ]
                },
            ),
        ]
    )

    rows, error = _extract_claude_structured_rows(response)

    assert error is None
    assert rows == [
        AIResponseRow(
            question="Q10",
            answer="B. Option B",
            probability=82.0,
            reason="Rationale",
        )
    ]


def test_extract_claude_structured_rows_normalizes_letter_only_answer_using_question_options() -> None:
    response = _Obj(
        content=[
            _Obj(
                type="tool_use",
                name=_OPENAI_STRUCTURED_TOOL_NAME,
                input={
                    "rows": [
                        {
                            "question": "Q?\nA. Option A\nB. Option B\nE. Option E",
                            "answer": "e)",
                            "probability": 81,
                            "reason": "Rationale",
                        }
                    ]
                },
            )
        ]
    )

    rows, error = _extract_claude_structured_rows(response)

    assert error is None
    assert rows == [
        AIResponseRow(
            question="Q?\nA. Option A\nB. Option B\nE. Option E",
            answer="E. Option E",
            probability=81.0,
            reason="Rationale",
        )
    ]


def test_build_claude_messages_uses_uploaded_file_ids() -> None:
    payload = _build_claude_messages(
        messages=[],
        file_ids=["file_pdf", "file_doc", "file_docx"],
    )

    assert len(payload) == 1
    assert payload[0]["role"] == "user"
    content = payload[0]["content"]
    file_ids = [item["source"]["file_id"] for item in content]
    source_types = [item["source"]["type"] for item in content]
    assert file_ids == ["file_pdf", "file_doc", "file_docx"]
    assert source_types == ["file", "file", "file"]


class _ClaudeFilesUploadStub:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def upload(self, **kwargs):  # type: ignore[no-untyped-def]
        self.calls.append(kwargs)
        index = len(self.calls)
        return _Obj(id=f"file_{index}")


class _ClaudeClientStub:
    def __init__(self) -> None:
        self.files = _ClaudeFilesUploadStub()


class _ClaudeMessagesStub:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs):  # type: ignore[no-untyped-def]
        self.calls.append(kwargs)
        betas = kwargs.get("betas")
        extra_headers = kwargs.get("extra_headers")
        beta_enabled = (
            isinstance(betas, list)
            and _CLAUDE_FILES_API_BETA in betas
            or isinstance(extra_headers, dict)
            and extra_headers.get("anthropic-beta") == _CLAUDE_FILES_API_BETA
        )
        if not beta_enabled:
            raise RuntimeError("files api beta not enabled")
        return _Obj(content=[], stop_reason="end_turn")


class _ClaudeMessageClientStub:
    def __init__(self) -> None:
        self.messages = _ClaudeMessagesStub()


def test_upload_claude_file_ids_uploads_supported_existing_attachments(
    tmp_path: Path,
) -> None:
    pdf = tmp_path / "input.pdf"
    pdf.write_bytes(b"%PDF-1.4 mock")
    unsupported = tmp_path / "note.txt"
    unsupported.write_text("ignore me")
    missing = tmp_path / "missing.docx"
    client = _ClaudeClientStub()

    file_ids = _upload_claude_file_ids(
        client=client,
        file_paths=[pdf, unsupported, missing],
    )

    assert file_ids == ["file_1"]
    assert len(client.files.calls) == 1


def test_create_claude_message_enables_files_beta_when_needed() -> None:
    client = _ClaudeMessageClientStub()

    _create_claude_message(
        client=client,
        model="claude-sonnet-4-6",
        system_prompt="sys",
        max_tokens=1024,
        messages=[{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        use_files_beta=True,
    )

    assert len(client.messages.calls) >= 1


def test_extract_openai_tool_rows_rejects_answer_without_letter_prefix() -> None:
    response = _Obj(
        output=[
            _Obj(
                type="function_call",
                name=_OPENAI_STRUCTURED_TOOL_NAME,
                arguments='{"rows":[{"question":"Q7","answer":"Option only","probability":73,"reason":"Rationale"}]}',
            )
        ]
    )

    assert _extract_openai_tool_rows(response) is None


def test_extract_openai_tool_rows_accepts_answer_with_letter_e() -> None:
    response = _Obj(
        output=[
            _Obj(
                type="function_call",
                name=_OPENAI_STRUCTURED_TOOL_NAME,
                arguments='{"rows":[{"question":"Q8","answer":"E. Option E","probability":73,"reason":"Rationale"}]}',
            )
        ]
    )

    rows = _extract_openai_tool_rows(response)

    assert rows == [
        AIResponseRow(
            question="Q8",
            answer="E. Option E",
            probability=73.0,
            reason="Rationale",
        )
    ]


def test_next_claude_retry_max_tokens_grows_and_caps() -> None:
    assert _next_claude_retry_max_tokens(1024) == 2048
    assert _next_claude_retry_max_tokens(9000) == 18000
    assert _next_claude_retry_max_tokens(20000) == 32768


def test_build_claude_max_tokens_retry_instruction_mentions_rows_schema() -> None:
    instruction = _build_claude_max_tokens_retry_instruction(
        parse_error="payload 'rows' must be a list",
        attempt=2,
    )

    assert "Retry attempt 2" in instruction
    assert '{"rows":[...]}' in instruction
    assert "payload 'rows' must be a list" in instruction


def test_retry_claude_on_max_tokens_recovers_rows_on_retry() -> None:
    initial_response = _Obj(
        content=[
            _Obj(
                type="tool_use",
                name=_OPENAI_STRUCTURED_TOOL_NAME,
                input={"rows": {"bad": "shape"}},
            )
        ],
        stop_reason="max_tokens",
    )
    recovered_response = _Obj(
        content=[
            _Obj(
                type="tool_use",
                name=_OPENAI_STRUCTURED_TOOL_NAME,
                input={
                    "rows": [
                        {
                            "question": "Q11",
                            "answer": "A. Option A",
                            "probability": 77,
                            "reason": "Rationale",
                        }
                    ]
                },
            )
        ],
        stop_reason="end_turn",
    )

    calls: list[dict[str, object]] = []

    def _create(**kwargs):  # type: ignore[no-untyped-def]
        calls.append(kwargs)
        return recovered_response

    response, rows, error = _retry_claude_on_max_tokens(
        client=_Obj(),
        model="claude-sonnet-4-6",
        system_prompt="system",
        base_messages=[AIMessage(role=MessageRole.USER, text="payload")],
        file_ids=[],
        initial_response=initial_response,
        initial_parse_error="required tool call failed schema validation: payload 'rows' must be a list",
        initial_max_tokens=1024,
        create_message=_create,
    )

    assert response is recovered_response
    assert error is None
    assert rows == [
        AIResponseRow(
            question="Q11",
            answer="A. Option A",
            probability=77.0,
            reason="Rationale",
        )
    ]
    assert len(calls) == 1
    assert int(calls[0]["max_tokens"]) > 1024
