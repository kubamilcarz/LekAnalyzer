from __future__ import annotations

from domain import AIResponseRow
from infrastructure.ai_clients import (
    _OPENAI_STRUCTURED_TOOL_NAME,
    _extract_claude_structured_rows,
    _extract_gemini_structured_rows,
    _extract_openai_tool_rows,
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


def test_extract_gemini_structured_rows_returns_none_without_function_call() -> None:
    response = _Obj(candidates=[_Obj(content=_Obj(parts=[_Obj(text='{"rows":[]}')]))])

    assert _extract_gemini_structured_rows(response) is None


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


def test_extract_claude_structured_rows_reports_missing_tool() -> None:
    response = _Obj(content=[_Obj(type="text", text="No tool call")], stop_reason="end_turn")

    rows, error = _extract_claude_structured_rows(response)

    assert rows is None
    assert error is not None
    assert "required tool call" in error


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
