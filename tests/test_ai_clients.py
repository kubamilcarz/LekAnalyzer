from __future__ import annotations

from domain import AIResponseRow
from infrastructure.ai_clients import (
    _OPENAI_STRUCTURED_TOOL_NAME,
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
                arguments='{"rows":[{"question":"Q1","answer":"A","probability":87.5,"reason":"Clinical rationale"}]}',
            )
        ]
    )

    rows = _extract_openai_tool_rows(response)

    assert rows == [
        AIResponseRow(
            question="Q1",
            answer="A",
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
                                    "answer": "B",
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
            answer="B",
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
                arguments='{"rows":[{"question":"Q1","answer":"A","probability":101,"reason":"oops"}]}',
            )
        ]
    )

    assert _extract_openai_tool_rows(response) is None


def test_rows_from_payload_supports_wrapped_rows_structure() -> None:
    payload = {
        "rows": [
            {
                "question": "Q3",
                "answer": "C",
                "probability": 42.5,
                "reason": "Reason text",
            }
        ]
    }

    rows = _rows_from_payload(payload)

    assert rows == [
        AIResponseRow(question="Q3", answer="C", probability=42.5, reason="Reason text")
    ]


def test_extract_gemini_structured_rows_prefers_response_parsed() -> None:
    response = _Obj(
        parsed={
            "rows": [
                {
                    "question": "Q4",
                    "answer": "D",
                    "probability": 88,
                    "reason": "Parsed response",
                }
            ]
        },
        text="",
        candidates=[],
    )

    rows = _extract_gemini_structured_rows(response)

    assert rows == [
        AIResponseRow(
            question="Q4",
            answer="D",
            probability=88.0,
            reason="Parsed response",
        )
    ]


def test_extract_gemini_structured_rows_falls_back_to_text_json() -> None:
    response = _Obj(
        parsed=None,
        text='{"rows":[{"question":"Q5","answer":"A","probability":72.25,"reason":"From text"}]}',
        candidates=[],
    )

    rows = _extract_gemini_structured_rows(response)

    assert rows == [
        AIResponseRow(
            question="Q5",
            answer="A",
            probability=72.25,
            reason="From text",
        )
    ]


def test_extract_gemini_structured_rows_returns_none_for_invalid_rows() -> None:
    response = _Obj(
        parsed={
            "rows": [
                {
                    "question": "Q6",
                    "answer": "B",
                    "probability": 101,
                    "reason": "Invalid probability",
                }
            ]
        },
        text="",
        candidates=[],
    )

    assert _extract_gemini_structured_rows(response) is None
