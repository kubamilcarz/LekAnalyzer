from __future__ import annotations

from domain import AIResponseRow
from infrastructure.ai_clients import _OPENAI_STRUCTURED_TOOL_NAME, _extract_openai_tool_rows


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
