from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
from typing import Any

from domain import (
    AIError,
    AIErrorKind,
    AIMessage,
    AIRequest,
    AIResponse,
    AIResponseRow,
    MessageRole,
    Provider,
)

_DEFAULT_OPENAI_MODEL = "gpt-5.4-2026-03-05"
_DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"
_DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-5-20250929"
_STRUCTURED_TOOL_NAME = "submit_analysis_rows"
_OPENAI_STRUCTURED_TOOL_NAME = _STRUCTURED_TOOL_NAME
_ANSWER_FIELD_PATTERN = r"^[A-D]\.\s.+$"
_ANSWER_FIELD_RE = re.compile(_ANSWER_FIELD_PATTERN)
_STRUCTURED_ROWS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "rows": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "question": {"type": "string"},
                    "answer": {
                        "type": "string",
                        "pattern": _ANSWER_FIELD_PATTERN,
                        "description": "Selected option copied verbatim in format: LETTER. Answer",
                    },
                    "probability": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["question", "answer", "probability", "reason"],
            },
        }
    },
    "required": ["rows"],
}
_OPENAI_STRUCTURED_TOOL = {
    "type": "function",
    "name": _STRUCTURED_TOOL_NAME,
    "description": "Return extracted LEK analysis rows in strict structured format.",
    "parameters": _STRUCTURED_ROWS_SCHEMA,
    "strict": True,
}
_ANTHROPIC_STRUCTURED_TOOL = {
    "name": _STRUCTURED_TOOL_NAME,
    "description": "Return extracted LEK analysis rows in strict structured format.",
    "input_schema": _STRUCTURED_ROWS_SCHEMA,
    "strict": True,
}


def _missing_dependency_error(package: str) -> AIError:
    return AIError(
        kind=AIErrorKind.VALIDATION,
        message=(
            f"Missing dependency: {package}. Install project dependencies to enable this provider."
        ),
    )


def _missing_key_error(provider: Provider, key_name: str) -> AIError:
    return AIError(
        kind=AIErrorKind.AUTH,
        message=f"Missing API key for {provider.value}: set environment variable {key_name}.",
    )


def _map_provider_error(exc: Exception) -> AIError:
    text = str(exc).lower()
    cls = exc.__class__.__name__.lower()
    if "rate" in text and "limit" in text:
        return AIError(kind=AIErrorKind.RATE_LIMIT, message=str(exc))
    if "rate" in cls and "limit" in cls:
        return AIError(kind=AIErrorKind.RATE_LIMIT, message=str(exc))
    if "auth" in text or "api key" in text or "unauthorized" in text:
        return AIError(kind=AIErrorKind.AUTH, message=str(exc))
    if "auth" in cls:
        return AIError(kind=AIErrorKind.AUTH, message=str(exc))
    if "invalid" in text or "validation" in text:
        return AIError(kind=AIErrorKind.VALIDATION, message=str(exc))
    return AIError(kind=AIErrorKind.TRANSPORT, message=str(exc))


def _as_nonempty_text(value: Any) -> str | None:
    if isinstance(value, str):
        text = value.strip()
        return text if text else None
    return None


def _resolve_model(env_name: str, default_value: str) -> str:
    return (os.getenv(env_name) or default_value).strip()


def _read_api_key(primary: str, *aliases: str) -> str:
    for name in (primary, *aliases):
        value = (os.getenv(name) or "").strip()
        if value:
            return value
    return ""


class OpenAIClientAdapter:
    def __init__(self) -> None:
        self._api_key_env = "OPENAI_API_KEY"
        self._model_env = "OPENAI_MODEL"

    def send_messages(self, request: AIRequest) -> tuple[AIResponse | None, AIError | None]:
        api_key = _read_api_key(self._api_key_env)
        if not api_key:
            return None, _missing_key_error(request.provider, self._api_key_env)

        try:
            from openai import OpenAI
        except ImportError:
            return None, _missing_dependency_error("openai")

        model = _resolve_model(self._model_env, _DEFAULT_OPENAI_MODEL)
        client = OpenAI(api_key=api_key)
        try:
            input_payload = _build_openai_input(request=request, client=client)
            response = client.responses.create(
                model=model,
                input=input_payload,
                tools=[_OPENAI_STRUCTURED_TOOL],
                tool_choice={"type": "function", "name": _STRUCTURED_TOOL_NAME},
            )
            structured_rows = _extract_openai_tool_rows(response)
            text = _extract_openai_text(response)
        except Exception as exc:  # pragma: no cover - exercised via adapter integration
            return None, _map_provider_error(exc)

        if structured_rows is None:
            return None, AIError(
                kind=AIErrorKind.VALIDATION,
                message=f"{request.provider.value} did not return structured tool rows.",
            )
        return AIResponse(text=text or "", rows=structured_rows), None


def _build_openai_input(request: AIRequest, client: Any) -> list[dict[str, Any]]:
    input_payload: list[dict[str, Any]] = []
    if request.system_prompt.strip():
        input_payload.append(
            {
                "role": "system",
                "content": [{"type": "input_text", "text": request.system_prompt.strip()}],
            }
        )

    for message in request.messages:
        if message.role is MessageRole.SYSTEM:
            continue
        role = _openai_role(message.role)
        text = message.text.strip()
        if not text:
            continue
        input_payload.append({"role": role, "content": [{"type": "input_text", "text": text}]})

    file_blocks: list[dict[str, str]] = []
    for file_path in request.file_paths:
        if not file_path.exists():
            continue
        with file_path.open("rb") as handle:
            uploaded = client.files.create(file=handle, purpose="user_data")
        file_id = getattr(uploaded, "id", None)
        if not file_id:
            continue
        file_blocks.append({"type": "input_file", "file_id": str(file_id)})

    if file_blocks:
        input_payload.append({"role": "user", "content": file_blocks})

    return input_payload


def _openai_role(role: MessageRole) -> str:
    if role is MessageRole.ASSISTANT:
        return "assistant"
    if role is MessageRole.SYSTEM:
        return "system"
    return "user"


def _extract_openai_text(response: Any) -> str | None:
    direct_text = _as_nonempty_text(getattr(response, "output_text", None))
    if direct_text is not None:
        return direct_text

    chunks: list[str] = []
    output = getattr(response, "output", None) or []
    for item in output:
        for content in getattr(item, "content", None) or []:
            maybe_text = _as_nonempty_text(getattr(content, "text", None))
            if maybe_text is not None:
                chunks.append(maybe_text)
    if not chunks:
        return None
    return "\n".join(chunks)


def _extract_openai_tool_rows(response: Any) -> list[AIResponseRow] | None:
    output = _as_sequence(_read_field(response, "output"))
    for item in output:
        extracted = _extract_rows_from_tool_call(item)
        if extracted is not None:
            return extracted
        for content in _as_sequence(_read_field(item, "content")):
            extracted = _extract_rows_from_tool_call(content)
            if extracted is not None:
                return extracted
    return None


def _extract_rows_from_tool_call(candidate: Any) -> list[AIResponseRow] | None:
    name = _tool_name(candidate)
    if name != _STRUCTURED_TOOL_NAME:
        return None
    arguments = _tool_arguments(candidate)
    payload = _parse_json_object(arguments)
    if payload is None:
        return None
    return _rows_from_payload(payload)


def _tool_name(candidate: Any) -> str:
    direct = _as_nonempty_text(_read_field(candidate, "name"))
    if direct is not None:
        return direct
    direct = _as_nonempty_text(_read_field(candidate, "function_name"))
    if direct is not None:
        return direct
    function_obj = _read_field(candidate, "function")
    nested = _as_nonempty_text(_read_field(function_obj, "name"))
    return nested or ""


def _tool_arguments(candidate: Any) -> Any:
    direct = _read_field(candidate, "arguments")
    if direct is not None:
        return direct
    direct = _read_field(candidate, "args")
    if direct is not None:
        return direct
    direct = _read_field(candidate, "input")
    if direct is not None:
        return direct
    function_obj = _read_field(candidate, "function")
    nested = _read_field(function_obj, "arguments")
    if nested is not None:
        return nested
    return _read_field(function_obj, "args")


def _parse_json_object(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    return parsed


def _rows_from_payload(payload: Any) -> list[AIResponseRow] | None:
    if isinstance(payload, dict):
        rows_payload = payload.get("rows")
    elif isinstance(payload, list):
        rows_payload = payload
    else:
        return None
    if not isinstance(rows_payload, list):
        return None

    rows: list[AIResponseRow] = []
    for item in rows_payload:
        if not isinstance(item, dict):
            return None
        question = _required_text_field(item.get("question"))
        answer = _required_text_field(item.get("answer"))
        reason_value = _required_text_field(item.get("reason"))
        if question is None or answer is None or reason_value is None:
            return None
        reason = reason_value.strip()
        probability = _parse_probability_number(item.get("probability"))
        if probability is None or not reason or not _is_letter_answer(answer):
            return None
        rows.append(
            AIResponseRow(
                question=question,
                answer=answer,
                probability=probability,
                reason=reason,
            )
        )
    return rows


def _required_text_field(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    if not value.strip():
        return None
    return value


def _is_letter_answer(value: str) -> bool:
    return _ANSWER_FIELD_RE.match(value) is not None


def _parse_probability_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        numeric = float(value)
    elif isinstance(value, str):
        text = value.strip().removesuffix("%")
        if not text:
            return None
        try:
            numeric = float(text)
        except ValueError:
            return None
    else:
        return None
    if numeric < 0 or numeric > 100:
        return None
    return numeric


def _read_field(value: Any, field: str) -> Any:
    if isinstance(value, dict):
        return value.get(field)
    return getattr(value, field, None)


def _as_sequence(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    return []


class GeminiClientAdapter:
    def __init__(self) -> None:
        self._api_key_env = "GEMINI_API_KEY"
        self._model_env = "GEMINI_MODEL"

    def send_messages(self, request: AIRequest) -> tuple[AIResponse | None, AIError | None]:
        api_key = _read_api_key(self._api_key_env)
        if not api_key:
            return None, _missing_key_error(request.provider, self._api_key_env)

        try:
            from google import genai
            from google.genai import types
        except ImportError:
            return None, _missing_dependency_error("google-genai")

        model = _resolve_model(self._model_env, _DEFAULT_GEMINI_MODEL)
        client = genai.Client(api_key=api_key)
        try:
            contents: list[Any] = []
            for message in request.messages:
                if message.role is MessageRole.SYSTEM:
                    continue
                text = message.text.strip()
                if not text:
                    continue
                contents.append(
                    types.Content(
                        role=_gemini_role(message.role),
                        parts=[types.Part(text=text)],
                    )
                )

            for file_path in request.file_paths:
                if file_path.exists():
                    uploaded = client.files.upload(file=str(file_path))
                    contents.append(uploaded)

            config_kwargs: dict[str, Any] = {
                "tools": [_gemini_structured_tool(types)],
                "tool_config": types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode="ANY",
                        allowed_function_names=[_STRUCTURED_TOOL_NAME],
                    )
                ),
            }
            if request.system_prompt.strip():
                config_kwargs["system_instruction"] = request.system_prompt.strip()
            config = types.GenerateContentConfig(**config_kwargs)

            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            structured_rows = _extract_gemini_structured_rows(response)
            text = _extract_gemini_text(response)
        except Exception as exc:  # pragma: no cover - exercised via adapter integration
            return None, _map_provider_error(exc)

        if structured_rows is None:
            return None, AIError(
                kind=AIErrorKind.VALIDATION,
                message=f"{request.provider.value} did not return structured tool rows.",
            )
        return AIResponse(text=text or "", rows=structured_rows), None


def _gemini_structured_tool(types: Any) -> Any:
    return types.Tool(
        functionDeclarations=[
            types.FunctionDeclaration(
                name=_STRUCTURED_TOOL_NAME,
                description="Return extracted LEK analysis rows in strict structured format.",
                parametersJsonSchema=_STRUCTURED_ROWS_SCHEMA,
            )
        ]
    )


def _gemini_role(role: MessageRole) -> str:
    if role is MessageRole.ASSISTANT:
        return "model"
    return "user"


def _extract_gemini_text(response: Any) -> str | None:
    direct_text = _as_nonempty_text(getattr(response, "text", None))
    if direct_text is not None:
        return direct_text

    chunks: list[str] = []
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            maybe_text = _as_nonempty_text(getattr(part, "text", None))
            if maybe_text is not None:
                chunks.append(maybe_text)
    if not chunks:
        return None
    return "\n".join(chunks)


def _extract_gemini_structured_rows(response: Any) -> list[AIResponseRow] | None:
    candidates = _as_sequence(_read_field(response, "candidates"))
    for candidate in candidates:
        content = _read_field(candidate, "content")
        parts = _as_sequence(_read_field(content, "parts"))
        for part in parts:
            function_call = _read_field(part, "function_call")
            if function_call is None:
                function_call = _read_field(part, "functionCall")
            rows = _extract_rows_from_tool_call(function_call)
            if rows is not None:
                return rows
    return None


class ClaudeClientAdapter:
    def __init__(self) -> None:
        self._api_key_env = "ANTHROPIC_API_KEY"
        self._api_key_alias_env = "CLAUDE_API_KEY"
        self._model_env = "CLAUDE_MODEL"

    def send_messages(self, request: AIRequest) -> tuple[AIResponse | None, AIError | None]:
        api_key = _read_api_key(self._api_key_env, self._api_key_alias_env)
        if not api_key:
            return None, _missing_key_error(request.provider, self._api_key_env)

        try:
            from anthropic import Anthropic
        except ImportError:
            return None, _missing_dependency_error("anthropic")

        model = _resolve_model(self._model_env, _DEFAULT_CLAUDE_MODEL)
        client = Anthropic(api_key=api_key)
        try:
            messages = _build_claude_messages(request.messages, request.file_paths)
            response = client.messages.create(
                model=model,
                system=request.system_prompt.strip(),
                max_tokens=2048,
                messages=messages,
                tools=[_ANTHROPIC_STRUCTURED_TOOL],
                tool_choice={
                    "type": "tool",
                    "name": _STRUCTURED_TOOL_NAME,
                    "disable_parallel_tool_use": True,
                },
            )
            structured_rows = _extract_claude_structured_rows(response)
            text = _extract_claude_text(response)
        except Exception as exc:  # pragma: no cover - exercised via adapter integration
            return None, _map_provider_error(exc)

        if structured_rows is None:
            return None, AIError(
                kind=AIErrorKind.VALIDATION,
                message=f"{request.provider.value} did not return structured tool rows.",
            )
        return AIResponse(text=text or "", rows=structured_rows), None


def _build_claude_messages(
    messages: list[AIMessage], file_paths: list[Path]
) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for message in messages:
        if message.role is MessageRole.SYSTEM:
            continue
        text = message.text.strip()
        if not text:
            continue
        payload.append(
            {
                "role": "assistant" if message.role is MessageRole.ASSISTANT else "user",
                "content": [{"type": "text", "text": text}],
            }
        )

    document_blocks: list[dict[str, Any]] = []
    for path in file_paths:
        if not path.exists():
            continue
        payload_bytes = path.read_bytes()
        document_blocks.append(
            {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": base64.b64encode(payload_bytes).decode("utf-8"),
                },
            }
        )

    if document_blocks:
        if payload and payload[-1]["role"] == "user":
            payload[-1]["content"].extend(document_blocks)
        else:
            payload.append({"role": "user", "content": document_blocks})

    if payload:
        return payload
    return [{"role": "user", "content": [{"type": "text", "text": "Analyze the input."}]}]


def _extract_claude_text(response: Any) -> str | None:
    chunks: list[str] = []
    for item in getattr(response, "content", None) or []:
        if getattr(item, "type", None) != "text":
            continue
        maybe_text = _as_nonempty_text(getattr(item, "text", None))
        if maybe_text is not None:
            chunks.append(maybe_text)
    if not chunks:
        return None
    return "\n".join(chunks)


def _extract_claude_structured_rows(response: Any) -> list[AIResponseRow] | None:
    for item in _as_sequence(_read_field(response, "content")):
        rows = _extract_rows_from_tool_call(item)
        if rows is not None:
            return rows
    return None


class MultiProviderAIClientAdapter:
    def __init__(self) -> None:
        self._openai = OpenAIClientAdapter()
        self._gemini = GeminiClientAdapter()
        self._claude = ClaudeClientAdapter()

    def send_messages(self, request: AIRequest) -> tuple[AIResponse | None, AIError | None]:
        if request.provider is Provider.GPT:
            response, error = self._openai.send_messages(request)
        elif request.provider is Provider.GEMINI:
            response, error = self._gemini.send_messages(request)
        elif request.provider is Provider.CLAUDE:
            response, error = self._claude.send_messages(request)
        else:
            return None, AIError(
                kind=AIErrorKind.VALIDATION,
                message=f"Unsupported provider: {request.provider.value}",
            )

        if error is not None:
            return None, error

        if response is None:
            return None, AIError(
                kind=AIErrorKind.UNKNOWN,
                message=f"{request.provider.value} returned empty response.",
            )
        return response, None
