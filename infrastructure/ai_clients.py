from __future__ import annotations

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
_DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-6"
_DEFAULT_CLAUDE_MAX_TOKENS = 8192
_CLAUDE_MAX_TOKENS_RECOVERY_PASSES = 2
_CLAUDE_MAX_TOKENS_RECOVERY_CAP = 32768
_CLAUDE_FILES_API_BETA = "files-api-2025-04-14"
_STRUCTURED_TOOL_NAME = "submit_analysis_rows"
_OPENAI_STRUCTURED_TOOL_NAME = _STRUCTURED_TOOL_NAME
_GEMINI_MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".doc": "application/msword",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
_CLAUDE_MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".doc": "application/msword",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
_ANSWER_FIELD_PATTERN = r"^[A-Za-z]\.\s.+$"
_ANSWER_FIELD_RE = re.compile(_ANSWER_FIELD_PATTERN)
_ANSWER_WITH_SEPARATOR_RE = re.compile(r"^\s*([A-Za-z])\s*[\.\):\-]\s*(.+?)\s*$")
_ANSWER_WITH_SPACE_RE = re.compile(r"^\s*([A-Za-z])\s+(.+?)\s*$")
_ANSWER_LETTER_ONLY_RE = re.compile(r"^\s*([A-Za-z])\s*[\.\):\-]?\s*$")
_OPTION_LINE_RE = re.compile(r"^\s*([A-Za-z])\s*[\.\):\-]\s*(.+?)\s*$")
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


def _resolve_max_tokens(env_name: str, default_value: int) -> int:
    raw = (os.getenv(env_name) or "").strip()
    if not raw:
        return default_value
    try:
        parsed = int(raw)
    except ValueError:
        return default_value
    if parsed <= 0:
        return default_value
    return parsed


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
    collected_rows: list[AIResponseRow] = []
    saw_target_tool = False
    saw_invalid_target_tool = False
    saw_valid_target_tool = False

    def _collect(candidate: Any) -> None:
        nonlocal saw_target_tool, saw_invalid_target_tool, saw_valid_target_tool
        name = _tool_name(candidate)
        if name != _STRUCTURED_TOOL_NAME:
            return
        saw_target_tool = True
        arguments = _tool_arguments(candidate)
        payload = _parse_json_object(arguments)
        if payload is None:
            saw_invalid_target_tool = True
            return
        rows = _rows_from_payload(payload)
        if rows is None:
            saw_invalid_target_tool = True
            return
        saw_valid_target_tool = True
        collected_rows.extend(rows)

    output = _as_sequence(_read_field(response, "output"))
    for item in output:
        _collect(item)
        for content in _as_sequence(_read_field(item, "content")):
            _collect(content)
    if collected_rows:
        return collected_rows
    if saw_valid_target_tool:
        return []
    if saw_target_tool and saw_invalid_target_tool:
        return None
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
    rows, _ = _rows_from_payload_with_error(payload)
    return rows


def _rows_from_payload_with_error(payload: Any) -> tuple[list[AIResponseRow] | None, str | None]:
    if isinstance(payload, dict):
        if "rows" in payload:
            rows_payload = payload.get("rows")
        elif _looks_like_row_object(payload):
            rows_payload = [payload]
        else:
            rows_payload = None
    elif isinstance(payload, list):
        rows_payload = payload
    else:
        return None, "payload must be an object with 'rows' or a rows list"
    rows_payload = _coerce_rows_payload(rows_payload)
    if not isinstance(rows_payload, list):
        return None, "payload 'rows' must be a list"

    rows: list[AIResponseRow] = []
    for index, item in enumerate(rows_payload, start=1):
        if not isinstance(item, dict):
            return None, f"row #{index} must be an object"
        question = _required_text_field(item.get("question"))
        answer = _required_text_field(item.get("answer"))
        reason_value = _required_text_field(item.get("reason"))
        if question is None or answer is None or reason_value is None:
            if question is None:
                return None, f"row #{index} question is missing"
            if answer is None:
                return None, f"row #{index} answer is missing"
            return None, f"row #{index} reason is missing"
        reason = reason_value.strip()
        probability = _parse_probability_number(item.get("probability"))
        if probability is None:
            return None, f"row #{index} probability must be a number in range 0..100"
        if not reason:
            return None, f"row #{index} reason is missing"
        if not _is_letter_answer(answer):
            return None, f"row #{index} answer must be in format 'LETTER. Answer'"
        rows.append(
            AIResponseRow(
                question=question,
                answer=answer,
                probability=probability,
                reason=reason,
            )
        )
    return rows, None


def _looks_like_row_object(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    required_keys = {"question", "answer", "probability", "reason"}
    return required_keys.issubset(value.keys())


def _coerce_rows_payload(value: Any) -> Any:
    if isinstance(value, list):
        return value
    if not isinstance(value, dict):
        return value

    if _looks_like_row_object(value):
        return [value]

    row_items: list[dict[str, Any]] = []
    numeric_items: list[tuple[int, dict[str, Any]]] = []
    saw_numeric_key = False
    for key, item in value.items():
        if not isinstance(item, dict) or not _looks_like_row_object(item):
            return value
        if isinstance(key, str) and key.isdigit():
            saw_numeric_key = True
            numeric_items.append((int(key), item))
            continue
        row_items.append(item)

    if saw_numeric_key:
        row_items.extend(item for _, item in sorted(numeric_items, key=lambda pair: pair[0]))
    return row_items


def _required_text_field(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    if not value.strip():
        return None
    return value


def _is_letter_answer(value: str) -> bool:
    return _ANSWER_FIELD_RE.match(value) is not None


def _extract_options_from_question(question: str) -> dict[str, str]:
    options: dict[str, str] = {}
    for line in question.splitlines():
        match = _OPTION_LINE_RE.match(line)
        if match is None:
            continue
        letter = match.group(1).upper()
        text = match.group(2).strip()
        if text:
            options[letter] = text
    return options


def _canonicalize_answer(answer: str, options: dict[str, str]) -> str:
    text = answer.strip()
    if not text:
        return answer

    if _is_letter_answer(text):
        return f"{text[0].upper()}. {text[3:].strip()}"

    match = _ANSWER_WITH_SEPARATOR_RE.match(text)
    if match is not None:
        letter = match.group(1).upper()
        body = match.group(2).strip()
        if body:
            return f"{letter}. {body}"

    match = _ANSWER_WITH_SPACE_RE.match(text)
    if match is not None:
        letter = match.group(1).upper()
        body = match.group(2).strip()
        if body:
            return f"{letter}. {body}"

    match = _ANSWER_LETTER_ONLY_RE.match(text)
    if match is not None:
        letter = match.group(1).upper()
        option_text = options.get(letter)
        if option_text:
            return f"{letter}. {option_text}"

    normalized_answer_text = " ".join(text.casefold().split())
    if normalized_answer_text:
        for letter, option_text in options.items():
            normalized_option_text = " ".join(option_text.casefold().split())
            if normalized_answer_text == normalized_option_text:
                return f"{letter}. {option_text}"

    return answer


def _normalize_claude_payload(payload: dict[str, Any]) -> dict[str, Any]:
    rows_payload = payload.get("rows")
    if not isinstance(rows_payload, list):
        return payload

    normalized_rows: list[Any] = []
    for item in rows_payload:
        if not isinstance(item, dict):
            normalized_rows.append(item)
            continue
        normalized_item = dict(item)
        question = normalized_item.get("question")
        answer = normalized_item.get("answer")
        if isinstance(question, str) and isinstance(answer, str):
            options = _extract_options_from_question(question)
            normalized_item["answer"] = _canonicalize_answer(answer, options)
        normalized_rows.append(normalized_item)

    normalized_payload = dict(payload)
    normalized_payload["rows"] = normalized_rows
    return normalized_payload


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

            uploaded_files = _upload_gemini_file_references(
                client=client,
                file_paths=request.file_paths,
            )
            contents.extend(uploaded_files)

            if not contents:
                return None, AIError(
                    kind=AIErrorKind.VALIDATION,
                    message=(
                        f"{request.provider.value} request has no analyzable content "
                        "(no text and no uploadable attachments)."
                    ),
                )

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


def _upload_gemini_file_references(*, client: Any, file_paths: list[Path]) -> list[Any]:
    uploaded_references: list[Any] = []
    files_api = _read_field(client, "files")
    upload_method = _read_field(files_api, "upload")
    if not callable(upload_method):
        raise RuntimeError("Gemini client does not expose files.upload API.")

    for path in file_paths:
        if not path.exists():
            continue
        media_type = _gemini_media_type_for_path(path)
        if media_type is None:
            continue
        try:
            uploaded = _upload_gemini_file(
                upload_method=upload_method,
                file_path=path,
                media_type=media_type,
            )
        except Exception:
            continue
        reference = _gemini_uploaded_file_reference(uploaded)
        if reference is None:
            continue
        uploaded_references.append(reference)

    return uploaded_references


def _upload_gemini_file(*, upload_method: Any, file_path: Path, media_type: str) -> Any:
    file_text = str(file_path)
    candidates = [
        {"file": file_text, "config": {"mime_type": media_type}},
        {"file": file_text, "mime_type": media_type},
        {"path": file_text, "config": {"mime_type": media_type}},
        {"path": file_text, "mime_type": media_type},
        {"file": file_text},
        {"path": file_text},
    ]
    last_error: Exception | None = None
    for kwargs in candidates:
        try:
            return upload_method(**kwargs)
        except Exception as exc:
            last_error = exc
            continue
    if last_error is not None:
        raise last_error
    raise RuntimeError("Unable to upload attachment using Gemini files API.")


def _gemini_uploaded_file_reference(uploaded: Any) -> Any | None:
    uri = _as_nonempty_text(_read_field(uploaded, "uri"))
    name = _as_nonempty_text(_read_field(uploaded, "name"))
    file_id = _as_nonempty_text(_read_field(uploaded, "id"))
    if uri is not None or name is not None or file_id is not None:
        return uploaded

    nested_file = _read_field(uploaded, "file")
    nested_uri = _as_nonempty_text(_read_field(nested_file, "uri"))
    nested_name = _as_nonempty_text(_read_field(nested_file, "name"))
    nested_id = _as_nonempty_text(_read_field(nested_file, "id"))
    if nested_uri is None and nested_name is None and nested_id is None:
        return None
    return nested_file


def _gemini_media_type_for_path(path: Path) -> str | None:
    return _GEMINI_MEDIA_TYPES.get(path.suffix.lower())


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
    collected_rows: list[AIResponseRow] = []
    saw_target_tool = False
    saw_invalid_target_tool = False
    saw_valid_target_tool = False

    candidates = _as_sequence(_read_field(response, "candidates"))
    for candidate in candidates:
        content = _read_field(candidate, "content")
        parts = _as_sequence(_read_field(content, "parts"))
        for part in parts:
            function_call = _read_field(part, "function_call")
            if function_call is None:
                function_call = _read_field(part, "functionCall")
            name = _tool_name(function_call)
            if name != _STRUCTURED_TOOL_NAME:
                continue
            saw_target_tool = True
            arguments = _tool_arguments(function_call)
            payload = _parse_json_object(arguments)
            if payload is None:
                saw_invalid_target_tool = True
                continue
            rows = _rows_from_payload(payload)
            if rows is None:
                saw_invalid_target_tool = True
                continue
            saw_valid_target_tool = True
            collected_rows.extend(rows)
    if collected_rows:
        return collected_rows
    if saw_valid_target_tool:
        return []
    if saw_target_tool and saw_invalid_target_tool:
        return None
    return None


class ClaudeClientAdapter:
    def __init__(self) -> None:
        self._api_key_env = "ANTHROPIC_API_KEY"
        self._api_key_alias_env = "CLAUDE_API_KEY"
        self._model_env = "CLAUDE_MODEL"
        self._max_tokens_env = "CLAUDE_MAX_TOKENS"

    def send_messages(self, request: AIRequest) -> tuple[AIResponse | None, AIError | None]:
        api_key = _read_api_key(self._api_key_env, self._api_key_alias_env)
        if not api_key:
            return None, _missing_key_error(request.provider, self._api_key_env)

        try:
            from anthropic import Anthropic
        except ImportError:
            return None, _missing_dependency_error("anthropic")

        model = _resolve_model(self._model_env, _DEFAULT_CLAUDE_MODEL)
        max_tokens = _resolve_max_tokens(self._max_tokens_env, _DEFAULT_CLAUDE_MAX_TOKENS)
        client = Anthropic(api_key=api_key)
        try:
            file_ids = _upload_claude_file_ids(client=client, file_paths=request.file_paths)
            messages = _build_claude_messages(request.messages, file_ids)
            response = _create_claude_message(
                client=client,
                model=model,
                system_prompt=request.system_prompt.strip(),
                max_tokens=max_tokens,
                messages=messages,
                use_files_beta=bool(file_ids),
            )
            structured_rows, parse_error = _extract_claude_structured_rows(response)
            stop_reason = _as_nonempty_text(_read_field(response, "stop_reason"))
            if structured_rows is None and stop_reason == "max_tokens":
                response, structured_rows, parse_error = _retry_claude_on_max_tokens(
                    client=client,
                    model=model,
                    system_prompt=request.system_prompt.strip(),
                    base_messages=request.messages,
                    file_ids=file_ids,
                    initial_response=response,
                    initial_parse_error=parse_error,
                    initial_max_tokens=max_tokens,
                )
            text = _extract_claude_text(response)
        except Exception as exc:  # pragma: no cover - exercised via adapter integration
            return None, _map_provider_error(exc)

        if structured_rows is None:
            stop_reason = _as_nonempty_text(_read_field(response, "stop_reason")) or "unknown"
            details = parse_error or "unknown parsing error"
            return None, AIError(
                kind=AIErrorKind.VALIDATION,
                message=(
                    f"{request.provider.value} did not return structured tool rows: "
                    f"{details} (stop_reason={stop_reason})."
                ),
            )
        return AIResponse(text=text or "", rows=structured_rows), None


def _next_claude_retry_max_tokens(current: int) -> int:
    base = max(1024, current)
    grown = max(base + 1024, base * 2)
    return min(grown, _CLAUDE_MAX_TOKENS_RECOVERY_CAP)


def _build_claude_max_tokens_retry_instruction(*, parse_error: str | None, attempt: int) -> str:
    parse_note = ""
    if parse_error:
        parse_note = f" Previous parse issue: {parse_error}."
    return (
        "Previous response was cut off by max token limit. "
        f"Retry attempt {attempt}. Re-run extraction for the full input and call tool "
        "submit_analysis_rows with strict payload format {\"rows\":[...]}."
        " Keep each reason concise (max 140 chars)."
        ' If there are no valid rows, return {"rows":[]}. '
        f"{parse_note}".strip()
    )


def _retry_claude_on_max_tokens(
    *,
    client: Any,
    model: str,
    system_prompt: str,
    base_messages: list[AIMessage],
    file_ids: list[str],
    initial_response: Any,
    initial_parse_error: str | None,
    initial_max_tokens: int,
    create_message: Any | None = None,
) -> tuple[Any, list[AIResponseRow] | None, str | None]:
    response = initial_response
    parse_error = initial_parse_error
    max_tokens = max(1024, initial_max_tokens)
    create = create_message or _create_claude_message

    for attempt in range(1, _CLAUDE_MAX_TOKENS_RECOVERY_PASSES + 1):
        assistant_text = _extract_claude_text(response)
        retry_instruction = _build_claude_max_tokens_retry_instruction(
            parse_error=parse_error,
            attempt=attempt,
        )

        retry_messages = list(base_messages)
        if assistant_text:
            retry_messages.append(
                AIMessage(role=MessageRole.ASSISTANT, text=assistant_text)
            )
        retry_messages.append(AIMessage(role=MessageRole.USER, text=retry_instruction))

        max_tokens = _next_claude_retry_max_tokens(max_tokens)
        response = create(
            client=client,
            model=model,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            messages=_build_claude_messages(retry_messages, file_ids),
            use_files_beta=bool(file_ids),
        )
        rows, parse_error = _extract_claude_structured_rows(response)
        if rows is not None:
            return response, rows, None

        stop_reason = _as_nonempty_text(_read_field(response, "stop_reason"))
        if stop_reason != "max_tokens":
            return response, None, parse_error

    return response, None, parse_error


def _build_claude_messages(
    messages: list[AIMessage], file_ids: list[str]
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
    for file_id in file_ids:
        normalized_file_id = _as_nonempty_text(file_id)
        if normalized_file_id is None:
            continue
        document_blocks.append(
            {
                "type": "document",
                "source": {
                    "type": "file",
                    "file_id": normalized_file_id,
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


def _upload_claude_file_ids(*, client: Any, file_paths: list[Path]) -> list[str]:
    file_ids: list[str] = []
    for path in file_paths:
        if not path.exists():
            continue
        media_type = _claude_media_type_for_path(path)
        if media_type is None:
            continue
        uploaded = _upload_claude_file(client=client, file_path=path, media_type=media_type)
        file_id = _claude_uploaded_file_id(uploaded)
        if file_id is None:
            continue
        file_ids.append(file_id)
    return file_ids


def _upload_claude_file(*, client: Any, file_path: Path, media_type: str) -> Any:
    del media_type  # Media type is validated via suffix filter before upload.
    file_apis: list[Any] = []
    direct_files_api = _read_field(client, "files")
    if direct_files_api is not None:
        file_apis.append(direct_files_api)
    beta_files_api = _read_field(_read_field(client, "beta"), "files")
    if beta_files_api is not None:
        file_apis.append(beta_files_api)

    if not file_apis:
        raise RuntimeError("Anthropic client does not expose files API.")

    last_error: Exception | None = None
    with file_path.open("rb") as handle:
        for file_api in file_apis:
            for method_name in ("upload", "create"):
                method = _read_field(file_api, method_name)
                if not callable(method):
                    continue
                try:
                    return _try_claude_file_upload_method(
                        method=method,
                        handle=handle,
                        file_path=file_path,
                    )
                except Exception as exc:
                    last_error = exc
                    continue
    if last_error is not None:
        raise last_error
    raise RuntimeError("Unable to upload attachment using Anthropic file APIs.")


def _try_claude_file_upload_method(*, method: Any, handle: Any, file_path: Path) -> Any:
    candidates = [
        {
            "file": handle,
            "purpose": "user_data",
            "betas": [_CLAUDE_FILES_API_BETA],
        },
        {
            "file": handle,
            "purpose": "user_data",
            "extra_headers": {"anthropic-beta": _CLAUDE_FILES_API_BETA},
        },
        {"file": handle, "purpose": "user_data"},
        {"file": handle},
        {
            "file": str(file_path),
            "purpose": "user_data",
            "betas": [_CLAUDE_FILES_API_BETA],
        },
        {
            "file": str(file_path),
            "purpose": "user_data",
            "extra_headers": {"anthropic-beta": _CLAUDE_FILES_API_BETA},
        },
        {"file": str(file_path), "purpose": "user_data"},
        {"file": str(file_path)},
        {
            "path": str(file_path),
            "purpose": "user_data",
            "betas": [_CLAUDE_FILES_API_BETA],
        },
        {
            "path": str(file_path),
            "purpose": "user_data",
            "extra_headers": {"anthropic-beta": _CLAUDE_FILES_API_BETA},
        },
        {"path": str(file_path), "purpose": "user_data"},
        {"path": str(file_path)},
    ]
    last_error: Exception | None = None
    for kwargs in candidates:
        if kwargs.get("file") is handle and hasattr(handle, "seek"):
            handle.seek(0)
        try:
            return method(**kwargs)
        except Exception as exc:
            last_error = exc
            continue
    if last_error is not None:
        raise last_error
    raise TypeError("Unsupported file upload method signature.")


def _create_claude_message(
    *,
    client: Any,
    model: str,
    system_prompt: str,
    max_tokens: int,
    messages: list[dict[str, Any]],
    use_files_beta: bool,
) -> Any:
    request_kwargs: dict[str, Any] = {
        "model": model,
        "system": system_prompt,
        "max_tokens": max_tokens,
        "messages": messages,
        "tools": [_ANTHROPIC_STRUCTURED_TOOL],
        "tool_choice": {
            "type": "tool",
            "name": _STRUCTURED_TOOL_NAME,
            "disable_parallel_tool_use": True,
        },
    }

    create_methods: list[Any] = []
    beta_messages = _read_field(_read_field(client, "beta"), "messages")
    beta_create = _read_field(beta_messages, "create")
    if callable(beta_create):
        create_methods.append(beta_create)
    messages_api = _read_field(client, "messages")
    regular_create = _read_field(messages_api, "create")
    if callable(regular_create):
        create_methods.append(regular_create)
    if not create_methods:
        raise RuntimeError("Anthropic client does not expose messages.create API.")

    last_error: Exception | None = None
    for create in create_methods:
        if use_files_beta:
            candidates = [
                {**request_kwargs, "betas": [_CLAUDE_FILES_API_BETA]},
                {
                    **request_kwargs,
                    "extra_headers": {"anthropic-beta": _CLAUDE_FILES_API_BETA},
                },
                request_kwargs,
            ]
        else:
            candidates = [request_kwargs]
        for candidate in candidates:
            try:
                return create(**candidate)
            except Exception as exc:
                last_error = exc
                continue

    if last_error is not None:
        raise last_error
    raise RuntimeError("Unable to execute Anthropic messages.create call.")


def _claude_uploaded_file_id(uploaded: Any) -> str | None:
    direct_id = _as_nonempty_text(_read_field(uploaded, "id"))
    if direct_id is not None:
        return direct_id
    alternate_id = _as_nonempty_text(_read_field(uploaded, "file_id"))
    if alternate_id is not None:
        return alternate_id
    nested_file = _read_field(uploaded, "file")
    nested_file_id = _as_nonempty_text(_read_field(nested_file, "id"))
    if nested_file_id is not None:
        return nested_file_id
    return _as_nonempty_text(_read_field(nested_file, "file_id"))


def _claude_media_type_for_path(path: Path) -> str | None:
    return _CLAUDE_MEDIA_TYPES.get(path.suffix.lower())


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


def _extract_claude_structured_rows(response: Any) -> tuple[list[AIResponseRow] | None, str | None]:
    saw_target_tool = False
    saw_valid_target_tool = False
    collected_rows: list[AIResponseRow] = []
    validation_errors: list[str] = []
    for item in _as_sequence(_read_field(response, "content")):
        if _tool_name(item) != _STRUCTURED_TOOL_NAME:
            continue
        saw_target_tool = True
        arguments = _tool_arguments(item)
        payload = _parse_json_object(arguments)
        if payload is None:
            validation_errors.append("required tool call returned non-JSON-object arguments")
            continue
        normalized_payload = _normalize_claude_payload(payload)
        rows, row_error = _rows_from_payload_with_error(normalized_payload)
        if rows is None:
            detail = row_error or "unknown validation error"
            validation_errors.append(f"required tool call failed schema validation: {detail}")
            continue
        saw_valid_target_tool = True
        collected_rows.extend(rows)

    if saw_target_tool:
        if collected_rows:
            return collected_rows, None
        if saw_valid_target_tool:
            return [], None
        if validation_errors:
            return None, validation_errors[-1]
        return None, "required tool call returned zero rows"
    return None, f"required tool call '{_STRUCTURED_TOOL_NAME}' not found in response"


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
