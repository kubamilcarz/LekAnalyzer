from __future__ import annotations

from pathlib import Path

from infrastructure.env_loader import load_dotenv_file


def test_load_dotenv_file_loads_variables(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join(
            [
                "# comment",
                "OPENAI_API_KEY=abc",
                "export GEMINI_API_KEY='def'",
                "CLAUDE_API_KEY=\"ghi\"",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_API_KEY", raising=False)
    load_dotenv_file(path=env_path)

    assert env_get("OPENAI_API_KEY") == "abc"
    assert env_get("GEMINI_API_KEY") == "def"
    assert env_get("CLAUDE_API_KEY") == "ghi"


def test_load_dotenv_file_does_not_override_existing_by_default(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    env_path = tmp_path / ".env"
    env_path.write_text("OPENAI_API_KEY=new\n", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "old")

    load_dotenv_file(path=env_path, override=False)

    assert env_get("OPENAI_API_KEY") == "old"


def env_get(name: str) -> str | None:
    from os import getenv

    return getenv(name)
