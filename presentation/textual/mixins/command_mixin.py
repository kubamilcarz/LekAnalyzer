from __future__ import annotations

import asyncio
from pathlib import Path
import shutil
import subprocess

from rich.panel import Panel
from rich.text import Text

from application import AnalysisRunError, AnalysisRunSuccess
from presentation.textual.commands import GLOBAL_COMMANDS, PROVIDER_COMMANDS
from presentation.textual.screens import build_saved_command_map


class CommandMixin:
    async def _submit(self) -> None:
        raw_value = self._input().text
        if not raw_value.strip():
            self._set_hint("Type command (/home /saved /gpt ...) or paste provider payload.")
            return

        self._append_history(raw_value)
        self._input().text = ""
        self.history_index = None
        self.history_draft = ""
        self._refresh_suggestions("")
        if self._is_command(raw_value):
            command = self._resolve_command(raw_value)
            await self._execute_command(command)
        else:
            await self._handle_provider_payload(raw_value)

    def _is_command(self, raw_value: str) -> bool:
        if "\n" in raw_value:
            return False

        line = raw_value.strip()
        if not line.startswith("/"):
            return False

        line_lower = line.lower()
        if line_lower in GLOBAL_COMMANDS or line_lower in self.saved_commands:
            return True

        if self.mode in {"provider", "provider_result"}:
            extraction = self.use_cases.extract_payload(raw_text=line, cwd=Path.cwd())
            if extraction.attachment_paths or extraction.invalid_attachment_references:
                return False
        return True

    def _in_command_mode(self) -> bool:
        value = self._input().text.strip()
        return bool(value) and "\n" not in value and value.startswith("/")

    def _resolve_command(self, raw_value: str) -> str:
        return raw_value.splitlines()[0].strip().lower()

    def _split_command(self, command: str) -> tuple[str, str]:
        parts = command.split(maxsplit=1)
        if len(parts) == 1:
            return parts[0], ""
        return parts[0], parts[1].strip()

    async def _execute_command(self, command: str) -> None:
        if command in self.saved_commands:
            self._show_saved_detail(self.saved_commands[command])
            return

        base_command, command_args = self._split_command(command)

        if base_command in PROVIDER_COMMANDS:
            if command_args:
                self._set_hint(f"Command does not accept arguments: {base_command}")
                return
            self._show_provider_screen(PROVIDER_COMMANDS[base_command])
            return

        if base_command == "/home":
            if command_args:
                self._set_hint("Usage: /home")
                return
            self._show_home_screen()
            return

        if base_command == "/saved":
            self._show_saved_screen(filter_query=command_args)
            return

        if base_command == "/open-latest":
            if command_args:
                self._set_hint("Usage: /open-latest")
                return
            self._open_latest_saved()
            return

        if base_command == "/rerun":
            if command_args:
                self._set_hint("Usage: /rerun")
                return
            await self._rerun_last_payload()
            return

        if base_command == "/copy":
            if command_args:
                self._set_hint("Usage: /copy")
                return
            self._copy_current_screen_text()
            return

        if base_command == "/select":
            if command_args:
                self._set_hint("Usage: /select")
                return
            self._show_selectable_screen_text()
            return

        if base_command == "/help":
            if command_args:
                self._set_hint("Usage: /help")
                return
            self._show_help_screen()
            return

        if base_command in {"/exit", "/quit"}:
            self.exit()
            return

        if base_command == "/back":
            if command_args:
                self._set_hint("Usage: /back")
                return
            self._handle_back_command()
            return

        self._set_hint(f"Unknown command: {command}")

    def _open_latest_saved(self) -> None:
        base_dir = Path("outputs")
        latest = self.use_cases.open_latest_saved(base_dir=base_dir)
        if latest is None:
            self._show_saved_screen()
            self._set_hint("No saved runs yet. Start with /gpt, /claude, or /gemini.")
            return

        saved = self.use_cases.list_saved_runs(base_dir=base_dir)
        self.saved_filter_query = ""
        self.saved_commands = build_saved_command_map(saved=saved, base_dir=base_dir)
        self._show_saved_detail(latest)

    async def _rerun_last_payload(self) -> None:
        if self.last_payload_provider is None or not self.last_payload_raw:
            self._set_hint("Nothing to rerun yet. Submit provider payload first.")
            return

        if (
            self.active_provider != self.last_payload_provider
            or self.mode not in {"provider", "provider_result"}
        ):
            self._show_provider_screen(self.last_payload_provider)

        self._set_hint(f"Rerunning last payload with {self.last_payload_provider.value}...")
        await self._handle_provider_payload(
            raw_value=self.last_payload_raw, remember_for_rerun=False
        )

    def _handle_back_command(self) -> None:
        if self.mode == "saved_detail":
            self._show_saved_screen(filter_query=self.saved_filter_query)
            return

        if self.mode == "saved":
            self._show_home_screen()
            return

        if self.mode == "provider_result" and self.active_provider is not None:
            self._show_provider_screen(self.active_provider)
            return

        if self.mode in {"provider", "help"}:
            self._show_home_screen()
            return

        self._show_home_screen()

    async def _handle_provider_payload(
        self, raw_value: str, remember_for_rerun: bool = True
    ) -> None:
        provider = self.active_provider
        if provider is None:
            self._set_hint("Select provider first: /claude, /gpt, /gemini.")
            return

        extraction = self.use_cases.extract_payload(raw_text=raw_value, cwd=Path.cwd())
        validation_error = self.use_cases.validate_payload_extraction(extraction)
        if validation_error is not None:
            self._show_provider_screen(provider)
            self._mount(
                Panel(
                    Text(validation_error, style="bold red"),
                    title="Error Details",
                    border_style="red",
                )
            )
            self._append_screen_text(f"Error Details\n{validation_error}")
            self._set_hint(validation_error)
            return

        if remember_for_rerun:
            self.last_payload_provider = provider
            self.last_payload_raw = raw_value

        self._show_processing_screen(
            provider=provider,
            attachment_count=len(extraction.attachment_paths),
        )
        await asyncio.sleep(0.05)

        outcome = await asyncio.to_thread(
            self.use_cases.run_provider_payload,
            provider=provider,
            extraction=extraction,
            uploads_dir=Path("uploads"),
            outputs_dir=Path("outputs"),
        )
        if isinstance(outcome, AnalysisRunError):
            self._show_provider_screen(provider)
            self._mount(
                Panel(
                    Text(outcome.message, style="bold red"),
                    title="Error Details",
                    border_style="red",
                )
            )
            self._append_screen_text(f"Error Details\n{outcome.message}")
            self._set_hint(outcome.message)
            return

        assert isinstance(outcome, AnalysisRunSuccess)
        self._show_provider_result(
            provider=provider,
            rows=outcome.rows,
            uploads=outcome.uploads,
            csv_path=outcome.csv_path,
            timestamp=outcome.timestamp,
            requested_uploads=outcome.requested_uploads,
            notices=outcome.notices,
        )

    def _copy_current_screen_text(self) -> None:
        text = self.last_screen_text.strip()
        if not text:
            self._set_hint("No screen text available to copy yet.")
            return
        if _copy_to_system_clipboard(text):
            self._set_hint("Copied current screen text to clipboard.")
            return
        self._set_hint(
            "Clipboard tool not found. Use /select, then select text in terminal and copy manually."
        )


def _copy_to_system_clipboard(text: str) -> bool:
    commands = [
        ["pbcopy"],
        ["wl-copy"],
        ["xclip", "-selection", "clipboard"],
        ["xsel", "--clipboard", "--input"],
        ["clip"],
    ]
    for command in commands:
        binary = command[0]
        if shutil.which(binary) is None:
            continue
        try:
            subprocess.run(
                command,
                input=text,
                text=True,
                check=True,
                capture_output=True,
            )
            return True
        except (OSError, subprocess.CalledProcessError):
            continue
    return False
