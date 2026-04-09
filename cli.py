from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, VerticalScroll
from textual.widget import Widget
from textual.widgets import Static, TextArea

from services.mock_analyzer import Provider, analyze_raw_text
from services.provider_input import (
    UploadFailure,
    UploadedPDF,
    extract_text_and_pdf_paths,
    stage_pdf_uploads,
)
from storage.csv_store import list_saved_csvs, read_csv_rows, save_rows
from ui.commands import GLOBAL_COMMANDS, PROVIDER_COMMANDS
from ui.screens import (
    build_saved_command_map,
    help_renderables,
    home_renderables,
    mount_renderables,
    processing_renderables,
    provider_renderables,
    provider_result_renderables,
    saved_detail_renderables,
    saved_renderables,
)
from ui.styles import APP_CSS


class LekAnalyzerApp(App[None]):
    CSS = APP_CSS

    BINDINGS = [
        Binding("ctrl+enter", "submit", "Submit"),
        Binding("ctrl+l", "clear_input", "Clear Input"),
        Binding("ctrl+c", "quit", "Exit"),
        Binding("pageup", "scroll_content_up", "Scroll Up"),
        Binding("pagedown", "scroll_content_down", "Scroll Down"),
        Binding("ctrl+d", "quit", "Exit"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.mode = "home"
        self.active_provider: Provider | None = None
        self.saved_commands: dict[str, dict[str, str]] = {}
        self.filtered_suggestions: list[str] = []
        self.selected_suggestion = 0
        self.last_hint = ""

    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="content")
        with VerticalScroll(id="suggestions"):
            yield Static("", id="suggestions_body")
        with Container(id="input_shell"):
            yield Static("", id="status_bar")
            with Horizontal(id="input_row"):
                yield Static(">", id="prompt_marker")
                yield TextArea("", id="input_field")

    def on_mount(self) -> None:
        self._show_home_screen()
        self._input().focus()
        self._refresh_suggestions("")

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id == "input_field":
            self._refresh_suggestions(event.text_area.text)

    def on_key(self, event) -> None:  # type: ignore[no-untyped-def]
        if self.focused is not self._input():
            return

        if event.key in {"down", "tab"} and not self._in_command_mode():
            if not self._input().text.strip():
                event.stop()
                event.prevent_default()
                self._input().text = "/"
                self._input().move_cursor((0, 1))
                self._refresh_suggestions("/")
                return

        if event.key == "enter":
            if self.mode not in {"provider", "provider_result"} or self._in_command_mode():
                event.stop()
                event.prevent_default()
                self.action_submit()
                return

        if event.key == "up" and self.filtered_suggestions:
            event.stop()
            event.prevent_default()
            self.action_suggest_up()
            return

        if event.key == "down" and self.filtered_suggestions:
            event.stop()
            event.prevent_default()
            self.action_suggest_down()
            return

        if event.key == "tab" and self.filtered_suggestions:
            event.stop()
            event.prevent_default()
            self.action_accept_suggestion()
            return

        if not self._in_command_mode():
            return

    def action_clear_input(self) -> None:
        self._input().text = ""
        self._refresh_suggestions("")

    def action_suggest_up(self) -> None:
        if not self._in_command_mode() or not self.filtered_suggestions:
            return
        self.selected_suggestion = (self.selected_suggestion - 1) % len(self.filtered_suggestions)
        self._render_suggestions()

    def action_suggest_down(self) -> None:
        if not self._in_command_mode() or not self.filtered_suggestions:
            return
        self.selected_suggestion = (self.selected_suggestion + 1) % len(self.filtered_suggestions)
        self._render_suggestions()

    def action_accept_suggestion(self) -> None:
        if not self._in_command_mode() or not self.filtered_suggestions:
            return
        selected = self.filtered_suggestions[self.selected_suggestion]
        self._input().text = selected
        self._input().move_cursor((0, len(selected)))
        self._refresh_suggestions(selected)

    def action_scroll_content_up(self) -> None:
        self._content().scroll_page_up()

    def action_scroll_content_down(self) -> None:
        self._content().scroll_page_down()

    def action_submit(self) -> None:
        self.run_worker(self._submit(), exclusive=True, thread=False)

    async def _submit(self) -> None:
        value = self._input().text.strip()
        if not value:
            self._set_hint("Type command (/home /saved /gpt ...) or paste provider payload.")
            return

        self._input().text = ""
        self._refresh_suggestions("")
        if self._is_command(value):
            command = self._resolve_command(value)
            await self._execute_command(command)
        else:
            await self._handle_provider_payload(value)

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
            extraction = extract_text_and_pdf_paths(raw_text=line, cwd=Path.cwd())
            if (
                extraction.pdf_paths or extraction.invalid_pdf_references
            ) and not extraction.text_payload:
                return False
        return True

    def _in_command_mode(self) -> bool:
        value = self._input().text.strip()
        return bool(value) and "\n" not in value and value.startswith("/")

    def _resolve_command(self, raw_value: str) -> str:
        command = raw_value.splitlines()[0].strip().lower()
        if command in self._current_suggestion_pool():
            return command
        if self.filtered_suggestions:
            return self.filtered_suggestions[self.selected_suggestion]
        return command

    async def _execute_command(self, command: str) -> None:
        if command in PROVIDER_COMMANDS:
            self._show_provider_screen(PROVIDER_COMMANDS[command])
            return

        if command == "/home":
            self._show_home_screen()
            return

        if command == "/saved":
            self._show_saved_screen()
            return

        if command == "/help":
            self._show_help_screen()
            return

        if command in {"/exit", "/quit"}:
            self.exit()
            return

        if command == "/back":
            self._handle_back_command()
            return

        if command in self.saved_commands:
            self._show_saved_detail(self.saved_commands[command])
            return

        self._set_hint(f"Unknown command: {command}")

    def _handle_back_command(self) -> None:
        if self.mode == "saved_detail":
            self._show_saved_screen()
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

    async def _handle_provider_payload(self, raw_value: str) -> None:
        provider = self.active_provider
        if provider is None:
            self._set_hint("Select provider first: /claude, /gpt, /gemini.")
            return

        extraction = extract_text_and_pdf_paths(raw_text=raw_value, cwd=Path.cwd())
        text_payload = extraction.text_payload
        pdf_paths = extraction.pdf_paths
        invalid_pdf_references = extraction.invalid_pdf_references

        if not text_payload and not pdf_paths and not invalid_pdf_references:
            self._set_hint("Payload is empty. Paste text or PDF file path(s).")
            return

        if invalid_pdf_references and not text_payload and not pdf_paths:
            self._set_hint(
                f"Invalid PDF reference(s): {', '.join(invalid_pdf_references[:2])}"
            )
            return

        self._show_processing_screen(provider=provider, pdf_count=len(pdf_paths))
        await asyncio.sleep(0.05)

        uploads: list[UploadedPDF] = []
        upload_failures: list[UploadFailure] = []
        if pdf_paths:
            uploads, upload_failures = stage_pdf_uploads(
                pdf_paths=pdf_paths, provider=provider, base_dir=Path("uploads")
            )

        notices: list[str] = []
        if invalid_pdf_references:
            notices.append(
                f"Ignored invalid PDF reference(s): {', '.join(invalid_pdf_references)}"
            )
        if upload_failures:
            notices.append(
                "Failed to stage PDF(s): "
                + ", ".join(failure.original_path.name for failure in upload_failures)
            )

        if not text_payload and uploads:
            notices.append(
                "PDF handling: staged for provider-side analysis; this mock app does not parse PDF text locally. Using filename placeholders for mock scoring."
            )
            placeholder_lines: list[str] = []
            for upload in uploads:
                placeholder_lines.extend(
                    [
                        f"PDF file: {upload.original_path.name}",
                        "staged for provider-side analysis",
                    ]
                )
            text_payload = "\n".join(placeholder_lines)

        if not text_payload:
            self._show_provider_screen(provider)
            self._set_hint(
                "No analyzable content. Add text payload or provide at least one valid PDF."
            )
            return

        rows = analyze_raw_text(raw_text=text_payload, provider=provider)
        csv_path = save_rows(provider=provider, rows=rows, base_dir=Path("outputs"))
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        self._show_provider_result(
            provider=provider,
            rows=rows,
            uploads=uploads,
            csv_path=csv_path,
            timestamp=timestamp,
            requested_uploads=len(pdf_paths),
            notices=notices,
        )

    def _input(self) -> TextArea:
        return self.query_one("#input_field", TextArea)

    def _content(self) -> VerticalScroll:
        return self.query_one("#content", VerticalScroll)

    def _suggestions(self) -> VerticalScroll:
        return self.query_one("#suggestions", VerticalScroll)

    def _suggestions_body(self) -> Static:
        return self.query_one("#suggestions_body", Static)

    def _set_hint(self, message: str) -> None:
        self.last_hint = message
        self.query_one("#status_bar", Static).update(message)

    def _show_suggestions_dropdown(self, show: bool) -> None:
        self._suggestions().styles.display = "block" if show else "none"

    def _clear_content(self) -> None:
        content = self._content()
        for child in list(content.children):
            child.remove()

    def _mount(self, renderable) -> None:  # type: ignore[no-untyped-def]
        if isinstance(renderable, Widget):
            self._content().mount(renderable)
            return
        self._content().mount(Static(renderable))

    def _show_home_screen(self) -> None:
        self.mode = "home"
        self.active_provider = None
        self.saved_commands = {}
        self._clear_content()

        saved = list_saved_csvs(base_dir=Path("outputs"))
        mount_renderables(self._mount, home_renderables(saved))

        self._set_hint("Type `/` for suggestions. Use arrows + Tab + Enter for quick command pick.")
        self._refresh_suggestions(self._input().text)

    def _show_help_screen(self) -> None:
        self.mode = "help"
        self._clear_content()
        mount_renderables(self._mount, help_renderables())

        self._set_hint("Commands: /home /saved /claude /gpt /gemini /exit")
        self._refresh_suggestions(self._input().text)

    def _show_provider_screen(self, provider: Provider) -> None:
        self.mode = "provider"
        self.active_provider = provider
        self.saved_commands = {}
        self._clear_content()
        mount_renderables(self._mount, provider_renderables(provider))

        self._set_hint("Provider mode active. Commands: /back /saved /home")
        self._refresh_suggestions(self._input().text)

    def _show_processing_screen(self, provider: Provider, pdf_count: int) -> None:
        self.mode = "provider"
        self._clear_content()
        mount_renderables(self._mount, processing_renderables(provider=provider, pdf_count=pdf_count))
        self._set_hint("Running...")

    def _show_provider_result(
        self,
        provider: Provider,
        rows: list[dict[str, str]],
        uploads: list[UploadedPDF],
        csv_path: Path,
        timestamp: str,
        requested_uploads: int,
        notices: list[str],
    ) -> None:
        self.mode = "provider_result"
        self.active_provider = provider
        self._clear_content()
        mount_renderables(
            self._mount,
            provider_result_renderables(
                provider=provider,
                rows=rows,
                uploads=uploads,
                csv_path=csv_path,
                timestamp=timestamp,
                requested_uploads=requested_uploads,
                notices=notices,
            ),
        )

        self._set_hint("You can submit another payload or use /home /saved /back.")
        self._refresh_suggestions(self._input().text)

    def _show_saved_screen(self) -> None:
        self.mode = "saved"
        self._clear_content()

        base_dir = Path("outputs")
        saved = list_saved_csvs(base_dir=base_dir)
        self.saved_commands = build_saved_command_map(saved=saved, base_dir=base_dir)
        mount_renderables(self._mount, saved_renderables(saved=saved, base_dir=base_dir))

        if not saved:
            self._set_hint("Run /claude /gpt /gemini first.")
            return

        self._set_hint("Saved mode: type /<provider>/<file.csv> or /back.")
        self._refresh_suggestions(self._input().text)

    def _show_saved_detail(self, item: dict[str, str]) -> None:
        self.mode = "saved_detail"
        self._clear_content()

        path = Path(item["path"])
        rows = read_csv_rows(path=path)
        mount_renderables(self._mount, saved_detail_renderables(item=item, rows=rows))

        self._set_hint("Use /saved for another file or /back.")
        self._refresh_suggestions(self._input().text)

    def _current_suggestion_pool(self) -> list[str]:
        pool = set(GLOBAL_COMMANDS)
        pool.update(self.saved_commands.keys())
        return sorted(pool)

    def _refresh_suggestions(self, raw_input: str) -> None:
        value = raw_input.strip().lower()
        if not value.startswith("/"):
            self.filtered_suggestions = []
            self.selected_suggestion = 0
            self._suggestions_body().update("")
            self._suggestions().scroll_home(animate=False)
            self._show_suggestions_dropdown(False)
            return

        query = value.splitlines()[0]
        pool = self._current_suggestion_pool()
        if query == "/":
            matches = pool
        else:
            matches = [item for item in pool if item.startswith(query)]
            if not matches:
                matches = [item for item in pool if query in item]

        self.filtered_suggestions = matches
        if self.selected_suggestion >= len(self.filtered_suggestions):
            self.selected_suggestion = 0
        self._show_suggestions_dropdown(True)
        self._render_suggestions()

    def _render_suggestions(self) -> None:
        if not self.filtered_suggestions:
            self._suggestions_body().update("[dim]No matching suggestions[/dim]")
            self._suggestions().scroll_home(animate=False)
            return

        lines: list[str] = []
        for idx, item in enumerate(self.filtered_suggestions):
            if idx == self.selected_suggestion:
                lines.append(f"[black on #93c5fd]> {item}[/]")
            else:
                lines.append(f"  {item}")
        self._suggestions_body().update("\n".join(lines))
        self._suggestions().scroll_to(y=self.selected_suggestion, animate=False)


def main() -> None:
    LekAnalyzerApp().run()


if __name__ == "__main__":
    main()
