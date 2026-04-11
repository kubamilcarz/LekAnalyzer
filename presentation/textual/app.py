from __future__ import annotations

from pathlib import Path

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, VerticalScroll
from textual.widgets import Static, TextArea

from application import LekAnalyzerUseCases, SystemClock
from domain import Provider, SavedRun
from infrastructure import (
    CsvSavedRunsRepository,
    LocalProviderInputAdapter,
    MultiProviderAIClientAdapter,
    load_dotenv_file,
)
from presentation.textual.mixins import CommandMixin, ViewMixin
from presentation.textual.state import AppState
from presentation.textual.styles import APP_CSS


def _load_prompt(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


class LekAnalyzerApp(CommandMixin, ViewMixin, App[None]):
    CSS = APP_CSS

    BINDINGS = [
        Binding("ctrl+enter", "submit", "Submit"),
        Binding("ctrl+l", "clear_input", "Clear Input"),
        Binding("ctrl+y", "copy_screen", "Copy Screen"),
        Binding("pageup", "scroll_content_up", "Scroll Up"),
        Binding("pagedown", "scroll_content_down", "Scroll Down"),
        Binding("ctrl+d", "quit", "Exit"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._state = AppState()
        load_dotenv_file(Path(".env"))

        payload_adapter = LocalProviderInputAdapter()
        self.use_cases = LekAnalyzerUseCases(
            ai_client=MultiProviderAIClientAdapter(),
            system_prompt=_load_prompt(Path("prompts/system_prompt_pl.txt")),
            attachment_prompt=_load_prompt(Path("prompts/attachment_prompt_pl.txt")),
            payload_extractor=payload_adapter,
            upload_stager=payload_adapter,
            repository=CsvSavedRunsRepository(),
            clock=SystemClock(),
        )

    @property
    def mode(self) -> str:
        return self._state.mode

    @mode.setter
    def mode(self, value: str) -> None:
        self._state.mode = value

    @property
    def active_provider(self) -> Provider | None:
        return self._state.active_provider

    @active_provider.setter
    def active_provider(self, value: Provider | None) -> None:
        self._state.active_provider = value

    @property
    def active_saved_filename(self) -> str | None:
        return self._state.active_saved_filename

    @active_saved_filename.setter
    def active_saved_filename(self, value: str | None) -> None:
        self._state.active_saved_filename = value

    @property
    def saved_filter_query(self) -> str:
        return self._state.saved_filter_query

    @saved_filter_query.setter
    def saved_filter_query(self, value: str) -> None:
        self._state.saved_filter_query = value

    @property
    def saved_commands(self) -> dict[str, SavedRun]:
        return self._state.saved_commands

    @saved_commands.setter
    def saved_commands(self, value: dict[str, SavedRun]) -> None:
        self._state.saved_commands = value

    @property
    def filtered_suggestions(self) -> list[str]:
        return self._state.filtered_suggestions

    @filtered_suggestions.setter
    def filtered_suggestions(self, value: list[str]) -> None:
        self._state.filtered_suggestions = value

    @property
    def selected_suggestion(self) -> int:
        return self._state.selected_suggestion

    @selected_suggestion.setter
    def selected_suggestion(self, value: int) -> None:
        self._state.selected_suggestion = value

    @property
    def command_history(self) -> list[str]:
        return self._state.command_history

    @command_history.setter
    def command_history(self, value: list[str]) -> None:
        self._state.command_history = value

    @property
    def history_index(self) -> int | None:
        return self._state.history_index

    @history_index.setter
    def history_index(self, value: int | None) -> None:
        self._state.history_index = value

    @property
    def history_draft(self) -> str:
        return self._state.history_draft

    @history_draft.setter
    def history_draft(self, value: str) -> None:
        self._state.history_draft = value

    @property
    def last_payload_provider(self) -> Provider | None:
        return self._state.last_payload_provider

    @last_payload_provider.setter
    def last_payload_provider(self, value: Provider | None) -> None:
        self._state.last_payload_provider = value

    @property
    def last_payload_raw(self) -> str:
        return self._state.last_payload_raw

    @last_payload_raw.setter
    def last_payload_raw(self, value: str) -> None:
        self._state.last_payload_raw = value

    @property
    def last_context(self) -> str:
        return self._state.last_context

    @last_context.setter
    def last_context(self, value: str) -> None:
        self._state.last_context = value

    @property
    def last_hint(self) -> str:
        return self._state.last_hint

    @last_hint.setter
    def last_hint(self, value: str) -> None:
        self._state.last_hint = value

    @property
    def last_screen_text(self) -> str:
        return self._state.last_screen_text

    @last_screen_text.setter
    def last_screen_text(self, value: str) -> None:
        self._state.last_screen_text = value

    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="content")
        with VerticalScroll(id="suggestions"):
            yield Static("", id="suggestions_body")
        with Container(id="input_shell"):
            yield Static("", id="context_bar")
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
            if self.history_index is not None:
                current_history = self.command_history[self.history_index]
                if event.text_area.text != current_history:
                    self.history_index = None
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

        if event.key == "up":
            if self.filtered_suggestions:
                event.stop()
                event.prevent_default()
                self.action_suggest_up()
                return
            if self._should_use_history_prev():
                event.stop()
                event.prevent_default()
                self.action_history_prev()
                return

        if event.key == "down":
            if self.filtered_suggestions:
                event.stop()
                event.prevent_default()
                self.action_suggest_down()
                return
            if self._should_use_history_next():
                event.stop()
                event.prevent_default()
                self.action_history_next()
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

    def action_history_prev(self) -> None:
        self._navigate_history(previous=True)

    def action_history_next(self) -> None:
        self._navigate_history(previous=False)

    def action_scroll_content_up(self) -> None:
        self._content().scroll_page_up()

    def action_scroll_content_down(self) -> None:
        self._content().scroll_page_down()

    def action_submit(self) -> None:
        self.run_worker(self._submit(), exclusive=True, thread=False)

    def action_copy_screen(self) -> None:
        self._copy_current_screen_text()


def main() -> None:
    LekAnalyzerApp().run()
