from __future__ import annotations

from pathlib import Path

from rich.console import Console, RenderableType
from rich.panel import Panel
from rich.text import Text
from textual.containers import VerticalScroll
from textual.widget import Widget
from textual.widgets import Static, TextArea

from presentation.textual.commands import GLOBAL_COMMANDS
from presentation.textual.screens import (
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


class ViewMixin:
    def _input(self) -> TextArea:
        return self.query_one("#input_field", TextArea)

    def _content(self) -> VerticalScroll:
        return self.query_one("#content", VerticalScroll)

    def _suggestions(self) -> VerticalScroll:
        return self.query_one("#suggestions", VerticalScroll)

    def _suggestions_body(self) -> Static:
        return self.query_one("#suggestions_body", Static)

    def _context_bar(self) -> Static:
        return self.query_one("#context_bar", Static)

    def _set_hint(self, message: str) -> None:
        self.last_hint = message
        self.query_one("#status_bar", Static).update(
            Text(message, no_wrap=False, overflow="fold")
        )

    def _update_context(self) -> None:
        provider_part = (
            f"provider={self.active_provider.value}"
            if self.active_provider is not None
            else "provider=none"
        )
        if self.mode == "home":
            text = "Mode: home"
        elif self.mode == "help":
            text = "Mode: help"
        elif self.mode == "saved":
            if self.saved_filter_query:
                text = f"Mode: saved list | filter={self.saved_filter_query}"
            else:
                text = "Mode: saved list"
        elif self.mode == "saved_detail":
            file_part = self.active_saved_filename or "n/a"
            text = f"Mode: saved detail | file={file_part}"
        elif self.mode == "provider":
            text = f"Mode: provider input | {provider_part}"
        elif self.mode == "provider_result":
            text = f"Mode: provider result | {provider_part}"
        else:
            text = f"Mode: {self.mode} | {provider_part}"
        self.last_context = text
        self._context_bar().update(text)

    def _append_history(self, value: str) -> None:
        if not value:
            return
        if self.command_history and self.command_history[-1] == value:
            return
        self.command_history.append(value)

    def _replace_input(self, value: str) -> None:
        input_widget = self._input()
        input_widget.text = value
        lines = value.split("\n")
        input_widget.move_cursor((len(lines) - 1, len(lines[-1])))
        self._refresh_suggestions(value)

    def _navigate_history(self, previous: bool) -> None:
        if not self.command_history:
            return

        if self.history_index is None:
            if not previous:
                return
            self.history_draft = self._input().text
            self.history_index = len(self.command_history) - 1
        elif previous:
            self.history_index = max(0, self.history_index - 1)
        else:
            next_index = self.history_index + 1
            if next_index >= len(self.command_history):
                self.history_index = None
                self._replace_input(self.history_draft)
                return
            self.history_index = next_index

        self._replace_input(self.command_history[self.history_index])

    def _should_use_history_prev(self) -> bool:
        if not self.command_history:
            return False
        cursor_row, _ = self._input().cursor_location
        return cursor_row == 0

    def _should_use_history_next(self) -> bool:
        if self.history_index is None:
            return False
        input_widget = self._input()
        cursor_row, _ = input_widget.cursor_location
        last_row = len(input_widget.text.split("\n")) - 1
        return cursor_row == last_row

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

    def _mount_and_cache(self, renderables: list[RenderableType]) -> None:
        mount_renderables(self._mount, renderables)
        self._cache_screen_text(renderables)

    def _cache_screen_text(self, renderables: list[RenderableType]) -> None:
        width = max(80, (self.size.width or 120) - 4)
        console = Console(width=width, record=True, no_color=True)
        for renderable in renderables:
            if isinstance(renderable, Widget):
                continue
            console.print(renderable)
        self.last_screen_text = console.export_text(styles=False).strip()

    def _append_screen_text(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        if self.last_screen_text:
            self.last_screen_text = f"{self.last_screen_text}\n\n{text}"
            return
        self.last_screen_text = text

    def _show_selectable_screen_text(self) -> None:
        text = self.last_screen_text.strip()
        if not text:
            self._set_hint("No screen text available to select yet.")
            return
        for existing in self.query("#selectable_output"):
            existing.remove()
        for existing in self.query("#selectable_hint"):
            existing.remove()
        self._mount(
            Panel(
                Text("Selectable view: mark text and copy in your terminal.", style="bold cyan"),
                border_style="cyan",
            )
        )
        selectable = TextArea(text, id="selectable_output")
        selectable.read_only = True
        selectable.show_line_numbers = False
        self._content().mount(selectable)
        selectable.focus()
        self._mount(Static("Use /copy to copy all visible screen text to clipboard.", id="selectable_hint"))
        self._set_hint("Selectable text view opened at the bottom of content.")

    def _show_home_screen(self) -> None:
        self.mode = "home"
        self.active_provider = None
        self.active_saved_filename = None
        self.saved_filter_query = ""
        self.saved_commands = {}
        self._clear_content()
        self._update_context()

        saved = self.use_cases.list_saved_runs(base_dir=Path("outputs"))
        renderables = home_renderables(saved)
        self._mount_and_cache(renderables)

        self._set_hint(
            "Type `/` for suggestions. Use arrows + Tab + Enter for quick command pick."
        )
        self._refresh_suggestions(self._input().text)

    def _show_help_screen(self) -> None:
        self.mode = "help"
        self.active_saved_filename = None
        self.saved_filter_query = ""
        self._clear_content()
        self._update_context()
        renderables = help_renderables()
        self._mount_and_cache(renderables)

        self._set_hint(
            "Commands: /home /saved [/filter] /open-latest /claude /gpt /gemini /rerun /copy /select /exit"
        )
        self._refresh_suggestions(self._input().text)

    def _show_provider_screen(self, provider) -> None:
        self.mode = "provider"
        self.active_provider = provider
        self.active_saved_filename = None
        self.saved_filter_query = ""
        self.saved_commands = {}
        self._clear_content()
        self._update_context()
        renderables = provider_renderables(provider)
        self._mount_and_cache(renderables)

        self._set_hint("Provider mode active. Commands: /rerun /saved /copy /select /back /home")
        self._refresh_suggestions(self._input().text)

    def _show_processing_screen(self, provider, attachment_count: int) -> None:
        self.mode = "provider"
        self.saved_filter_query = ""
        self._clear_content()
        self._update_context()
        renderables = processing_renderables(
            provider=provider,
            attachment_count=attachment_count,
        )
        self._mount_and_cache(renderables)
        self._set_hint("Running...")

    def _show_provider_result(
        self,
        provider,
        rows,
        uploads,
        csv_path,
        timestamp: str,
        requested_uploads: int,
        notices: list[str],
    ) -> None:
        self.mode = "provider_result"
        self.active_provider = provider
        self.active_saved_filename = None
        self.saved_filter_query = ""
        self._clear_content()
        self._update_context()
        renderables = provider_result_renderables(
            provider=provider,
            rows=rows,
            uploads=uploads,
            csv_path=csv_path,
            timestamp=timestamp,
            requested_uploads=requested_uploads,
            notices=notices,
        )
        self._mount_and_cache(renderables)

        self._set_hint("Quick actions: /rerun /open-latest /saved /copy /select /back.")
        self._refresh_suggestions(self._input().text)

    def _show_saved_screen(self, filter_query: str = "") -> None:
        self.mode = "saved"
        self.active_saved_filename = None
        self.saved_filter_query = filter_query.strip()
        self._clear_content()

        base_dir = Path("outputs")
        all_saved = self.use_cases.list_saved_runs(base_dir=base_dir)
        saved = self.use_cases.filter_saved_runs(
            saved=all_saved,
            filter_query=self.saved_filter_query,
        )
        self.saved_commands = build_saved_command_map(saved=saved, base_dir=base_dir)
        self._update_context()
        renderables = saved_renderables(
            saved=saved,
            base_dir=base_dir,
            filter_query=self.saved_filter_query,
            total_count=len(all_saved),
        )
        self._mount_and_cache(renderables)

        if not all_saved:
            self._set_hint("No saved runs yet. Next step: /gpt, /claude, or /gemini.")
            self._refresh_suggestions(self._input().text)
            return

        if self.saved_filter_query and not saved:
            self._set_hint(
                f"No results for filter '{self.saved_filter_query}'. Try /saved, /saved today, or /saved gpt."
            )
            self._refresh_suggestions(self._input().text)
            return

        self._set_hint(
            "Saved mode: /saved <keyword>, /saved today, /saved gpt, or type /<provider>/<file.csv>."
        )
        self._refresh_suggestions(self._input().text)

    def _show_saved_detail(self, item) -> None:
        self.mode = "saved_detail"
        self.active_saved_filename = item.path.name
        self._clear_content()
        self._update_context()

        rows = self.use_cases.read_saved_rows(path=item.path)
        renderables = saved_detail_renderables(item=item, rows=rows)
        self._mount_and_cache(renderables)

        self._set_hint("Use /saved for another file or /back.")
        self._refresh_suggestions(self._input().text)

    def _current_suggestion_pool(self) -> list[str]:
        pool = set(GLOBAL_COMMANDS)
        pool.update(
            {
                "/saved gpt",
                "/saved claude",
                "/saved gemini",
                "/saved today",
            }
        )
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
