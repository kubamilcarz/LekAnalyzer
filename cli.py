from __future__ import annotations

import asyncio
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from rich import box
from rich.columns import Columns
from rich.panel import Panel
from rich.table import Table as RichTable
from rich.text import Text
from rich.tree import Tree
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, VerticalScroll
from textual.widgets import LoadingIndicator, Static, TextArea

from services.mock_analyzer import Provider, analyze_raw_text
from services.provider_input import UploadedPDF, extract_text_and_pdf_paths, stage_pdf_uploads
from storage.csv_store import list_saved_csvs, read_csv_rows, save_rows

GLOBAL_COMMANDS = {
    "/home",
    "/saved",
    "/claude",
    "/gpt",
    "/gemini",
    "/help",
    "/back",
    "/exit",
}

PROVIDER_COMMANDS = {
    "/claude": Provider.CLAUDE,
    "/gpt": Provider.GPT,
    "/gemini": Provider.GEMINI,
}


def _format_bytes(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


class LekAnalyzerApp(App[None]):
    CSS = """
    Screen {
        layout: vertical;
        background: #0b1220;
        color: #e5e7eb;
    }

    #input_shell {
        dock: bottom;
        height: 7;
        border-top: solid #2b3646;
        background: #121a28;
        padding: 1 1 1 1;
    }

    #input_row {
        height: 5;
    }

    #prompt_marker {
        width: 3;
        content-align: center middle;
        color: #a5b4cc;
        background: #2d3644;
        border-left: round #47566d;
        border-top: round #47566d;
        border-bottom: round #47566d;
    }

    #input_field {
        height: 5;
        border-right: round #47566d;
        border-top: round #47566d;
        border-bottom: round #47566d;
        background: #2d3644;
        color: #f8fafc;
        padding: 0 1;
    }

    #suggestions {
        dock: bottom;
        height: 8;
        border: round #3b4557;
        background: #1a2230;
        color: #cbd5e1;
        padding: 0 1;
        overflow-y: auto;
        offset: 0 -7;
        display: none;
    }

    #suggestions_body {
        width: 100%;
    }

    #content {
        height: 1fr;
        overflow-y: auto;
        padding: 1 2;
    }
    """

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

    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="content")
        with VerticalScroll(id="suggestions"):
            yield Static("", id="suggestions_body")
        with Container(id="input_shell"):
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
            text_only, pdfs = extract_text_and_pdf_paths(raw_text=line, cwd=Path.cwd())
            if pdfs and not text_only:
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
            self._show_home_screen()
            return

        if command in self.saved_commands:
            self._show_saved_detail(self.saved_commands[command])
            return

        self._set_hint(f"Unknown command: {command}")

    async def _handle_provider_payload(self, raw_value: str) -> None:
        provider = self.active_provider
        if provider is None:
            self._set_hint("Select provider first: /claude, /gpt, /gemini.")
            return

        text_payload, pdf_paths = extract_text_and_pdf_paths(raw_text=raw_value, cwd=Path.cwd())
        if not text_payload and not pdf_paths:
            self._set_hint("Payload is empty. Paste text or PDF file path(s).")
            return

        self._show_processing_screen(provider=provider, pdf_count=len(pdf_paths))
        await asyncio.sleep(0.05)

        uploads: list[UploadedPDF] = []
        if pdf_paths:
            uploads = stage_pdf_uploads(pdf_paths=pdf_paths, provider=provider, base_dir=Path("uploads"))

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
        _ = message

    def _show_suggestions_dropdown(self, show: bool) -> None:
        self._suggestions().styles.display = "block" if show else "none"

    def _clear_content(self) -> None:
        content = self._content()
        for child in list(content.children):
            child.remove()

    def _mount(self, renderable) -> None:  # type: ignore[no-untyped-def]
        self._content().mount(Static(renderable))

    def _show_home_screen(self) -> None:
        self.mode = "home"
        self.active_provider = None
        self.saved_commands = {}
        self._clear_content()

        saved = list_saved_csvs(base_dir=Path("outputs"))
        latest = saved[0]["created_at"] if saved else "n/a"
        per_provider: dict[str, int] = defaultdict(int)
        for item in saved:
            per_provider[item["provider"]] += 1

        header = Panel(
            Text("Welcome to LEK Analyzer", justify="center", style="bold cyan"),
            subtitle="Research CLI for LEK Question Evaluation",
            subtitle_align="center",
            border_style="cyan",
            box=box.ROUNDED,
            padding=(1, 2),
        )
        self._mount(header)
        self._mount("")

        commands = RichTable(
            title="Actions",
            box=box.ROUNDED,
            header_style="bold magenta",
            pad_edge=True,
        )
        commands.add_column("Key", style="bold", width=10)
        commands.add_column("Command", min_width=20)
        commands.add_row("/saved", "see saved")
        commands.add_row("/claude", "claude")
        commands.add_row("/gpt", "gpt")
        commands.add_row("/gemini", "gemini")
        commands.add_row("/help", "help")
        commands.add_row("/exit", "exit")

        stats = RichTable(title="Workspace", show_header=False, box=box.SIMPLE)
        stats.add_column("Metric", style="bold blue")
        stats.add_column("Value")
        stats.add_row("Total CSVs", str(len(saved)))
        stats.add_row("Latest run", latest)
        stats.add_row("Claude runs", str(per_provider["claude"]))
        stats.add_row("GPT runs", str(per_provider["gpt"]))
        stats.add_row("Gemini runs", str(per_provider["gemini"]))
        workspace_panel = Panel(
            stats,
            title="Workspace",
            border_style="blue",
            box=box.ROUNDED,
            padding=(0, 1),
        )
        self._mount(Columns([commands, workspace_panel], expand=True, padding=(0, 3)))

        self._set_hint("Type `/` for suggestions. Use arrows + Tab + Enter for quick command pick.")
        self._refresh_suggestions(self._input().text)

    def _show_help_screen(self) -> None:
        self.mode = "home"
        self._clear_content()

        self._mount(
            Panel(
                Text("Help", justify="center", style="bold cyan"),
                subtitle="Use top input only. Content below is scrollable.",
                border_style="cyan",
            )
        )

        guide = RichTable(title="Keybindings", header_style="bold white")
        guide.add_column("Key")
        guide.add_column("Action")
        guide.add_row("Ctrl+Enter", "Submit command or provider payload")
        guide.add_row("Ctrl+L", "Clear top input")
        guide.add_row("PageUp / PageDown", "Scroll content region")
        guide.add_row("Ctrl+D", "Exit app")
        guide.add_row("Command starts with /", "Command mode")
        guide.add_row("Plain text", "Provider payload mode")
        self._mount(guide)

        self._set_hint("Commands: /home /saved /claude /gpt /gemini /exit")
        self._refresh_suggestions(self._input().text)

    def _show_provider_screen(self, provider: Provider) -> None:
        self.mode = "provider"
        self.active_provider = provider
        self.saved_commands = {}
        self._clear_content()

        self._mount(
            Panel(
                Text(f"{provider.value.upper()} Provider", justify="center", style="bold green"),
                subtitle="Paste questions/answers or PDF paths in top input, then Ctrl+Enter",
                border_style="green",
            )
        )

        flow = RichTable(title="Flow", header_style="bold white")
        flow.add_column("Step")
        flow.add_column("Details")
        flow.add_row("1", "Paste LEK text payload in the top input box")
        flow.add_row("2", "Optional: include dragged PDF file paths")
        flow.add_row("3", "Press Ctrl+Enter to run")
        flow.add_row("4", "Screen replaces with run summary and breakdown")
        self._mount(flow)

        self._set_hint("Provider mode active. Commands: /back /saved /home")
        self._refresh_suggestions(self._input().text)

    def _show_processing_screen(self, provider: Provider, pdf_count: int) -> None:
        self.mode = "provider"
        self._clear_content()

        label = f"Processing {provider.value} run"
        if pdf_count:
            label += f" with {pdf_count} PDF upload(s)"
        self._mount(
            Panel(
                Text(label, justify="center", style="bold cyan"),
                subtitle="Please wait...",
                border_style="cyan",
            )
        )
        self._content().mount(LoadingIndicator())
        self._set_hint("Running...")

    def _show_provider_result(
        self,
        provider: Provider,
        rows: list[dict[str, str]],
        uploads: list[UploadedPDF],
        csv_path: Path,
        timestamp: str,
        requested_uploads: int,
    ) -> None:
        self.mode = "provider_result"
        self.active_provider = provider
        self._clear_content()

        summary = RichTable(title=f"{provider.value.upper()} Summary", show_header=False)
        summary.add_column("Key", style="bold cyan")
        summary.add_column("Value")
        summary.add_row("Provider", provider.value)
        summary.add_row("Rows", str(len(rows)))
        summary.add_row("PDF Uploads", f"{len(uploads)}/{requested_uploads}")
        summary.add_row("CSV", str(csv_path))
        summary.add_row("Generated", timestamp)
        self._mount(summary)

        if uploads:
            table = RichTable(title="Uploaded PDFs", header_style="bold magenta")
            table.add_column("#", justify="right")
            table.add_column("original")
            table.add_column("uploaded_as")
            table.add_column("size", justify="right")
            for idx, upload in enumerate(uploads, start=1):
                table.add_row(
                    str(idx),
                    str(upload.original_path),
                    str(upload.staged_path),
                    _format_bytes(upload.size_bytes),
                )
            self._mount(table)

        breakdown = RichTable(title="Question/Answer Breakdown", header_style="bold white")
        breakdown.add_column("#", justify="right", style="dim")
        breakdown.add_column("question", style="cyan")
        breakdown.add_column("answer")
        breakdown.add_column("probability", justify="right")
        for idx, row in enumerate(rows, start=1):
            breakdown.add_row(
                str(idx),
                row.get("question", ""),
                row.get("answer", ""),
                row.get("probability", ""),
            )
        if not rows:
            breakdown.add_row("-", "[yellow]No parsable question rows[/yellow]", "", "")
        self._mount(breakdown)

        self._set_hint("You can submit another payload or use /home /saved /back.")
        self._refresh_suggestions(self._input().text)

    def _build_saved_command_map(
        self, saved: list[dict[str, str]], base_dir: Path
    ) -> dict[str, dict[str, str]]:
        commands: dict[str, dict[str, str]] = {}
        filename_counts: dict[str, int] = defaultdict(int)
        for item in saved:
            filename_counts[Path(item["path"]).name] += 1

        for item in saved:
            path = Path(item["path"])
            try:
                rel = path.relative_to(base_dir).as_posix()
            except ValueError:
                rel = path.name
            commands[f"/{rel}".lower()] = item
            if filename_counts[path.name] == 1:
                commands[f"/{path.name}".lower()] = item
        return commands

    def _show_saved_screen(self) -> None:
        self.mode = "saved"
        self._clear_content()

        base_dir = Path("outputs")
        saved = list_saved_csvs(base_dir=base_dir)
        self.saved_commands = self._build_saved_command_map(saved=saved, base_dir=base_dir)

        self._mount(
            Panel(
                Text("Saved Results", justify="center", style="bold blue"),
                subtitle="Open details by typing the file command in top input",
                border_style="blue",
            )
        )

        if not saved:
            self._mount(Panel("No saved CSV files yet.", border_style="yellow"))
            self._set_hint("Run /claude /gpt /gemini first.")
            return

        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        for item in saved:
            grouped[item["provider"]].append(item)

        tree = Tree("outputs/")
        for provider, items in sorted(grouped.items()):
            branch = tree.add(f"{provider} ({len(items)})")
            for item in items:
                branch.add(Path(item["path"]).name)
        self._mount(tree)

        listing = RichTable(title="Openable Files", header_style="bold cyan")
        listing.add_column("command", style="bold cyan")
        listing.add_column("provider")
        listing.add_column("created_at")
        listing.add_column("rows", justify="right")
        listing.add_column("file")
        for item in saved:
            path = Path(item["path"])
            try:
                rel = path.relative_to(base_dir).as_posix()
            except ValueError:
                rel = path.name
            listing.add_row(
                f"/{rel}",
                item["provider"],
                item["created_at"],
                item["row_count"],
                path.name,
            )
        self._mount(listing)

        self._set_hint("Saved mode: type /<provider>/<file.csv> or /back.")
        self._refresh_suggestions(self._input().text)

    def _show_saved_detail(self, item: dict[str, str]) -> None:
        self.mode = "saved_detail"
        self._clear_content()

        path = Path(item["path"])
        rows = read_csv_rows(path=path)
        self._mount(
            Panel(
                Text(path.name, justify="center", style="bold green"),
                subtitle="Detailed question/answer breakdown",
                border_style="green",
            )
        )

        meta = RichTable(title="Metadata", show_header=False)
        meta.add_column("Key", style="bold green")
        meta.add_column("Value")
        meta.add_row("Provider", item["provider"])
        meta.add_row("Created", item["created_at"])
        meta.add_row("Rows", item["row_count"])
        meta.add_row("Path", str(path))
        self._mount(meta)

        details = RichTable(title="Breakdown", header_style="bold white")
        details.add_column("#", justify="right", style="dim")
        details.add_column("question", style="cyan")
        details.add_column("answer")
        details.add_column("probability", justify="right")
        for idx, row in enumerate(rows, start=1):
            details.add_row(
                str(idx),
                row.get("question", ""),
                row.get("answer", ""),
                row.get("probability", ""),
            )
        if not rows:
            details.add_row("-", "[yellow]No readable rows[/yellow]", "", "")
        self._mount(details)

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
