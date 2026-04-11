from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Callable

from rich import box
from rich.columns import Columns
from rich.console import RenderableType
from rich.panel import Panel
from rich.table import Table as RichTable
from rich.text import Text
from rich.tree import Tree
from textual.widgets import LoadingIndicator, Static

from domain import AnalysisRow, Provider, SavedRun, UploadedAttachment, summarize_confidence


class FunSpinner(Static):
    _FRAMES = ["-", "\\", "|", "/"]

    def __init__(self, label: str) -> None:
        super().__init__("", id="fun_spinner")
        self._label = label
        self._index = 0

    def on_mount(self) -> None:
        self._render_frame()
        self.set_interval(0.12, self._render_frame)

    def _render_frame(self) -> None:
        frame = self._FRAMES[self._index % len(self._FRAMES)]
        self._index += 1
        self.update(Text(f"{frame} {self._label}", style="bold magenta"))


def _format_bytes(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def build_saved_command_map(
    saved: list[SavedRun], base_dir: Path
) -> dict[str, SavedRun]:
    commands: dict[str, SavedRun] = {}
    filename_counts: dict[str, int] = defaultdict(int)
    for item in saved:
        filename_counts[item.path.name] += 1

    for item in saved:
        path = item.path
        try:
            rel = path.relative_to(base_dir).as_posix()
        except ValueError:
            rel = path.name
        commands[f"/{rel}".lower()] = item
        if filename_counts[path.name] == 1:
            commands[f"/{path.name}".lower()] = item
    return commands


def home_renderables(saved: list[SavedRun]) -> list[RenderableType]:
    latest = saved[0].created_at if saved else "n/a"
    per_provider: dict[str, int] = defaultdict(int)
    for item in saved:
        per_provider[item.provider] += 1

    header = Panel(
        Text("Welcome to LEK Analyzer", justify="center", style="bold cyan"),
        subtitle="Research CLI for LEK Question Evaluation",
        subtitle_align="center",
        border_style="cyan",
        box=box.ROUNDED,
        padding=(1, 2),
    )

    commands = RichTable(
        title="Actions",
        box=box.ROUNDED,
        header_style="bold magenta",
        pad_edge=True,
    )
    commands.add_column("Key", style="bold", width=10)
    commands.add_column("Command", min_width=20)
    commands.add_row("/saved", "see saved")
    commands.add_row("/open-latest", "open latest saved detail")
    commands.add_row("/claude", "claude")
    commands.add_row("/gpt", "gpt")
    commands.add_row("/gemini", "gemini")
    commands.add_row("/rerun", "rerun last provider payload")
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

    return [header, "", Columns([commands, workspace_panel], expand=True, padding=(0, 3))]


def help_renderables() -> list[RenderableType]:
    title = Panel(
        Text("Help", justify="center", style="bold cyan"),
        subtitle="Use top input only. Content below is scrollable.",
        border_style="cyan",
    )

    guide = RichTable(title="Keybindings", header_style="bold white")
    guide.add_column("Key")
    guide.add_column("Action")
    guide.add_row("Ctrl+Enter", "Submit command or provider payload")
    guide.add_row("Ctrl+L", "Clear top input")
    guide.add_row("Ctrl+Y", "Copy currently visible screen text")
    guide.add_row("PageUp / PageDown", "Scroll content region")
    guide.add_row("Up / Down", "Suggestions in command mode; input history at top/bottom")
    guide.add_row("Ctrl+D", "Exit app")
    guide.add_row("/copy", "Copy current screen text to clipboard")
    guide.add_row("/select", "Open selectable text block for manual copy")
    guide.add_row("Command starts with /", "Command mode")
    guide.add_row("/saved gpt | /saved today", "Filter saved list")
    guide.add_row("/open-latest | /rerun", "Result flow quick actions")
    guide.add_row("Plain text", "Provider payload mode")
    return [title, guide]


def provider_renderables(provider: Provider) -> list[RenderableType]:
    title = Panel(
        Text(f"{provider.value.upper()} Provider", justify="center", style="bold green"),
        subtitle=(
            "Paste questions/answers or attachment paths (PDF/DOC/DOCX) in top input, "
            "then Ctrl+Enter"
        ),
        border_style="green",
    )
    return [title]


def processing_renderables(provider: Provider, attachment_count: int) -> list[RenderableType]:
    label = f"Processing {provider.value} run"
    if attachment_count:
        label += f" with {attachment_count} attachment upload(s)"
    stage_label = f"Preparing final analysis for {provider.value.upper()}..."
    return [
        Panel(
            Text(label, justify="center", style="bold cyan"),
            subtitle="Brewing a diagnosis-grade answer...",
            border_style="cyan",
        ),
        FunSpinner(stage_label),
        LoadingIndicator(),
    ]


def provider_result_renderables(
    provider: Provider,
    rows: list[AnalysisRow],
    uploads: list[UploadedAttachment],
    csv_path: Path,
    timestamp: str,
    requested_uploads: int,
    notices: list[str],
) -> list[RenderableType]:
    result: list[RenderableType] = []

    summary = RichTable(title=f"{provider.value.upper()} Summary", show_header=False)
    summary.add_column("Key", style="bold cyan")
    summary.add_column("Value")
    summary.add_row("Provider", provider.value)
    summary.add_row("Rows", str(len(rows)))
    summary.add_row("Attachments", f"{len(uploads)}/{requested_uploads}")
    summary.add_row("CSV", str(csv_path))
    summary.add_row("Generated", timestamp)
    result.append(summary)

    quick_actions = RichTable(title="Quick Actions", header_style="bold green")
    quick_actions.add_column("Command", style="bold green", width=14)
    quick_actions.add_column("What it does")
    quick_actions.add_row("/open-latest", "Open most recently saved result")
    quick_actions.add_row("/saved", "Browse all saved results")
    quick_actions.add_row("/rerun", "Re-run the last submitted payload")
    quick_actions.add_row("/back", "Return to provider input")
    result.append(quick_actions)

    if notices:
        note_text = Text("\n".join(f"- {notice}" for notice in notices), style="yellow")
        result.append(Panel(note_text, title="Notices", border_style="yellow"))

    if uploads:
        table = RichTable(title="Uploaded Attachments", header_style="bold magenta")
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
        result.append(table)

    breakdown = RichTable(
        title="Question/Answer Breakdown",
        header_style="bold white",
        show_lines=True,
    )
    breakdown.add_column("#", justify="right", style="dim")
    breakdown.add_column("question", style="cyan")
    breakdown.add_column("answer")
    breakdown.add_column("probability", justify="right")
    breakdown.add_column("reason")
    for idx, row in enumerate(rows, start=1):
        breakdown.add_row(
            str(idx),
            row.question,
            row.answer,
            row.probability,
            row.reason,
        )
    if not rows:
        breakdown.add_row("-", "[yellow]No parsable question rows[/yellow]", "", "", "")
    result.append(breakdown)
    return result


def saved_renderables(
    saved: list[SavedRun], base_dir: Path, filter_query: str, total_count: int
) -> list[RenderableType]:
    subtitle = "Open details by typing the file command in top input"
    if filter_query:
        subtitle = f"Filter: {filter_query!r} | Open details via file command"
    title = Panel(
        Text("Saved Results", justify="center", style="bold blue"),
        subtitle=subtitle,
        border_style="blue",
    )
    result: list[RenderableType] = [title]

    if total_count == 0:
        ctas = RichTable(title="Next Steps", header_style="bold yellow")
        ctas.add_column("Command", style="bold yellow", width=16)
        ctas.add_column("Action")
        ctas.add_row("/gpt", "Run first analysis with GPT")
        ctas.add_row("/claude", "Run first analysis with Claude")
        ctas.add_row("/gemini", "Run first analysis with Gemini")
        ctas.add_row("/help", "See all input and command patterns")
        result.append(Panel("No saved CSV files yet.", border_style="yellow"))
        result.append(ctas)
        return result

    if not saved:
        ctas = RichTable(title="No Matches", header_style="bold yellow")
        ctas.add_column("Command", style="bold yellow", width=16)
        ctas.add_column("Action")
        ctas.add_row("/saved", "Show all saved runs")
        ctas.add_row("/saved today", "Filter to runs from today")
        ctas.add_row("/saved gpt", "Filter to GPT runs")
        ctas.add_row("/saved <keyword>", "Filter by filename/provider/date")
        result.append(
            Panel(f"No saved files matched filter: {filter_query!r}", border_style="yellow")
        )
        result.append(ctas)
        return result

    grouped: dict[str, list[SavedRun]] = defaultdict(list)
    for item in saved:
        grouped[item.provider].append(item)

    tree = Tree("outputs/")
    for provider, items in sorted(grouped.items()):
        branch = tree.add(f"{provider} ({len(items)})")
        for item in items:
            branch.add(item.path.name)
    result.append(tree)

    listing = RichTable(title="Openable Files", header_style="bold cyan")
    listing.add_column("command", style="bold cyan")
    listing.add_column("provider")
    listing.add_column("created_at")
    listing.add_column("rows", justify="right")
    listing.add_column("file")
    for item in saved:
        path = item.path
        try:
            rel = path.relative_to(base_dir).as_posix()
        except ValueError:
            rel = path.name
        listing.add_row(
            f"/{rel}",
            item.provider,
            item.created_at,
            str(item.row_count),
            path.name,
        )
    result.append(listing)
    return result


def saved_detail_renderables(item: SavedRun, rows: list[AnalysisRow]) -> list[RenderableType]:
    path = item.path
    title = Panel(
        Text(path.name, justify="center", style="bold green"),
        subtitle="Detailed question/answer breakdown",
        border_style="green",
    )

    meta = RichTable(title="Metadata", show_header=False)
    meta.add_column("Key", style="bold green")
    meta.add_column("Value")
    meta.add_row("Provider", item.provider)
    meta.add_row("Created", item.created_at)
    meta.add_row("Rows", str(item.row_count))
    meta.add_row("Path", str(path))

    preview = RichTable(title="Preview (First 3 Rows)", header_style="bold cyan", show_lines=True)
    preview.add_column("#", justify="right", style="dim")
    preview.add_column("question", style="cyan")
    preview.add_column("answer")
    preview.add_column("probability", justify="right")
    preview.add_column("reason")
    for idx, row in enumerate(rows[:3], start=1):
        preview.add_row(
            str(idx),
            row.question,
            row.answer,
            row.probability,
            row.reason,
        )
    if not rows:
        preview.add_row("-", "[yellow]No readable rows[/yellow]", "", "", "")

    confidence_summary = summarize_confidence(rows)

    confidence = RichTable(title="Confidence Distribution", header_style="bold magenta")
    confidence.add_column("Band")
    confidence.add_column("Count", justify="right")
    confidence.add_row("High (70-100%)", str(confidence_summary.high))
    confidence.add_row("Medium (40-69%)", str(confidence_summary.medium))
    confidence.add_row("Low (0-39%)", str(confidence_summary.low))
    confidence.add_row("Unparseable", str(confidence_summary.unknown))
    confidence.add_row("Average", confidence_summary.average)

    details = RichTable(title="Breakdown", header_style="bold white", show_lines=True)
    details.add_column("#", justify="right", style="dim")
    details.add_column("question", style="cyan")
    details.add_column("answer")
    details.add_column("probability", justify="right")
    details.add_column("reason")
    for idx, row in enumerate(rows, start=1):
        details.add_row(
            str(idx),
            row.question,
            row.answer,
            row.probability,
            row.reason,
        )
    if not rows:
        details.add_row("-", "[yellow]No readable rows[/yellow]", "", "", "")
    return [title, meta, Columns([preview, confidence], expand=True, padding=(0, 3)), details]


def mount_renderables(
    mount_fn: Callable[[RenderableType], None], renderables: list[RenderableType]
) -> None:
    for renderable in renderables:
        mount_fn(renderable)
