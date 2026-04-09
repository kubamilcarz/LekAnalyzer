from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from rich import box
from rich.columns import Columns
from rich.console import RenderableType
from rich.panel import Panel
from rich.table import Table as RichTable
from rich.text import Text
from rich.tree import Tree
from textual.widgets import LoadingIndicator

from services.mock_analyzer import Provider
from services.provider_input import UploadedPDF


def _format_bytes(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def build_saved_command_map(
    saved: list[dict[str, str]], base_dir: Path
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


def home_renderables(saved: list[dict[str, str]]) -> list[RenderableType]:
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
    guide.add_row("PageUp / PageDown", "Scroll content region")
    guide.add_row("Ctrl+D", "Exit app")
    guide.add_row("Command starts with /", "Command mode")
    guide.add_row("Plain text", "Provider payload mode")
    return [title, guide]


def provider_renderables(provider: Provider) -> list[RenderableType]:
    title = Panel(
        Text(f"{provider.value.upper()} Provider", justify="center", style="bold green"),
        subtitle="Paste questions/answers or PDF paths in top input, then Ctrl+Enter",
        border_style="green",
    )

    flow = RichTable(title="Flow", header_style="bold white")
    flow.add_column("Step")
    flow.add_column("Details")
    flow.add_row("1", "Paste LEK text payload in the top input box")
    flow.add_row("2", "Optional: include dragged PDF file paths")
    flow.add_row("3", "Press Ctrl+Enter to run")
    flow.add_row("4", "Screen replaces with run summary and breakdown")
    return [title, flow]


def processing_renderables(provider: Provider, pdf_count: int) -> list[RenderableType]:
    label = f"Processing {provider.value} run"
    if pdf_count:
        label += f" with {pdf_count} PDF upload(s)"
    return [
        Panel(
            Text(label, justify="center", style="bold cyan"),
            subtitle="Please wait...",
            border_style="cyan",
        ),
        LoadingIndicator(),
    ]


def provider_result_renderables(
    provider: Provider,
    rows: list[dict[str, str]],
    uploads: list[UploadedPDF],
    csv_path: Path,
    timestamp: str,
    requested_uploads: int,
) -> list[RenderableType]:
    result: list[RenderableType] = []

    summary = RichTable(title=f"{provider.value.upper()} Summary", show_header=False)
    summary.add_column("Key", style="bold cyan")
    summary.add_column("Value")
    summary.add_row("Provider", provider.value)
    summary.add_row("Rows", str(len(rows)))
    summary.add_row("PDF Uploads", f"{len(uploads)}/{requested_uploads}")
    summary.add_row("CSV", str(csv_path))
    summary.add_row("Generated", timestamp)
    result.append(summary)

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
        result.append(table)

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
    result.append(breakdown)
    return result


def saved_renderables(saved: list[dict[str, str]], base_dir: Path) -> list[RenderableType]:
    title = Panel(
        Text("Saved Results", justify="center", style="bold blue"),
        subtitle="Open details by typing the file command in top input",
        border_style="blue",
    )
    result: list[RenderableType] = [title]

    if not saved:
        result.append(Panel("No saved CSV files yet.", border_style="yellow"))
        return result

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for item in saved:
        grouped[item["provider"]].append(item)

    tree = Tree("outputs/")
    for provider, items in sorted(grouped.items()):
        branch = tree.add(f"{provider} ({len(items)})")
        for item in items:
            branch.add(Path(item["path"]).name)
    result.append(tree)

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
    result.append(listing)
    return result


def saved_detail_renderables(item: dict[str, str], rows: list[dict[str, str]]) -> list[RenderableType]:
    path = Path(item["path"])
    title = Panel(
        Text(path.name, justify="center", style="bold green"),
        subtitle="Detailed question/answer breakdown",
        border_style="green",
    )

    meta = RichTable(title="Metadata", show_header=False)
    meta.add_column("Key", style="bold green")
    meta.add_column("Value")
    meta.add_row("Provider", item["provider"])
    meta.add_row("Created", item["created_at"])
    meta.add_row("Rows", item["row_count"])
    meta.add_row("Path", str(path))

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
    return [title, meta, details]


def mount_renderables(mount_fn: Any, renderables: list[RenderableType]) -> None:
    for renderable in renderables:
        mount_fn(renderable)

