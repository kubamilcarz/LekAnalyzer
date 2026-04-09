from __future__ import annotations

from pathlib import Path
from time import sleep

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from services.mock_analyzer import Provider, analyze_raw_text
from storage.csv_store import list_saved_csvs, preview_csv_rows, save_rows

app = typer.Typer(add_completion=False, no_args_is_help=False)
console = Console()


def _show_welcome() -> None:
    console.print(
        Panel.fit(
            "[bold cyan]Welcome to LEK Analyzer[/bold cyan]",
            border_style="cyan",
        )
    )


def _show_main_menu() -> None:
    menu = Table(title="Main Menu", show_header=True, header_style="bold magenta")
    menu.add_column("Option", style="bold")
    menu.add_column("Action")
    menu.add_row("1", "see saved")
    menu.add_row("2", "claude")
    menu.add_row("3", "gpt")
    menu.add_row("4", "gemini")
    menu.add_row("0", "exit")
    console.print(menu)


def _read_multiline_input() -> str:
    console.print(
        "[bold]Paste your LEK questions and answers text below.[/bold]\n"
        "Finish with EOF (`Ctrl-D` on macOS/Linux, `Ctrl-Z` then Enter on Windows)."
    )
    lines: list[str] = []
    while True:
        try:
            lines.append(input())
        except EOFError:
            break
    return "\n".join(lines).strip()


def _render_result_table(provider: Provider, rows: list[dict[str, str]]) -> None:
    title = f"{provider.value.upper()} Results"
    table = Table(title=title, header_style="bold green")
    table.add_column("question", overflow="fold")
    table.add_column("answer", overflow="fold")
    table.add_column("probability", justify="right")

    for row in rows:
        table.add_row(row["question"], row["answer"], row["probability"])

    console.print(table)


def _run_provider_flow(provider: Provider) -> None:
    raw_text = _read_multiline_input()
    if not raw_text:
        console.print("[yellow]No input received. Returning to menu.[/yellow]")
        return

    with console.status(f"[bold green]Analyzing with {provider.value}...[/bold green]"):
        sleep(1.2)
        rows = analyze_raw_text(raw_text=raw_text, provider=provider)

    csv_path = save_rows(provider=provider, rows=rows, base_dir=Path("outputs"))
    _render_result_table(provider=provider, rows=rows)
    console.print(f"[bold cyan]Saved:[/bold cyan] {csv_path}")


def _render_saved_table(saved: list[dict[str, str]]) -> None:
    table = Table(title="Saved Runs", header_style="bold blue")
    table.add_column("provider")
    table.add_column("created_at")
    table.add_column("rows", justify="right")
    table.add_column("file")

    for item in saved:
        table.add_row(
            item["provider"],
            item["created_at"],
            item["row_count"],
            item["path"],
        )
    console.print(table)


def _show_saved_runs() -> None:
    saved = list_saved_csvs(base_dir=Path("outputs"))
    if not saved:
        console.print("[yellow]No saved CSV results found.[/yellow]")
        return

    _render_saved_table(saved)
    for item in saved:
        path = Path(item["path"])
        preview = preview_csv_rows(path=path, limit=3)
        console.print(Panel.fit(f"[bold]{path.name}[/bold]", border_style="green"))
        preview_table = Table(header_style="bold white")
        preview_table.add_column("question", overflow="fold")
        preview_table.add_column("answer", overflow="fold")
        preview_table.add_column("probability", justify="right")
        for row in preview:
            preview_table.add_row(
                row.get("question", ""),
                row.get("answer", ""),
                row.get("probability", ""),
            )
        console.print(preview_table)


def _handle_choice(choice: str) -> bool:
    if choice == "1":
        _show_saved_runs()
        return True
    if choice == "2":
        _run_provider_flow(Provider.CLAUDE)
        return True
    if choice == "3":
        _run_provider_flow(Provider.GPT)
        return True
    if choice == "4":
        _run_provider_flow(Provider.GEMINI)
        return True
    if choice == "0":
        console.print("[bold]Goodbye.[/bold]")
        return False

    console.print("[red]Unknown option. Please choose 0-4.[/red]")
    return True


@app.command()
def main() -> None:
    _show_welcome()
    keep_running = True
    while keep_running:
        _show_main_menu()
        choice = Prompt.ask("Choose option", default="1")
        keep_running = _handle_choice(choice.strip())


if __name__ == "__main__":
    app()
