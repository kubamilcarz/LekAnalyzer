from __future__ import annotations

from dataclasses import dataclass, field

from domain import Provider, SavedRun


@dataclass
class AppState:
    mode: str = "home"
    active_provider: Provider | None = None
    active_saved_filename: str | None = None
    saved_filter_query: str = ""
    saved_commands: dict[str, SavedRun] = field(default_factory=dict)
    filtered_suggestions: list[str] = field(default_factory=list)
    selected_suggestion: int = 0
    command_history: list[str] = field(default_factory=list)
    history_index: int | None = None
    history_draft: str = ""
    last_payload_provider: Provider | None = None
    last_payload_raw: str = ""
    last_context: str = ""
    last_hint: str = ""
    last_screen_text: str = ""
