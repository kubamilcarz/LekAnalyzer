# LEK Analyzer

Textual-based Python CLI for running LEK analysis flows with OpenAI, Gemini, or Claude and exporting CSV results.

## Features (v1)

- Layered architecture:
  - `presentation/` (Textual CLI)
  - `application/` (use-cases and orchestration)
  - `domain/` (typed core models/rules)
  - `infrastructure/` (provider API adapters, local file adapters)
- Screen-based UX: each action replaces the previous content screen
- Static top input field that stays visible across screens
- Scrollable content area for long results
- Provider modes: `/claude`, `/gpt`, `/gemini`
- Saved browser mode: `/saved` with file-command drill-down to detail view
- Paste raw questions/answers text and submit with `Ctrl+Enter`
- Drag/drop attachment file paths (`.pdf`, `.doc`, `.docx`) into input to stage uploads
- Supports mixed input in one run: pasted text + attachments
- Processing progress indicator while provider call runs
- Auto-saved CSV results with columns:
  - `question`
  - `answer`
  - `probability`
  - `reason`
- Saved runs listing with per-file preview in terminal

## Prompt Storage

- LEK system prompt (PL): `prompts/system_prompt_pl.txt`
- Attachment-aware prompt (PL, PDF/DOC/DOCX context): `prompts/attachment_prompt_pl.txt`

## Environment Variables

The app auto-loads `./.env` on startup.

- `OPENAI_API_KEY`
- `GEMINI_API_KEY`
- `ANTHROPIC_API_KEY` (preferred) or `CLAUDE_API_KEY` (supported alias)
- Optional model overrides:
  - `OPENAI_MODEL` (default: `gpt-5-4-2026-03-05`)
  - `GEMINI_MODEL` (default: `gemini-3-flash-preview`)
  - `CLAUDE_MODEL` (default: `claude-sonnet-4-6`)

Example `.env`:

```bash
OPENAI_API_KEY=...
GEMINI_API_KEY=...
ANTHROPIC_API_KEY=...
```

## Run

```bash
pip install -e .
lek-analyzer
```

Or:

```bash
python cli.py
```
