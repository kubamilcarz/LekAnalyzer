# LEK Analyzer

Textual-based Python CLI for running mock LEK analysis flows and exporting CSV results.

## Features (v1)

- Layered architecture:
  - `presentation/` (Textual CLI)
  - `application/` (use-cases and orchestration)
  - `domain/` (typed core models/rules)
  - `infrastructure/` (mock analyzer, local file adapters)
- Screen-based UX: each action replaces the previous content screen
- Static top input field that stays visible across screens
- Scrollable content area for long results
- Provider modes: `/claude`, `/gpt`, `/gemini`
- Saved browser mode: `/saved` with file-command drill-down to detail view
- Paste raw questions/answers text and submit with `Ctrl+Enter`
- Drag/drop PDF file paths into input to stage uploads for provider requests
- Processing progress indicator while mock analysis runs
- Auto-saved CSV results with columns:
  - `question`
  - `answer`
  - `probability`
- Saved runs listing with per-file preview in terminal

## Prompt Storage

- LEK system prompt (PL): `prompts/system_prompt_pl.txt`

## Run

```bash
pip install -e .
lek-analyzer
```

Or:

```bash
python cli.py
```
