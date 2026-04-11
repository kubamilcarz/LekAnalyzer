# LEK Analyzer

Textual-based Python CLI for running LEK analysis flows with OpenAI, Gemini, or Claude and exporting CSV results.

## Screenshots

![Home screen](assets/home.png)

![Results screen](assets/results.png)

## Requirements

- Python `>=3.9.6` (Python 3.11+ recommended)
- `pip`
- Internet access for provider APIs (OpenAI, Gemini, Claude)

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

## Installation (full setup)

1. Clone and enter the project:

```bash
git clone https://github.com/kubamilcarz/LekAnalyzer.git
cd LekAnalyzer
```

2. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. Upgrade packaging tools:

```bash
python -m pip install --upgrade pip setuptools wheel
```

4. Install the app and all project dependencies:

```bash
python -m pip install -e .
```

5. (Optional) Install developer/test dependencies:

```bash
python -m pip install -e ".[dev]"
```

6. Create `.env` in the project root and add API keys:

```bash
cat > .env << 'EOF'
OPENAI_API_KEY=your_openai_key
GEMINI_API_KEY=your_gemini_key
ANTHROPIC_API_KEY=your_anthropic_key
EOF
```

You can skip keys for providers you do not plan to use.

7. Run the app:

```bash
lek-analyzer
```

If the command is not available in your shell, run:

```bash
python cli.py
```

## Optional: Build a standalone executable

```bash
python -m pip install pyinstaller
pyinstaller --onefile --name lekanalyzer cli.py
```

The binary will be created under `dist/`.

## Run Tests

```bash
pytest
```

## Quick Run (minimal)

```bash
pip install -e .
lek-analyzer
```
