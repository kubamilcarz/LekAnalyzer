# LEK Analyzer

UI-only Python CLI for running mock LEK analysis flows and exporting CSV results.

## Features (v1)

- Interactive terminal menu:
  - `see saved`
  - `claude`
  - `gpt`
  - `gemini`
- Paste raw questions/answers text (multi-line, end with EOF)
- Loading animation while mock analysis runs
- Auto-saved CSV results with columns:
  - `question`
  - `answer`
  - `probability`
- Saved runs listing with per-file preview in terminal

## Run

```bash
pip install -e .
lek-analyzer
```

Or:

```bash
python cli.py
```
