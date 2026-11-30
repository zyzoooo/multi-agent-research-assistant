# Multi-Agent Research Assistant

An asynchronous Python research team that turns a complex question into a structured, cited report. The example challenge is **automating competitive analysis**: two research agents investigate different angles, an analyst compares the evidence, and a judge/editor produces the final report.

## Architecture

```text
Question
   │
   ├── Researcher: background + current facts ──┐
   └── Skeptic: counterarguments + risks ────────┤  (asyncio.gather)
                                                ▼
                                      Analyst: synthesize evidence
                                                │
                                                ▼
                                      Judge: check + format report
```

Each agent has one responsibility and communicates through typed dataclasses. External providers are isolated behind small interfaces, so the orchestration can be tested with deterministic demo providers. API calls retry transient failures with exponential backoff; a failed research branch is recorded instead of crashing the whole run.

## Quick start

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows: .venv\Scripts\Activate.ps1
pip install -e .
copy .env.example .env  # Windows; use cp on macOS/Linux
research-assistant "How should a startup compare two competitors?" --out report.md
# Or, without installing the console script:
python -m research_assistant "How should a startup compare two competitors?" --out report.md
```

The command works immediately in demo mode. Set `AI_PROVIDER` in `.env` to use another model:

| Provider | Required settings | Example model |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | `gpt-4o-mini` |
| `claude` | `CLAUDE_API_KEY` | `claude-3-5-haiku-latest` |
| `gemini` | `GEMINI_API_KEY` | `gemini-2.0-flash` |
| `deepseek` | `DEEPSEEK_API_KEY` | `deepseek-chat` |
| `ollama` | Ollama running locally | `llama3.2` |

Set `AI_MODEL` to override the default. DeepSeek and Ollama use their OpenAI-compatible chat APIs. Add `BRAVE_SEARCH_API_KEY` for live web search; otherwise the deterministic demo search provider is used.

For Ollama, start the local server and download a model first:

```bash
ollama serve
ollama pull llama3.2
```

Then set `AI_PROVIDER=ollama` in `.env`.

## Development

```bash
python -m pytest
```

## Demo video

Add a short screen recording here after recording the CLI run:

`[Watch the demo](https://youtu.be/REPLACE_WITH_YOUR_VIDEO_ID)`

## Next steps

- Add source deduplication and domain-quality scoring.
- Persist agent messages for observability.
- Add a human approval step before publishing a report.
- Replace the simple editor with structured JSON output validation.
