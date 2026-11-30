import argparse
import asyncio
from pathlib import Path

from dotenv import load_dotenv

from .agents import research_orchestrator
from .providers import build_providers, provider_error


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a team of research agents a question.")
    parser.add_argument("question", nargs="+", help="The question to investigate")
    parser.add_argument("--out", type=Path, help="Optionally write the report to a Markdown file")
    args = parser.parse_args()
    question = " ".join(args.question).strip()
    if not question:
        parser.error("question cannot be empty")
    load_dotenv()
    try:
        search, llm = build_providers()
    except provider_error as exc:
        parser.error(str(exc))
    report = asyncio.run(research_orchestrator(search, llm).run(question))
    markdown = report.as_markdown()
    if args.out:
        args.out.write_text(markdown, encoding="utf-8")
        print(f"Wrote report to {args.out}")
    else:
        print(markdown)
