import asyncio

from research_assistant.agents import research_orchestrator
from research_assistant.providers import build_llm_provider, demo_llm_provider, demo_search_provider


def test_orchestrator_returns_cited_report():
    report = asyncio.run(research_orchestrator(demo_search_provider(), demo_llm_provider()).run("How should a team evaluate a new market?"))
    assert report.answer
    assert len(report.sources) == 4
    assert "## Sources" in report.as_markdown()


def test_demo_provider_is_default(monkeypatch):
    monkeypatch.delenv("AI_PROVIDER", raising=False)
    assert isinstance(build_llm_provider(), demo_llm_provider)
