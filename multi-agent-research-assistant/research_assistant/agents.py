import asyncio
from collections.abc import Sequence

from .models import report, research_note, source
from .providers import llm_provider, provider_error, retryable_provider_error, search_provider


async def with_retries(operation, attempts: int = 3, base_delay: float = 0.3):
    for attempt in range(attempts):
        try:
            return await operation()
        except retryable_provider_error:
            if attempt == attempts - 1:
                raise
            await asyncio.sleep(base_delay * (2**attempt))


class researcher_agent:
    def __init__(self, name: str, search: search_provider):
        self.name, self.search = name, search

    async def run(self, question: str, angle: str) -> research_note:
        query = f"{question} — {angle}"
        try:
            sources = await with_retries(lambda: self.search.search(query))
            summary = f"{self.name} found {len(sources)} sources focused on {angle}."
            return research_note(self.name, query, sources, summary)
        except (retryable_provider_error, provider_error) as exc:
            return research_note(self.name, query, error=str(exc))


class analyst_agent:
    def __init__(self, llm: llm_provider):
        self.llm = llm

    async def run(self, question: str, notes: Sequence[research_note]) -> str:
        evidence = "\n".join(f"[{s.title}] {s.snippet}" for n in notes for s in n.sources)
        try:
            return await with_retries(lambda: self.llm.complete("You are an evidence analyst. Be precise and flag uncertainty.", f"Question: {question}\nEvidence:\n{evidence}"))
        except (retryable_provider_error, provider_error) as exc:
            return f"The analyst could not complete the synthesis: {exc}"


class judge_agent:
    def __init__(self, llm: llm_provider):
        self.llm = llm

    async def run(self, question: str, analysis: str, sources: list[source]) -> report:
        try:
            answer = await with_retries(lambda: self.llm.complete("You are a strict editor. Write a concise, useful final answer.", f"Question: {question}\nDraft analysis: {analysis}"))
        except (retryable_provider_error, provider_error) as exc:
            answer = f"The final editor could not complete the answer: {exc}"
        findings = [line.strip("- ") for line in analysis.splitlines() if line.strip()][:3] or [analysis]
        limitations = ["Demo mode uses placeholder sources; configure API keys for live research."] if any("example.com" in s.url for s in sources) else []
        return report(question, answer, findings, sources, limitations)


class research_orchestrator:
    def __init__(self, search: search_provider, llm: llm_provider):
        self.researchers = [researcher_agent("Researcher", search), researcher_agent("Skeptic", search)]
        self.analyst, self.judge = analyst_agent(llm), judge_agent(llm)

    async def run(self, question: str) -> report:
        notes = await asyncio.gather(*(agent.run(question, angle) for agent, angle in zip(self.researchers, ["background and current facts", "counterarguments and risks"])))
        analysis = await self.analyst.run(question, notes)
        sources = [source for note in notes for source in note.sources]
        return await self.judge.run(question, analysis, sources)
