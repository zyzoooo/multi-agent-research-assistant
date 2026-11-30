from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass(frozen=True)
class source:
    title: str
    url: str
    snippet: str


@dataclass
class research_note:
    agent: str
    query: str
    sources: list[source] = field(default_factory=list)
    summary: str = ""
    error: str | None = None


@dataclass
class report:
    question: str
    answer: str
    key_findings: list[str]
    sources: list[source]
    limitations: list[str]
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def as_markdown(self) -> str:
        lines = [f"# Research report\n\n**Question:** {self.question}", "", self.answer, "", "## Key findings"]
        lines += [f"- {item}" for item in self.key_findings]
        lines += ["", "## Sources"]
        lines += [f"- [{s.title}]({s.url}) — {s.snippet}" for s in self.sources]
        if self.limitations:
            lines += ["", "## Limitations"] + [f"- {item}" for item in self.limitations]
        return "\n".join(lines) + "\n"
