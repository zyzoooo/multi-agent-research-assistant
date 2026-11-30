import asyncio
import json
import os
from typing import Any

import httpx

from .models import source


class retryable_provider_error(RuntimeError):
    """An upstream error that should be retried by the caller."""


class provider_error(RuntimeError):
    """An upstream error that should be shown to the user without retrying."""


class search_provider:
    async def search(self, query: str, limit: int = 5) -> list[source]:
        raise NotImplementedError


class demo_search_provider(search_provider):
    async def search(self, query: str, limit: int = 5) -> list[source]:
        await asyncio.sleep(0.05)
        return [
            source("Research planning guide", "https://example.com/research-planning", f"Background context for: {query}"),
            source("Evidence evaluation checklist", "https://example.com/evidence", "Compare source quality, recency, and agreement."),
        ][:limit]


class brave_search_provider(search_provider):
    def __init__(self, api_key: str, timeout: float = 20.0):
        self.api_key = api_key
        self.timeout = timeout

    async def search(self, query: str, limit: int = 5) -> list[source]:
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.get(
                    "https://api.search.brave.com/res/v1/web/search",
                    params={"q": query, "count": limit},
                    headers={"X-Subscription-Token": self.api_key, "Accept": "application/json"},
                )
                if response.status_code in {429, 500, 502, 503, 504}:
                    raise retryable_provider_error(f"search returned HTTP {response.status_code}")
                response.raise_for_status()
                results = response.json().get("web", {}).get("results", [])
                return [
                    source(r.get("title", "Untitled"), r["url"], r.get("description", ""))
                    for r in results[:limit]
                    if r.get("url")
                ]
        except httpx.HTTPStatusError as exc:
            raise provider_error(f"search provider returned HTTP {exc.response.status_code}") from exc
        except (httpx.TimeoutException, httpx.NetworkError, json.JSONDecodeError) as exc:
            raise retryable_provider_error(str(exc)) from exc


class llm_provider:
    async def complete(self, system: str, user: str) -> str:
        raise NotImplementedError


class demo_llm_provider(llm_provider):
    async def complete(self, system: str, user: str) -> str:
        await asyncio.sleep(0.05)
        return "A practical answer should combine the strongest evidence, explain uncertainty, and cite each important claim."


class openai_compatible_provider(llm_provider):
    def __init__(self, api_key: str, base_url: str, model: str, timeout: float = 45.0):
        self.api_key, self.base_url, self.model, self.timeout = api_key, base_url.rstrip("/"), model, timeout

    async def complete(self, system: str, user: str) -> str:
        payload: dict[str, Any] = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "temperature": 0.2}
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
                response = await client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
                if response.status_code in {429, 500, 502, 503, 504}:
                    raise retryable_provider_error(f"LLM returned HTTP {response.status_code}")
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"].strip()
        except httpx.HTTPStatusError as exc:
            raise provider_error(f"LLM provider returned HTTP {exc.response.status_code}") from exc
        except (httpx.TimeoutException, httpx.NetworkError, KeyError, json.JSONDecodeError) as exc:
            raise retryable_provider_error(str(exc)) from exc


class claude_provider(llm_provider):
    def __init__(self, api_key: str, model: str, timeout: float = 45.0):
        self.api_key, self.model, self.timeout = api_key, model, timeout

    async def complete(self, system: str, user: str) -> str:
        payload = {"model": self.model, "max_tokens": 2048, "system": system, "messages": [{"role": "user", "content": user}]}
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    "https://api.anthropic.com/v1/messages",
                    json=payload,
                    headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                )
                if response.status_code in {429, 500, 502, 503, 504}:
                    raise retryable_provider_error(f"Claude returned HTTP {response.status_code}")
                response.raise_for_status()
                content = response.json()["content"]
                return "\n".join(item["text"] for item in content if item.get("type") == "text").strip()
        except httpx.HTTPStatusError as exc:
            raise provider_error(f"Claude returned HTTP {exc.response.status_code}") from exc
        except (httpx.TimeoutException, httpx.NetworkError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise retryable_provider_error(str(exc)) from exc


class gemini_provider(llm_provider):
    def __init__(self, api_key: str, model: str, timeout: float = 45.0):
        self.api_key, self.model, self.timeout = api_key, model, timeout

    async def complete(self, system: str, user: str) -> str:
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0.2},
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(url, params={"key": self.api_key}, json=payload)
                if response.status_code in {429, 500, 502, 503, 504}:
                    raise retryable_provider_error(f"Gemini returned HTTP {response.status_code}")
                response.raise_for_status()
                parts = response.json()["candidates"][0]["content"]["parts"]
                return "\n".join(part["text"] for part in parts if "text" in part).strip()
        except httpx.HTTPStatusError as exc:
            raise provider_error(f"Gemini returned HTTP {exc.response.status_code}") from exc
        except (httpx.TimeoutException, httpx.NetworkError, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise retryable_provider_error(str(exc)) from exc


def build_llm_provider() -> llm_provider:
    provider = os.getenv("AI_PROVIDER", "demo").strip().lower()
    if provider == "demo":
        return demo_llm_provider()
    if provider in {"openai", "deepseek", "ollama"}:
        defaults = {
            "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
            "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
            "ollama": ("http://localhost:11434/v1", "llama3.2"),
        }
        default_url, default_model = defaults[provider]
        api_key = os.getenv(f"{provider.upper()}_API_KEY", "")
        if provider != "ollama" and not api_key:
            raise provider_error(f"AI_PROVIDER={provider} requires {provider.upper()}_API_KEY")
        model = os.getenv("AI_MODEL") or os.getenv(f"{provider.upper()}_MODEL") or default_model
        return openai_compatible_provider(api_key, os.getenv(f"{provider.upper()}_BASE_URL") or default_url, model)
    if provider == "claude":
        api_key = os.getenv("CLAUDE_API_KEY")
        if not api_key:
            raise provider_error("AI_PROVIDER=claude requires CLAUDE_API_KEY")
        return claude_provider(api_key, os.getenv("AI_MODEL") or "claude-3-5-haiku-latest")
    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise provider_error("AI_PROVIDER=gemini requires GEMINI_API_KEY")
        return gemini_provider(api_key, os.getenv("AI_MODEL") or "gemini-2.0-flash")
    raise provider_error("AI_PROVIDER must be demo, openai, claude, gemini, deepseek, or ollama")


def build_providers() -> tuple[search_provider, llm_provider]:
    search = brave_search_provider(os.environ["BRAVE_SEARCH_API_KEY"]) if os.getenv("BRAVE_SEARCH_API_KEY") else demo_search_provider()
    return search, build_llm_provider()
