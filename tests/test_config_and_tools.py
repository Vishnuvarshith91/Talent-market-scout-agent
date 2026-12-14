"""Tests for Settings validation, LLM provider factory, structured retry, and Adzuna HTTP errors & @tool."""

from __future__ import annotations

import pytest
import requests
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from src.config.settings import Settings
from src.nodes.collection import collect_jobs
from src.services.llm_factory import get_chat_model, invoke_structured
from src.tools.adzuna_client import AdzunaClient, AdzunaClientError
from src.tools.adzuna_tool import search_adzuna_jobs


class _MiniSchema(BaseModel):
    value: int


def test_settings_validation_and_provider_switching():
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        Settings(llm_provider="openrouter", openrouter_api_key="").validate_llm()
    with pytest.raises(ValueError, match="ADZUNA_APP_ID"):
        Settings(adzuna_app_id="", adzuna_app_key="").validate_adzuna()

    ollama_qwen = get_chat_model(Settings(llm_provider="ollama", ollama_model="qwen3:4b"))
    assert isinstance(ollama_qwen, ChatOllama)
    assert ollama_qwen.reasoning is False

    ollama_llama = get_chat_model(Settings(llm_provider="ollama", ollama_model="llama3.1:8b"))
    assert isinstance(ollama_llama, ChatOllama)
    assert ollama_llama.reasoning is None

    or_model = get_chat_model(Settings(llm_provider="openrouter", openrouter_api_key="sk-test", openrouter_model="openai/gpt-4o-mini"))
    assert isinstance(or_model, ChatOpenAI)


def test_invoke_structured_malformed_json_retries_and_recovers():
    attempts = {"count": 0}

    class FlakyWrapper:
        def invoke(self, messages):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise ValueError("Malformed JSON")
            return _MiniSchema(value=42)

    class FlakyLLM(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "flaky"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise NotImplementedError

        def with_structured_output(self, schema, **kwargs):
            return FlakyWrapper()

    res = invoke_structured(FlakyLLM(), _MiniSchema, [HumanMessage(content="test")], max_retries=2)
    assert res.value == 42
    assert attempts["count"] == 2

    class AlwaysBadLLM(FlakyLLM):
        def with_structured_output(self, schema, **kwargs):
            class Bad:
                def invoke(self, messages):
                    raise ValueError("Always invalid")
            return Bad()

    with pytest.raises(RuntimeError, match="Structured output failed"):
        invoke_structured(AlwaysBadLLM(), _MiniSchema, [HumanMessage(content="test")], max_retries=1)


def test_adzuna_client_429_http_date_4xx_and_malformed_records(monkeypatch):
    calls = {"n": 0}
    sleeps = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))

    class FakeResp:
        def __init__(self, status_code: int, payload: dict | None = None, headers: dict | None = None, text: str = ""):
            self.status_code = status_code
            self._payload = payload or {}
            self.headers = headers or {}
            self.text = text

        def json(self):
            return self._payload

    def fake_get_429_then_ok(url, params=None, timeout=20):
        calls["n"] += 1
        if calls["n"] == 1:
            return FakeResp(429, headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"})
        return FakeResp(200, payload={"results": [{"id": "9", "title": None, "company": None, "location": None}]})

    monkeypatch.setattr(requests, "get", fake_get_429_then_ok)
    client = AdzunaClient(settings=Settings(adzuna_app_id="id", adzuna_app_key="key"))
    postings = client.search("Python", "Bangalore", country="in", max_results=5)
    assert len(postings) == 1
    assert postings[0].title == "Untitled Role"
    assert len(sleeps) == 1  # single sleep, no double-sleep

    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResp(403, text="Forbidden"))
    with pytest.raises(AdzunaClientError, match="403"):
        client.search("Python", "Bangalore", country="in", max_results=5)


def test_search_adzuna_tool_and_zero_tool_call_fallback(monkeypatch):
    monkeypatch.setattr(
        AdzunaClient,
        "search",
        lambda self, what, where, country, max_days_old, max_results: [],
    )
    monkeypatch.setattr(
        "src.tools.adzuna_tool.get_settings",
        lambda: Settings(adzuna_app_id="id", adzuna_app_key="key"),
    )
    out = search_adzuna_jobs.invoke({"what": "Data Analyst", "where": "Bangalore"})
    assert out == []

    # Zero-tool-call LLM fallback in collect_jobs
    class NoToolLLM(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "notool"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            from langchain_core.messages import AIMessage
            from langchain_core.outputs import ChatGeneration, ChatResult
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok", tool_calls=[]))])

        def bind_tools(self, tools, **kwargs):
            return self

    monkeypatch.setattr(
        "src.nodes.collection.search_adzuna_jobs",
        type("T", (), {"invoke": staticmethod(lambda args: [])})(),
    )
    state = {
        "search_plan": {
            "title_variants": ["Data Analyst"],
            "location": "Bangalore",
            "country": "in",
            "date_days": 30,
            "target_postings": 25,
            "seniority": "Mid-level",
            "work_mode": "remote",
        }
    }
    res = collect_jobs(state, llm=NoToolLLM())
    assert any("did not emit tool calls" in w for w in res["warnings"])
    assert any("Mid-level" in q and "remote" in q for q in res["search_queries_used"])

    # Custom LLM whose bind_tools does not accept tool_choice still works cleanly
    class StrictBindLLM(NoToolLLM):
        def bind_tools(self, tools):
            return self

    res_strict = collect_jobs(state, llm=StrictBindLLM())
    assert any("did not emit tool calls" in w for w in res_strict["warnings"])
